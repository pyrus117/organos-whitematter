# LFM3-Omni-2B & LFM3-1.7B-Base Pre-Flight P0 + P2 Feasibility Results (2026-12-03)

**Date:** 2026-12-03  
**Hardware:** Homelab Proxmox LXC 110, AMD Radeon RX 9060 XT (16 GiB VRAM, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `PYTORCH_HIP_ALLOC_CONF` unset) — **0 Colab CU spent**  
**Code:** `src/organos/lfm3.py`, `scripts/lfm3_preflight_p0.py`, `scripts/lfm3_preflight_p2_oracle.py`, `tests/test_lfm3.py`  
**Raw artifacts on LXC 110:** `/mnt/organos/runs/{lfm3_omni_p0,lfm3_base_p0,lfm3_omni_p2_l06_5m,lfm3_omni_p2_l10_5m,lfm3_base_p2_l10_5m}/`

---

## 1. Decision Summary

**`LiquidAI/LFM3-Omni-2B` (`tap=L10`, `inject=(11, 14, 18)`) PASSED both Pre-Flight P0 and P2 Oracle Port and outperformed `ByteDance/Ouro-1.4B` on every measured beyond-window metric while running ~2.5–3× faster at slightly lower VRAM (`5.18 GiB`):**

1. **Pure-PyTorch implementation & parity:** `Lfm3Backbone` loads ONLY the 286 `model.language_model.*` (`1.729B`) bf16 tensors via streaming `safetensors.safe_open` (`3,297 MiB` VRAM, zero `transformers` dependency) and matched Liquid AI's official `Lfm3Model` (`transformers 5.24.0`, eager, `T=24 > sw=8`) to **`2.928e-6` max fp32 abs diff**; `5/5` unit tests (`19/19` combined with Ouro tests) passed.
2. **Critical BOS attention-sink finding (must keep in all LFM3 segmented runs):** On a 5-doc diagnostic, omitting `<|startoftext|>` (`bos_token_id = 124894`) at position 0 of each `512`-token segment inflated `LFM3-Omni-2B`'s segmented NLL by **`+0.644` nats** (`3.4249` vs `2.7808`), creating a fake `+0.896` gap (whereas `LFM3-1.7B-Base` was nearly invariant: `2.558` vs `2.534`). Pinning `<|startoftext|>` unperturbed at position 0 of every `512`-token segment and of the `full 2048` reference (scoring identical target tokens) eliminated the confound completely (`Seg 1 gap = 0.00000`).
3. **No hidden SSM confound:** Verified directly from `modeling_lfm3.py` that LFM3's 13 `conv` layers are finite width-7 depthwise convolutions (`k=7`, 6-token history) and 5 layers are `W=256` sliding attention; only 6 layers (`L02, L06, L10, L14, L18, L22`) use global attention.
4. **Best tap point:** **`tap = L10` (`inject = 11, 14, 18`)** decisively beat `tap = L06` (`inject = 7, 10, 14, 18`) on `LFM3-Omni-2B` (`R_O_pure = 20.8%` vs `16.2%`, OOD pure `22.0%` vs `17.9%`, faster throughput), and beat `Ouro-1.4B` (`R_O_pure = 19.3%`, OOD pure `13.0%`).
5. **Omni vs. Base comparison:** `LFM3-Omni-2B` showed **zero loss of pure beyond-window port readability** relative to `LFM3-1.7B-Base` (`R_O_pure = 20.8%` vs `19.7%`; OOD pure `22.0%` vs `21.7%`). The only difference on raw book prose is a larger static `seg1` chat-to-prose shift on Omni (`+0.1208` vs `+0.0255` on Base/Ouro), which `C1`/`C2` controls strip out cleanly (or which disappears if training/evaluating on conversational/multimodal streams).

---

## 2. Pre-Flight P0 Results (BOS-Pinned, 1,000× Paired Doc Bootstrap)

| Checkpoint | `philosophy_ethics_val` (211 docs) | `fineweb_edu_val` (147/151 docs) | `phil` `win512` / `full2048` | Tap Top-8 Outlier (`L06`/`L10`) | Gate (`≥ 0.04`) |
|---|---:|---:|---:|---:|---|
| **`Ouro-1.4B`** *(ref)* | `+0.39125` `[+0.3746, +0.4070]` | `+0.22266` `[+0.2110, +0.2341]` | `2.6325 / 2.2413` | `8.73%` (`h_0`) | PASS |
| **`LFM3-Omni-2B`** | **`+0.40738`** `[+0.3883, +0.4258]` | **`+0.25442`** `[+0.2404, +0.2684]` | `3.0738 / 2.6664` | `5.31%` / `5.66%` | **PASS (10.2×)** |
| **`LFM3-1.7B-Base`** | **`+0.42305`** `[+0.4057, +0.4401]` | **`+0.25556`** `[+0.2429, +0.2682]` | `2.8070 / 2.3839` | `5.99%` / `6.79%` | **PASS (10.6×)** |

- **Measured pre-layer residual RMS (`philosophy_ethics_val`, `[L06, L07, L10, L11, L14, L18, L22]`):**
  - `LFM3-Omni-2B`: `[0.0369, 0.0429, 0.0505, 0.0626, 0.0819, 0.1360, 0.2221]` (`rms_embed = 0.0243`, `rms_final = 3.3489`)
  - `LFM3-1.7B-Base`: `[0.0338, 0.0398, 0.0497, 0.0609, 0.0817, 0.1372, 0.2318]` (`rms_embed = 0.0238`, `rms_final = 1.7444`)
- No tap layer exceeded `8%` top-8 centered variance (`< 25%` bar) → `channel_norm` not needed.

---

## 3. Pre-Flight P2 Oracle Port Results (`5.00M` Tokens, `2.88M` Trainable Params, Seed 0)

All LFM3 P2 runs trained on `3,173` single-doc `uint32` streams (`6.50M` unique tokens, zero cross-doc seams) re-tokenized from `ouro_philosophy_ethics_train_2049.npy`, reserving the last 16 streams for init calibration. Optimizer: Muon (`w1, w2, theme_proj`) + AdamW (`site_gate_raw`), `lr=3e-3 → 0.0`, `warmup=30`, `wd=0.0`, `grad_accum=8` (`16,384` tok/step, `305` steps), `gate=0` bit-exact C0 parity verified before every run.

| Metric | `Ouro-1.4B` (`tap=0`, ref) | `LFM3-Omni-2B` (`L06`, inj `7,10,14,18`) | **`LFM3-Omni-2B` (`L10`, inj `11,14,18`)** | **`LFM3-1.7B-Base` (`L10`, inj `11,14,18`)** |
|---|---:|---:|---:|---:|
| **Trainable params** | `2,883,587` | `2,883,588` | `2,883,587` | `2,883,587` |
| **Wall time / `tok/s` (w/ eval)** | `~80m` / `~1,000` | `36.8m` / `2,261` (`~2,840` train) | **`35.4m` / `2,355` (`~3,070` train)** | **`35.5m` / `2,347` (`~3,060` train)** |
| **Peak VRAM / skips** | `5,330 MiB` / `0` | `5,208 MiB` / `0` | **`5,176 MiB` / `0`** | **`5,176 MiB` / `0`** |
| **`R_O_raw` (`≥ 25%` gate)** | `25.7%` (`+0.10054`) | `51.0%` (`+0.20771`) | **`53.2%` (`+0.21661`)** | **`27.9%` (`+0.11815`)** |
| **`R_O_pure` (`seg - full`)** | `19.3%` (`+0.07549`) | `16.2%` (`+0.06584`) | **`20.8%` (`+0.08466`)** | **`19.7%` (`+0.08333`)** |
| **`pureΔ` 95% doc CI** | `[+0.0676, +0.0848]` | `[+0.0624, +0.0693]` | **`[+0.0808, +0.0886]`** | **`[+0.0797, +0.0870]`** |
| **`R_O_adj` (`raw - seg1`)** | `~19%` | `19.4%` | **`23.5%`** | **`21.9%`** |
| **`seg1Δ` (domain shift)** | `+0.025` | `+0.12871` | `+0.12084` | **`+0.02545`** |
| **Final `site_gates`** | *(passes 1–3)* | `[0.060, 0.027, 0.018, 0.029]` | `[0.067, 0.023, 0.028]` | `[0.086, 0.014, 0.016]` |
| **Wrong-doc `swap - seg`** | `+0.28775` | `+0.12710` `[+.123,+.131]` | **`+0.14698`** `[+.142,+.153]` | **`+0.12649`** `[+.122,+.131]` |
| **Wrong-doc `swap - full`** | `+0.36324` | `+0.19294` | **`+0.23164`** | **`+0.20982`** |
| **OOD `FineWeb` Pure `seg-full`** | `+0.02906` (`13.0%`) | `+0.04556` (`17.9%`) | **`+0.05605` (`22.0%`)** | **`+0.05547` (`21.7%`)** |
| **OOD `FineWeb` `seg1 Δ` vs C0** | *(near 0)* | `-0.02797` | **`-0.01995`** | `+0.05697` |

---

## 4. Practical Implications for Next Step

- **LFM3-Omni-2B is green-lit as an Organos Limbic backbone** (`tap=L10`, `inject=(11, 14, 18)`, BOS sink pinned unperturbed at position 0, `uint32` token packs).
- **Zero-CU local Pilot 1 is now realistic:** At `~3,070 tok/s` training speed on the RX 9060 XT, a full `25M`-token Limbic arm (`L`, `C2`, or `C1`) takes roughly **~2.5 hours locally** (all 3 arms overnight for `0` Colab CU).
- **Recommended next step:** Wire `HybridAssociativeLimbic` (`16×64` Mode A, `diag(beta)` BPTT) onto `Lfm3Backbone` at `tap=L10, inject=(11, 14, 18)` (sharing the exact same `Lfm3OrganosLM` wrapper for both `LFM3-Omni-2B` and `LFM3-1.7B-Base`), run a quick P1 smoke check, and run the 3-arm 25M-token Pilot 1 carry test (`L` vs `C2` vs `C1`) locally on the RX 9060 XT (plus optional multimodal/conversational evaluation on `LFM3-Omni-2B` once text carry is confirmed).
