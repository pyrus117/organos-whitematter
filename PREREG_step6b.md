# Pre-Registration: Organos Step 6B (H-Net Option 1A + Step 6 #1 Looped Hybrid L0 — Plain vs. Multi-Chunk EMA, 200M-BPE-Equiv Bytes)

**Date:** 2026-11-25
**Status:** Committed **strictly before launching** any Step 6B full training run on LXC 110.
**Peer Review:** Design options Q1 & Q2 selected in consultation with **Claude Fable 5.2** (`claude-fable-5-2`, effort `high`, full read-only codebase audit).

---

## 1. Research Question

Step 6 established **`step6_loop_hybrid_muon_l0_200m`** (`2 Prelude → 2 Looped Core × 3 → 2 Coda` + Mode B Hybrid L0 `BatchedMuon3D` micro-nets) as our **#1 overall architecture at 200M BPE tokens** (`3.34572` nats). Meanwhile, Step 3's early 80MB byte-level H-Net (`1.5870` BPB) suffered two diagnosed structural confounds:
1. Full causal self-attention inside the byte encoder/decoder across an unscaled identity skip let byte layers predict directly around the chunk core (`Δno_theme = 0.0000`).
2. `ctx = 1024` bytes gave H-Net half of BPE's 512-token context window, and `77.7M` bytes (~20M BPE tokens) was too short for cold-start byte learning.

**Step 6B** combines our #1 **Step 6 Looped Hybrid L0** core with **repaired 1-stage H-Net Dynamic Chunking (Option 1A)** at the full **200M BPE-equivalent text budget (`781.8M` raw UTF-8 bytes)**, and compares plain single-chunk micro-net inputs against **multi-chunk causal EMA inputs (Option 2B)**:

1. **Can repaired conv-only H-Net + Looped Hybrid L0 (`ctx=2048` bytes) eliminate the Step 3 bypass confound and close the BPB gap to BPE at 200M-token scale?**
2. **At the learned chunk level (where 1 chunk ≈ 1 word/phrase ≈ 4 bytes), does concatenating a long-range centered multi-chunk causal EMA (`decay=0.95`, ~20-chunk / ~78-byte time constant) improve over plain single-chunk micro-net inputs?**

---

## 2. Exact Architecture & Fixes (Peer-Audited by Claude Fable 5.2)

- **H-Net Byte Stage (Option 1A):**
  - `hnet_d_byte = 256`, `hnet_enc_layers = 3`, `hnet_dec_layers = 3`, `ctx = 2048` bytes (~525 BPE-token parity).
  - Each `CausalByteBlock` replaces global byte attention with local causal depthwise `Conv1d(256, 256, k=8, groups=256)` (`left-pad = 7`) + `conv_proj` + `FeedForward(256, 768, "leaky2")` (`mlp_mult = 3`). Local receptive field is 22 bytes per side (43 bytes through skip); all longer context must flow through the chunk-level Looped Cortex + Mode B Limbic core.
  - Zero-initialized `residual_proj = Linear(256, 256, bias=False)` skip (`x_dec = main_to_dec(z_up) + residual_proj(x_enc)`), matching `goombalab/hnet`.
  - `rms_norm(z_main)` before vectorized closed-form fp32 `smooth_and_dechunk` (`C = cumsum(log(max(1 - P, 1e-6)))`, lower-triangular masked before `exp()` so upper-triangle diffs never overflow in backward).
  - Chunk-level Cortex residual stream kept in fp32 (`rms_norm(enc_to_main(chunks)).float()`), matching `OrganosLM`.
- **Chunk-Level Core (Exact Step 6 `#1`):**
  - Split-Cortex Loop (`2 Prelude → 2 Looped Core × 3 → 2 Coda`, `loop_anchor = "gated"`, top-level `loop_gain`/`loop_gate_bias` init `1.0` in AdamW `wd=0`, `loop_gate.weight` zero-init in Muon, `head.weight` zero-init in AdamW `wd=0`).
  - Mode B Hybrid L0 (`64` nodes, `hidden = 64`, `BatchedMuon3D` at `0.25×` LR, `MicroNetBank` in fp32 to prevent `gfx1200` bf16 skinny-GEMM page faults, `limbic_center = 0.99`, `limbic_detach_input = true`, `fast_every = 8`, Triton recurrence kernel).
  - **Chunk Padding Mask (`valid_mask`):** Right-padded trailing chunk slots from `pack_chunks` are masked to exact zero after centering (preventing `_rms_norm(-in_mean)` pad firing), zeroed on `act_seq`/`dir_seq`, and excluded from `in_mean`, `ema_rate`, `fire_rate`, `active_min/max`, and EMA statistics.
  - **Seed Isolation:** `MicroNetBank` draws inside `fork_rng(devices=[])` with `w2` before `w1`, making Arm 1 and Arm 2 **bit-identical on every tensor at step 0 except `limbic.micro_bank.w1`**.
- **Arm 2 Multi-Chunk EMA (Option 2B):**
  - `limbic_micro_input = "token_and_ema"`, `limbic_micro_hidden = 64`, `limbic_micro_ema_decay = 0.95` (~20-chunk / ~78-byte time constant, well beyond the 22-byte encoder receptive field).
  - Exclusive past-only bias-corrected EMA computed in fp32 with autocast off, centered by `in_mean` before RMSNorm, and pad-masked.
  - Extra `1,572,864` weights read strictly the EMA half so a null result decisively kills chunk-level EMA with zero capacity-bottleneck excuse. **Conditional follow-up:** if Arm 2 achieves `EMA_WIN`, register a param-matched `token` (`limbic_micro_hidden = 112`, exact `3,670,016` micro-bank params) attribution control before scaling further.

---

## 3. Exact Arms, Data Parity & 300-Step Hardware Smoke Verification

- **Matched Text Budget:** Decoded all `200,000,154` tokens of FineWeb-Edu `train.bin` → `/mnt/organos/data/train_bytes.bin` (`781,819,420` bytes). Training runs **`781,778,944` bytes** (`11,929` steps × `batch 32` × `ctx 2048`, `micro = 16` grad-accum `2`, `eval_every = 1491` for 8 evenly spaced checkpoints).
- **Matched Validation Set:** Full `/mnt/organos/data/val_bytes.bin` (`8,110,262` bytes = 3,960 non-overlapping 2048-byte windows), decoded from full `val.bin`.
- **Corrected Apples-to-Apples BPE References:** Exact byte count of `val.bin[:2,097,152]` on LXC 110 is `8,106,366` bytes → **`3.865417` B/tok** (correcting `bytes_per_token()`'s 200k-token sample of `3.8838` B/tok):
  - Step 6 `#1` `step6_loop_hybrid_muon_l0_200m` (`3.34572` nats): **`1.2487` BPB**
  - Step 6 `#2` `step6_loop_hybrid_muon_l2_200m` (`3.35052` nats): **`1.2505` BPB**
  - Step 6 `step6_loop_flat_200m` (`3.35799` nats): **`1.2533` BPB**
  - Step 5a `step5a_modeb_hybrid_muon_l0_200m` (`3.38842` nats): **`1.2647` BPB**
  - Step 4 `step4_flat_200m` (`3.41033` nats): **`1.2728` BPB**

| Arm | Config | Micro-Net Input | Non-Emb Params | 300-Step Smoke VRAM | 300-Step Smoke Speed | 300-Step `Δno_theme` | Est. Wall |
|---|---|---|---:|---:|---:|---:|---:|
| **Arm 1** | `configs/step6b_hnet_loop_hybrid_l0_200m.json` | `token` (`h=64`) | **16,557,638** | 7,982 MiB | ~82k B/s | `+0.00330` nats/B | ~2.85h |
| **Arm 2** | `configs/step6b_hnet_loop_hybrid_ema_l0_200m.json` | `token_and_ema` (`h=64, d=0.95`) | **18,130,502** | 8,111 MiB | ~80k B/s | `+0.00427` nats/B | ~2.90h |

*(Both 300-step smoke runs passed on AMD RX 9060 XT with `0` non-finite skips, `0` GPU faults, `100%` live nodes, `7.2–7.6%` fire rate, bit-identical step-0 `train_loss=5.583659` & `l_max=1034`, settling to `l_max ≈ 487–496` & `pad_share ≈ 7–10%` by step 299. Total estimated wall time: ~5.75 hours.)*

---

## 4. Registered Decision Rules

All health bars required on both arms:
- `compression_ratio ∈ [3.4, 4.6]`
- `live_node_share >= 0.80`
- Masked `fire_rate ∈ [0.03, 0.20]`
- `theme_ablation_delta (Δno_theme) >= +0.0026` nats/byte (bypass confound definitively eliminated)
- `nonfinite_grad_skips == 0`

**Question 1 — H-Net Option 1A + Looped Hybrid L0 vs. Corrected BPE References (best healthy arm):**
- **`HNET_PARITY`:** `val_bpb <= 1.2487` (matches or beats Step 6 `#1` BPE champion from raw bytes).
- **`HNET_VIABLE`:** `val_bpb <= 1.2728` (matches or beats Step 4 Plain GPT BPE).
- **`HNET_PROGRESS`:** `val_bpb <= 1.3100` (major jump over Step 3's `1.5870`, within ~5% of BPE champion).
- **`HNET_FAIL`:** `val_bpb > 1.3400`.

**Question 2 — Multi-Chunk EMA (Arm 2) vs. Plain Chunk (Arm 1):**
- **`EMA_WIN` (provisional → triggers param-matched `token hidden=112` follow-up):** Arm 2 `val_bpb <= Arm 1 − 0.0040` AND Arm 2 ahead of Arm 1 at **`>= 6` of 8 checkpoints**.
- **`EMA_NULL`:** `|Arm 2 − Arm 1| < 0.0040` BPB (retires chunk-level EMA cleanly).
- **`EMA_HURT`:** Arm 2 `val_bpb >= Arm 1 + 0.0040`.

---

## 5. Blind Predictions (Committed Strictly Before Launch)

- **Claude Fable 5.2 blind prediction:**
  - Arm 1: **`1.305` BPB** (range `1.275 – 1.345`), `< 10%` chance of beating BPE champion (`1.2487`).
  - Arm 2 − Arm 1: **`−0.001` BPB** (range `−0.005` to `+0.003`, leaning `EMA_NULL`).
- **Our blind prediction (incorporating the strong 300-step smoke `Δno_theme` + clean `4.5×` chunking):**
  - Arm 1: **`1.285 – 1.320` BPB** (point guess **`1.298` BPB** — `HNET_PROGRESS`, with `~15%` chance of `HNET_VIABLE ≤ 1.2728` and `< 5%` chance of `HNET_PARITY ≤ 1.2487`).
  - Arm 2: **`1.283 – 1.318` BPB** (point guess **`1.296` BPB**; Δ ≈ `−0.002` BPB → **`EMA_NULL`** `~70%`, `EMA_WIN` `~20%`, `EMA_HURT` `~10%`).
  - Both arms hit `Δno_theme >= +0.020` nats/byte by 200M (totally shattering Step 3's `0.0000` bypass).
