# Pre-Registration: Organos-350M TPU-Optimized Scale-Up (`v6e-1` / JAX + PyTorch Bridge)

**Date:** 2026-11-28  
**Branch:** `scale-350m` (`/home/nate/Projects/hyper-router llm`)  
**Peer Audit:** `notes/organos_350m_tpu_audit_opus_2026-11-28.md` (Claude Opus `--effort xhigh`, verdict `MODIFY_PLAN` — all 8 mandatory modifications locked below)  
**Target Pretrain Hardware:** Google Colab TPU **`v6e-1`** (Trillium, 32 GiB HBM, 918 TFLOPS peak bf16, ~4.08 CU/hr; `v5e-1` 16 GiB fallback with 10B token cap; `v2-8` dropped)  
**Target Post-Train Hardware:** Homelab Proxmox LXC 110 AMD Radeon RX 9060 XT (16 GiB VRAM, ROCm 7.2.4, `0` Colab CU for Stages 0–3)

---

## 1. Locked Architectures (MXU-Aligned, Untied `32K` Vocab, `ctx = 2048`)

| Field | `Organos-110M` Proxy (`scale110m_proxy_tpu.json`) | `Organos-350M` Flagship (`scale350m_flagship_tpu.json`) |
|---|---|---|
| **Total / Non-Emb Params** | `162.0M` / **`111.6M`** | **`342.5M`** / **`275.4M`** |
| **Width & Heads** | `d = 768`, `H = 6`, `head_dim = 128`, MHA | `d = 1024`, `H = 8`, `head_dim = 128`, MHA |
| **Layer Split (`1:1:1`)** | `12L`: `4P(W=256) + 4C×3 + 4D` = **`20` eff L** | `18L`: `6P(W=256) + 6C×3 + 6D` = **`30` eff L** |
| **Attention & QK** | `split_qkv=True`, `qk_gain_max=3.0`, `rope_base=10000`, `softcap=15.0`, Splash `LocalMask(255, 0)` + `segment_ids` | Same |
| **Activation** | `leaky2` (`LeakyReLU(0.5)^2`, `mlp_mult = 4`) | Same |
| **Embeddings** | Untied `vocab = 32,768` (`IDs 0–63` reserved, `0 = EOT`), zero-init `head` | Same |
| **Limbic (Locked L0)** | `N = 128`, `limbic_layer = 0`, `detach_input = True`, `Mode B` dense-masked (`micro_hidden = 192`, `theme_dim = 192`), `log` decays `β ∈ [0.60, 0.995]`, `target_rate = 0.08`, `fast_decay = 0.9`, `fast_scale = 0.25`, `fast_every = 8`, `hebb_lr = 0.05` | Same with `micro_hidden = 256`, `theme_dim = 256` (`42.1M` Limbic = `12.3%`) |
| **Packing & Reset** | `[EOT d1 ... EOT d2 ...]`, `seg = cumsum(idx == 0)`, Splash `segment_ids` all layers, Limbic zeroed at `idx == 0`, mirrored in PyTorch + Triton | Same |
| **Control Arm** | Matched `loop_flat-110M` (identical `d, H, 12L`, no Limbic) | Selected by Gate 2 (`Organos-350M` iff Gate 2 passes, else `loop_flat-350M`) |

---

## 2. Locked TPU / JAX Implementation Invariants

1. **Dense-Masked Mode B Bank:** `(S, d) @ (d, N*h) → fp32 leaky2 ⊙ where(s > 0, s, 0) → (S, N*h) @ (N*h, theme_dim)` (bf16 MXU with `preferred_element_type=f32`, fp32 `leaky2` & `s`-gating; mirrored identically in PyTorch `limbic_micro_dispatch="dense"`).
2. **One Global-Batch Limbic Scan per Optimizer Step:** Run `s_all, vjp = jax.vjp(limbic_scan, limbic_params, h_all)` once over all `B = 128` sequences (`262,144` tokens), accumulate `ds` (`134 MB`) across micro-batches, then call `vjp(ds_acc)` once. Use two-level remat (`16 × 16` chunks) and **`jax.lax.Precision.HIGHEST`** + fp32 state (`u, s, trace, fast_lat, θ, β`) on all Limbic ops.
3. **Memory & Compile Policy:** Selective remat (save dot outputs; ~`3.1 GF/tok` vs `4.1 GF/tok` full remat), mandatory chunked cross-entropy (`≤ 2,048` tokens/chunk = `0.27 GB`), `lax.scan` over stacked params within homogeneous layer groups (prelude/core/coda), fp32 master weights + fp32 Muon/AdamW momentum, pinned `jax`/`libtpu`/`orbax` + persistent compile cache.
4. **Silent Bridge Guards (Verified in Gate 0):** Interleaved RoPE (`0::2 / 1::2`), Splash `LocalMask(window_size=(255, 0))` (256 keys), explicit fp32 `q` pre-scale `gain / √128`, transposed 2D Linear weights in `safetensors` bridge, `split_qkv` in both frameworks.

---

## 3. Locked Optimizer, Schedule & Homeostasis (`262,144` tok/step = `128 × 2048`)

- **Muon (`5`-step quintic Newton-Schulz, `match_rms_adamw`, `mom = 0.95` fp32, Nesterov, `wd = 0.10`):**
  - All 2D Cortex weights (`wq, wk, wv, proj, up, down, loop_gate`, `lr_mult = 1.0`) and 2D Limbic weights (`w_in, w_lat, theme_proj`, `limbic_lr_mult = 0.25`).
  - **BatchedMuon3D (`vmap` over `N = 128`, dormant-expert skip, `wd = 0.10`):** `MicroNetBank` (`w1, w2`, `micro_lr_mult = 0.25`).
- **AdamW (`betas = (0.9, 0.95)`, `wd = 0.0`):**
  - `embed` & scalar params (`loop_gain, loop_gate_bias, qk_gain_logit, theme_gate, decay_log`): **`adam_mult = 0.5`** (`1.0e-3` at `lr = 0.0020`).
  - `head`: **`head_lr_mult = 0.3`** (`6.0e-4` at `lr = 0.0020`, `μP` output-layer rule).
- **Peak LR & Proxy Transfer:**
  - `110M` proxy (`d = 768`) LR sweep: `{0.0016, 0.0023, 0.0032}` over `1.0B` compressed WSD (`0.75B` stable + `0.25B` linear-to-0); transfer winner `× √(768/1024) = × 0.866` to `350M` (prior point estimate: **`lr = 0.0020`**).
- **Schedule (Flagship WSD `75% / 25%`):**
  - `20B` target (`v6e-1`, `76,294` steps): `500`-step warmup (`131M`), stable trunk to step `57,220` (`15.0B`), linear decay to `0.0` over `19,074` steps (`5.0B`).
  - `10B` fallback (if `v5e-1` or partial CU cap): `500`-step warmup, stable trunk to `7.5B`, linear decay to `0.0` over `2.5B`.
- **Homeostasis:** Keep `homeo_lr = 0.20`, `θ`-EMA `0.10`, `center_mom = 0.99`, `calibrate_theta` (3 iters on 16 packed calibration streams before step 0).
- **Checkpointing:** Rolling async Orbax resume checkpoints (`latest` + `prev`) every **30 minutes**; permanent full-state WSD trunk anchors at `{2B, 5B, 7.5B, 10B, 12.5B, 15B}`; weights-only bf16 milestones every `1B`.

---

## 4. Locked `32K` Tokenizer & `20B` Multi-Domain Corpus Pack

- **Tokenizer:** `32,768` byte-level BPE (`uint16`), GPT-4 regex with single-digit splitting (`\p{N}{1}`), **IDs `0–63` reserved (`0 = EOT`)**, trained on a `1,024 MB` domain-stratified text sample (`187,425` docs across all 7 domains), frozen & SHA-256 locked: `c3503effb35dc32fa279b8a4a097f7449e2ef4b6cde59c2f80c16600cd0bff83` (`personal:organos/scale_350m/data_32k_20b/tokenizer_32k.json`).
- **Revised Mix (constant through cooldown; document-interleaved BEFORE packing into `~40` shards; all live-verified Parquet-native, non-gated HF repos):**
  - `46%` (`9.2B`) FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-100BT`)
  - `15%` (`3.0B`) Stack-Edu (`common-pile/stackv2_edu_filtered`, multi-language educational code)
  - `12%` (`2.4B`) FineMath-4+ (`HuggingFaceTB/finemath`, `finemath-4plus`)
  - `10%` (`2.0B`) Open-Access & Classic Books (`common-pile/doab_filtered` + `common-pile/project_gutenberg_filtered`, English + OCR-quality filtered)
  - `8%` (`1.6B`) Sci / Med (`common-pile/peS2o_filtered` + `common-pile/pubmed_filtered`)
  - `5%` (`1.0B`) Philosophy & Ethics (`timaeus/pile-philpapers` `≤ 2` epochs + `AiresPucrs/stanford-encyclopedia-philosophy` + `JackHsieh/peS2o-humanities` to hold exact `5.0%` through all `40` shards; carve out a **strictly disjoint `≥ 100M`-token Stage-0 reserve** from `pile-philpapers` FIRST!)
  - `4%` (`0.8B`) Legal (`common-pile/caselaw_access_project_filtered`, boilerplate stripped)
- **Validation & Contamination Gate:**
  - Global alignment-free 64-gram contamination check of **all** training shards against **all 5** validation suites (`val_fineweb`, `val_philosophy`, `val_code`, `val_math`, `val_books`).
  - Report exact **document-aligned BPB** = `Σ nats / (ln 2 · Σ UTF-8 bytes)` counting `EOT = 0` as `0` bytes; re-score Step 9 under this exact protocol (`scripts/eval_doc_bpb.py`).
  - **Measured Step 9 (`16.48M`, `4.0B`, `ctx = 512`, `8K` BPE) Document-Aligned Baselines (RX 9060 XT, bf16):**
    - `val.bin` (`1,702` docs, `2,097,153` scored tok, `8,094,459` UTF-8 bytes): **`doc_val_loss = 3.00021` nats**, **`doc_val_bpb = 1.12142` BPB** *(vs. legacy un-masked `2.99218` / `1.1168`)*.
    - `val_philosophy_ethics.bin` (`222` docs, `2,946,985` scored tok, `10,990,596` UTF-8 bytes): **`doc_val_loss = 3.65698` nats**, **`doc_val_bpb = 1.41466` BPB** *(vs. legacy un-masked `3.47285` / `1.3434`; higher due to `~13.3k`-tok long docs cold-resetting every 511 tok under `ctx = 512`)*.

---

## 5. Locked Pre-Registered Gates & Kill Rules

### Gate 0 — CPU FP32 Parity (`HIGHEST` Precision, `0 CU`)
- Cortex logits `max|Δ| ≤ 1e-5`; gradients relative error `≤ 1e-4`.
- Limbic at `T = 128`: `0` spike flips and `max|Δu| ≤ 1e-5`. At `T = 2048`: flip rate `≤ 1e-5` per unit-step and `|Δloss| ≤ 1e-4`.
- Mask & RoPE tests: offset `255` visible, `256` masked; segment & EOT reset semantics identical; interleaved RoPE verified.
- 1-step optimizer parity: Adam rel error `≤ 1e-6`; Muon rel error `≤ 1e-5` (fp32 NS) or `≤ 1e-2` (bf16 NS); `post_step_update` exact; `safetensors` round-trip bit-exact.

### Gate 1 — TPU Bring-Up & Benchmark (`≤ 3h` / `~10 CU`)
- Zero XLA recompiles after step 2; cold compile `≤ 10 min`, cached `≤ 1 min`.
- Peak HBM `≤ 85%` of chip capacity (`≤ 27.2 GiB` on `v6e-1`, `≤ 13.6 GiB` on `v5e-1`).
- Global Limbic scan `≤ 8%` of step time; dense Mode B bank `≤ 10%` of step time.
- Throughput `≥ 85k tok/s` (`v6e-1`) or `≥ 20k tok/s` (`v5e-1`); record live Colab `CU/hr`.
- Step-0 loss TPU vs. CPU-JAX `|Δ| ≤ 2e-3`; `300` steps with `0` NaNs; kill-and-resume produces bit-identical batch hashes and loss continuity within `1e-3`.

### Gate 2 — `Organos-110M` Proxy Ladder (`~15h` / `~61 CU` on `v6e-1`)
- Winning LR from `{0.0016, 0.0023, 0.0032}` is **not** at a sweep edge (if at edge, extend 1 step before flagship).
- **Equal-wall-clock attribution (`2` seeds each, `~2B` tokens/run):** `Organos-110M` (`limbic_layer = 0`, Mode B dense) must beat matched `loop_flat-110M` by **`≥ 0.015` nats** on the 2-seed mean **with the same sign on both seeds** — otherwise the `350M` flagship runs `loop_flat-350M` (Mode A allowed only as tie-break arm).
- Limbic health: `≥ 95%` nodes live with firing rate in `[0.04, 0.16]`, `Δno_theme > 0`.
- **Bridge verification:** Converted PyTorch `110M` checkpoint evaluates within `5e-3` nats of TPU doc-aligned val loss on RX 9060 XT and runs `50` SFT steps cleanly.

### Gate 3 — `Organos-350M` Flagship Launch & In-Run Monitors
- **Pre-launch budget lock:** `forecast_hours = tokens / measured_tok_s × 1.15` must fit within `available_hours − 20h` (or plan explicit WSD trunk pause points at `{2B, 5B, 7.5B, 10B, 15B}`).
- **2.0B Kill Check:** `val_fineweb` at `2.0B` must be **`≥ 0.05` nats below** the `110M` proxy at `2.0B`.
- **Continuous Health Monitors (every `250M` tokens, all 5 domains):** pre-softcap logit saturation `≤ 5%`, `≤ 25%` of heads at the `3.0` `qk_gain` cap, Limbic firing rates in `[0.04, 0.16]`.
- **Spike protocol:** Any loss spike `> +0.1` nats not recovering within `500` steps → roll back to prior 30-min checkpoint, skip offending window, multiply `lr × 0.8`.
