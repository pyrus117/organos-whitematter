# Pre-Registration: Organos Step 5 (Unchaining Mode B — BatchedMuon3D, Mid-Cortex Layer 2, & Triton Limbic)

**Date:** 2026-11-24
**Status:** Committed **strictly before syncing or launching** any Step 5 run on LXC 110.

---

## 1. Research Question

In Step 4 (200M tokens), **`step4_modeb_hybrid_200m`** earned massive, growing Cortex reliance (`Δno_theme = +0.388` nats), surged back from `+0.0314` behind at 100M to edge out Plain GPT right at 200M (`3.4097` vs. `3.4103`), and learned real domain themes — while code audit revealed **two severe architectural/optimizer handicaps** holding Mode B back:

1. **Optimizer handicap:** `MicroNetBank.w1` `[64, 384, 64]` and `w2` `[64, 64, 128]` are 3D tensors, so `p.dim() == 2` excluded them from `Muon (lr=8e-3, wd=0.1)` and silently dumped them into **`AdamW (lr=2e-3, wd=0.0)`** even though each specialist only wakes on ~7.5% of tokens.
2. **Layer-0 context blindness:** `MicroNetBank` ran before Cortex Block 0, reading isolated single-token embeddings (`embed(x_t)`) rather than contextualized multi-word sentence vectors.
3. **Engineering bottleneck:** Hybrid's 512-step Python loop took 1,340 ms/step (`10.5k tok/s`, 5.52h for 200M). Our new fused Triton recurrence kernel (`src/organos/limbic_triton.py`) cuts the 512-step forward+backward to **2.02 ms/step** (>500× recurrence speedup), and `BatchedMuon3D` orthogonalizes all 64 micro-nets in **2.31 ms/step**.

Step 5 isolates and tests these two fixes cleanly at **200M tokens** against our existing Step 4 baselines (`step4_flat_200m = 3.4103`, `step4_modea_hebbian_200m = 3.4025`, `step4_modeb_hybrid_200m = 3.4097`) so the winning unchained Mode B architecture can then be promoted to a **500M-token true overtraining run** (`count_corpus.bin`) in Step 5b.

---

## 2. Arms & Exact Setup

Machine: Homelab `LXC 110` (`rocm`, detached runner `scripts/step5_runner.sh`), AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, `train.bin` 200M tokens, full `val.bin` 2,097,152 tokens, `eval_every = 1525` [~25M tok], `Muon lr = 8e-3` Cortex + `BatchedMuon3D lr = 8e-3, wd = 0.1` Micro-Nets, `limbic_lr_mult = 0.25` router).

| Arm | What Changes vs. Step 4 Mode B | Non-Emb Params | Active / Tok | Est. Runtime |
|---|---|---:|---:|---:|
| **`step5_modeb_hybrid_muon_l0_200m`** | **Fix #1 only:** `BatchedMuon3D (lr=8e-3, wd=0.1)` + Triton (`fast_every=8`) at Layer 0 | 16.18M | ~14.25M | ~60 min |
| **`step5_modeb_hybrid_muon_l2_200m`** | **Fix #1 + Fix #2 (Headline):** `BatchedMuon3D` + **Mid-Cortex `limbic_layer=2`** (`detach_input=false, detach_router=true`) + Triton | 16.08M | ~14.15M | ~60 min |
| **`step5_modeb_hebbian_muon_l2_200m`** | **Zero-backprop Hebbian WTA + Fix #1 + Fix #2:** `BatchedMuon3D` + **Mid-Cortex `limbic_layer=2`** (`detach_input=false`) + Triton | 16.06M | ~14.13M | ~55 min |

Total estimated runtime: ~2h 55m.

---

## 3. Registered Decision Rules

### Health Bars (required for any Pass/Win)
1. `live_node_share >= 0.80`
2. `fire_rate ∈ [0.03, 0.20]` with `active_min < active_max`
3. `proto_cos <= 0.25`
4. `theme_ablation_delta >= +0.010` nats

### Verdicts vs. `step4_flat_200m` (`3.4103` nats)
- **`SCALE_STRONG_WIN`:** All 4 health bars met AND `val_loss <= 3.3803` (beats flat by **≥ 0.030 nats** AND beats Mode A `3.4025` by **≥ 0.020 nats**).
- **`SCALE_WIN`:** All 4 health bars met AND `val_loss <= 3.3953` (beats flat by **≥ 0.015 nats**).
- **`SCALE_PASS`:** All 4 health bars met AND `val_loss <= 3.4203`.
- **`SCALE_FAIL`:** `val_loss > 3.4203` OR violates any health bar.

### Causal Bottleneck Attribution Tests
- **`MUON_BOTTLENECK_CONFIRMED`:** `step5_modeb_hybrid_muon_l0_200m <= 3.3997` (beats Step 4 Layer-0 AdamW Mode B Hybrid `3.4097` by ≥ 0.010 nats).
- **`MIDCORTEX_CONFIRMED`:** `step5_modeb_hybrid_muon_l2_200m <= step5_modeb_hybrid_muon_l0_200m − 0.010` (moving specialist micro-nets to contextualized Layer-2 representations adds ≥ 0.010 nats on top of BatchedMuon3D).

### Step 5b Promotion Rule
- If any Step 5 arm earns **`SCALE_WIN`** or **`SCALE_STRONG_WIN`**, promote the champion to a **500M-token overtraining run** (`count_corpus.bin`, ~40M tokens per micro-net) head-to-head against a 500M Plain GPT baseline.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted 200M `val_loss` (nats) | Predicted Δ vs. Flat (`3.4103`) | Predicted `Δno_theme` | Predicted Speed |
|---|---|---|---|---|
| `step5_modeb_hybrid_muon_l0_200m` | 3.375 – 3.405 (guess **3.392**) | −0.035 to −0.005 (guess **−0.018**) | +0.25 – +0.60 | 50k–65k tok/s |
| `step5_modeb_hybrid_muon_l2_200m` | **3.340 – 3.385** (guess **3.365**) | **−0.070 to −0.025 (guess −0.045)** | +0.40 – +1.20 | 50k–65k tok/s |
| `step5_modeb_hebbian_muon_l2_200m` | 3.375 – 3.410 (guess **3.395**) | −0.035 to 0.000 (guess **−0.015**) | +0.05 – +0.35 | 50k–65k tok/s |

- **Predicted odds:** `MUON_BOTTLENECK_CONFIRMED`: **75%** · `MIDCORTEX_CONFIRMED`: **80%** · `step5_modeb_hybrid_muon_l2_200m` achieves `SCALE_STRONG_WIN` (`<= 3.3803`): **70%** · Triton speedup ≥ 4× on Mode B Hybrid (`>= 42k tok/s`): **95%**.
- **Qualitative prediction:** Placing the limbic layer at Layer 2 will produce visibly more conceptual, multi-word specialist themes (less single-punctuation/suffix clustering) and stronger `"In ancient Rome, ..."` topic separation than Layer 0.

---

## 5. Addendum — Step 5a (Post-Audit Fixes & Sparse-Batch Muon Calibration, 2026-11-24)

### What Happened on the Original Step 5 Launch
- **`step5_modeb_hybrid_muon_l0_200m`** completed on RX 9060 XT at **`3.4241` nats (`1.2719` BPB, +0.0138 vs. flat → formal `SCALE_FAIL`)**, while confirming the Triton speedup (**57.1k tok/s**, 1.01h vs. 5.52h in Step 4, **5.4× faster**).
- During the high-LR phase (`lr ≈ 0.008`), `l0` lagged flat by `+0.234` (25M) and `+0.298` (50M), then snapped back to `+0.0138` once cosine decay cooled LR below `~0.005`.
- **`step5_modeb_hybrid_muon_l2_200m`** auto-started and immediately spiked `+0.42` / `+0.51` nats at steps 200 and 300 as warmup hit `lr = 0.008`, and was halted at ~300 steps following the pre-launch peer audit (`notes/step5_peer_audit_2026-11-24.md`).

### Verified Fixes Applied in Step 5a (Zero Architectural Departure from Organos Vision)
1. **Sparse-batch Muon LR (`micro_lr_mult = 0.25`, `lr = 2e-3`):** Each micro-net sees ~8% of tokens per step (~12.5× smaller batch than Cortex; `√0.08 ≈ 0.28`). Verified via 25M-token probes on the exact 200M cosine schedule: `1.0 → 4.2923`, `0.5 → 4.0818`, **`0.25 → 4.0507`** (`−0.0079` ahead of `step4_flat_200m = 4.0586` and ahead of `step4_modea_hebbian_200m = 4.0532` right at 25M!).
2. **Calmer `theme_gate` updates:** Routed `*.theme_gate` into the `limbic_lr_mult` (`0.25×`) AdamW group instead of full Cortex `8e-3` AdamW, while keeping unnormalized `theme_ctx` to preserve variable-intensity threshold firing.
3. **Causal router input centering for `HybridAssociativeLimbic` (`limbic_center = 0.99`):** A 400-step `l2` probe revealed severe mid-Cortex Muon anisotropy (mean vector norm `0.675`), starving 32/64 uncentered nodes (`fire_rate = 0.0188`). Adding strictly causal running-mean centering (matching `HebbianOjaLimbic`) restored `fire_rate = 0.0786` with **60/64 nodes balanced in `[0.04, 0.12]`**, `0/64` starved, and zero spikes.
4. **Fixed `fast_every = 8` chunked Hebbian memory:** Replaced boolean-OR `max` × `5.7× lr` with decayed firing accumulation + chunk-averaged trace × plain `fast_lr` (raising cosine vs. per-token from `0.863 → 0.940` and memory retention from `12% → 31%`), and re-zeroed `w_lat`'s diagonal after each step.
5. **Exact Cortex `init_weights` parity & BPTT safety:** Deferred `theme_proj` RNG draws to the end so all Step 5a arms start with bit-identical Cortex weights to `step4_flat_200m`. Added separate limbic vs. Cortex gradient clipping and a non-finite gradient skip guard in `train.py`.
6. **Target-device Triton parity gate:** `scripts/check_triton_parity.py` verified fp32 fwd+bwd parity directly on the RX 9060 XT (`loss_diff ≤ 9.5e-7`, `max_rel_grad_err ≤ 1.8e-5`) and runs automatically before Step 5a training.

### Step 5a Arms, Decision Rules, & Control Gate
- **Arms (`scripts/step5a_runner.sh`, `seed = 0`, 200M tokens):** `step5a_modeb_hybrid_muon_l0_200m`, `step5a_modeb_hybrid_muon_l2_200m`, `step5a_modeb_hebbian_muon_l2_200m`.
- **Verdict thresholds:** Identical to §3 above (`SCALE_STRONG_WIN <= 3.3803`, `SCALE_WIN <= 3.3953`, `SCALE_PASS <= 3.4203`, `MUON_BOTTLENECK_CONFIRMED <= 3.3997`, `MIDCORTEX_CONFIRMED <= l0 − 0.010`), noting `Δno_theme` is treated as a *non-bypass* check rather than proof of net benefit.
- **Registered Attribution Control Gate (before any 500M promotion):** If any Step 5a arm earns **`SCALE_WIN`** (or beats `step4_flat_200m = 3.4103` meaningfully), run a matched-capacity **frozen stateless random-router control** (`hebbian_oja` with `decay_min=decay_max=0.0, hebb_lr=0, repel=0, lateral_scale=0, reset_scale=0`) at the winning layer before promoting to 500M tokens, to confirm learned threshold+lateral routing beats random sparse capacity.

### Updated Calibrated Predictions (Step 5a, Committed Before Launch)
| Arm | Predicted 200M `val_loss` (nats) | Predicted Δ vs. Flat (`3.4103`) |
|---|---|---|
| `step5a_modeb_hybrid_muon_l0_200m` | **3.382 – 3.402** (guess **3.392**) | −0.028 to −0.008 (guess **−0.018**) |
| `step5a_modeb_hybrid_muon_l2_200m` | **3.372 – 3.398** (guess **3.385**) | −0.038 to −0.012 (guess **−0.025**) |
| `step5a_modeb_hebbian_muon_l2_200m` | **3.388 – 3.412** (guess **3.398**) | −0.022 to +0.002 (guess **−0.012**) |

- **Calibrated odds:** `MUON_BOTTLENECK_CONFIRMED`: **75%** · `MIDCORTEX_CONFIRMED`: **45%** · `SCALE_WIN` (`<= 3.3953`): **75%** · `SCALE_STRONG_WIN` (`<= 3.3803`): **25%**.

---

## 6. Addendum — Step 5a Attribution Control (`step5a_ctrl_randhash_muon_l0_200m`, 2026-11-24)

### Motivation
`step5a_modeb_hybrid_muon_l0_200m` earned **`SCALE_WIN`** at **`3.3884` nats** (`−0.0219` vs. `step4_flat_200m = 3.4103`, `notes/step5a_result_2026-11-24.md`). Per §5's registered Control Gate, before promoting to 500M tokens or Step 6, we test how much of that `−0.0219` win comes from **Organos's learned leaky multi-timescale + slow/fast lateral theme graph** versus **raw sparse Layer-0 micro-net capacity (`+17.6%` params)**.

### Exact Control Setup (Zero New Code)
- **Config:** `configs/step5a_ctrl_randhash_muon_l0_200m.json` (`seed = 0`, 200M tokens, identical data order, bit-identical Cortex `init_weights`, identical 64 Mode B micro-nets trained with `BatchedMuon3D @ micro_lr_mult=0.25`, identical 6 conditioned blocks with `theme_gate @ 0.25×` AdamW, identical causal centering `0.99` and `8%` homeostatic firing target).
- **Router ablated to stateless frozen random hyperplanes:** `arch = "hebbian_oja"`, `limbic_decay_min = limbic_decay_max = 0.0` (zero temporal memory), `limbic_hebb_lr = 0.0` & `limbic_repel = 0.0` (frozen random `w_in`, zero learning), `limbic_lateral_scale = 0.0` (zero lateral spreading), `limbic_reset_scale = 0.0`.

### Registered Attribution Decision Rules (vs. `step5a_modeb_hybrid_muon_l0_200m = 3.3884`)
- **`ROUTING_CONFIRMED`:** `ctrl - hybrid_l0 >= +0.0080` nats (`ctrl >= 3.3964`) — Organos's learned leaky + lateral theme graph provides a clear gain beyond sparse random-hash micro-net capacity.
- **`MIXED_ATTRIBUTION`:** `ctrl ∈ (3.3914, 3.3964)` — both sparse micro-net capacity and learned temporal/lateral routing contribute meaningfully.
- **`CAPACITY_DOMINATED`:** `ctrl <= 3.3914` (`ctrl - hybrid_l0 <= +0.0030` nats) — sparse Layer-0 micro-net capacity explains nearly all of the `−0.0219` gain; redirect focus toward making the limbic graph carry genuinely multi-token theme signal (e.g., Step 6 Looped Core / EMA context input) before scaling to 500M tokens.

### Blind Prediction (Committed Strictly Before Launch)
- **Predicted `step5a_ctrl_randhash_muon_l0_200m` 200M `val_loss`:** **`3.395 – 3.404` (guess `3.399`, Δ vs. flat `−0.011`, leaving `~0.011` nats attributable to learned leaky+lateral routing)**.
- **Predicted odds:** `ROUTING_CONFIRMED`: **55%** · `MIXED_ATTRIBUTION`: **30%** · `CAPACITY_DOMINATED`: **15%**.
