# Pre-Registration: Organos Step 6 (Split-Cortex Looped Core — Inkling 2 Mini Style)

**Date:** 2026-11-24
**Status:** Committed **strictly before syncing or launching** any Step 6 run on LXC 110.

---

## 1. Research Question

Steps 5a and 5b established two sharp facts at 200M tokens on FineWeb-Edu:
1. **`step5a_modeb_hybrid_muon_l0_200m`** (`token`, `hidden=64`) achieved **`SCALE_WIN`** at **`3.3884` nats** (`−0.0219` vs. Plain GPT `3.4103`, `+0.0050` over frozen random router across all 8/8 checkpoints). Unlearned Layer-0 causal EMA (`Step 5b`, `MULTITOKEN_NULL`) trailed plain `token` (`3.3943` / `3.4010`).
2. **`step5a_modeb_hybrid_muon_l2_200m`** (`3.3965`, `−0.0138` vs. flat) learned visibly richer conceptual/medical lateral chains on contextualized Layer-2 representations, but trailed `l0` by `+0.0081` nats because placing the limbic layer at Layer 2 left only **4 conditioned Cortex blocks** (`2–5`) instead of all 6.

Step 6 tests Nate's **Split-Cortex Looped Core** upgrade inspired by **Inkling 2 Mini** (6 Prelude → 12 Looped Core ×3 → 6 Coda) and `connectome-lm` Stage 2D/2N (`2 + 2×K + 2` `LoopGPT`):
- **1:4 scale split of our 6-layer Cortex:** **2 Prelude (blocks 0–1, run once) → 2 Looped Core (blocks 2–3, run `3×`) → 2 Coda (blocks 4–5, run once)** = **10 effective layers** from the exact same 6 physical Cortex blocks.
- **Cross-pass mechanics:** Per-pass channel `loop_gain` `(3, 384)` initialized to `1.0` and kept in AdamW (`lr=8e-3, wd=0.0`, per Stage 2N `SHARED` rule so `head.weight` & `loop_gain` never kill the loop), plus an Inkling-style **prelude-anchored forget/blend gate** (`h = x_prelude + g * (x - x_prelude)`, where `g = sigmoid(loop_gate([rms(x_prelude), rms(x)]) + bias)`, `loop_gate.weight` zero-init in Muon, `bias = +1.0` in AdamW `wd=0.0`).
- **Why this pairs directly with Organos Layer 2:** Placing the limbic layer at the **Prelude → Looped Core boundary (`limbic_layer = 2`)** feeds genuine self-attention contextualized representations into the Mode B specialists AND conditions **8 effective layers (`2×3 + 2`)** instead of 4!

---

## 2. Arms & Exact Setup

Machine: Homelab `LXC 110` (`rocm`, detached runner `scripts/step6_runner.sh`), AMD Radeon RX 9060 XT (`bf16` Cortex + `fp32` `MicroNetBank`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, `train.bin` 200M tokens, full `val.bin` 2.1M tokens, `Muon lr = 8e-3` Cortex, `AdamW lr = 8e-3` `head`/`embed`/`loop_gain`, `BatchedMuon3D micro_lr_mult = 0.25`, `limbic_lr_mult = 0.25`, `limbic_center = 0.99`, bit-identical Cortex `init_weights` to `step4_flat_200m`).

| Arm | Cortex | Limbic Placement | Effective Conditioned Layers | Non-Emb Params | Est. Wall |
|---|---|---|---:|---:|---:|
| **`step6_loop_flat_200m`** | `2 + 2×3 + 2` Gated Loop | None (matched looped baseline) | 0 | 14.06M | ~1.25h |
| **`step6_loop_hybrid_muon_l2_200m`** | `2 + 2×3 + 2` Gated Loop | Mode B Hybrid @ **Layer 2 (Prelude→Core)** | **8** | 16.38M | ~1.60h |
| **`step6_loop_hybrid_muon_l0_200m`** | `2 + 2×3 + 2` Gated Loop | Mode B Hybrid @ **Layer 0** (`token`, h=64) | **10** | 16.48M | ~1.55h |

Total estimated runtime: ~4.4 hours (overnight).

---

## 3. Registered Decision Rules

All 4 health bars remain required for Organos arms (`live >= 0.80`, `fire_rate ∈ [0.03, 0.20]`, `proto_cos <= 0.25`, `Δno_theme >= +0.010`, `nonfinite_grad_skips == 0`).

- **`LOOP_CORTEX_CONFIRMED`:** `step6_loop_flat_200m <= 3.3853` (Inkling-style Split-Cortex Looping alone beats `step4_flat_200m = 3.4103` by `≥ 0.025` nats with zero extra Cortex blocks).
- **`LOOP_ORGANOS_WIN`:** Best Looped Organos arm (`l2` or `l0`) meets all health bars AND beats `step6_loop_flat_200m` by **`≥ 0.015` nats** (`val_loss <= step6_loop_flat_200m − 0.015`).
- **`LOOP_MIDCORTEX_FLIP`:** `step6_loop_hybrid_muon_l2_200m <= step6_loop_hybrid_muon_l0_200m − 0.005` (giving Layer 2 eight looped conditioned layers flips Step 5a's `l0 > l2` ranking!).
- **Post-Step-6 Top-Two Rule (Standing Nate Policy):** After Step 6 (plus any troubleshooting) completes, carry forward **only the top two architectures** (from Step 6 + prior champions) into all subsequent experiments (matched attribution control + 500M scaling on `count_corpus.bin`).

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted 200M `val_loss` (nats) | Predicted Δ vs. `step4_flat` (`3.4103`) | Predicted Δ vs. `step6_loop_flat` |
|---|---|---|---|
| `step6_loop_flat_200m` | **3.368 – 3.388** (guess **3.378**) | −0.042 to −0.022 (guess **−0.032**) | — |
| `step6_loop_hybrid_muon_l2_200m` | **3.348 – 3.372** (guess **3.359**) | −0.062 to −0.038 (guess **−0.051**) | **−0.019** |
| `step6_loop_hybrid_muon_l0_200m` | **3.352 – 3.374** (guess **3.362**) | −0.058 to −0.036 (guess **−0.048**) | **−0.016** |

- **Predicted odds:** `LOOP_CORTEX_CONFIRMED`: **80%** · `LOOP_ORGANOS_WIN`: **65%** · `LOOP_MIDCORTEX_FLIP`: **55%**.
