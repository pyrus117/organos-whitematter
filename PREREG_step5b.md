# Pre-Registration: Organos Step 5b (Multi-Token Context Input for Layer-0 Specialist Micro-Nets)

**Date:** 2026-11-24
**Status:** Committed **strictly before syncing or launching** any Step 5b run on LXC 110.

---

## 1. Research Question

In Step 5a (`notes/step5a_result_2026-11-24.md`), **`step5a_modeb_hybrid_muon_l0_200m`** achieved **`SCALE_WIN`** at **`3.3884` nats** (`−0.0219` vs. Plain GPT `3.4103`), while the Layer-0 frozen stateless random-router control (`step5a_ctrl_randhash_muon_l0_200m`) scored **`3.3934` nats** (`−0.0169` vs. flat → **`MIXED_ATTRIBUTION`**, `+0.0050` nats consistent routing gain across all 8/8 checkpoints).

Why could a stateless random token hash (`beta = 0`, `lateral = 0`) capture ~77% (`−0.0169`) of Layer 0's win? Because `MicroNetBank` currently receives only the **single isolated token embedding `embed(x_t)`** — letting random hash buckets act as sparse token-specific FFN lookup tables.

Step 5b tests whether feeding Mode B micro-nets **strictly causal multi-token passage context** (a zero-overhead lower-triangular bias-corrected causal EMA with decay `γ = 0.90`, ~10-token window) at Layer 0 — with **matched or fewer parameters** — improves total validation loss AND widens Organos's learned-routing advantage over a stateless random router:

1. **`ema_only` (`limbic_micro_input = "ema"`, `hidden = 64`, `16.18M` exact params):** Replaces `embed(x_t)` into `MicroNetBank` with `rms_norm(causal_ema_{0..t}(h))`, blocking single-token lookup memorization and forcing specialists to compute passage-context features.
2. **`ema_cat` (`limbic_micro_input = "token_and_ema"`, `hidden = 32`, `15.92M` params — 262k *fewer* params than Step 5a L0):** Feeds `cat([h_t, rms_norm(causal_ema_{0..t-1}(h))])` into squared-leaky-ReLU micro-nets, explicitly enabling bilinear `(current token × past passage context)` interactions while staying strictly smaller and faster than Step 5a L0.
3. **`ctrl_randhash_ema_cat` (`15.89M` params):** Exact matched stateless frozen random-hyperplane control (`beta = 0, hebb_lr = 0, lateral_scale = 0, reset_scale = 0`) for `ema_cat`.

---

## 2. Arms & Exact Setup

Machine: Homelab `LXC 110` (`rocm`, detached runner `scripts/step5b_runner.sh`), AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, `train.bin` 200M tokens, full `val.bin` 2.1M tokens, `Muon lr = 8e-3` Cortex, `BatchedMuon3D micro_lr_mult = 0.25`, `limbic_lr_mult = 0.25`, `limbic_center = 0.99`, bit-identical Cortex `init_weights` to `step4_flat_200m`).

| Arm | Micro-Net Input | `micro_hidden` | Non-Emb Params | Est. Wall |
|---|---|---:|---:|---:|
| **`step5b_modeb_hybrid_ema_only_l0_200m`** | Pure causal EMA (`0..t`, `γ=0.90`) | 64 | 16.18M | ~61 min |
| **`step5b_modeb_hybrid_ema_cat_l0_200m`** | `[h_t, rms_norm(ema_{0..t-1})]` (`γ=0.90`) | 32 | 15.92M | ~58 min |
| **`step5b_ctrl_randhash_ema_cat_l0_200m`** | Same `[h_t, ema_{0..t-1}]`, frozen random router | 32 | 15.89M | ~56 min |

Total estimated runtime: ~2h 55m.

---

## 3. Registered Decision Rules

All 4 health bars from Step 5 remain required (`live >= 0.80`, `fire_rate ∈ [0.03, 0.20]`, `proto_cos <= 0.25`, `Δno_theme >= +0.010`, `nonfinite_grad_skips == 0`).

- **`MULTITOKEN_WIN`:** Either Hybrid EMA arm achieves `val_loss <= 3.3834` (beats our Step 5a champion `3.3884` by `≥ 0.005` nats with matched/fewer params).
- **`SCALE_STRONG_WIN`:** Achieves `val_loss <= 3.3803` (`≥ 0.030` nats ahead of Plain GPT `3.4103`).
- **`ROUTING_GAP_WIDENED`:** `step5b_ctrl_randhash_ema_cat_l0_200m − step5b_modeb_hybrid_ema_cat_l0_200m >= +0.0080` nats (widens Step 5a's `+0.0050` routing advantage over stateless random hashing).
- **`MULTITOKEN_NULL`:** Neither arm beats `3.3884` and routing gap stays `<= +0.0050` nats → proceed directly to **Step 6 (Split-Cortex Looped Core — Inkling 2 Mini Style)** using plain Layer-2 contextualized Prelude states instead of Layer-0 EMA.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted 200M `val_loss` (nats) | Predicted Δ vs. Flat (`3.4103`) | Predicted Δ vs. Step 5a L0 (`3.3884`) |
|---|---|---|---|
| `step5b_modeb_hybrid_ema_only_l0_200m` | 3.386 – 3.400 (guess **3.393**) | −0.024 to −0.010 (guess **−0.017**) | +0.005 *(loses sharp token FFN)* |
| `step5b_modeb_hybrid_ema_cat_l0_200m` | **3.376 – 3.389** (guess **3.382**) | **−0.034 to −0.021 (guess −0.028)** | **−0.006** *(bilinear token × context)* |
| `step5b_ctrl_randhash_ema_cat_l0_200m` | 3.387 – 3.397 (guess **3.391**) | −0.023 to −0.013 (guess **−0.019**) | +0.003 *(routing gap ~+0.009)* |

- **Predicted odds:** `MULTITOKEN_WIN` (`<= 3.3834`): **55%** · `SCALE_STRONG_WIN` (`<= 3.3803`): **30%** · `ROUTING_GAP_WIDENED` (`>= +0.0080`): **60%**.
