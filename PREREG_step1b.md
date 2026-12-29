# Pre-Registration: Organos Step 1b (Fixed Sparsity, WTA Competition & Multi-Timescale Decay)

**Date:** 2026-11-23
**Status:** Committed **strictly before syncing or launching** any Step 1b run on LXC 110.

---

## 1. What Changed From Step 1 (Addressing Three Verified Bugs)

Step 1 (`notes/step1_result_2026-11-23.md`) showed strong Cortex dependence on themes (`Δno_theme = +0.88` to `+1.91` nats) and `hebbian_oja` beating flat (`3.9462` vs `3.9627`), but failed strict sparsity/diversity checks due to three measured mechanical defects:
1. **Removed the artificial `5.0` threshold cap:** Replaced additive `clamp(0.05, 5.0)` with multiplicative homeostasis (`theta *= exp(0.20 * err)`, `clamp(0.05, 50.0)`) and unit-row-norm keeping on `w_in` after each step.
2. **Prevented Hebbian clone collapse (`proto_cos = 0.996`):** Added strictly causal running-mean input centering (`0.99`), competitive Winner-Take-All (`wta_k = 1`) prototype updates, and gentle anti-Hebbian repulsion (`0.05` when `cos > 0.25`).
3. **Protected Cortex embeddings & added multi-timescale memory:** Detached `x` entering the limbic layer (`limbic_detach_input = true`), scaled limbic LR to `0.25×` Cortex LR (`2e-3` vs `8e-3`), and log-spaced node decays across **`β ∈ [0.60, 0.97]`** (half-lives ~1.4 to ~23 tokens, with steady-state `sqrt(1 - β²)` normalization so all timescales share one threshold scale).

---

## 2. Arms & Exact Run Setup

Machine: Homelab `LXC 110` (`rocm`), AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, 20M training tokens, 1,048,576 validation tokens, `Muon lr = 8e-3` Cortex / `2e-3` Limbic, `micro = 32`, `batch = 32`).

| Arm | Config | Non-Emb Params | Reference Baseline |
|---|---|---:|---|
| Baseline (Step 0) | `configs/step0_flat_muon.json` | 13.76M | **3.9627 nats / 1.4719 BPB** |
| **`step1b_hebbian_wta`** | `configs/step1b_hebbian.json` | 14.09M | Competitive WTA + centered + anti-Hebbian (zero backprop into graph) |
| **`step1b_lif_v2`** | `configs/step1b_lif.json` | 14.25M | Surrogate LIF + detached input + multi-timescale |
| **`step1b_hybrid_v2`** | `configs/step1b_hybrid.json` | 14.25M | JumpReLU + fast L1-bounded lateral spreading + detached input |

---

## 3. Registered Decision & Kill Rules

Scored individually against `step0_flat_muon_20m` (**3.9627 nats**):

- **`LIMBIC_WIN`:** All four hold:
  1. `final_val_loss <= 3.9527` (beats flat by ≥ **0.010 nats**),
  2. `theme_ablation_delta >= +0.005` nats (Cortex actively uses themes),
  3. `live_node_share >= 0.75` AND **`0.015 <= fire_rate <= 0.15`** (alive and genuinely sparse around 4% target),
  4. **`proto_cos <= 0.25`** (diverse theme prototypes; zero clone collapse).
- **`LIMBIC_PASS`:** Conditions (2), (3), and (4) hold, and `final_val_loss <= 3.9727` (matches flat within ±0.010 nats with clean sparse, diverse, causal themes).
- **Confound tags:** `BYPASS_CONFOUND` (`Δno_theme < +0.005`), `SATURATION_CONFOUND` (`fire_rate > 0.15`), `CLONE_CONFOUND` (`proto_cos > 0.25`), `DEAD_GRAPH_CONFOUND` (`live_node_share < 0.75`).
- **Advancement rule:** Top passing arm (by `val_loss`, tie-broken by `theme_ablation_delta` and `lateral_share`) advances to **Step 2 (Mode B specialist micro-nets)** and **Step 3 (H-Net Dynamic Chunking 2×2)**.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | `val_loss` (nats) | `fire_rate` | `proto_cos` | `lateral_share` | `Δno_theme` |
|---|---|---|---|---|---|
| `step1b_hebbian_wta` | 3.93 – 3.98 (guess ~3.955) | 3% – 8% | < 0.10 | 2% – 15% | +0.10 – +0.60 |
| `step1b_lif_v2` | 3.93 – 3.99 (guess ~3.960) | 3% – 10% | < 0.10 | 0.5% – 6% | +0.10 – +0.80 |
| `step1b_hybrid_v2` | 3.91 – 3.97 (guess ~3.940) | 3% – 10% | < 0.10 | 1% – 10% | +0.15 – +1.00 |

- **Predicted odds:** ≥1 `LIMBIC_WIN` 50% · ≥1 `LIMBIC_PASS` 85% · winner: `hybrid_v2` 45%, `hebbian_wta` 35%, `lif_v2` 20%.
- **Secondary qualitative prediction:** On the `"In ancient Rome, a slave..."` vs `"A slave..."` probe in `inspect_themes.py`, the slow-decay nodes (`β = 0.97`) will now produce **visibly different active theme sets** at the final token (unlike Step 1 where `"Rome"` faded out completely).
