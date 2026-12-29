# Pre-Registration: Organos Step 1 (Mode A Limbic Learning Rules)

**Date:** 2026-11-23
**Status:** Committed *prior to reading any Step 1 output, log, or validation loss*.
*(Disclosure: runs were launched on LXC 110 at commit `e180bf0` while `PREREG_step1.md` is being committed; zero Step 1 results or logs have been inspected prior to this commit.)*

---

## 1. Research Question

Which limbic learning rule best drives a **leaky, threshold-fired, laterally-connected theme layer** (Mode A: 256 lightweight theme nodes) feeding into a 13.76M-param GPU Transformer Cortex on 20M FineWeb-Edu tokens?

Arms under test (all `seed=0`, `Muon lr=8e-3`, `micro=32`, `batch=32`, `bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, evaluated on the same 1,048,576 validation tokens):

| Arm | Config | Non-Emb Params | Learning Rule |
|---|---|---:|---|
| Baseline (completed in Step 0) | `configs/step0_flat_muon.json` | 13.76M | None (flat Cortex: **3.9627 nats / 1.4719 BPB**) |
| **`step1_hebbian_muon_20m`** | `configs/step1_hebbian.json` | 14.09M | Pure local Hebbian/Oja prototypes + L1-bounded lateral co-firing (zero backprop into theme graph) |
| **`step1_lif_muon_20m`** | `configs/step1_lif.json` | 14.25M | End-to-end surrogate-gradient recurrent LIF (hard 0/1 spikes + learnable decay) |
| **`step1_hybrid_muon_20m`** | `configs/step1_hybrid.json` | 14.25M | Learned slow JumpReLU theme graph + fast within-sequence L1-bounded Hebbian lateral spreading |

---

## 2. Primary Metric & Diagnostics

- **Primary metric:** `final_val_loss` (nats) and `final_val_bpb` (bits-per-byte) on 1,048,576 validation tokens (`val.bin`).
- **Causal usage check:** `theme_ablation_delta = val_loss_no_themes - val_loss` (measured on the first 64 validation windows with `theme_ctx = 0`). Positive values prove the GPU Cortex actively relies on the limbic themes.
- **Sparsity & health checks:** `live_node_share`, `fire_rate`, `active_per_token` (`min`/`max`), `lateral_share` (fraction of active spikes newly recruited by lateral theme-to-theme spread), `theme_gate_rms`, throughput (`tokens_per_sec`), and peak VRAM/RSS.

---

## 3. Decision & Kill Rules

Each arm is scored individually against `step0_flat_muon_20m` (**3.9627 nats**):

- **`LIMBIC_WIN`:** All four hold:
  1. `final_val_loss <= 3.9527` (beats flat baseline by ≥ **0.010 nats**),
  2. `theme_ablation_delta >= +0.005` nats (Cortex genuinely uses themes),
  3. `live_node_share >= 0.70` and `fire_rate <= 0.25` (alive and genuinely sparse),
  4. `active_min < active_max` (variable threshold firing confirmed).
- **`LIMBIC_PASS`:** Conditions (2), (3), and (4) hold, and `final_val_loss <= 3.9727` (matches flat within ±0.010 nats while using sparse, alive themes).
- **Confound tags (diagnosed if a bar misses):**
  - `BYPASS_CONFOUND`: `theme_ablation_delta < +0.005` (Cortex ignored the limbic layer).
  - `SATURATION_CONFOUND`: `fire_rate > 0.25` (thresholds lost sparsity).
  - `DEAD_GRAPH_CONFOUND`: `live_node_share < 0.70`.
- **`LIMBIC_FAIL`:** Trails flat by > 0.010 nats (`> 3.9727`) or hits a confound without clearing the pass bars.

**Advancement rule:**
- The top-ranked `LIMBIC_WIN` / `LIMBIC_PASS` arm (ranked by `final_val_loss`, tie-broken by `theme_ablation_delta` and `lateral_share`) advances to **Step 2 (Mode B specialist micro-nets)** and **Step 3 (H-Net Dynamic Chunking)**.
- If **all three** hit `BYPASS_CONFOUND` (zero-init `theme_gate` stayed closed), Step 1b investigates gating/conditioning before moving on rather than blaming the limbic dynamics.

---

## 4. Blind Predictions (Written Before Reading Any Step 1 Output)

| Arm | Predicted `val_loss` (nats) | Predicted `live_node_share` | Predicted `lateral_share` | Predicted `theme_ablation_delta` |
|---|---|---|---|---|
| `step1_hebbian` | 3.93 – 3.99 (best guess ~3.96) | 85% – 100% | 3% – 15% | +0.000 to +0.015 (bypass risk) |
| `step1_lif` | 3.91 – 3.98 (best guess ~3.94) | 75% – 100% | 0.5% – 8% | +0.005 to +0.050 |
| `step1_hybrid` | 3.89 – 3.97 (best guess ~3.93) | 80% – 100% | 2% – 12% | +0.010 to +0.080 |

- **Predicted overall winner odds:** `hybrid` 45% · `lif_surrogate` 35% · `hebbian_oja` 15% · none beat flat 5%.
- **Key secondary prediction:** `hebbian_oja` will show the highest raw `lateral_share` (explicit co-firing rule) and fastest speed (~30k tok/s), while `hybrid` and `lif_surrogate` will show higher `theme_ablation_delta` (stronger Cortex reliance) because gradients directly shape what themes represent.

---

## 5. Known Limits of Step 1

- Single seed (`seed=0`), short 20M-token smoke tests (~1,220 steps).
- Slight parameter asymmetry: limbic arms have +2.4% to +3.6% more non-embedding parameters than `step0_flat_muon_20m` (mostly the 6 × `128×384` `theme_proj` layers). Any gain under ~0.015 nats must be verified against a parameter-matched control or verified by `theme_ablation_delta` + qualitative theme inspection before scaling.
- `PREREG_step1.md` was committed after the run launched (but strictly before reading any Step 1 output). Future stages (Step 2, Step 3) will commit pre-registrations strictly before launch.
