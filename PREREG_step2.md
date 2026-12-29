# Pre-Registration: Organos Step 2 (Mode B Threshold-Woken Specialist Micro-Nets)

**Date:** 2026-11-23
**Status:** Committed **strictly before syncing or launching** any Step 2 run on LXC 110.

---

## 1. Research Question

In Step 1b (`notes/step1b_result_2026-11-23.md`), **Mode A** (256 lightweight static theme vectors) passed with `step1b_hebbian_wta` (`3.9582` vs `3.9627` flat) and showed clean 4% sparsity, 100% live nodes, and zero cloning across all arms.

Step 2 tests **Mode B**: instead of each threshold-firing theme node emitting only a static vector, crossing a node's threshold **wakes a dedicated specialist mini-network** (`384 → 64 → 128`, ~33k params each, 64 micro-nets total = 2.10M total micro-net params, targeting ~8% firing ≈ **~5.1 active micro-nets / ~168k active micro-net params per token**). Dormant micro-nets do exact zero work and receive exact zero gradient; zero tokens are dropped (no fixed `top-k`).

Both **`Hebbian` (WTA)** and **`Hybrid`** advance together as requested by Nate.

---

## 2. Arms & Baselines

Machine: Homelab `LXC 110`, AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, 20M training tokens, 1,048,576 validation tokens, `Muon lr = 8e-3` Cortex / `2e-3` Limbic, `micro = 32`, `batch = 32`).

| Arm | Config | Total Non-Emb Params | Active Non-Emb / Tok (~8% fire) | Reference Loss (20M) |
|---|---|---:|---:|---:|
| Flat GPT baseline (Step 0) | `configs/step0_flat_muon.json` | 13.76M | 13.76M | **3.9627 nats (1.4719 BPB)** |
| Mode A Hebbian (Step 1b) | `configs/step1b_hebbian.json` | 14.09M | 14.09M | **3.9582 nats (1.4703 BPB)** |
| Mode A Hybrid (Step 1b) | `configs/step1b_hybrid.json` | 14.25M | 14.25M | **3.9860 nats (1.4806 BPB)** |
| **`step2_modeb_hebbian_20m`** | `configs/step2_modeb_hebbian.json` | 16.16M | ~14.23M | *Test arm 1* |
| **`step2_modeb_hybrid_20m`** | `configs/step2_modeb_hybrid.json` | 16.18M | ~14.25M | *Test arm 2* |

---

## 3. Registered Decision Rules

Health bars (must all hold for any Pass/Improve/Win):
1. `live_node_share >= 0.80` (≥ 51 of 64 specialist micro-nets alive),
2. `0.03 <= fire_rate <= 0.20` (~2–13 active micro-nets/token, variable sparsity `active_min < active_max`),
3. `proto_cos <= 0.25` (diverse routing prototypes, no clone collapse),
4. `theme_ablation_delta >= +0.010` nats (Cortex genuinely uses the woken micro-nets).

Verdicts per arm:
- **`MODEB_WIN`:** All health bars met, `final_val_loss <= 3.9527` (beats flat by ≥ 0.010 nats), AND beats its own Mode A counterpart by ≥ **0.008 nats**.
- **`MODEB_IMPROVE`:** All health bars met AND beats its own Mode A counterpart by ≥ **0.008 nats** (`<= 3.9502` for Hebbian; `<= 3.9780` for Hybrid).
- **`MODEB_PARITY`:** All health bars met AND within `±0.008` nats of its Mode A counterpart.
- **`MODEB_FAIL`:** Trails its Mode A counterpart by `> 0.008` nats OR violates a health bar (tagged with `SATURATION_CONFOUND`, `CLONE_CONFOUND`, `DEAD_GRAPH_CONFOUND`, or `BYPASS_CONFOUND`).

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted `val_loss` (nats) | Predicted `fire_rate` | Predicted `proto_cos` | Predicted `lateral_share` | Predicted `Δno_theme` |
|---|---|---|---|---|---|
| `step2_modeb_hebbian_20m` | 3.91 – 3.96 (best guess ~3.935) | 6% – 11% (~4–7 active) | < 0.10 | 2% – 10% | +0.03 – +0.25 |
| `step2_modeb_hybrid_20m` | 3.93 – 3.99 (best guess ~3.955) | 5% – 11% (~3–7 active) | < 0.10 | 1% – 8% | +0.08 – +0.40 |

- **Predicted odds:** `step2_modeb_hebbian` hits `MODEB_WIN`: 60% · `step2_modeb_hybrid` beats its Mode A (`MODEB_IMPROVE` or `MODEB_WIN`): 70%.
- **Speed prediction:** With `M = 64` nodes (4× smaller recurrent state than Step 1b's `256` nodes) and 1-sync `MicroNetBank`, `step2_modeb_hybrid` should run substantially faster and use much less VRAM than Step 1b's `hybrid` (`9.7 GiB` → ~`5.5–6.5 GiB`).

---

## 5. Known Limits

- Single seed (`seed = 0`), 20M tokens.
- Mode B adds ~2.1M *total* specialist parameters (~168k *active* per token vs ~13.76M flat). If Mode B wins strongly, a follow-up scale test (e.g. 40M–100M tokens) or parameter-matched check belongs after Step 3 (H-Net dynamic chunking).
