# Pre-Registration: Organos Step 4 (Full 200M-Token Scale-Up & Mode B Overtraining Test)

**Date:** 2026-11-23
**Status:** Committed **strictly before syncing or launching** any Step 4 run on LXC 110.

---

## 1. Research Question

In Steps 1b & 2 (20M tokens), **Mode A `Hebbian`** beat Plain GPT (`3.9582` vs `3.9627` nats), while **Mode B** (64 threshold-woken specialist micro-nets) showed 2.6×–6.5× stronger Cortex reliance (`Δno_theme = +0.102` to `+0.185`) yet trailed at `3.985` — likely because each micro-net only woke on ~8% of tokens (~1.6M tokens seen per specialist).

Step 4 tests Nate's scale / overtraining hypothesis across the **full 200M-token FineWeb-Edu corpus** (10× longer: `12,207` steps, where each Mode B specialist micro-net now sees **~16M tokens**, ~500 tokens per micro-net parameter!). Validation is logged every ~25M tokens (`1,525` steps) on the **entire `2,097,152`-token validation set** (`val.bin`), producing an exact scaling curve from 25M → 200M tokens.

---

## 2. Arms & Run Setup

Machine: Homelab `LXC 110` (`rocm`, detached overnight runner `scripts/step4_overnight.sh`), AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `seed = 0`, `Muon lr = 8e-3` Cortex / `2e-3` Limbic, `batch = 32`, `ctx = 512`, `warmup = 200`, `ckpt_every = 1000`, `eval_every = 1525`).

| Arm | Config | Total Non-Emb Params | Active Non-Emb / Tok | Est. Runtime |
|---|---|---:|---:|---:|
| **`step4_flat_200m`** | `configs/step4_flat_200m.json` | 13.76M | 13.76M | ~45 min |
| **`step4_modea_hebbian_200m`** | `configs/step4_modea_hebbian_200m.json` | 14.09M | 14.09M | ~1 hr 43 min |
| **`step4_modeb_hebbian_200m`** | `configs/step4_modeb_hebbian_200m.json` | 16.15M | ~14.23M | ~1 hr 50 min |
| **`step4_modeb_hybrid_200m`** | `configs/step4_modeb_hybrid_200m.json` | 16.18M | ~14.25M | ~5 hr 20 min |

Total estimated runtime: ~9 hr 40 min overnight.

---

## 3. Registered Decision Rules

### Health Bars (required for any Pass/Win)
1. `live_node_share >= 0.80`
2. `fire_rate ∈ [0.015, 0.15]` (Mode A) or `[0.03, 0.20]` (Mode B), with `active_min < active_max`
3. `proto_cos <= 0.25` (zero clone collapse)
4. `theme_ablation_delta >= +0.010` nats (Cortex genuinely relies on themes)

### Final 200M Verdicts (vs. `step4_flat_200m`)
- **`SCALE_WIN`:** All health bars met AND beats `step4_flat_200m` by **≥ 0.015 nats** (clear of single-seed rerun noise ~0.008 nats).
- **`SCALE_PASS`:** All health bars met AND lands within `<= flat + 0.010` nats.
- **`SCALE_FAIL`:** Trails `step4_flat_200m` by `> 0.010` nats OR violates a health bar.

### Mode B Overtraining / Crossover Test
Let `gap(T) = val_loss(Mode B) − val_loss(flat)` measured at the `25M` and `200M` checkpoints:
- **`MODEB_SCALE_CONFIRMED`:** `gap(200M) <= gap(25M) − 0.015` nats (Mode B shrinks its early deficit — or widens its lead — by at least 0.015 nats over the 25M → 200M trajectory).

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted 200M `val_loss` (nats) | Predicted Δ vs `step4_flat_200m` | Predicted `Δno_theme` |
|---|---|---|---|
| `step4_flat_200m` | **3.30 – 3.42** (guess ~**3.36**, ~1.25 BPB) | — | — |
| `step4_modea_hebbian_200m` | 3.29 – 3.43 | −0.015 to +0.010 (guess **−0.005**) | +0.015 – +0.08 |
| `step4_modeb_hebbian_200m` | 3.27 – 3.41 | −0.035 to +0.010 (guess **−0.018**, best shot at `SCALE_WIN`!) | +0.08 – +0.35 |
| `step4_modeb_hybrid_200m` | 3.28 – 3.43 | −0.030 to +0.025 (guess **−0.005**) | +0.12 – +0.45 |

- **Predicted odds:** `MODEB_SCALE_CONFIRMED`: **75%** · At least one Organos arm achieves `SCALE_WIN` (beats flat by ≥ 0.015 nats): **55%** · `step4_modeb_hebbian` beats `step4_modea_hebbian` at 200M (reversing Step 2's 20M result): **70%**.
- **Qualitative prediction:** At 200M tokens (10× Step 2), `inspect_themes.py` will show substantially cleaner multi-word semantic themes and clearer `"In ancient Rome, ..."` next-word shifts (potentially surfacing `"freedman"` / `"citizen"` / Roman terms rather than generic quotes/punctuation!).
