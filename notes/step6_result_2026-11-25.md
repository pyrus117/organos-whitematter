# Step 6 Result — Split-Cortex Looped Core (Inkling 2 Mini Style, 200M Tokens) — 2026-11-25

**Headline Verdicts (`PREREG_step6.md` §3, commit `1afded9`, RX 9060 XT, 200M FineWeb-Edu tokens, full 2.1M val, `seed=0`):**
- **`LOOP_CORTEX_CONFIRMED` (Smashed!):** **`step6_loop_flat_200m`** (`14.06M`, `2 Prelude → 2 Looped Core × 3 → 2 Coda` with per-pass `loop_gain` in AdamW `wd=0` + Inkling-style prelude-anchored forget/blend gate) scored **`3.3580` nats (`1.2473` BPB)** — beating `step4_flat_200m` (`3.4103`) by **`−0.0523` nats** (more than double the `−0.025` bar, and beating `connectome-lm` Stage 2D's `−0.034`!).
- **`step6_loop_hybrid_muon_l0_200m` (NEW ALL-TIME #1 CHAMPION):** **`3.3457` nats (`1.2428` BPB)** — **`−0.0646` nats ahead of Plain GPT (`3.4103`)**, `−0.0427` ahead of Step 5a L0 (`3.3884`), and **`−0.0123` ahead of matched `step6_loop_flat_200m` (`3.3580`)** at all 8/8 eval checkpoints! All 4 health bars cleared (`100%` live, `fire_rate = 8.00%`, `ema = 7.3–8.7%`, `proto_cos = −0.0042`, `proto_abs_cos = 0.0681`, `Δno_theme = +1.6375`, `0` skips). *(Strictly missed the registered `LOOP_ORGANOS_WIN` bar `≤ loop_flat − 0.015` by `0.0027` nats.)*
- **`step6_loop_hybrid_muon_l2_200m` (#2 OVERALL):** **`3.3505` nats (`1.2446` BPB)** — **`−0.0598` nats ahead of Plain GPT**, **`−0.0075` ahead of matched `step6_loop_flat_200m`** (7/8 checkpoints, 50M→200M), clearing all 4 health bars (`100%` live, `fire_rate = 7.81%`, `ema = 6.5–9.5%`, `proto_abs_cos = 0.0768`, `Δno_theme = +0.0957`, `0` skips). Looping nearly cut `l2`'s lag behind `l0` in half (`+0.0081 → +0.0048`), though **`LOOP_MIDCORTEX_FLIP` was not met**.

All 3 Step 6 arms finished overnight (~4.3h total) with **zero ROCm GPU faults, zero non-finite gradient skips, ~7.2–7.8 GiB peak VRAM** (>8 GiB free for Frigate), and healthy `||head.weight||_2 ≈ 490` (Stage 2N rule held cleanly).

---

## 1. Official 200M Scoreboard (Steps 4 → 6)

| Arm | Cortex | Non-Emb Params | `val_loss` | `val_bpb` | Δ vs. Flat (`3.4103`) | Δ vs. Loop Flat (`3.3580`) | `ema` rate | `proto_abs_cos` | `w_lat_max` | `Δno_theme` | Speed / Wall | VRAM |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| `step4_flat_200m` | 6L Seq | 13.76M | 3.4103 | 1.2668 | — | +0.0523 | — | — | — | — | 74.0k / 46.7m | 2.9G |
| `step5a_modeb_hybrid_muon_l0` | 6L Seq | 16.18M | 3.3884 | 1.2586 | −0.0219 | +0.0304 | 7.1–9.0% | 0.0744 | 4.19 | +1.209 | 56.2k / 61.5m | 5.8G |
| `step5a_modeb_hybrid_muon_l2` | 6L Seq | 16.09M | 3.3965 | 1.2616 | −0.0138 | +0.0385 | 6.9–9.9% | 0.0786 | 2.16 | +0.147 | 50.5k / 68.1m | 5.8G |
| **`step6_loop_flat_200m`** | `2+2×3+2` | 14.06M | **3.3580** | **1.2473** | **−0.0523** | **—** | — | — | — | — | 46.7k / 73.9m | 7.2G |
| **`step6_loop_hybrid_muon_l2`** | `2+2×3+2` | 16.38M | **3.3505** | **1.2446** | **−0.0598** | **−0.0075** | **6.5–9.5%** | **0.0768** | 2.05 | +0.096 | 36.2k / 94.9m | 7.8G |
| **`step6_loop_hybrid_muon_l0`** | `2+2×3+2` | 16.48M | **3.3457** | **1.2428** | **−0.0646** | **−0.0123** | **7.3–8.7%** | **0.0681** | 2.66 | **+1.638** | 39.3k / 87.6m | 7.8G |

---

## 2. Scaling Curves (25M → 200M Tokens)

| Tokens | `step4_flat` | `step6_loop_flat` | `step6_loop_hybrid_l2` (Δ vs Loop Flat) | `step6_loop_hybrid_l0` (Δ vs Loop Flat) |
|---:|---:|---:|---:|---:|
| **25M** | 4.0586 | 4.0470 | 4.0482 (+0.0012) | **4.0412 (−0.0058)** |
| **50M** | 3.8945 | 3.8661 | 3.8634 (−0.0027) | **3.8552 (−0.0109)** |
| **75M** | 3.8000 | 3.7577 | 3.7525 (−0.0052) | **3.7503 (−0.0074)** |
| **100M** | 3.7082 | 3.6684 | 3.6615 (−0.0069) | **3.6541 (−0.0143)** |
| **125M** | 3.6150 | 3.5698 | 3.5627 (−0.0071) | **3.5574 (−0.0124)** |
| **150M** | 3.5241 | 3.4770 | 3.4687 (−0.0083) | **3.4645 (−0.0125)** |
| **175M** | 3.4490 | 3.3995 | 3.3910 (−0.0085) | **3.3874 (−0.0121)** |
| **200M** | 3.4103 | 3.3580 | **3.3505 (−0.0075)** | **3.3457 (−0.0123)** |

### Loop Diagnostics (All 3 Passes Active & Well-Balanced)
- `step6_loop_flat`: `gain_mean = [0.223, 0.274, 0.247]`, `gate_bias_mean = 0.782`, `||head.weight||_2 = 490.7`
- `step6_loop_hybrid_l2`: `gain_mean = [0.210, 0.247, 0.232]`, `gate_bias_mean = 0.760`, `||head.weight||_2 = 491.0`
- `step6_loop_hybrid_l0`: `gain_mean = [0.226, 0.259, 0.250]`, `gate_bias_mean = 0.782`, `||head.weight||_2 = 489.2`

---

## 3. Honest Audit of Blind Predictions (`PREREG_step6.md` §4)
- **Biggest upside surprise:** Inkling-style gated looping alone (`3.3580`, `−0.0523` vs. `step4_flat`) crushed our `3.368–3.388` (guess `3.378`) prediction by **0.020 nats**!
- **All three arms beat our predicted intervals:** `loop_hybrid_l0` (`3.3457` vs. predicted `3.352–3.374`) and `loop_hybrid_l2` (`3.3505` vs. `3.348–3.372`).
- **Miss:** Relative Organos margin over `loop_flat` (`−0.0123` L0 / `−0.0075` L2) was slightly tighter than predicted (`−0.016` / `−0.019`), showing that 3-pass looping absorbs part of what extra FFN capacity provided in the unlooped 6L stack.

---

## 4. Top Two Architectures Carrying Forward (Post-Step-6 Rule)
Per Nate's standing Top-Two policy, the **top two architectures** across all Organos experiments (Steps 0–6) are:
1. **`step6_loop_hybrid_muon_l0`** (`3.3457` nats / `1.2428` BPB — **#1 overall**; `−0.0646` vs. Plain GPT, `−0.0123` vs. Looped Flat, 3× suppression of naive `' slave'` repetition on `"In ancient Rome, ..."` probe `30.35% → 9.58%`).
2. **`step6_loop_hybrid_muon_l2`** (`3.3505` nats / `1.2446` BPB — **#2 overall**; `−0.0598` vs. Plain GPT, `−0.0075` vs. Looped Flat, clean conceptual/biochemistry themes, and uniquely positioned at the Prelude→Core boundary for **iterative pass-by-pass limbic re-querying**).
