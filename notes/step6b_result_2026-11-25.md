# Step 6B Result — H-Net Option 1A + Looped Hybrid L0 (Plain vs. Multi-Chunk EMA, 200M-BPE-Equiv Bytes) — 2026-11-25

**Headline Verdicts (`PREREG_step6b.md` §4, commit `6564c9a`, RX 9060 XT, `781.8M` FineWeb-Edu bytes = `200M` BPE tokens, full `8.11M`-byte val, `seed=0`):**
- **Question 1 — Repaired Conv-Only H-Net 1A + Step 6 `#1` Looped Hybrid L0 vs. Corrected BPE References:** **`HNET_PROGRESS` (`≤ 1.3100`) — caveated by compression health-bar breach (`2.73×` vs. `[3.4×, 4.6×]`).**
  - **Arm 1 (`step6b_hnet_loop_hybrid_l0_200m`, plain `token`, `16.56M` non-emb params):** **`1.3041` BPB** (`0.90394` nats/B; `1.3039` at ckpt 8) — **`−0.2829` BPB** ahead of Step 3 H-Net (`1.5870`), **`+0.0313` BPB** behind Step 4 Flat BPE (`1.2728`), and **`+0.0554` BPB** behind Step 6 `#1` BPE champ (`1.2487`).
  - **Step 3 bypass confound definitively eliminated:** `Δno_theme = +0.2596` nats/B on Arm 1 (**100×** the `+0.0026` pre-registered bar) and `+0.1147` nats/B on Arm 2 (**44×** the bar), vs. Step 3's `0.0000`. All 3 loop passes active (`gain_mean = [0.411, 0.701, 1.149]`), `100%` live nodes, `8.20%` fire rate, `0` non-finite skips.
- **Question 2 — Multi-Chunk Causal EMA (Arm 2) vs. Plain Chunk (Arm 1):** **`EMA_HURT` (`Arm 2 − Arm 1 = +0.0069` BPB ≥ `+0.0040`).**
  - **Arm 2 (`step6b_hnet_loop_hybrid_ema_l0_200m`, `token_and_ema`, `decay=0.95`, `18.13M` params, +1.57M extra):** **`1.3110` BPB** (`0.90869` nats/B). Lost to Arm 1 at **all 8/8 scheduled checkpoints** (0/9 eval entries ahead) despite +1.57M extra parameters and identical final compression (`2.73×`).
  - Adding the 20-chunk EMA also halved L0's causal leverage (`Δno_theme = +0.1147` vs. `+0.2596`, `theme_gate_rms = 0.068` vs. `0.292`). **Chunk-level EMA is decisively retired** (matching Step 5b's token-level `MULTITOKEN_NULL`) — no param-matched `hidden=112` follow-up needed.

---

## 1. Official Scoreboard vs. Corrected BPE References (`3.865417` B/tok)

| Arm | Input / Core | Non-Emb Params | Final BPB | Δ vs. BPE Champ (`1.2487`) | Comp | `live%` | `fire_rate` | `proto_abs_cos` | `w_lat_max` | `Δno_theme` | Speed / Wall | Peak VRAM | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| *Step 6 `#1` BPE (`loop_hybrid_l0`)* | *8k BPE, `2+2×3+2`* | *16.48M* | *`1.2487`* | *—* | *`3.87 B/tok`* | *100%* | *8.00%* | *0.0681* | *2.66* | *+1.638/tok* | *39.3k tok/s / 87.6m* | *7.8G* | *0* |
| *Step 6 `loop_flat_200m`* | *8k BPE, `2+2×3+2`* | *14.06M* | *`1.2533`* | *`+0.0046`* | *`3.87 B/tok`* | *—* | *—* | *—* | *—* | *—* | *46.7k tok/s / 73.9m* | *7.2G* | *0* |
| *Step 4 `step4_flat_200m`* | *8k BPE, 6L Seq* | *13.76M* | *`1.2728`* | *`+0.0241`* | *`3.87 B/tok`* | *—* | *—* | *—* | *—* | *—* | *74.0k tok/s / 46.7m* | *2.9G* | *0* |
| *Step 3 `step3_hnet_flat_80mb`* | *Bytes (20M eq, `ctx=1024`)* | *13.37M* | *`1.5870`* | *`+0.3383`* | *`3.91×`* | *—* | *—* | *—* | *—* | *0.0000* | *77.9k B/s* | *2.9G* | *0* |
| **Arm 1 — `step6b_hnet_loop_hybrid_l0`** | **Bytes `ctx=2048`, `token`** | **16.56M** | **`1.3041`** | **`+0.0554`** | **`2.73×`** | **100%** | **8.20%** | **0.0790** | **1.70** | **`+0.2596`** | **58.1k B/s / 222.5m** | **12.1G** | **0** |
| **Arm 2 — `step6b_hnet_loop_hybrid_ema_l0`** | **Bytes `ctx=2048`, `token+ema`** | **18.13M** | **`1.3110`** | **`+0.0622`** | **`2.73×`** | **100%** | **7.93%** | **0.0661** | **1.21** | **`+0.1147`** | **58.0k B/s / 221.2m** | **11.6G** | **0** |

---

## 2. Checkpoint Curves (97.7M → 781.8M Bytes)

| Ckpt | Step | Bytes | Arm 1 BPB (Comp, `Δno_theme`) | Arm 2 BPB (Comp, `Δno_theme`) | Δ (`Arm 2 − Arm 1`) |
|---:|---:|---:|---|---|---:|
| 1 | 1,491 | 97.7M | `1.7691` (`3.95×`, `+0.0294`) | `1.7754` (`3.96×`, `+0.0323`) | `+0.0063` |
| 2 | 2,982 | 195.4M | `1.6651` (`3.59×`, `+0.2867`) | `1.6815` (`3.63×`, `+0.1241`) | `+0.0163` |
| 3 | 4,473 | 293.1M | `1.5384` (`2.45×`, `+0.2325`) | `1.6049` (`3.46×`, `+0.2196`) | `+0.0664` |
| 4 | 5,964 | 390.9M | `1.4672` (`2.49×`, `+0.2516`) | `1.4845` (`2.47×`, `+0.1477`) | `+0.0173` |
| 5 | 7,455 | 488.6M | `1.4165` (`2.61×`, `+0.3431`) | `1.4248` (`2.56×`, `+0.1492`) | `+0.0084` |
| 6 | 8,946 | 586.3M | `1.3680` (`2.64×`, `+0.3240`) | `1.3768` (`2.69×`, `+0.1326`) | `+0.0088` |
| 7 | 10,437 | 684.0M | `1.3268` (`2.69×`, `+0.2726`) | `1.3331` (`2.70×`, `+0.1122`) | `+0.0063` |
| 8 | 11,928 | 781.7M | `1.3039` (`2.73×`, `+0.2608`) | `1.3109` (`2.72×`, `+0.1173`) | `+0.0070` |
| Final | 11,929 | 781.8M | **`1.3041`** (`2.73×`, `+0.2596`) | **`1.3110`** (`2.73×`, `+0.1147`) | **`+0.0069`** |

### Loop & Limbic Internals
- **Arm 1:** `loop_gain_mean = [0.411, 0.701, 1.149]`, `gate_bias_mean = 0.935`, `||res_proj||_2 = 16.98`, `||head||_2 = 66.8`, `theta = [0.05, 2.44, 6.53]`, `ema = [0.012, 0.0788, 0.095]`, `lateral_share = 2.39%`.
- **Arm 2:** `loop_gain_mean = [0.440, 0.641, 0.838]`, `gate_bias_mean = 0.873`, `||res_proj||_2 = 17.00`, `||head||_2 = 66.2`, `theta = [0.87, 1.97, 5.08]`, `ema = [0.049, 0.0780, 0.094]`, `lateral_share = 1.89%`.

---

## 3. Root-Cause Diagnosis of the `2.73×` Compression Drift (From Final Checkpoints)

Inspecting both finished checkpoints on `16 × 2048` validation bytes revealed the **exact same `F ≠ G` ("soft-boundary") loophole** in both arms:
- **Arm 1:** `f_frac = 0.3583` (`2.79×`), `g_prob = 0.2925`, `ratio_loss = 1.0246`; **`mean p (b=1) = 0.787`**, `mean p (b=0) = 0.016`, only `1.3%` in `[0.4, 0.6]`, only `1.1% > 0.9`.
- **Arm 2:** `f_frac = 0.3654` (`2.74×`), `g_prob = 0.2987`, `ratio_loss = 1.0300`; **`mean p (b=1) = 0.788`**, `mean p (b=0) = 0.017`, only `1.8%` in `[0.4, 0.6]`, only `1.9% > 0.9`.

Three compounding mechanisms caused this:
1. **`F ≠ G` soft-boundary gaming:** Because `boundary = (p >= 0.5)` is a hard step, both routers parked boundary bytes at `p ≈ 0.79` instead of `~1.0`, opening **+43% more actual chunks** (`f_frac ≈ 0.36`) while keeping `g_prob ≈ 0.29` close to `0.25`. Multiplied by `hnet_ratio_weight = 0.03`, the router paid only **`0.00074` nats/byte** (`0.03 × 0.0246`) to buy ~`0.05` BPB of extra chunk-core compute (directly observed at Eval 3, where Arm 1 at `2.45×` jumped `−0.0664` BPB ahead of Arm 2 at `3.46×`!).
2. **Closed byte bypass amplifies CE pressure on chunks:** Unlike Step 3 (global byte attention bypass, `Δno_theme = 0`) or Mamba-2 H-Net, our 22-byte local-conv byte blocks force all longer-range prediction through the 3-pass Looped Hybrid core, easily overwhelming static `α = 0.03`.
3. **Batch-level ratio loss + quadratic `l_max` padding caused transient OOM warnings:** Batch-mean `ratio_loss` allowed outlier sequences to spike to `l_max = 1,318–1,435` chunks (`pad_share ≈ 35–40%`), triggering two recoverable `HIPCachingAllocator` OOM warnings in Arm 1 and one in Arm 2 (zero crashes or skips, but slowed runs from `~78k` to `58k B/s`).

**Planned fix (next step):** Homeostatic shifted-cosine sigmoid router (`tau_cos` buffer updated via `post_step_update()` directly from hard `f_frac`, keeping `p = 0.5` continuous at the decision boundary) + **per-sequence** `L_ratio` anchor (`∂L_ratio/∂G = 0` at `F_i = 1/N`, zero interference at equilibrium while preventing cosine ceiling saturation and single-sequence blowups) + GeneZip-style (`arXiv:2602.17739`) `max_chunks` hard safety cap.

---

## 4. Honest Audit of Blind Predictions (`PREREG_step6b.md` §5)

- **Spot-on hit on Arm 1 BPB:** Claude Fable 5.2 predicted **`1.305` BPB** (actual **`1.3041`**, within `0.0009` BPB); our guess was `1.298` (`1.285–1.320`).
- **Hit on bypass elimination:** Predicted `Δno_theme >= +0.020`; actual was **`+0.2596`** on Arm 1 and **`+0.1147`** on Arm 2.
- **Miss on EMA direction & compression stability:** Predicted `EMA_NULL` (`−0.001` / `−0.002`) and clean `~4×` compression; actual was decisive **`EMA_HURT` (`+0.0069`)** and **`2.73×`** compression drift on both arms.
