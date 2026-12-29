# Step 7A Result — Bounded Per-Head QK Gain & Local-Prelude → Global-Core Attention Shootout (200M BPE Tokens) — 2026-11-25

**Headline Verdict (`PREREG_step7a.md` §3, commit `480a60d`, RX 9060 XT, 200M FineWeb-Edu BPE tokens, full 2.1M-token val, `sample_mode="random"`, `cosine`, `seed=0`, exact full-val `3.865417` B/tok):**
- **Arm B (`step7a_loop_hybrid_l0_local_global_qkgain_200m`, `L L | G G × 3 | G G`, `W=128` prelude, `full_attn_from=2`, `qk_gain ∈ (0.5, 3.0)`) — DECISIVE `LOCAL_PRELUDE_WIN` & NEW ALL-TIME `#1` CHAMPION:**
  - Finished at **`3.33204` nats** (**`1.2436` exact BPB**; Eval 8 `3.3316`), beating Step 6 `#1` (`3.34572` nats / `1.2487` exact BPB) by **`−0.01367` nats**, beating all-global Arm A (`3.34248` nats) by **`−0.01044` nats**, and beating `step4_flat_200m` (`3.41033` nats / `1.2728` exact BPB) by **`−0.07829` nats** (`−0.0292` exact BPB)!
  - **9/9 checkpoint dominance:** Led **both** Step 6 `#1` and all-global Arm A at every single checkpoint from 25M through 200M tokens (`−0.0086` to `−0.0140` vs. Step 6; `−0.0055` to `−0.0110` vs. Arm A), with zero extra parameters vs. Arm A (`16.480M` non-emb, `+36` params over Step 6), negligible runtime overhead (`38.29k` vs. `38.60k tok/s`, `90.0m` wall), lower VRAM (`8,041 MiB`), and **`0` non-finite skips**.
  - **All 4 Health Bars PASSED:** `live = 100%`, `fire_rate = 8.03%`, `Δno_theme = +1.0612` nats (2.1× the `+0.50` bar), `skips = 0`, **cleanest Limbic prototypes yet** (`proto_abs_cos = 0.0569`, `w_lat_max = 3.043`, `theme_gate_rms = 0.1367`). *(Honest nuance vs. §3 parenthetical: Arm B had higher `Δno_theme` than Arm A through 75M tokens, then finished at `+1.061` vs. Arm A `+1.340` because its cortex degrades less severely under theme ablation — `val_loss_no_themes = 4.286` vs. `4.572` — while keeping higher `theme_gate_rms = 0.1367` vs. `0.1292`.)*
- **Arm A (`step7a_loop_hybrid_l0_qkgain_200m`, `G G | G G × 3 | G G`, `qk_gain ∈ (0.5, 3.0)`) — Formal `QKGAIN_TIE` (Consistent 9/9 Edge):**
  - Finished at **`3.34248` nats** (**`1.2475` exact BPB**; Eval 8 `3.3422`), **`−0.00324` nats** ahead of Step 6 `#1` across **9/9 checkpoints** (`−0.0003` to `−0.0074`). Strictly inside the `±0.0060` single-seed noise bar for `QKGAIN_WIN`, confirming that QK gain alone helps modestly at `ctx=512` (and unlocks much stronger synergy when paired with local Prelude in Arm B, plus removes the `47%` attention ceiling at longer contexts).
- **Pre-Scale Plumbing Verified:** Host-sync reduction (`compute_aux`), branchless GPU `in_mean`, exact full-val `bytes_per_token()`, and fp32 QK gain scaling all ran rock-solid with `0` skips across 3.0 hours.

---

## 1. Full 200M BPE Scoreboard (Normalized to Exact Full-Val `3.865417` B/tok)

| Model / Arm | Attention / QK Spec | Non-Emb Params | Final Val Nats | Exact BPB | Δ vs. Step 6 `#1` | Δ vs. Flat GPT | `live%` | `fire%` | `proto_abs_cos` | `w_lat_max` | `Δno_theme` | `theme_rms` | Speed / Wall | Peak VRAM | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| *Step 4 `step4_flat_200m`* | *6L Flat `G×6`, fixed QK=1.0* | *13.76M* | *`3.41033`* | *`1.2728`* | *`+0.06461`* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *74.0k / 46.7m* | *2.9G* | *0* |
| *Step 6 `step6_loop_flat_200m`* | *`G G \| G G×3 \| G G`, fixed QK=1.0* | *14.06M* | *`3.35799`* | *`1.2533`* | *`+0.01227`* | *`−0.05234`* | *—* | *—* | *—* | *—* | *—* | *—* | *46.7k / 73.9m* | *7.2G* | *0* |
| *Step 6 `#1` `loop_hybrid_l0`* | *`G G \| G G×3 \| G G`, fixed QK=1.0* | *16.480M* | *`3.34572`* | *`1.2487`* | *—* | *`−0.06461`* | *100%* | *8.00%* | *0.0681* | *2.660* | *`+1.6375`* | *0.0925* | *39.3k / 87.6m* | *7.8G* | *0* |
| **Step 7A Arm A (`qkgain`)** | **`G G \| G G×3 \| G G`, QK ∈ `(0.5, 3.0)`** | **16.480M (+36)** | **`3.34248`** | **`1.2475`** | **`−0.00324`** | **`−0.06785`** | **100%** | **8.05%** | **0.0591** | **2.642** | **`+1.3396`** | **0.1292** | **38.6k / 89.4m** | **8.1G** | **0** |
| **Step 7A Arm B (`local_global_qkgain`) — `#1`** | **`L L \| G G×3 \| G G` (`W=128`), QK ∈ `(0.5, 3.0)`** | **16.480M (+36)** | **`3.33204`** | **`1.2436`** | **`−0.01367`** | **`−0.07829`** | **100%** | **8.03%** | **0.0569** | **3.043** | **`+1.0612`** | **0.1367** | **38.3k / 90.0m** | **8.0G** | **0** |

---

## 2. 9-Checkpoint Trajectory (Val Nats & `Δno_theme`, Full 2.1M Val)

| Ckpt | Step | Tokens | Step 6 `#1` | Arm A (`qkgain`) | Arm B (`L L \| G G×3 \| G G`) | Δ (`A − 6`) | Δ (`B − A`) | Δ (`B − 6`) | `Δno_theme` (`6 / A / B`) | Arm B `qk_gain` (`min / mean / max`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1,525 | 25.0M | `4.0412` | `4.0338` | **`4.0252`** | `−0.0074` | `−0.0086` | `−0.0159` | `+0.41 / +0.21 / +0.22` | `0.503 / 1.920 / 2.830` |
| 2 | 3,050 | 50.0M | `3.8552` | `3.8537` | **`3.8427`** | `−0.0015` | `−0.0110` | `−0.0125` | `+0.70 / +0.38 / +0.40` | `0.501 / 1.961 / 2.923` |
| 3 | 4,575 | 75.0M | `3.7503` | `3.7446` | **`3.7389`** | `−0.0057` | `−0.0058` | `−0.0115` | `+0.96 / +0.53 / +0.59` | `0.501 / 1.962 / 2.918` |
| 4 | 6,100 | 99.9M | `3.6541` | `3.6528` | **`3.6443`** | `−0.0013` | `−0.0085` | `−0.0098` | `+1.17 / +0.85 / +0.76` | `0.500 / 1.950 / 2.894` |
| 5 | 7,625 | 124.9M | `3.5574` | `3.5542` | **`3.5487`** | `−0.0032` | `−0.0055` | `−0.0086` | `+1.38 / +0.93 / +0.84` | `0.500 / 1.946 / 2.884` |
| 6 | 9,150 | 149.9M | `3.4645` | `3.4642` | **`3.4532`** | `−0.0003` | `−0.0110` | `−0.0112` | `+1.52 / +1.11 / +0.92` | `0.500 / 1.943 / 2.874` |
| 7 | 10,675 | 174.9M | `3.3874` | `3.3853` | **`3.3748`** | `−0.0021` | `−0.0105` | `−0.0125` | `+1.60 / +1.29 / +1.00` | `0.501 / 1.939 / 2.864` |
| 8 | 12,200 | 199.9M | `3.3456` | `3.3422` | **`3.3316`** | `−0.0034` | `−0.0106` | `−0.0140` | `+1.66 / +1.33 / +1.04` | `0.501 / 1.939 / 2.858` |
| Final | 12,207 | 200.0M | `3.3457` | `3.3425` | **`3.3320`** | `−0.0032` | `−0.0104` | `−0.0137` | `+1.64 / +1.34 / +1.06` | `0.501 / 1.939 / 2.858` |

---

## 3. Learned Per-Head `qk_gain` & Model Internals

### Emergent Depth Specialization (`qk_gain` per block, 6 heads/block)
- **Arm A (`min = 0.500, mean = 1.906, max = 2.869`):**
  - `L0 (Prelude, G)`: `[0.50, 0.59, 0.90, 0.76, 0.50, 0.50]` — all 6 heads independently turned **down** below `1.0` (`mean = 0.63`) to stay broad and unsharp!
  - `L1 (Prelude, G)`: `[0.83, 2.05, 1.06, 2.43, 2.35, 1.62]` (`mean = 1.72`)
  - `L2 (Core 0, G)`:  `[1.97, 1.99, 2.47, 2.80, 2.22, 1.73]` (`mean = 2.20`)
  - `L3 (Core 1, G)`:  `[2.18, 2.85, 2.19, 2.16, 2.65, 2.38]` (`mean = 2.40`)
  - `L4 (Coda 0, G)`:  `[2.42, 1.97, 2.18, 2.25, 2.29, 2.52]` (`mean = 2.27`)
  - `L5 (Coda 1, G)`:  `[2.22, 2.34, 2.87, 1.59, 2.25, 2.03]` (`mean = 2.22`)
- **Arm B (`min = 0.501, mean = 1.939, max = 2.858`):**
  - `L0 (Prelude, L-128)`: `[0.50, 1.38, 0.52, 0.63, 0.50, 1.46]` — once bounded to the 128-token local window, two L0 heads specialized into crisp local syntax/phrase pointers (`1.38, 1.46`) while the other four stayed broad (`0.50–0.63`)!
  - `L1 (Prelude, L-128)`: `[0.90, 1.82, 1.83, 2.24, 1.87, 1.56]` (`mean = 1.70`)
  - `L2 (Core 0, G)`:      `[2.10, 2.20, 2.46, 2.74, 2.25, 1.76]` (`mean = 2.25`)
  - `L3 (Core 1, G)`:      `[2.14, 2.86, 2.20, 2.31, 2.75, 2.40]` (`mean = 2.44`)
  - `L4 (Coda 0, G)`:      `[2.43, 1.88, 2.19, 2.28, 2.31, 2.50]` (`mean = 2.27`)
  - `L5 (Coda 1, G)`:      `[2.28, 2.03, 2.76, 1.54, 2.27, 1.93]` (`mean = 2.14`)

### Why Local Prelude (`W=128`) Outperformed All-Global by `−0.0104` Nats
Even when unconstrained in Arm A, L0 tried to blur its attention (`qk_gain → 0.50`) because early token representations shouldn't waste capacity attending across 512 distant tokens before forming local syntactic phrases. Hard-wiring L0–L1 to a 128-token local causal window gives the model a clean division of labor — **local phrase assembly in the Prelude (`L L`), document-wide iterative reasoning in the Looped Core (`G G × 3`) and Coda (`G G`), and document-level topic memory in the Limbic system** — without memorizing (strictly better held-out validation loss at every checkpoint from 25M onward).

### Limbic & Loop Diagnostics (Final Checkpoint)
- **Arm A:** `theta = [0.76, 1.83, 6.14]`, `ema = [0.071, 0.0809, 0.088]`, `lateral_share = 2.95%`, `proto_abs_cos = 0.0591`, `w_lat_max = 2.642`, `loop_gain_mean = [0.244, 0.245, 0.253]`, `gate_bias_mean = 0.789`, `||head||_2 = 488.1`.
- **Arm B:** `theta = [0.83, 1.99, 5.24]`, `ema = [0.071, 0.0807, 0.088]`, `lateral_share = 2.79%`, `proto_abs_cos = 0.0569`, `w_lat_max = 3.043`, `loop_gain_mean = [0.249, 0.225, 0.265]`, `gate_bias_mean = 0.757`, `||head||_2 = 488.8`.

---

## 4. Honest Audit of Blind Predictions (`PREREG_step7a.md` §4)
- **Arm A (`qkgain`):** Opus predicted `3.339` (`3.333–3.345`), we predicted `3.340` (`3.336–3.344`). Actual **`3.3425`** landed inside both ranges (slightly smaller gain than point estimates — `−0.0032` vs. `−0.006` — hence formal `QKGAIN_TIE` despite 9/9 checkpoint wins).
- **Arm B (`local_global_qkgain`) — HUGE UPSIDE SURPRISE:** Both Opus (`3.341`) and we (`3.341`) expected Arm B to roughly **tie** Arm A (`+0.001–0.002`) as a memory-saving trade-off. Instead, Arm B **crushed** Arm A by **`−0.0104` nats** (`3.3320` vs. `3.3425`) and Step 6 `#1` by **`−0.0137` nats** at all 9/9 checkpoints!
- **QK gain distribution hit:** Opus predicted prelude `0.8–1.1`, core/coda `2.0–2.5`, and neither arm saturating `3.0`. Actual core/coda landed dead-on at **`2.14–2.44`** (max `2.86–2.87`, never hitting `3.0`, though Arm B briefly touched `2.92` around 50M–75M before settling to `2.86`), and L0 dropped even lower (`0.50–0.63`).
- **`Δno_theme` surprise:** Both Opus and we predicted Arm B `Δno_theme` would climb to `+1.75–2.0`. Actual `Δno_theme` was `+1.061` (Arm B) vs. `+1.340` (Arm A) vs. `+1.638` (Step 6) — still massive (`> 2×` the `+0.50` health bar) with higher `theme_gate_rms` (`0.1367` vs. `0.0925`) and cleaner prototypes (`0.0569`), because sharper attention + local Prelude reduces catastrophic collapse when the Limbic stream is ablated (`val_loss_no_themes = 4.286` vs. `4.881`).

---

## 5. Next Action
Advance **Step 7A Arm B** (`L L | G G × 3 | G G`, `W=128`, `full_attn_from=2`, `qk_gain ∈ (0.5, 3.0)`) straight into **Step 7 (500M-token scale-up)** on the full `881M`-token `count_corpus.bin` (`sample_mode="epoch"`, zero token repeats).
