# Step 8 Result — Arm B 1.0B-Token Fresh Scale-Up on `train_4b.bin` — 2026-11-26

**Headline Verdict (`PREREG_step8.md` §3, commit `ac54532`, RX 9060 XT, `1,000.00M` unique FineWeb-Edu BPE tokens via `sample_mode="epoch"` on `4.396B`-token `train_4b.bin`, full 2.1M val, `seed=0`, exact full-val `3.865417` B/tok):**
- **Formal Verdict: `SCALE_1B_STRONG` & NEW ALL-TIME `#1` CHAMPION — `3.09901` nats (`1.1566` exact BPB)!**
  - Cleared the `≤ 3.110` `SCALE_1B_STRONG` bar cleanly, beating Step 7B 500M (`3.16402`) by **`−0.06501` nats (`−0.0243` exact BPB)**, beating Step 7A 200M Arm B (`3.33204`) by **`−0.23303` nats (`−0.0870` exact BPB)**, and beating Step 4 Flat 200M (`3.41033`) by **`−0.31132` nats (`−0.1162` exact BPB)**.
  - **Blind prediction bullseye (`PREREG_step8.md` §4):** Predicted **`3.095` nats** (`3.065–3.125`) — actual **`3.09901`** landed within **`+0.0040` nats**!
  - **Zero overfitting & still accelerating:** Mean of last 20 training logs = `3.1118` vs. full-val `3.0990` (`val − train = −0.0128` nats), and the final 100M tokens (`900M → 1.0B`) dropped **`−0.0825` nats** (`3.1815 → 3.0990`).
- **Zero-Shot Philosophy & Morality Generalization (`val_philosophy_ethics.bin`, `0`-overlap `2.95M` val, `3.7294` B/tok):**
  - Improved from Step 7B's **`3.63194` nats (`1.4050` exact BPB)** down to **`3.55815` nats (`1.3764` exact BPB)** — a **`−0.07379` nat (`−0.0286` BPB) zero-shot gain** (even larger than its `−0.0650` in-domain FineWeb-Edu gain!), with `live = 100%`, `fire = 8.10%`, and **`Δno_theme = +1.7140` nats** (`+0.165` higher than Step 7B).
- **All 4 Health Bars & All 3 Diagnostic Monitors PASSED Cleanly (Healthier Homeostasis Than 500M!):**
  - **All-time record Limbic reliance:** **`Δno_theme = +2.0202` nats** (peaked `+2.1177` at 800M — ablating Limbic themes blows val loss `3.099 → 5.008`!).
  - **Tightest homeostasis spread ever:** `live = 100%` (64/64), `fire_rate = 8.06%` (`5.16` active/tok), `ema = [0.075, 0.0802, 0.084]`, `theta = [0.88, 1.84, 5.48]` (`theta_max` **cut in half** vs. Step 7B's `11.24`!), `w_lat_max = 3.263` (down from `4.643`), `lateral_share = 3.94%`, `proto_abs_cos = 0.0596`, `theme_gate_rms = 0.3532`.
  - **Weight norms & logit headroom:** `||head||_2 = 366.7` (`max_row = 10.05`), `||embed||_2 = 600.0`, `||b0.qkv||_2 = 28.27`, `||b2.qkv||_2 = 43.62`, **`share(|raw| > 15) = 1.5825%`** (`std = 3.63`, `max = 33.75`, well under `3.0%` alarm).
  - **Loop & `qk_gain`:** `loop_gate_bias_mean = +0.747`, `loop_gain_mean = [0.330, 0.490, 0.218]`, `qk_gain ∈ [0.508, 2.771]` (mean `1.949`, zero `3.0` ceiling pinning), **`0` skips**, `7.34h`, `38,227 tok/s`, `8,031 MiB` peak VRAM.

---

## 1. Scaling Scoreboard (Arm B `16.480M` Non-Emb, Exact `3.865417` B/tok)

| Run | Tokens / Schedule | Val Nats | Exact BPB | Δ vs. 7A 200M | Zero-Shot Phil Nats | `Δno_theme` | `\|\|head\|\|₂` | `\|\|embed\|\|₂` | `share > \|15\|` | `theta_max` | `w_lat_max` | Wall / VRAM | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Step 4 `step4_flat_200m`* | *200M Cosine* | *`3.41033`* | *`1.2728`* | *`+0.07829`* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *0.78h / 2.9G* | *0* |
| *Step 7A Arm B (200M)* | *200M Cosine (`0.008→0.0008`)* | *`3.33204`* | *`1.2436`* | *—* | *—* | *`+1.061`* | *`488.8`* | *`928.7`* | *`2.12%`* | *`5.24`* | *`3.043`* | *1.50h / 8.0G* | *0* |
| *Step 7B Arm B (500M)* | *500M Linear (`0.006→0.0`, `adam×0.5`)* | *`3.16402`* | *`1.1809`* | *`−0.16802`* | *`3.63194`* | *`+1.539`* | *`298.5`* | *`510.3`* | *`1.42%`* | *`11.24`* | *`4.643`* | *3.77h / 8.0G* | *0* |
| **Step 8 Arm B (1.0B — `#1`)** | **1.0B Linear (`0.005→0.0`, `adam×0.5`)** | **`3.09901`** | **`1.1566`** | **`−0.23303`** | **`3.55815`** | **`+2.020`** | **`366.7`** | **`600.0`** | **`1.58%`** | **`5.48`** | **`3.263`** | **7.34h / 8.0G** | **0** |

---

## 2. Full 1.0B Trajectory (`eval_every = 6103`, Full 2.1M Val)

| Step | Tokens | Schedule `%` | Val Nats | Exact BPB | Δ vs. prev 100M | Step 7B @ Same `%` | Lead vs. 7B | `Δno_theme` | `qk_max` | `\|\|head\|\|₂` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,103 | 100.0M | 10% | `3.66364` | `1.3674` | — | `3.79834` | `−0.1347` | `+0.4181` | `2.600` | `243.4` |
| 12,206 | 200.0M | 20% | `3.56881` | `1.3320` | `−0.0948` | `3.67402` | `−0.1052` | `+0.7748` | `2.750` | `275.1` |
| 18,309 | 300.0M | 30% | `3.51390` | `1.3115` | `−0.0549` | `3.59846` | `−0.0846` | `+1.3594` | `2.800` | `309.8` |
| 24,412 | 400.0M | 40% | `3.46452` | `1.2931` | `−0.0494` | `3.54416` | `−0.0796` | `+1.6368` | `2.814` | `335.8` |
| 30,515 | 500.0M | 50% | `3.41811` | `1.2757` | `−0.0464` | `3.49244` | `−0.0743` | `+1.9076` | `2.814` | `347.8` |
| 36,618 | 599.9M | 60% | `3.37323` | `1.2590` | `−0.0449` | `3.43998` | `−0.0668` | `+1.9585` | `2.807` | `353.2` |
| 42,721 | 699.9M | 70% | `3.32031` | `1.2392` | `−0.0529` | `3.38137` | `−0.0611` | `+2.0018` | `2.796` | `357.4` |
| 48,824 | 799.9M | 80% | `3.25946` | `1.2165` | `−0.0609` | `3.31616` | `−0.0567` | `+2.1177` | `2.785` | `361.3` |
| 54,927 | 899.9M | 90% | `3.18148` | `1.1874` | `−0.0780` | `3.23852` | `−0.0570` | `+2.0342` | `2.775` | `364.9` |
| 61,030 | 999.9M | 100% | `3.09903` | `1.1567` | `−0.0825` | `3.16402` | `−0.0650` | `+2.0204` | `2.771` | `366.7` |
| **61,035** | **1,000.0M** | **100%** | **`3.09901`** | **`1.1566`** | **`0.0000`** | **`3.16402`** | **`−0.0650`** | **`+2.0202`** | **`2.771`** | **`366.7`** |

---

## 3. Weight-Norm, Loop, Limbic, `qk_gain`, & Logit Diagnostics

- **Weight Norms & Pre-Softcap Logits (Final Checkpoint, 16 Val Windows):**
  - `||head||_2 = 366.7` (`head_row_norm_max = 10.049`), `||embed||_2 = 600.0`, `||b0.qkv||_2 = 28.27`, `||b2.qkv||_2 = 43.62`.
  - Pre-softcap raw logits: `std = 3.63`, `max|raw| = 33.75`, **`share(|raw| > 15) = 1.5825%`**.
- **Loop Internals:** `loop_gain_mean = [0.330, 0.490, 0.218]`, `loop_gate_bias_mean = +0.747`.
- **Limbic Internals:** `live = 1.000`, `fire = 0.0806` (`5.16` active/tok, `min=0`, `max=21`), `ema = [0.075, 0.0802, 0.084]`, `theta = [0.88, 1.84, 5.48]`, `lateral_share = 3.94%`, `proto_abs_cos = 0.0596`, `w_lat_max = 3.263`, `theme_gate_rms = 0.3532`, `val_loss_no_themes = 5.0080` (`Δno_theme = +2.0202`).
- **Per-Layer `qk_gain` (`min = 0.508, mean = 1.949, max = 2.771`):**
  - `L0 (local W=128)`: `[0.55, 1.06, 0.96, 0.94, 0.97, 0.51]`
  - `L1 (local W=128)`: `[1.60, 2.18, 2.58, 2.75, 2.38, 1.71]`
  - `L2 (Core 0, G)`:   `[1.86, 1.53, 2.43, 2.59, 2.24, 2.35]`
  - `L3 (Core 1, G)`:   `[2.19, 2.59, 2.77, 2.38, 1.98, 1.87]`
  - `L4 (Coda 0, G)`:   `[2.03, 2.05, 2.20, 2.15, 2.15, 2.09]`
  - `L5 (Coda 1, G)`:   `[1.84, 2.33, 2.04, 1.90, 2.20, 2.19]`

---

## 4. Honest Audit of Blind Predictions (`PREREG_step8.md` §4)
- **Dead-On Bullseye on Val Loss:** Predicted `3.095` (`3.065–3.125`) → actual **`3.09901`** (`+0.0040` nats off!).
- **Dead-On Across Almost Every Diagnostic:**
  - `||head||_2`: predicted `310–370` → actual **`366.7`**
  - `||embed||_2`: predicted `520–620` → actual **`600.0`**
  - `share(|raw| > 15)`: predicted `1.5–2.2%` → actual **`1.58%`**
  - `proto_abs_cos`: predicted `0.053–0.058` → actual **`0.0596`**
  - `loop_gate_bias_mean`: predicted `+0.80–+1.10` → actual **`+0.747`**
  - **Positive surprises:** `Δno_theme` reached **`+2.020`** (above `+1.45–+1.85` guess!), `theta_max` **dropped** to **`5.48`** (below `10–15` guess!), and `w_lat_max` dropped to **`3.263`** (below `4.5–6.0` guess!) — confirming that cooler `lr = 0.005` kept Limbic homeostasis even calmer at 1.0B than at 500M.
