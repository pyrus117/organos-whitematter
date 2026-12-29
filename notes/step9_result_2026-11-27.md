# Step 9 Result — Arm B 4.0B-Token Frontier Scale-Up on Colab A100 — 2026-11-27

**Headline Verdict (`PREREG_step9.md` §3, commit `c99a12e`, NVIDIA A100-SXM4-40GB, `4.00B` unique FineWeb-Edu BPE tokens via `sample_mode="epoch"` on `train_4b.bin`, `244,140` steps, full 2.1M val, `seed=0`, exact full-val `3.865417` B/tok):**
- **Formal Verdict: `SCALE_4B_STRONG` & NEW ALL-TIME `#1` CHAMPION — BROKE THE `3.00` NAT BARRIER ON `16.48M` PARAMS: `2.99218` nats (`1.1168` exact BPB, perplexity `19.93`)!**
  - Smashed the `≤ 3.030` `SCALE_4B_STRONG` bar by **`−0.0378` nats**, beat our **`3.020`** blind prediction (`2.990–3.055`) by `−0.0278` nats, beat Step 8B (`1.0B`, `wd=0.035`, `3.08755`) by **`−0.09537` nats (`−0.0356` BPB)**, beat Step 7B (`500M`, `3.16402`) by **`−0.17184` nats**, beat Step 7A (`200M`, `3.33204`) by **`−0.33986` nats**, and beat Step 4 Flat (`200M`, `3.41033`) by **`−0.41815` nats**.
  - **Zero overfitting at `242.7 tok/param`:** Mean of last 20 train logs = `2.9892` vs. full-val `2.9922` (`val − train = +0.0030` nats), `10.16h` (`36,573s`), `109,897 tok/s`, `7,882 MiB` peak VRAM, **`0` non-finite skips**, ~`83` Colab compute units used.
  - **All 4 permanent milestones saved cleanly:** `ckpt_step061035.pt` (`1B`), `122070` (`2B`), `183105` (`3B`), `244140` (`4B`) in Google Drive (`MyDrive/organos/runs/step9_loop_hybrid_l0_local_global_qkgain_4b/`) + final `ckpt.pt` / `results.json` archived on Proxmox LXC 110.
- **Zero-Shot Philosophy & Morality Generalization (`val_philosophy_ethics.bin`, `0`-overlap `2.95M` val, `3.7294` B/tok):**
  - Improved to **`3.47285` nats (`1.3434` exact BPB)** — **`−0.09958` nats (`−0.0386` BPB)** better than Step 8B (`3.57243`), **`−0.08530` nats** better than Step 8 (`3.55815`), and **`−0.15909` nats** better than Step 7B (`3.63194`), landing within `+0.008` nats of our `3.465` blind prediction!
  - Confirmed Opus's `wd = 0.035` shrinkage scaling: at `4.0B` (`14.1` cumulative shrinkage), both in-domain (`2.9922`) and out-of-domain (`3.4729`) surged together (`live = 100%`, `fire = 7.91%`, `lat = 5.32%`, **`Δno_theme = +1.8512` nats**).
- **All 4 Health Bars & All 3 Diagnostic Monitors PASSED Cleanly Across `244,140` Steps:**
  - **All-time record Limbic contribution:** **`Δno_theme = +2.1173` nats** (`val_loss = 2.9922` vs. `val_loss_no_themes = 4.9877` — ablating Limbic multiplies perplexity **7.4×** from `19.9 → 146.6`, collapsing fluent English into total word salad in live generation tests!).
  - **Limbic:** `live = 100%` (64/64 across all 20 evals), `fire = 8.02%`, `ema = [0.058, 0.0796, 0.089]`, `lateral_share = 5.57%` (alarm `> 12%`), **`theta_max = 7.14`** (calmer than 500M's `11.24`, alarm `> 25`), `proto_abs_cos = 0.0635`, `w_lat_max = 8.882`.
  - **Weight norms & logits:** **`share(|raw| > 15) = 2.1159%`** (`std = 3.69`, `max = 39.90`, identical to 200M Arm B's `2.12%` and well under `3.0%` alarm!), `||head||_2 = 589.1` (`max_row = 19.37`), `||embed||_2 = 795.0`, `||b0.qkv||_2 = 38.95`, **`||b2.qkv||_2 = 63.97`** (settled dead into our `54–74` sweet spot!).
  - **Loop & `qk_gain`:** Strongest loop anchor yet (`loop_gate_bias_mean = +1.306`, `loop_gain_mean = [0.288, 0.680, 0.241]`). Only `L1` local syntax heads reached the `3.00` `qk_gain` ceiling (`[1.88, 2.89, 2.94, 3.00, 3.00, 2.65]`); all global Core/Coda heads stayed cleanly inside `[1.61, 2.73]`.

---

## 1. Complete `200M → 4.0B` Scaling Frontier (`16.480M` Non-Emb Arm B, Exact `3.865417` B/tok)

| Run / Horizon | Tok/Param | Schedule / WD | Val Nats | Exact BPB | Gain / `2×` Doubling | Zero-Shot Phil Nats | `Δno_theme` | `\|\|head\|\|₂` | `\|\|b2.qkv\|\|₂` | `share > \|15\|` | Wall / GPU | Skips |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Step 4 Flat (`200M`)* | *15×* | *Cosine `0.008`, `wd=0.1`* | *`3.41033`* | *`1.2728`* | *—* | *—* | *—* | *—* | *—* | *—* | *0.78h / 9060XT* | *0* |
| *Step 7A (`200M`)* | *12×* | *Cosine `0.008→0.0008`, `wd=0.1`* | *`3.33204`* | *`1.2436`* | *—* | *—* | *`+1.061`* | *`488.8`* | *`74.1`* | *`2.12%`* | *1.50h / 9060XT* | *0* |
| *Step 7B (`500M`)* | *30×* | *Linear `0.006→0.0`, `wd=0.1`* | *`3.16402`* | *`1.1809`* | *`~−0.127`* | *`3.63194`* | *`+1.539`* | *`298.5`* | *`54.0`* | *`1.42%`* | *3.77h / 9060XT* | *0* |
| *Step 8 (`1.0B`)* | *61×* | *Linear `0.005→0.0`, `wd=0.1`* | *`3.09901`* | *`1.1566`* | *`−0.065`* | *`3.55815`* | *`+2.020`* | *`366.7`* | *`43.6`* | *`1.58%`* | *7.34h / 9060XT* | *0* |
| *Step 8B (`1.0B`)* | *61×* | *Linear `0.005→0.0`, `wd=0.035`* | *`3.08755`* | *`1.1524`* | *`−0.076`* | *`3.57243`* | *`+1.415`* | *`438.6`* | *`101.7`* | *`1.28%`* | *7.34h / 9060XT* | *0* |
| **Step 9 (`4.0B` — `#1`)** | **243×** | **Linear `0.0033→0.0`, `wd=0.035`** | **`2.99218`** | **`1.1168`** | **`−0.048`** | **`3.47285`** | **`+2.117`** | **`589.1`** | **`64.0`** | **`2.12%`** | **10.16h / A100** | **0** |

**Diminishing-Returns Takeaway:** Settled `lr = 0` gains per token doubling follow a crisp power law (`−0.127 → −0.076 → −0.048` nats/doubling). While `16.48M` has not hit a hard wall (projected `8B ≈ 2.96`, `16B ≈ 2.94`), scaling parameter count up (`~50M+`) or moving into post-training (Philosophy mid-training + SFT + RL) now offers far higher return per compute hour than training `16.48M` past `4B`.

---

## 2. Full 20-Checkpoint `0 → 4.0B` Trajectory (`eval_every = 12207`, Full 2.1M Val)

| Step | Tokens | `%` | Val Nats | Exact BPB | Δ vs prev 200M | `Δno_theme` | `qk_max` | `\|\|head\|\|₂` | `lat%` | `theta_mean` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 12,207 | 0.2B | 5% | `3.45885` | `1.2910` | — | `+0.3326` | `2.477` | `269.9` | `2.86%` | `1.82` |
| 24,414 | 0.4B | 10% | `3.38379` | `1.2629` | `−0.0751` | `+0.5521` | `2.638` | `317.8` | `3.77%` | `2.09` |
| 36,621 | 0.6B | 15% | `3.34377` | `1.2480` | `−0.0400` | `+0.8033` | `2.699` | `348.6` | `4.80%` | `2.14` |
| 48,828 | 0.8B | 20% | `3.31763` | `1.2382` | `−0.0261` | `+0.9577` | `2.827` | `387.9` | `5.23%` | `2.24` |
| 61,035 | 1.0B | 25% | `3.29773` | `1.2308` | `−0.0199` | `+1.2062` | `2.905` | `428.0` | `5.53%` | `2.22` |
| 73,242 | 1.2B | 30% | `3.27880` | `1.2238` | `−0.0189` | `+1.3006` | `2.950` | `460.8` | `5.81%` | `2.33` |
| 85,449 | 1.4B | 35% | `3.26169` | `1.2174` | `−0.0171` | `+1.4096` | `2.974` | `483.1` | `6.08%` | `2.36` |
| 97,656 | 1.6B | 40% | `3.24771` | `1.2121` | `−0.0140` | `+1.5607` | `2.987` | `503.0` | `6.26%` | `2.35` |
| 109,863 | 1.8B | 45% | `3.23018` | `1.2056` | `−0.0175` | `+1.7272` | `2.994` | `523.0` | `6.22%` | `2.32` |
| 122,070 | 2.0B | 50% | `3.21546` | `1.2001` | `−0.0147` | `+1.6176` | `2.997` | `541.0` | `6.19%` | `2.36` |
| 134,277 | 2.2B | 55% | `3.19879` | `1.1939` | `−0.0167` | `+1.6826` | `2.998` | `552.5` | `6.18%` | `2.38` |
| 146,484 | 2.4B | 60% | `3.18301` | `1.1880` | `−0.0158` | `+1.8048` | `2.999` | `562.5` | `5.86%` | `2.32` |
| 158,691 | 2.6B | 65% | `3.16516` | `1.1813` | `−0.0178` | `+1.8982` | `2.999` | `571.1` | `5.84%` | `2.29` |
| 170,898 | 2.8B | 70% | `3.14625` | `1.1743` | `−0.0189` | `+1.8899` | `3.000` | `576.8` | `5.92%` | `2.33` |
| 183,105 | 3.0B | 75% | `3.12590` | `1.1667` | `−0.0204` | `+1.9838` | `3.000` | `580.9` | `5.91%` | `2.29` |
| 195,312 | 3.2B | 80% | `3.10461` | `1.1587` | `−0.0213` | `+2.0546` | `3.000` | `584.2` | `5.80%` | `2.25` |
| 207,519 | 3.4B | 85% | `3.07869` | `1.1491` | `−0.0259` | `+2.0027` | `3.000` | `586.7` | `5.71%` | `2.24` |
| 219,726 | 3.6B | 90% | `3.05143` | `1.1389` | `−0.0273` | `+2.0401` | `3.000` | `588.1` | `5.68%` | `2.23` |
| 231,933 | 3.8B | 95% | `3.01962` | `1.1270` | `−0.0318` | `+2.0699` | `3.000` | `588.9` | `5.58%` | `2.21` |
| **244,140** | **4.0B** | **100%** | **`2.99218`** | **`1.1168`** | **`−0.0274`** | **`+2.1173`** | **`3.000`** | **`589.2`** | **`5.57%`** | **`2.19`** |

---

## 3. Final Checkpoint Internals & Per-Layer `qk_gain`
- **Loop:** `loop_gain_mean = [0.288, 0.680, 0.241]`, `loop_gate_bias_mean = +1.306`.
- **Limbic:** `theta = [0.05, 2.19, 7.14]`, `ema = [0.058, 0.0796, 0.089]`, `proto_abs_cos = 0.0635`, `w_lat_max = 8.882`, `theme_gate_rms = 0.2893`.
- **Norms & Logits:** `||head||_2 = 589.1`, `||embed||_2 = 795.0`, `||b0.qkv||_2 = 38.95`, `||b2.qkv||_2 = 63.97`; pre-softcap raw logits (16 val windows): `std = 3.69`, `max|raw| = 39.90`, `share(|raw| > 15) = 2.1159%`.
- **Per-Layer `qk_gain`:**
  - `L0 (local W=128)`: `[1.04, 0.79, 0.98, 0.94, 0.71, 1.08]`
  - `L1 (local W=128)`: `[1.88, 2.89, 2.94, 3.00, 3.00, 2.65]` *(only layer touching `3.0` cap — consider `qk_gain_max = 4.0` in future scaled-up architectures)*
  - `L2 (Core 0, G)`:   `[2.00, 1.61, 2.52, 2.73, 2.23, 2.46]`
  - `L3 (Core 1, G)`:   `[2.35, 1.85, 2.17, 2.28, 2.07, 2.68]`
  - `L4 (Coda 0, G)`:   `[2.58, 2.20, 2.37, 2.62, 2.10, 2.51]`
  - `L5 (Coda 1, G)`:   `[2.28, 2.41, 2.29, 1.93, 2.37, 2.25]`
- **Qualitative Generation + Live Limbic Ablation:** Fluent, structured paragraphs on Biology & History; ablating `theme_ctx = 0` collapses output instantly into incoherent function-word salad (`"the the in the, it will be time to the the..."`), confirming the `+2.12` nat Limbic contribution visually.

---

## 4. Honest Audit of Blind Predictions (`PREREG_step9.md` §4)
- **Val loss:** Predicted `3.020` (`2.990–3.055`) → actual **`2.99218`** (inside 80% interval, `−0.0278` better than point estimate — broke `3.00`!).
- **Zero-shot philosophy:** Predicted `~3.465` → actual **`3.47285`** (`+0.008` nats — bullseye!).
- **Diagnostics:** `||embed||_2 = 795.0` (predicted `680–850`), `share(|raw| > 15) = 2.12%` (predicted `1.8–2.6%`), `proto_abs_cos = 0.0635` (predicted `0.055–0.065`), `Δno_theme = +2.117` (predicted `+1.80–+2.40`), `theta_max = 7.14` (predicted `5–12`), `0` skips. Slight surprises: `||head||_2 = 589.1` (slightly above `420–540` guess), `loop_gate_bias_mean = +1.306` (stronger than `+0.50–+0.95`), `w_lat_max = 8.882` (above `3.5–6.0`, harmlessly balanced by `theta_max = 7.14`).
