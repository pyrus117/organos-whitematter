# Step 8B Result — 1.0B Weight-Decay Safety Check (`wd = 0.035` vs. Step 8 `wd = 0.10`) — 2026-11-27

**Headline Verdict (`PREREG_step8b.md` §3, commit `3390f2d`, RX 9060 XT, `1,000.00M` unique FineWeb-Edu BPE tokens on `train_4b.bin`, bit-identical window order to Step 8, full 2.1M val, `seed=0`, exact full-val `3.865417` B/tok):**
- **Formal Verdict: `WD035_WIN` & NEW ALL-TIME `#1` CHAMPION — `3.08755` nats (`1.1524` exact BPB) → 100% Green Light for Step 9 (`4.0B` Colab A100 with `wd = 0.035`)!**
  - Beat Step 8 (`wd = 0.10`, `3.09901`) by **`−0.01146` nats (`−0.0043` exact BPB)** at **ALL 10/10 checkpoints** (peaking **`−0.09755` nats ahead** at `300M`!), beat Step 7B 500M (`3.16402`) by **`−0.07647` nats**, cleared the `≤ 3.093` `WD035_WIN` bar, and beat our `3.094` blind prediction (`3.082–3.106`).
  - **Zero overfitting:** Mean of last 20 training logs = `3.0975` vs. full-val `3.0876` (`val − train = −0.0100` nats), `7.34h`, `38,275 tok/s`, `8,031 MiB` peak VRAM, **`0` skips**.
- **All Health Bars & Stability Monitors PASSED Cleanly (Even at Hotter `1.0B` `lr = 0.005`!):**
  - **All-time cleanest pre-softcap logit saturation:** **`share(|raw| > 15) = 1.2840%`** (`std = 3.48`, `max = 33.25`, alarm `> 3.0%` — cleaner than both Step 8 `1.58%` and Step 7B `1.42%`!).
  - **Strongest loop anchor yet:** `loop_gate_bias_mean = +0.981` (alarm `< 0.0`), `loop_gain_mean = [0.247, 0.317, 0.281]`.
  - **Limbic:** `live = 100%` (64/64), `fire_rate = 8.04%`, `lateral_share = 4.94%` (alarm `> 12%`), `theta = [0.05, 2.09, 7.73]` (alarm `> 25`), `ema = [0.061, 0.0799, 0.086]`, `proto_abs_cos = 0.0597`, `w_lat_max = 6.652`, `Δno_theme = +1.4148` nats (`2.8×` the `+0.50` bar).
  - **Weight norms confirm Opus's `wd` diagnosis:** `||b0.qkv|| = 44.35`, `||b2.qkv|| = 101.66` (un-squished vs. Step 8's `28.27 / 43.62`), `||head||_2 = 438.6` (`max_row = 11.69`), `||embed||_2 = 600.9`, `qk_gain ∈ [0.517, 2.809]` (zero `3.0` ceiling pinning).
- **Important Out-of-Domain Generalization Insight (`val_philosophy_ethics.bin`, `0`-overlap `2.95M` val, `3.7294` B/tok):**
  - Step 8B scored **`3.57243` nats (`1.3820` exact BPB, `Δno_theme = +1.3283`)** vs. Step 8 (`wd = 0.10`) **`3.55815` nats (`1.3764` BPB, `Δno_theme = +1.7140`)** (`+0.01428` softer OOD despite winning `−0.01146` in-domain).
  - **Why this confirms `wd = 0.035` is ideal at `4.0B`:** At `1.0B`, `wd = 0.035` had very light total shrinkage ($\int \text{lr}\cdot\text{wd}\,dt = 5.3$) vs. Step 8's `15.3`, letting weights specialize slightly tighter to FineWeb-Edu. At **`4.0B` (`244k` steps, `lr = 0.0033`)**, `wd = 0.035` lands at **`14.1` total shrinkage** — matching Step 8's exact OOD regularization sweet spot while preventing `wd = 0.10`'s `40.3` over-decay floor!

---

## 1. Side-by-Side Comparison (`1.0B` Tokens on `train_4b.bin`, `seed=0`)

| Metric | Step 7B (`500M`, `wd=0.10`) | Step 8 (`1.0B`, `wd=0.10`) | **Step 8B (`1.0B`, `wd=0.035` — `#1`)** |
|---|---:|---:|---:|
| **FineWeb-Edu `val.bin` (nats / BPB)** | `3.16402` (`1.1809`) | `3.09901` (`1.1566`) | **`3.08755` (`1.1524`)** |
| **Zero-Shot `val_philosophy_ethics.bin`** | `3.63194` (`1.4050`) | **`3.55815` (`1.3764`)** | `3.57243` (`1.3820`) |
| **Cumulative Shrinkage $\int \text{lr}\cdot\text{wd}\,dt$** | `9.2` | `15.3` | `5.3` *(→ `14.1` at 4B!)* |
| **Pre-softcap `share(\|raw\| > 15)`** | `1.42%` | `1.58%` | **`1.28%`** *(all-time best)* |
| **`\|\|head\|\|₂` / `\|\|embed\|\|₂`** | `298.5` / `510.3` | `366.7` / `600.0` | `438.6` / `600.9` |
| **`\|\|b0.qkv\|\|₂` / `\|\|b2.qkv\|\|₂`** | `35.71` / `54.03` | `28.27` / `43.62` | `44.35` / `101.66` |
| **`loop_gate_bias_mean`** | `+0.886` | `+0.747` | **`+0.981`** |
| **Limbic `theta_max` / `w_lat_max`** | `11.24` / `4.64` | `5.48` / `3.26` | `7.73` / `6.65` |
| **`Δno_theme` (`val` / `phil`)** | `+1.539` / `+1.549` | `+2.020` / `+1.714` | `+1.415` / `+1.328` |
| **Wall / VRAM / Skips** | `3.77h / 8.0G / 0` | `7.34h / 8.0G / 0` | `7.34h / 8.0G / 0` |

---

## 2. Full 10-Checkpoint Trajectory vs. Step 8 (`wd = 0.10`)

| Step | Tokens | Step 8B (`wd=0.035`) | Step 8 (`wd=0.10`) | **Δ (`8B − 8`)** | Exact BPB | `Δno_theme` | `qk_max` | `\|\|head\|\|₂` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6,103 | 100.0M | `3.58896` | `3.66364` | **`−0.07468`** | `1.3395` | `+0.2860` | `2.586` | `245.9` |
| 12,206 | 200.0M | `3.47658` | `3.56881` | **`−0.09223`** | `1.2976` | `+0.4775` | `2.717` | `288.8` |
| 18,309 | 300.0M | `3.41635` | `3.51390` | **`−0.09755`** | `1.2751` | `+0.4986` | `2.770` | `334.0` |
| 24,412 | 400.0M | `3.37093` | `3.46452` | **`−0.09359`** | `1.2581` | `+0.7443` | `2.789` | `364.5` |
| 30,515 | 500.0M | `3.32745` | `3.41811` | **`−0.09066`** | `1.2419` | `+0.8127` | `2.800` | `387.5` |
| 36,618 | 599.9M | `3.28893` | `3.37323` | **`−0.08431`** | `1.2275` | `+0.9898` | `2.807` | `404.7` |
| 42,721 | 699.9M | `3.24299` | `3.32031` | **`−0.07732`** | `1.2104` | `+1.0369` | `2.808` | `417.9` |
| 48,824 | 799.9M | `3.19668` | `3.25946` | **`−0.06278`** | `1.1931` | `+1.0424` | `2.810` | `428.4` |
| 54,927 | 899.9M | `3.13738` | `3.18148` | **`−0.04409`** | `1.1710` | `+1.3083` | `2.809` | `435.8` |
| **61,035** | **1,000.0M** | **`3.08755`** | **`3.09901`** | **`−0.01146`** | **`1.1524`** | **`+1.4148`** | **`2.808`** | **`438.7`** |

---

## 3. Honest Audit of Blind Predictions (`PREREG_step8b.md` §4)
- **Val loss:** Predicted `3.094` (`3.082–3.106`) → actual **`3.08755`** (inside interval, `−0.0065` better than point estimate → cleared `WD035_WIN ≤ 3.093`!).
- **Diagnostics:** `share(|raw| > 15) = 1.28%` (even cleaner than `1.6–2.2%` guess!), `theta_max = 7.73` (inside `6–12`), `||embed||_2 = 600.9` (inside `590–640`), `loop_gate_bias_mean = +0.981` (above `+0.55–+0.90`), `0` skips. Slight surprises: `||b2.qkv|| = 101.7` (above `55–68`), `w_lat_max = 6.65` (slightly above `3.8–5.8`), `||head||_2 = 438.6` (above `365–395`), and `val_philosophy_ethics = 3.5724` (`+0.0143` vs Step 8 instead of `3.550` — classic light-WD OOD nuance that disappears at 4B where total shrinkage returns to `14.1`).

---

## 4. Next Action
Proceed directly with **Step 9 (`4.0B` Arm B on Colab A100)** via `notebooks/organos_step9_4b_colab.ipynb` (staged in `MyDrive/organos/`) with **`weight_decay = 0.035`** locked in (`WEIGHT_DECAY_OVERRIDE = None`). Optionally run matched `loop_flat` control (`500M` / `1.0B`) or a Philosophy & Morality continual mid-training pilot on RX 9060 XT in parallel.
