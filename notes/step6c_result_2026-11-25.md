# Step 6C Result — Homeostatic Cosine H-Net Router + Looped Hybrid L0 (200M-BPE-Equiv Bytes) — 2026-11-25

**Headline Verdict (`PREREG_step6c.md` §4, commit `4a2f550`, RX 9060 XT, `781.8M` FineWeb-Edu bytes = `200M` BPE equiv, full `8.11M`-byte val, `seed=0`):**
- **Formal Verdict: `HOMEO_FAIL` (missed Health Bars #1 & #2 via bounded cosine ceiling saturation, while cleanly clearing Health Bars #3–#5 and landing dead-on the `1.322` BPB blind prediction at `1.3225` BPB).**
- **Engineering & Chunk-Quality Win:** Compared to Step 6B Arm 1 (`1.3041` BPB @ `2.73×`, 2 OOM warnings, `12.1 GiB` VRAM, `3.71h`), Step 6C cut peak VRAM by **35%** (`7,853 MiB` = `7.67 GiB`), eliminated all OOM warnings (`0`), ran **23% faster** (`71.5k B/s`, `3.12h` — 35 min quicker), kept `router_capped_share = 0.0003`, kept the Step 3 bypass dead (`Δno_theme = +0.0497` nats/B, 19× bar), and learned markedly cleaner whole-word chunks (`Non|-|communicable |diseases |such| |as| |heart| |disease |... |require| |long|-|term| |medical`, `3.92×` vs. Step 6B's fragmented `2.97×`).
- **Why It Missed Bars #1 & #2 (Trap 1 Confirmed):** `tau_cos` held compression in `[3.53×, 3.95×]` through Eval 4 (step 5,964), but hit its `+0.850` clamp around step ~4,100 (`|tau_cos| <= 0.65` fail) as `w_q, w_k` pushed `-cos(q, k)` against the bounded `+1.0` cosine wall. That squeezed boundary probabilities into `p ∈ [0.50, 0.646]` (`mean p(b=1) = 0.626`, `g_prob = 0.218`) and allowed compression to creep down to `3.25× → 3.13×` (below the `[3.6×, 4.4×]` final / `[3.4×, 4.6×]` all-checkpoint bar).
- **Strategic Decision (aligned with Claude Opus pre-scale audit):** **Park H-Net for now** (`+0.0738` BPB behind Step 6 `#1` BPE `1.2487` while taking 2.1× longer) and push our proven BPE Looped Hybrid winners onto larger token budgets (500M–2B+ tokens on LXC 110 & Colab A100).

---

## 1. Scoreboard vs. Step 6B Arm 1 & Corrected BPE References (`3.865417` B/tok)

| Arm | Params | Final BPB | Δ vs. 6B Arm 1 | Δ vs. BPE Champ (`1.2487`) | Comp | `tau_cos` | `g_prob` | `capped` | `live%` | `fire_rate` | `proto_abs_cos` | `Δno_theme` | Speed / Wall | Peak VRAM | OOMs | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| *Step 6 `#1` BPE (`loop_hybrid_l0`)* | *16.48M* | *`1.2487`* | *`−0.0554`* | *—* | *`3.87 B/tok`* | *—* | *—* | *—* | *100%* | *8.00%* | *0.0681* | *+1.638/tok* | *39.3k tok/s / 87.6m* | *7.8G* | *0* | *0* |
| *Step 4 `step4_flat_200m` (BPE)* | *13.76M* | *`1.2728`* | *`−0.0313`* | *`+0.0241`* | *`3.87 B/tok`* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *74.0k tok/s / 46.7m* | *2.9G* | *0* | *0* |
| *Step 6B Arm 1 (static router)* | *16.56M* | *`1.3041`* | *—* | *`+0.0554`* | *`2.73×`* | *—* | *0.293* | *—* | *100%* | *8.20%* | *0.0790* | *+0.2596* | *58.1k B/s / 222.5m* | *12.1G* | *2* | *0* |
| **Step 6C Homeo (`tau_cos` + per-seq + cap)** | **16.56M** | **`1.3225`** | **`+0.0184`** | **`+0.0738`** | **`3.13×`** | **`+0.850`** | **0.218** | **0.0003** | **100%** | **7.78%** | **0.0797** | **`+0.0497`** | **71.5k B/s / 187.3m** | **7.7G** | **0** | **0** |

---

## 2. Checkpoint Trajectory (Step 6C vs. Step 6B Arm 1)

| Ckpt | Step | Bytes | 6C BPB | 6B Arm 1 BPB | Δ (`6C − 6B`) | 6C Comp | 6B Comp | `tau_cos` | `capped` | 6C `Δno_theme` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,491 | 97.7M | **`1.7676`** | `1.7691` | `−0.0015` | `3.95×` | `3.95×` | `−0.198` | `0.000` | `+0.0205` |
| 2 | 2,982 | 195.4M | `1.6802` | `1.6651` | `+0.0151` | `3.86×` | `3.59×` | `+0.273` | `0.000` | `+0.1024` |
| 3 | 4,473 | 293.1M | `1.6095` | `1.5384` | `+0.0711` | `3.64×` | `2.45×` | `+0.850` | `0.000` | `+0.1169` |
| 4 | 5,964 | 390.9M | `1.5336` | `1.4672` | `+0.0663` | `3.53×` | `2.49×` | `+0.850` | `0.000` | `+0.0975` |
| 5 | 7,455 | 488.6M | `1.4525` | `1.4165` | `+0.0360` | `3.25×` | `2.61×` | `+0.850` | `0.000` | `+0.0775` |
| 6 | 8,946 | 586.3M | `1.3944` | `1.3680` | `+0.0264` | `3.13×` | `2.64×` | `+0.850` | `0.001` | `+0.0701` |
| 7 | 10,437 | 684.0M | `1.3483` | `1.3268` | `+0.0215` | `3.22×` | `2.69×` | `+0.850` | `0.000` | `+0.0508` |
| 8 | 11,928 | 781.7M | `1.3227` | `1.3039` | `+0.0188` | `3.14×` | `2.73×` | `+0.850` | `0.000` | `+0.0496` |
| Final | 11,929 | 781.8M | **`1.3225`** | **`1.3041`** | **`+0.0184`** | **`3.13×`** | **`2.73×`** | **`+0.850`** | **`0.000`** | **`+0.0497`** |

### Internals & Router Diagnostics (`16 × 2048` Val Bytes)
- **Loop:** `gain_mean = [0.317, 0.481, 0.747]`, `gate_bias_mean = 0.873`, `||res_proj||_2 = 16.71`, `||head||_2 = 67.7`.
- **Limbic:** `theta = [0.05, 2.50, 6.06]`, `ema = [0.030, 0.0776, 0.105]`, `proto_cos = −0.0066`, `proto_abs_cos = 0.0797`, `w_lat_max = 1.863`, `lateral_share = 2.17%`.
- **Router:** `f_frac = 0.3118` (`3.21×`), `g_prob = 0.2129`, `ratio_loss = 0.9885`, `mean p(b=1) = 0.626`, `mean p(b=0) = 0.026`, `in [0.4, 0.6] = 0.067`, seq chunk lengths `min = 579, med = 637, max = 715` (tight per-sequence variance vs. Step 6B's `l_max = 1,435` spikes).
- **Sample Learned Chunks (`inspect_chunks.py`):**
  - `A| |sl|ave |who| |had|, |through |hard |work| |and dedicated| |se|rvice|, |man|aged| |to |purchase| |their |free|dom |was| |called| |a` (`3.35×`, 4 active themes)
  - `Non|-|communicable |diseases |such| |as| |heart| |disease |and di|abet|es |require| |long|-|term| |medical |mo|n|itor|ing.` (`3.92×`, 7 active themes)

---

## 3. Honest Audit of Blind Predictions (`PREREG_step6c.md` §5)
- **Dead-on BPB hit:** Predicted `1.322` BPB (`1.312–1.338`); actual **`1.3225` BPB** (within `0.0005` BPB).
- **Hit on VRAM, OOMs, and cap inactivity:** Predicted `7.8–8.6 GiB`, `0` OOMs, `capped ≈ 0`; actual **`7.67 GiB` (`7,853 MiB`)**, `0` OOMs, `0.0003` capped.
- **Miss on `tau_cos` saturation:** Predicted `tau_cos` settling around `+0.15 to +0.40` and holding `~4.01×`; actual hit the `+0.850` cosine clamp at step ~4,100 and drifted to `3.13×`, confirming that bounded `cos_sim ∈ [-1, 1]` creates a ceiling arms race against CE+STE boundary pressure.
