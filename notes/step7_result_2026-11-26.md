# Step 7 Result — Arm B 500M-Token WSD Scale-Up on 881M `count_corpus.bin` — 2026-11-26

**Headline Verdict (`PREREG_step7.md` §3, commit `02b769a`, RX 9060 XT, `499.99M` unique FineWeb-Edu BPE tokens via `sample_mode="epoch"` on `881M`-token `count_corpus.bin`, full 2.1M val, `seed=0`, exact full-val `3.865417` B/tok):**
- **Formal Verdict: `SCALE_500M_STALL` (Val loss regressed `+0.01033` nats vs. 200M Cosine Arm B — `3.34237` vs. `3.33204` — while ALL 4 Limbic/numerical health bars passed cleanly and the Opus Audit #7 pre-softcap logit alarm tripped at `4.52% > 1.0%`!).**
- **Major Pre-A100 Discovery:** The Organos architecture itself remained rock-solid across `30,517` steps (`live = 100%`, `fire_rate = 8.05%`, `proto_abs_cos = 0.0545` cleanest yet, `Δno_theme = +0.946`, `qk_gain_max = 2.797`, `0` non-finite skips, `3.67h`, `38,456 tok/s`, `8,039 MiB` peak VRAM). What stalled was **our WSD LR/cooldown + zero-weight-decay AdamW (`embed`/`head`) schedule**:
  1. **Hot Flat WSD Plateau (`lr = 0.008` held constant for 27,465 steps = 450M tokens):** Val loss stagnated across `200M → 450M` (`3.7355 → 3.7138`, only `−0.022` nats across 250M tokens), while `adam_mult = 1.0` with `weight_decay = 0.0` inflated `||embed.weight||_2` by **2.37×** (`928.7 → 2,202.8`), `||head.weight||_2` by **1.84×** (`488.8 → 900.4` pre-decay / `866.8` final, `max_row = 27.76`), `||blocks.2.qkv||_2` by **1.83×** (`74.1 → 135.7` pre-decay), dragged `loop_gate_bias_mean` from `+0.757` to **`−0.206`**, and doubled pre-softcap logit saturation (`|raw| > 15`) from `2.12%` to **`4.52%`** (`max = 55.0`, `std = 5.82`) — confirming Opus Audit #7's exact hazard prediction!
  2. **Truncated Cooldown Floor (`decay_ratio = 0.10`, `min_lr_ratio = 0.1` → stops at `lr = 0.0008`):** During the final 50M tokens, val loss plunged **`−0.3714` nats** (`3.7138 → 3.3424`) and was still dropping sharply at the finish (`−0.00069` nats in the final 7 steps `30,510 → 30,517`).
- **Pre-Decay Trunk Preserved:** Automatic `ckpt_pre_decay.pt` snapshot succeeded at step `27,465` (`449.99M` tokens), enabling a fast 23-minute decay-to-zero (`min_lr_ratio = 0.0`) diagnostic branch on the exact same final 50M windows to isolate cooldown floor vs. plateau damage before launching a fixed 500M run.

---

## 1. Scoreboard vs. Step 7A Arm B (200M Cosine) & Prior Champions (Exact `3.865417` B/tok)

| Run | Tokens / Sampler / Schedule | Non-Emb Params | Final Val Nats | Exact BPB | Δ vs. 7A Arm B | `live%` | `fire%` | `proto_abs_cos` | `Δno_theme` | `\|\|head\|\|₂` | `\|\|embed\|\|₂` | `share > \|15\|` | Speed / Wall | VRAM | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| *Step 6 `#1` `loop_hybrid_l0`* | *200M random / Cosine* | *16.480M* | *`3.34572`* | *`1.2487`* | *`+0.01367`* | *100%* | *8.00%* | *0.0681* | *`+1.638`* | *489.2* | *—* | *—* | *39.3k / 1.46h* | *7.8G* | *0* |
| *Step 7A Arm B (`#1` Champ)* | *200M random / Cosine (`0.008→0.0008`)* | *16.480M* | *`3.33204`* | *`1.2436`* | *—* | *100%* | *8.03%* | *0.0569* | *`+1.061`* | *488.8* | *928.7* | *2.12%* | *38.3k / 1.50h* | *8.0G* | *0* |
| **Step 7 Arm B (500M WSD)** | **500M epoch / WSD (`0.008` 90% → `0.0008` 10%)** | **16.480M** | **`3.34237`** | **`1.2475`** | **`+0.01033`** | **100%** | **8.05%** | **0.0545** | **`+0.946`** | **866.8** | **2,202.8** | **4.52%** | **38.5k / 3.67h** | **8.0G** | **0** |

---

## 2. Full 500M Trajectory (`eval_every = 3051`, Full 2.1M Val)

| Step | Tokens | Phase / LR | Val Nats | Exact BPB | `Δno_theme` | `qk_gain_max` | `\|\|head\|\|₂` |
|---:|---:|---|---:|---:|---:|---:|---:|
| 3,051 | 50.0M | Stable (`0.0080`) | `3.86979` | `1.4443` | `+0.4157` | `2.900` | `505.0` |
| 6,102 | 100.0M | Stable (`0.0080`) | `3.80310` | `1.4194` | `+0.9210` | `2.915` | `641.2` |
| 9,153 | 150.0M | Stable (`0.0080`) | `3.75928` | `1.4031` | `+1.0171` | `2.999` | `721.1` |
| 12,204 | 200.0M | Stable (`0.0080`) | `3.73545` | `1.3942` | `+0.9625` | `2.990` | `810.9` |
| 15,255 | 249.9M | Stable (`0.0080`) | `3.73733` | `1.3949` | `+1.1026` | `2.912` | `822.8` |
| 18,306 | 299.9M | Stable (`0.0080`) | `3.72602` | `1.3907` | `+0.9543` | `2.864` | `846.0` |
| 21,357 | 349.9M | Stable (`0.0080`) | `3.71419` | `1.3863` | `+0.9187` | `2.840` | `906.4` |
| 24,408 | 399.9M | Stable (`0.0080`) | `3.70268` | `1.3820` | `+0.9713` | `2.817` | `902.7` |
| **27,459** | **449.9M** | **End Stable (`0.0080`)** | **`3.71377`** | **`1.3861`** | **`+1.1196`** | **`2.796`** | **`900.4`** |
| 30,510 | 499.9M | Cooldown (`0.0008`) | `3.34306` | `1.2477` | `+0.9569` | `2.797` | `866.9` |
| **30,517** | **500.0M** | **Final (`0.0008`)** | **`3.34237`** | **`1.2475`** | **`+0.9462`** | **`2.797`** | **`866.9`** |

---

## 3. Weight-Norm, Loop, Limbic, & Logit Diagnostics

- **Weight Norm Inflation vs. Step 7A (200M Cosine):**
  - `step7a_arm_b (200M cosine)`: `||head||_2 = 488.8` (`max_row = 12.31`), `||embed||_2 = 928.7`, `||b0.qkv|| = 53.95`, `||b2.qkv|| = 74.10`, `||micro.w1|| = 91.25`, `||micro.w2|| = 50.25`, raw logits `std = 4.30`, `max = 47.75`, `share > |15| = 2.12%`.
  - `step7 pre_decay (450M WSD)`: `||head||_2 = 900.4` (`max_row = 28.57`), `||embed||_2 = 2,158.1`, `||b0.qkv|| = 59.03`, `||b2.qkv|| = 135.68`, `||micro.w1|| = 123.90`, `||micro.w2|| = 67.05`, raw logits `std = 5.79`, `max = 59.50`, `share > |15| = 2.67%`.
  - `step7 final (500M WSD)`: `||head||_2 = 866.8` (`max_row = 27.76`), `||embed||_2 = 2,202.8`, `||b0.qkv|| = 42.00`, `||b2.qkv|| = 100.27`, `||micro.w1|| = 112.41`, `||micro.w2|| = 61.08`, raw logits `std = 5.82`, `max = 55.00`, **`share > |15| = 4.52%`**.
- **Loop Internals:** `gain_mean = [0.239, 0.160, 0.196]` (down from Step 7A `[0.249, 0.225, 0.265]`), **`gate_bias_mean = −0.206`** (dragged negative from Step 7A's `+0.757`).
- **Limbic Internals:** `theta = [0.97, 2.92, 10.41]`, `ema = [0.071, 0.0803, 0.092]`, `lateral_share = 6.19%`, `proto_abs_cos = 0.0545` (all-time cleanest diversity!), `w_lat_max = 6.822`, `theme_gate_rms = 0.1331`.
- **Per-Layer `qk_gain` (`min=0.500, mean=1.825, max=2.797`):**
  `L0:[0.5, 0.74, 0.54, 0.99, 0.52, 0.5] | L1:[1.41, 2.3, 2.57, 1.04, 2.8, 1.93] | L2:[1.77, 1.2, 1.89, 2.7, 2.13, 2.32] | L3:[2.26, 1.86, 2.04, 2.73, 2.4, 1.81] | L4:[2.16, 1.99, 1.97, 2.41, 1.86, 2.57] | L5:[1.8, 2.38, 2.1, 1.45, 2.17, 1.89]` (peaked at `2.999` around 150M during hot plateau, then relaxed to `2.797`).
- **Data Integrity Spot-Check:** Verified `count_corpus.bin` at offsets `0M / 200M / 450M / 750M` — uniform English FineWeb-Edu (`uniq = 8058–8071`, `eot_rate = 0.00078–0.00085`).

---

## 4. Honest Audit of Blind Predictions (`PREREG_step7.md` §4)
- **Big Miss on Loss & WSD Plateau:** Predicted `3.180` (`3.145–3.215`) final and `3.27–3.33` at 450M pre-decay; actual plateau stalled at **`3.7138`** and cooled down to **`3.3424`** (`+0.16` nats above guess). Underestimated how severely holding a 200M-cosine-tuned `lr = 0.008` flat for 27.5k steps inflates `wd=0` `embed`/`head` norms and keeps the model high above the basin, and how much a `min_lr_ratio = 0.1` floor truncates WSD cooldown.
- **Bullseye on `||head.weight||_2` & Hardware:** Predicted `||head||_2` climbing to `680–850` (actual **`866.9`**, peaking `906.4`), `3.70h` wall (actual **`3.67h`**), `8.0–8.1 GiB` VRAM (actual **`8.04 GiB`**), `live = 1.00`, `fire ≈ 0.080` (`0.0805`), `Δno_theme ∈ [+0.85, +1.30]` (`+0.946`), `proto_abs_cos ∈ [0.052, 0.065]` (`0.0545`), `0` skips.

---

## 5. Next Action
Run **Step 7-Diag** (~23 min on LXC 110): branch from the saved `450M` `ckpt_pre_decay.pt` for a **50M linear cooldown down to `min_lr_ratio = 0.0`** on the exact same final 50M windows (`eval_every = 610`), cleanly separating WSD cooldown-floor truncation (`0.1 → 0.0`) from `lr = 0.008` plateau/norm blowup before launching the properly-fixed 500M run.
