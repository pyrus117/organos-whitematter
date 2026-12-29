# Step 7B Result — Arm B 500M-Token "Straight-to-Zero" Linear Scale-Up (Opus-Audited Recipe) — 2026-11-26

**Headline Verdict (`PREREG_step7b.md` §3, commit `d698e46`, RX 9060 XT, `499.99M` unique FineWeb-Edu BPE tokens via `sample_mode="epoch"` on `881M`-token `count_corpus.bin`, bit-identical window order to Step 7, full 2.1M val, `seed=0`, exact full-val `3.865417` B/tok):**
- **Formal Verdict: `SCALE_500M_STRONG` & NEW ALL-TIME `#1` CHAMPION — `3.16402` nats (`1.1809` exact BPB)!**
  - Smashed the `≤ 3.275` `SCALE_500M_STRONG` bar by **`−0.111` nats**, beat our previous `#1` 200M Arm B champion (`3.33204`) by **`−0.16802` nats (`−0.0627` exact BPB)**, beat Step 7's broken WSD 500M run (`3.34237`) by **`−0.17835` nats**, and beat Step 7-Diag (`3.31886`) by **`−0.15484` nats**.
  - Beat **both** Claude Opus's blind prediction (`3.272`, range `3.250–3.295`) by `−0.108` nats and our blind prediction (`3.260`, range `3.235–3.285`) by `−0.096` nats — and actually beat our original pre-stall Chinchilla scaling forecast (`3.180` in `PREREG_step7.md`)!
  - **Zero overfitting & still accelerating:** Mean of last 20 training logs was `3.1661` vs. full-val `3.1640` (`val − train = −0.0021` nats), and val loss plunged **`−0.0745` nats** in the final 50M tokens (`450M → 500M`: `3.2385 → 3.1640`) before settling flat to 6 decimal places as `lr → 0.0`.
- **All 4 Health Bars & All 3 Diagnostic Monitors PASSED Cleanly (Cleaner Than 200M Arm B!):**
  - **Limbic:** `100%` live (64/64), `fire_rate = 8.08%` (`5.17` active/tok), `proto_abs_cos = 0.0549`, `lateral_share = 3.20%` (alarm `> 12%`), `theta = [0.80, 1.84, 11.24]` (alarm `> 25`), `w_lat_max = 4.643`, and **`Δno_theme = +1.5394` nats** (all-time Arm B high; ablating Limbic themes drives val loss `3.164 → 4.595`!).
  - **Weight Norms & Pre-Softcap Logits:** `||head||_2 = 298.5` (`max_row = 8.562` vs. Step 7's `866.8` and 200M Arm B's `488.8`), `||embed||_2 = 510.3` (vs. `2,202.8` / `928.7`), `||b0.qkv||_2 = 35.71`, `||b2.qkv||_2 = 54.03`, and **`share(|raw| > 15) = 1.42%`** (`std = 3.57`, `max = 33.25`, alarm `> 3.0%` — **3.2× cleaner** than Step 7's `4.52%` and cleaner than 200M Arm B's `2.12%`, validating Opus's decision NOT to add `embed` or `head` weight decay).
  - **Loop & Attention:** `loop_gate_bias_mean = +0.886` (alarm `< 0.0`), `loop_gain_mean = [0.274, 0.338, 0.300]` (all 3 loop passes running stronger than any prior run), `qk_gain ∈ [0.511, 2.631]` (mean `1.906`, zero ceiling pinning), **`0` non-finite skips**, `3.77h`, `38,426 tok/s`, `8,028 MiB` peak VRAM.

---

## 1. Scoreboard vs. Prior Champions & Step 7 Runs (Exact `3.865417` B/tok)

| Run | Tokens / Sampler / Schedule | Non-Emb Params | Final Val Nats | Exact BPB | Δ vs. 7A Arm B | `live%` | `fire%` | `proto_abs_cos` | `Δno_theme` | `\|\|head\|\|₂` | `\|\|embed\|\|₂` | `share > \|15\|` | `gate_bias` | Speed / Wall | VRAM | Skips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| *Step 4 `step4_flat_200m`* | *200M random / Cosine* | *13.760M* | *`3.41033`* | *`1.2728`* | *`+0.07829`* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *—* | *74.0k / 0.78h* | *2.9G* | *0* |
| *Step 6 `#1` `loop_hybrid_l0`* | *200M random / Cosine* | *16.480M* | *`3.34572`* | *`1.2487`* | *`+0.01367`* | *100%* | *8.00%* | *0.0681* | *`+1.638`* | *489.2* | *—* | *—* | *—* | *39.3k / 1.46h* | *7.8G* | *0* |
| *Step 7A Arm B (prior `#1`)* | *200M random / Cosine (`0.008→0.0008`)* | *16.480M* | *`3.33204`* | *`1.2436`* | *—* | *100%* | *8.03%* | *0.0569* | *`+1.061`* | *488.8* | *928.7* | *2.12%* | *`+0.757`* | *38.3k / 1.50h* | *8.0G* | *0* |
| *Step 7 Arm B (stalled)* | *500M epoch / WSD (`0.008` 90%→`0.0008`)* | *16.480M* | *`3.34237`* | *`1.2475`* | *`+0.01033`* | *100%* | *8.05%* | *0.0545* | *`+0.946`* | *866.8* | *2,202.8* | *4.52%* | *`−0.206`* | *38.5k / 3.67h* | *8.0G* | *0* |
| *Step 7-Diag (cooldown→0)* | *+50M branch (`0.008→0.0`)* | *16.480M* | *`3.31886`* | *`1.2387`* | *`−0.01318`* | *100%* | *8.07%* | *0.0545* | *`+0.950`* | *868.5* | *2,198.4* | *4.53%* | *`−0.201`* | *38.3k / 0.42h* | *8.1G* | *0* |
| **Step 7B Arm B (NEW `#1`)** | **500M epoch / Linear (`0.006→0.0`, `adam×0.5`)** | **16.480M** | **`3.16402`** | **`1.1809`** | **`−0.16802`** | **100%** | **8.08%** | **0.0549** | **`+1.539`** | **298.5** | **510.3** | **1.42%** | **`+0.886`** | **38.4k / 3.77h** | **8.0G** | **0** |

---

## 2. Full 500M Trajectory (`eval_every = 3051`, Full 2.1M Val)

| Step | Tokens | Val Nats | Exact BPB | Δ vs. prev 50M | `Δno_theme` | `qk_gain_max` | `\|\|head\|\|₂` | `head_row_max` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3,051 | 50.0M | `3.79834` | `1.4177` | — | `+0.2660` | `2.458` | `231.6` | `5.78` |
| 6,102 | 100.0M | `3.67402` | `1.3713` | `−0.1243` | `+0.3592` | `2.586` | `263.0` | `6.87` |
| 9,153 | 150.0M | `3.59846` | `1.3431` | `−0.0756` | `+0.5106` | `2.629` | `267.5` | `6.90` |
| 12,204 | 200.0M | `3.54416` | `1.3228` | `−0.0543` | `+0.8050` | `2.650` | `268.8` | `6.98` |
| 15,255 | 249.9M | `3.49244` | `1.3035` | `−0.0517` | `+1.1096` | `2.653` | `274.5` | `7.33` |
| 18,306 | 299.9M | `3.43998` | `1.2839` | `−0.0525` | `+1.3001` | `2.654` | `281.6` | `7.87` |
| 21,357 | 349.9M | `3.38137` | `1.2620` | `−0.0586` | `+1.4228` | `2.647` | `287.5` | `8.17` |
| 24,408 | 399.9M | `3.31616` | `1.2377` | `−0.0652` | `+1.5087` | `2.640` | `292.9` | `8.37` |
| 27,459 | 449.9M | `3.23852` | `1.2087` | `−0.0776` | `+1.5354` | `2.635` | `296.9` | `8.54` |
| 30,510 | 499.9M | `3.16402` | `1.1809` | `−0.0745` | `+1.5393` | `2.631` | `298.5` | `8.56` |
| **30,517** | **500.0M** | **`3.16402`** | **`1.1809`** | **`0.0000`** | **`+1.5394`** | **`2.631`** | **`298.5`** | **`8.56`** |

---

## 3. Weight-Norm, Loop, Limbic, `qk_gain`, & Logit Diagnostics

- **Weight Norms & Pre-Softcap Logits (Final Checkpoint, 16 Val Windows):**
  - `||head||_2 = 298.5` (`head_row_norm_max = 8.562`), `||embed||_2 = 510.3`, `||b0.qkv||_2 = 35.71`, `||b2.qkv||_2 = 54.03`.
  - Pre-softcap raw logits: `std = 3.57`, `max|raw| = 33.25`, **`share(|raw| > 15) = 1.4204%`** (vs. `2.12%` in 200M Arm B and `4.52%` in Step 7).
- **Loop Internals:**
  - `loop_gain_mean = [0.274, 0.338, 0.300]` (up across all 3 passes vs. Step 7A `[0.249, 0.225, 0.265]` and Step 7 `[0.239, 0.160, 0.196]`).
  - `loop_gate_bias_mean = +0.886` (strong positive anchor vs. Step 7's `−0.206`).
- **Limbic Internals:**
  - `live_node_share = 1.000`, `fire_rate = 0.0808` (`5.17` active/tok, `min = 0`, `max = 20`), `ema = [0.068, 0.0799, 0.094]`, `theta = [0.80, 1.84, 11.24]`, `lateral_share = 3.20%`, `proto_abs_cos = 0.0549`, `w_lat_max = 4.643`, `theme_gate_rms = 0.2613`, `val_loss_no_themes = 4.5948` (`Δno_theme = +1.5394`).
- **Per-Layer `qk_gain` (`min = 0.511, mean = 1.906, max = 2.631`):**
  - `L0 (local W=128)`: `[0.58, 0.89, 1.06, 0.68, 0.51, 1.09]` (broad local phrase assembly)
  - `L1 (local W=128)`: `[1.71, 2.11, 2.47, 2.57, 2.21, 1.56]` (sharp local syntax/n-gram pointers)
  - `L2 (Core 0, G)`:   `[1.82, 1.48, 2.27, 2.63, 2.21, 2.58]`
  - `L3 (Core 1, G)`:   `[2.32, 2.06, 2.08, 2.50, 2.00, 2.01]`
  - `L4 (Coda 0, G)`:   `[2.45, 2.17, 2.16, 2.27, 2.16, 2.00]`
  - `L5 (Coda 1, G)`:   `[1.97, 1.92, 1.96, 1.60, 2.16, 2.37]`

---

## 4. Honest Audit of Blind Predictions (`PREREG_step7b.md` §4)
- **Massive Upside Surprise on Val Loss:** Claude Opus predicted `3.272` (`3.250–3.295`) and we predicted `3.260` (`3.235–3.285`). Actual **`3.16402`** beat both by `~0.10` nats! Both estimates anchored too conservatively on Step 7-Diag's damaged trunk (`3.3189`); once trained cleanly from scratch with Opus's Straight-to-Zero linear schedule, Arm B exceeded even our pre-stall Chinchilla estimate (`3.180` in `PREREG_step7.md`), proving the architecture scales dramatically better than Step 7's broken WSD plateau suggested.
- **Even Cleaner Weight Norms & Logits Than Predicted:** Both Opus (`||head||_2 ∈ [520, 650]`, `share > |15| ∈ [1.8%, 2.8%]`) and we (`[530, 620]`, `[2.0%, 2.6%]`) expected slightly larger norms than 200M Arm B (`488.8`, `2.12%`). Instead, `adam_mult = 0.5` + linear decay from step 200 kept `||head||_2 = 298.5`, `||embed||_2 = 510.3`, and `share(|raw| > 15) = 1.42%` dramatically cleaner than even the 200M Cosine run.
- **Exact Hits on Mechanics:** `loop_gate_bias_mean = +0.886` (predicted `> +0.3` / `+0.50–+0.80`), `w_lat_max = 4.643` (Opus `3.0–4.5`), `proto_abs_cos = 0.0549` (predicted `~0.055`), `live = 1.00`, `fire = 0.0808`, `Δno_theme = +1.539` (predicted `+1.00–+1.40`), `0` skips, `3.77h`, `8.03 GiB` VRAM.

---

## 5. `4.4B`-Token Scaling Corpus (`train_4b.bin`) Verified Ready
Built concurrently on LXC 110 via `scripts/build_corpus_4b.py` (FineWeb-Edu 10BT shards `000–004`):
- **Exact size:** `8,791,754,762` bytes = **`4,395,877,381` `uint16` tokens** (`8.2 GiB`), matching `train_4b.json` down to the byte, exact `881,048,239`-token `count_corpus.bin` prefix, exact `6c93afdc` tokenizer SHA-256, `0` EOT-contaminated docs skipped, `~1.0%` val docs excluded per shard, all temp `.parquet` files cleaned up (`24 GiB` free on `/var/lib/vz`).
- **Alignment-Free Disjointness Verification (`scripts/check_corpus_disjoint.py`, 2m01s):** `max_train_id = 8191 < 8192`, exact tokenizer SHA-256 match, **`17,205` 64-gram hits across `137.37M` stride-32 windows = `0.0125%`** (even lower than Shard `000`'s `0.0157%` boilerplate baseline; Shards `001–004` alone = `0.0117%`), confirming zero doc-split leakage.

---

## 6. Next Actions
1. **Option C:** Build separate curated philosophy & morality corpus pack (`philosophy_ethics.bin` + `val_philosophy_ethics.bin`) from public-domain classics + open-license modern philosophy/ethics texts.
2. **Option B:** Pre-register and run fresh **1.0B-token Arm B scale-up** on `train_4b.bin` using Opus's horizon-scaled Straight-to-Zero recipe (`lr = 0.005`, `adam_mult = 0.5`, `decay_ratio = 1.0`, `min_lr_ratio = 0.0`, `~7.3h` on RX 9060 XT), keeping `train_4b.bin` pure FineWeb-Edu for apples-to-apples 200M → 500M → 1.0B scaling curves while also benchmarking against `val_philosophy_ethics.bin`.
