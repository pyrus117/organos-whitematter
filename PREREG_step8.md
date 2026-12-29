# Pre-Registration: Organos Step 8 (Arm B 1.0B-Token Fresh Scale-Up on `train_4b.bin`)

**Date:** 2026-11-26
**Status:** Committed **strictly before launching** on LXC 110.
**Basis:** Directly follows Step 7B's `SCALE_500M_STRONG` breakthrough (`3.16402` nats / `1.1809` exact BPB, still dropping `−0.0745` nats in the final 50M tokens, `val − train = −0.0021`, `share(|raw|>15) = 1.42%`, `Δno_theme = +1.5394`) and Claude Opus's horizon-scaled Straight-to-Zero linear recipe (`notes/step7b_fix_audit_opus_2026-11-26.md`).

---

## 1. Context & Research Question

Step 7B proved that our `16.480M`-param Arm B Organos architecture (`L L | G G × 3 | G G`, `W=128` local Prelude, `full_attn_from=2`, `qk_gain ∈ (0.5, 3.0)`, Layer-0 Mode B `MicroNetBank` + Limbic leaky-lateral router) scales dramatically better than expected at 500M tokens (`30.3 tok/param`): `3.16402` nats (`−0.16802` vs. 200M Arm B) with cleaner norms (`||head||₂ = 298.5`, `||embed||₂ = 510.3`) and stronger Limbic utilization (`Δno_theme = +1.5394`) than at 200M.

**Step 8** doubles the training horizon to **1.0B unique FineWeb-Edu tokens** (`60.7 tok/param`) **starting fresh on our newly built & disjoint-verified `4.396B`-token `/mnt/organos/data/train_4b.bin`** (avoiding the `EpochWindowSampler` length-dependent permutation mismatch Opus flagged if continuing from `count_corpus.bin`). Everything else stays strictly controlled vs. Step 7B except Opus's `(tokens / 500M)^−0.3` peak LR scaling:
- `train_file = "train_4b.bin"` (`1.0B / 4.396B = 22.7%` of 1 epoch, zero token repeats)
- `lr = 0.005`, `adam_mult = 0.5` (Muon `5e-3`, AdamW `2.5e-3`)
- `lr_schedule = "wsd"`, `decay_ratio = 1.0`, `min_lr_ratio = 0.0`, `warmup_steps = 200`, `weight_decay = 0.1`
- Keeps `train_4b.bin` pure FineWeb-Edu for an apples-to-apples 200M → 500M → 1.0B scaling law curve on `val.bin`, and also measures zero-shot generalization on our newly curated `val_philosophy_ethics.bin` benchmark (`Option C`) to establish a clean baseline before any philosophy/ethics mid-training or annealing!

**Core Question:** How steeply does this `16.480M`-param Arm B Organos architecture keep scaling from `30 tok/param` (`500M`, `3.1640` nats) to `61 tok/param` (`1.0B`), and do Limbic health, loop utilization, weight norms, and pre-softcap logit headroom stay clean across `61,035` steps?

---

## 2. Exact Run Specification

- **Config:** `configs/step8_loop_hybrid_l0_local_global_qkgain_1b.json`
- **Data:** `/mnt/organos/data/train_4b.bin` (`4,395,877,381` uint16 tokens, shards `000–004`, verified `0.0125%` 64-gram boilerplate overlap vs. `val.bin`), `sample_mode = "epoch"`, `seed = 0`.
- **Eval & Checkpoints:** `eval_every = 6103` (10 ~100M checkpoints on full `2,097,152`-token `val.bin`, exact `3.865417` B/tok), `ckpt_every = 5000`, `log_every = 100`. Post-run summary also evaluates zero-shot `val_philosophy_ethics.bin`.
- **Hardware & Runtime:** LXC 110 RX 9060 XT (`~38.4k tok/s`, `61,035` steps) → **`~7.30 hours`**, **`~8.0 GiB`** peak VRAM.

---

## 3. Registered Health Bars & Verdict Tiers

**Health Bars (ALL required to confirm clean 1B scaling):**
1. `live_node_share >= 0.90`
2. `fire_rate ∈ [0.04, 0.14]`
3. `theme_ablation_delta (Δno_theme) >= +0.50` nats
4. `nonfinite_grad_skips == 0`
5. **Diagnostic Monitors (flag if tripped):**
   - Pre-softcap logit saturation `share(|raw| > 15) > 3.0%`
   - Limbic lateral monitor: `lateral_share > 12%` or `theta_max > 25`
   - Loop anchor monitor: `loop_gate_bias_mean < 0.0`

**Verdict Tiers (exact full-val nats vs. Step 7B 500M `3.16402`):**
- **`SCALE_1B_STRONG`:** `final_val_loss <= 3.110` nats (`<= 1.161` exact BPB, `>= −0.054` below Step 7B) AND passes all 4 health bars → 16.5M Arm B still scaling strongly at `61 tok/param`; clear green light for 2B–4B (plus `wd = 0.03` check) and philosophy/ethics annealing!
- **`SCALE_1B_PASS`:** `3.110 < final_val_loss <= 3.135` nats (`1.161–1.170` exact BPB, `−0.029` to `−0.054` below Step 7B) AND passes all 4 health bars → genuine 1B gain confirmed, entering mild diminishing returns (test lower `weight_decay = 0.03` or scale model width/depth next).
- **`SCALE_1B_PLATEAU`:** `final_val_loss > 3.135` nats OR any health bar fails → 16.5M capacity / weight-decay ceiling reached around 500M–1B; prioritize scaling model size or tuning `weight_decay` before 2B–4B.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Final val loss (`val.bin`):** **`3.095` nats** (`80%` interval **`3.065 – 3.125`**, `~1.155` exact BPB, `−0.069` below Step 7B's `3.1640`) → **`SCALE_1B_STRONG`**.
- **Trajectory:** Smooth monotonic decline across all 10 checkpoints, crossing Step 7B's `3.164` around `800M–850M` tokens (`lr ≈ 0.0008–0.0010`) and gliding cleanly down through `1.0B` with zero overfitting (`|val − train| < 0.01`).
- **Diagnostics:** `live = 1.00`, `fire_rate ≈ 0.080`, `proto_abs_cos ≈ 0.053–0.058`, `Δno_theme ≈ +1.45 – +1.85`, `||head||₂ ≈ 310–370`, `||embed||₂ ≈ 520–620`, `share(|raw| > 15) ≈ 1.5–2.2%`, `loop_gate_bias_mean ≈ +0.80 – +1.10`, `w_lat_max ≈ 4.5–6.0`, `theta_max ≈ 10–15`, `0` skips.
