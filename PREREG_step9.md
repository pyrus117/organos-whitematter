# Pre-Registration: Organos Step 9 (Arm B 4.0B-Token Diminishing-Returns Frontier Run on Colab A100)

**Date:** 2026-11-26
**Status:** Committed **strictly before launching** on Google Colab A100.
**Basis:** Directly follows Step 7B (`500M` → `3.16402` nats / `1.1809` exact BPB) and Step 8 (`1.0B` → `3.09901` nats / `1.1566` exact BPB, within `0.0040` of blind prediction `3.095`, record `Δno_theme = +2.0202`, `theta_max = 5.48`, `share(|raw|>15) = 1.58%`) and Claude Opus's 4B scaling specification (`notes/step7b_fix_audit_opus_2026-11-26.md`).

---

## 1. Context & Research Question

Our `16.480M`-param Arm B Organos architecture (`L L | G G × 3 | G G`, `W=128` local Prelude, `full_attn_from=2`, `qk_gain ∈ (0.5, 3.0)`, Layer-0 Mode B `MicroNetBank` + Limbic leaky-lateral router) scaled cleanly from `200M → 500M → 1.0B` (`3.3320 → 3.1640 → 3.0990` nats) with zero overfitting (`val − train = −0.0128`) and improving Limbic homeostasis (`theta_max` halved `11.24 → 5.48`, `Δno_theme` jumped `+1.539 → +2.020`).

**Step 9** pushes this exact `16.480M` architecture all the way to **`4.0B` unique FineWeb-Edu tokens** (`242.7 tok/param`, `91.0%` of 1 epoch on `train_4b.bin`, `244,140` steps) on a **Google Colab A100** to map the full scaling curve out to the point of diminishing returns, while preserving permanent `1B / 2B / 3B / 4B` milestone checkpoints and tracking zero-shot generalization on our curated Philosophy & Morality benchmark (`val_philosophy_ethics.bin`).

**Hyperparameter Scaling (Opus Audit + Constant-Integral Weight Decay):**
- `lr = 0.0033`, `adam_mult = 0.5` (Muon `3.3e-3`, AdamW `1.65e-3`, following `(tokens / 500M)^−0.3` horizon scaling)
- `lr_schedule = "wsd"`, `decay_ratio = 1.0`, `min_lr_ratio = 0.0`, `warmup_steps = 200` (Straight-to-Zero linear)
- `weight_decay = 0.035` (holds cumulative decay $\int \text{lr}\cdot\text{wd}\,dt = 14.1$, matching Step 7B `9.2` and Step 8 `15.3`, avoiding the `40.3` over-decay floor Opus warned about if `wd = 0.1` were kept at `244k` steps)
- `batch = 32`, `micro = 32` (exact batch match to Steps 7A/7B/8; no batch-size LR confound)

**Core Question:** Where does this `16.480M` Organos architecture hit diminishing returns between `1.0B` (`61 tok/param`, `3.0990` nats) and `4.0B` (`243 tok/param`), and do Limbic homeostasis, `Δno_theme`, weight norms, and logit headroom remain stable across `244,140` steps?

---

## 2. Exact Run Specification

- **Config:** `configs/step9_loop_hybrid_l0_local_global_qkgain_4b.json`
- **Notebook:** `notebooks/organos_step9_4b_colab.ipynb` (runs `check_triton_parity.py` on A100 first, streams/caches `train_4b.bin` to local NVMe, writes atomic resume `ckpt.pt` + milestones straight to Google Drive).
- **Data:** `train_4b.bin` (`4,395,877,381` uint16 tokens, shards `000–004`, verified `0.0125%` 64-gram boilerplate overlap vs. `val.bin`), `sample_mode = "epoch"`, `seed = 0`.
- **Eval & Checkpoints:** `eval_every = 12207` (`20 × ~200M` checkpoints on full `2,097,152`-token `val.bin`, exact `3.865417` B/tok), `ckpt_every = 6103` (atomic resume every `100M` tokens), `milestone_every = 61035` (permanent `1B / 2B / 3B / 4B` snapshots), `log_every = 200`. Post-run cell evaluates zero-shot `val_philosophy_ethics.bin` across milestones.
- **Hardware & Estimated Runtime:** Colab A100 (`~140k–200k tok/s` estimated, `244,140` steps) → **`~5.5–8.0 hours`**, **`~8.0 GiB`** peak VRAM, seamless auto-resume across Colab disconnects.

---

## 3. Registered Health Bars & Verdict Tiers

**Health Bars (ALL required for clean 4B scaling):**
1. `live_node_share >= 0.90`
2. `fire_rate ∈ [0.04, 0.14]`
3. `theme_ablation_delta (Δno_theme) >= +0.50` nats
4. `nonfinite_grad_skips == 0`
5. **Diagnostic Monitors (flag if tripped):**
   - Pre-softcap logit saturation `share(|raw| > 15) > 3.0%`
   - Limbic lateral monitor: `lateral_share > 12%` or `theta_max > 25`
   - Loop anchor monitor: `loop_gate_bias_mean < 0.0`

**Verdict Tiers (exact full-val nats vs. Step 8 1.0B `3.09901`):**
- **`SCALE_4B_STRONG`:** `final_val_loss <= 3.030` nats (`<= 1.131` exact BPB, `>= −0.069` below Step 8 1.0B and `>= −0.134` below Step 7B 500M) AND passes all 4 health bars → 16.5M Arm B extracts huge extra capability all the way to `243 tok/param`!
- **`SCALE_4B_PASS`:** `3.030 < final_val_loss <= 3.060` nats (`1.131–1.142` exact BPB, `−0.039` to `−0.069` below Step 8) AND passes all 4 health bars → solid 4B gain with expected late diminishing returns; next big lever is scaling model width/depth + philosophy/ethics mid-training.
- **`SCALE_4B_CEILING`:** `final_val_loss > 3.060` nats OR any health bar fails → 16.5M parameter capacity ceiling reached near `1B–2B` tokens; scale model parameters (`d_model=512` / `~40–60M`) next.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Final val loss (`val.bin`):** **`3.020` nats** (`80%` interval **`2.990 – 3.055`**, `~1.127` exact BPB, `−0.079` below Step 8's `3.0990`, `−0.144` below Step 7B's `3.1640`) → **`SCALE_4B_STRONG`**.
- **Zero-shot `val_philosophy_ethics.bin`:** **`~3.465` nats** (`~1.340` exact BPB, `−0.093` below Step 8's `3.5582`).
- **Diagnostics:** `live = 1.00`, `fire_rate ≈ 0.080`, `proto_abs_cos ≈ 0.055–0.065`, `Δno_theme ≈ +1.80 – +2.40`, `||head||₂ ≈ 420–540`, `||embed||₂ ≈ 680–850`, `share(|raw| > 15) ≈ 1.8–2.6%`, `loop_gate_bias_mean ≈ +0.50 – +0.95`, `theta_max ≈ 5–12`, `w_lat_max ≈ 3.5–6.0`, `0` skips.
