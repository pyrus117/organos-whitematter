# Pre-Registration: Organos Step 8B (1.0B Weight-Decay Safety Check: `wd = 0.035` vs. Step 8 `wd = 0.10`)

**Date:** 2026-11-26
**Status:** Committed **strictly before launching** on LXC 110 (scheduled ~11:00 PM NZDT overnight run).
**Basis:** Directly tests Claude Opus's pre-4B weight-decay check (`notes/step7b_fix_audit_opus_2026-11-26.md` §4: *"At 4B, `lr·wd` makes the weight-decay timescale only about 1% of the run. Test `weight_decay` 0.03 vs 0.1 at 1B before committing."*).

---

## 1. Context & Research Question

Step 8 (`step8_loop_hybrid_l0_local_global_qkgain_1b`, `wd = 0.10`) hit **`3.09901` nats (`1.1566` exact BPB)** with cumulative weight decay $\int \text{lr}\cdot\text{wd}\,dt = 15.26$ (`||b2.qkv||` already shrank from Step 7B's `54.03` down to `43.62`). At 4.0B (`244,140` steps, `lr = 0.0033 → 0.0`), leaving `wd = 0.10` would push cumulative decay to **`40.3`**, whereas scaling to **`wd = 0.035`** holds cumulative decay at **`14.1`** (matching Step 7B `9.2` and Step 8 `15.3`).

**Step 8B** changes **strictly one knob** vs. Step 8 — `weight_decay: 0.10 → 0.035` — keeping the exact same `train_4b.bin` file, `seed = 0` (bit-identical 1.0B window order!), `lr = 0.005 → 0.0`, `adam_mult = 0.5`, and Arm B model. Because `1.0B` at `lr = 0.005`, `wd = 0.035` has *higher* peak LR and *lower* total shrinkage (`5.3`) than `4.0B` (`lr = 0.0033`, total shrinkage `14.1`), it is a **stricter stability stress test** than 4B itself.

**Core Question:** Does `wd = 0.035` stay completely stable across `61,035` steps (norms, pre-softcap logit saturation, Limbic `w_lat` & `theta`, loop gate bias) while matching or beating Step 8's `3.09901` nats — green-lighting `wd = 0.035` for Step 9 (`4.0B` on Colab A100)?

---

## 2. Exact Run Specification

- **Config:** `configs/step8b_loop_hybrid_l0_local_global_qkgain_1b_wd035.json`
- **Data:** `/mnt/organos/data/train_4b.bin` (`1.0B` tokens, bit-identical sequence order to Step 8), `seed = 0`.
- **Hardware & Runtime:** LXC 110 RX 9060 XT (`~38.2k tok/s`, `61,035` steps) → **`~7.34 hours`**, **`~8.0 GiB`** peak VRAM.

---

## 3. Registered Health Bars & Verdict Tiers (vs. Step 8 `3.09901`)

**Health Bars & Stability Monitors (ALL required to green-light `wd = 0.035` for Step 9 4B):**
1. `live_node_share >= 0.90`, `fire_rate ∈ [0.04, 0.14]`, `Δno_theme >= +0.50`, `nonfinite_grad_skips == 0`
2. Pre-softcap logit saturation `share(|raw| > 15) <= 3.0%`
3. Limbic lateral monitor: `lateral_share <= 12%` and `theta_max <= 25`
4. Loop anchor monitor: `loop_gate_bias_mean >= 0.0`

**Verdict Tiers:**
- **`WD035_WIN`:** `final_val_loss <= 3.093` nats (`>= −0.006` better than Step 8) AND passes all bars/monitors → `wd = 0.035` beats `0.10` even at 1B; decisively locked in for Step 9 (`4.0B`).
- **`WD035_SAFE_FOR_4B`:** `3.093 < final_val_loss <= 3.108` nats (within `±0.009` of Step 8) AND passes all bars/monitors → confirms `wd = 0.035` is completely safe even at hotter 1B LR; green light for Step 9 (`4.0B`) with `wd = 0.035`.
- **`WD035_UNSTABLE_OR_HURT`:** `final_val_loss > 3.108` nats OR any health bar / monitor trips → raise Step 9 (`4.0B`) `WEIGHT_DECAY_OVERRIDE` to `0.06`–`0.10` before running Colab.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Final val loss (`val.bin`):** **`3.094` nats** (`80%` interval **`3.082 – 3.106`**, `~1.155` exact BPB) → **`WD035_SAFE_FOR_4B`** / borderline **`WD035_WIN`**.
- **Zero-shot `val_philosophy_ethics.bin`:** **`~3.550` nats** (matching or slightly improving Step 8's `3.5582`).
- **Diagnostics:** Larger but healthy Muon norms (`||b2.qkv|| ≈ 55–68` vs. Step 8's `43.6`), `||head||₂ ≈ 365–395`, `||embed||₂ ≈ 590–640`, `share(|raw| > 15) ≈ 1.6–2.2%`, `theta_max ≈ 6–12`, `w_lat_max ≈ 3.8–5.8`, `Δno_theme ≈ +1.85 – +2.25`, `loop_gate_bias_mean ≈ +0.55 – +0.90`, `0` skips.
