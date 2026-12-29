# Pre-Registration: Organos Step 7B (Arm B 500M-Token "Straight-to-Zero" Linear Scale-Up — Opus-Audited Recipe)

**Date:** 2026-11-26
**Status:** Committed **strictly before launching** on LXC 110.
**Peer Review:** Audited & specified by **Claude Opus** (`claude --model opus --effort high`, verdict `MODIFY_FIX`, verbatim log in `notes/step7b_fix_audit_opus_2026-11-26.md`).

---

## 1. Context & Research Question

Step 7 (`step7_loop_hybrid_l0_local_global_qkgain_500m`) stalled at `3.34237` nats (`+0.01033` behind 200M Cosine Arm B `3.33204`), and Step 7-Diag (`3.31886` nats) proved that a short 10% cooldown from a flat `lr = 0.008` plateau could not fully settle the model. Opus's independent audit traced the stall to **two core schedule causes**:
1. **Muon LR (`0.008`) held flat was too hot** for a 500M horizon (`optim.py:257` uses `match_rms_adamw`, so all 16.5M Muon matrices ran at an AdamW-equivalent `8e-3`), compounded by `adam_mult = 1.0` (`8e-3` on `head`/`embed`/`loop_gate_bias`).
2. **10% linear cooldown was far too short** — loss fell linearly in LR (`−0.395` nats) and was still dropping `−0.029` nats in the final 5M tokens.

**Step 7B** keeps the exact Arm B model (`L L | G G × 3 | G G`, `W=128`, `qk_gain ∈ (0.5, 3.0)`, `16.480M` non-emb params), the exact same `count_corpus.bin` (`881M` tokens, `sample_mode="epoch"`), and `seed=0` (100% identical 500M-token window order as Step 7!) and switches to **Opus's Straight-to-Zero linear decay recipe** (Bergsma et al. 2025 + Bjorck et al. 2024 LR horizon scaling `0.008 × (500/200)^−0.3 ≈ 0.006`):
- `lr = 0.006`, `adam_mult = 0.5` (Muon `6e-3`, AdamW `3e-3`)
- `lr_schedule = "wsd"`, `decay_ratio = 1.0`, `min_lr_ratio = 0.0`, `warmup_steps = 200` (linear warmup 0→200, straight linear decay to `0.0` over steps 200→30,517)
- `weight_decay = 0.1` (no `head` or `embed` weight decay — rejected/deferred per Opus audit)
- Also fixed the latent `init_from` optimizer-hyperparam override bug caught by Opus in `src/organos/train.py` (+ unit test; 87/87 local tests pass).

**Core Question:** Does this clean Straight-to-Zero schedule unlock genuine 500M scaling cleanly below **`3.300` nats** (`< 1.232` exact BPB), while keeping weight norms, logit saturation, loop gate bias, and Limbic internals healthy?

---

## 2. Exact Run Specification

- **Config:** `configs/step7b_loop_hybrid_l0_local_global_qkgain_500m.json`
- **Data:** `/mnt/organos/data/count_corpus.bin` (`500M / 881M = 56.7%` of 1 epoch, zero repeats, bit-identical sequence order to Step 7).
- **Eval & Checkpoints:** `eval_every = 3051` (10 ~50M checkpoints on full `2,097,152`-token `val.bin`, exact `3.865417` B/tok), `ckpt_every = 2000`, `log_every = 50`, `seed = 0`.
- **Hardware & Runtime:** LXC 110 RX 9060 XT (`~38.4k tok/s`) → **`~3.67 hours`**, **`~8.0 GiB`** peak VRAM.
- *(Note on 1B–4B follow-ups: per Opus audit, 1B–4B runs will start fresh on `train_4b.bin` with peak `lr` scaled by `(tokens/500M)^−0.3`: `0.005` @ 1B, `0.004` @ 2B, `0.0033` @ 4B.)*

---

## 3. Registered Health Bars & Verdict Tiers

**Health Bars (ALL required to promote recipe to 1B–4B scaling):**
1. `live_node_share >= 0.90`
2. `fire_rate ∈ [0.04, 0.14]`
3. `theme_ablation_delta (Δno_theme) >= +0.50` nats
4. `nonfinite_grad_skips == 0`
5. **Diagnostic Monitors (flag if tripped, per Opus audit):**
   - Pre-softcap logit saturation `share(|raw| > 15) > 3.0%` (flag → try lower head LR or `1e-4` z-loss next)
   - Limbic lateral monitor: `lateral_share > 12%` or `theta_max > 25`
   - Loop anchor monitor: `loop_gate_bias_mean < 0.0`

**Verdict Tiers (exact full-val nats vs. 200M Arm B `3.3320`, Step 7 `3.3424`, Step 7-Diag `3.3189`):**
- **`SCALE_500M_STRONG`:** `final_val_loss <= 3.275` nats (`<= 1.222` exact BPB, `>= −0.057` below 200M Arm B) AND passes all 4 health bars → recipe validated for 1B–4B on `train_4b.bin` & Colab A100!
- **`SCALE_500M_PASS`:** `3.275 < final_val_loss <= 3.300` nats (`1.222–1.232` exact BPB, `−0.032` to `−0.057` below 200M Arm B) AND passes all 4 health bars → clear 500M scaling confirmed; check whether `weight_decay` (`0.03` vs `0.1`) or `loop_flat` control is next.
- **`SCALE_500M_FAIL`:** `final_val_loss > 3.300` nats OR any health bar fails → investigate capacity/WD ceiling before 1B–4B.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Claude Opus blind prediction (`notes/step7b_fix_audit_opus_2026-11-26.md`):**
  - **Final val loss:** **`3.272` nats** (`80%` interval **`3.250 – 3.295`**, `~1.221` exact BPB)
  - **Diagnostics:** `||head||_2 ∈ [520, 650]`, `|raw| > 15` at `1.8–2.8%`, `loop_gate_bias_mean > +0.3`, `w_lat_max ∈ [3.0, 4.5]`, `0` skips.
- **Our blind prediction:**
  - **Final val loss:** **`3.260` nats** (range **`3.235 – 3.285`**, `~1.217` exact BPB, `−0.072` below 200M Arm B and `−0.082` below Step 7) → **`SCALE_500M_STRONG`**.
  - **Mid-run behavior:** Smooth, steady monotonic drop across all 10 checkpoints (no flat plateau stall!), crossing below 200M Arm B's `3.332` around `400M–425M` tokens and gliding cleanly down through `500M`.
  - **Diagnostics:** `live = 1.00`, `fire_rate ≈ 0.080`, `proto_abs_cos ≈ 0.055`, `Δno_theme ≈ +1.00 – +1.40`, `||head||_2 ≈ 530–620`, `share(|raw| > 15) ≈ 2.0–2.6%`, `loop_gate_bias_mean ≈ +0.50 – +0.80`, `0` skips.
