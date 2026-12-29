# Pre-Registration: Organos Step 7-Diag (25-Minute `ckpt_pre_decay.pt` Decay-to-Zero Isolation Probe)

**Date:** 2026-11-26
**Status:** Committed **strictly before launching** on LXC 110.
**Parent Run:** Step 7 (`step7_loop_hybrid_l0_local_global_qkgain_500m`, `SCALE_500M_STALL` at `3.34237` nats vs. 200M Cosine Arm B `3.33204`).

---

## 1. Surgical Single-Variable Question

Step 7 stalled at `3.34237` nats after holding `lr = 0.008` flat for 450M tokens (`3.7138` pre-decay) and cooling down over 50M tokens (`3,052` steps) to `min_lr_ratio = 0.1` (`lr = 0.0008`). Two distinct mechanisms were confounded:
1. **Truncated Cooldown Floor (`min_lr_ratio = 0.1`):** Loss fell `−0.3714` nats in the final 50M tokens and was still plunging at `lr = 0.0008`.
2. **Overheated `lr = 0.008` WSD Plateau + `wd = 0.0` `embed`/`head` Blowup:** `||embed||_2` hit `2,203`, `||head||_2` hit `900`, pre-softcap logit saturation (`|raw| > 15`) hit `4.52%`, and `loop_gate_bias` turned negative (`−0.206`).

**Step 7-Diag** loads Step 7's preserved `450M` pre-decay checkpoint (`ckpt_pre_decay.pt`, step `27,465`, including full optimizer states) and replays the **exact same final 50M tokens** (`3,052` steps, `epoch_window_offset = 878,880`, bit-for-bit identical windows) changing **one single knob**: `min_lr_ratio: 0.1 → 0.0` (linear cooldown `0.008 → 0.0`, evaluated every `305` steps = ~5M tokens).

- **Runtime:** ~25 minutes on LXC 110 RX 9060 XT (`3,052` steps + 10 full-val evals).

---

## 2. Decision Rules (Informs Fixed Step 7B 500M Schedule)

- **`COOLDOWN_FLOOR_DOMINANT` (`final_val_loss <= 3.240` nats, `>= −0.102` below Step 7 `3.3424`):**
  The 450M trunk actually learned strong representations and stopping cooldown at `0.1 × lr` was the primary bottleneck. For Step 7B / A100 scaling, keep WSD with `min_lr_ratio = 0.0`, longer cooldown (`15–20%`), AND add `head`/`embed` weight decay (`0.1`) to prevent Opus #7 logit saturation from worsening at 1B–2B.
- **`MIXED_CAUSE` (`3.240 < final_val_loss <= 3.305` nats, `−0.037` to `−0.102` below Step 7):**
  Decaying to `0.0` recovers meaningful loss, **and** the hot `0.008` WSD plateau + `wd=0` norm blowup clearly capped the trunk's ceiling. For Step 7B, lower the LR (`0.004–0.005` WSD or `0.006` Cosine) + add `head`/`embed` weight decay (`0.1`) + gentler `adam_mult = 0.5` + decay to `0.0`.
- **`PLATEAU_COOKED` (`final_val_loss > 3.305` nats):**
  Even decaying all the way to `lr = 0.0` cannot rescue the `lr = 0.008` 450M plateau trunk. For Step 7B, fix the trunk recipe directly (lower LR + `head`/`embed` `wd = 0.1` + `adam_mult = 0.5`, testing clean 500M Cosine or gentler WSD).

---

## 3. Blind Prediction (Committed Strictly Before Launch)

- **Point guess:** **`3.265` nats** (`1.2186` exact BPB, range **`3.235 – 3.295` nats**, `−0.077` nats below Step 7 and `−0.067` below 200M Arm B `3.3320`) → **`MIXED_CAUSE`**!
  - Expect steady drop across 455M→490M (`3.65 → 3.36`), passing Step 7's `3.342` right around 492M–495M (`lr ≈ 0.0010`), then dropping another `~0.06–0.08` nats as `lr → 0.0` over the final 5M tokens — proving BOTH that `min_lr_ratio = 0.0` is essential for WSD AND that a cooler trunk + `head`/`embed` weight decay is still needed to break `< 3.18` nats (`< 1.19` BPB).
- **Pre-softcap logit saturation (`|raw| > 15`):** stays elevated (`~4.0–5.0%`) because `||head||_2` starts at `900.4` with `wd = 0.0`, confirming why adding `wd = 0.1` on `head`/`embed` is still required for Step 7B & A100.
