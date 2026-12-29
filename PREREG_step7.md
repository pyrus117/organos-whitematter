# Pre-Registration: Organos Step 7 (Arm B Champion 500M-Token Scale-Up on 881M `count_corpus.bin`)

**Date:** 2026-11-25
**Status:** Committed **strictly before launching** the Step 7 training run on LXC 110.
**Architecture Promoted:** Step 7A Arm B (`L L | G G × 3 | G G`, `local_attn_window=128`, `full_attn_from=2`, bounded per-head `qk_gain ∈ (0.5, 3.0)`, Mode B Hybrid L0 `MicroNetBank`, `16,479,850` non-emb params), our all-time `#1` 200M champion (`3.33204` nats / `1.2436` exact BPB, `−0.01367` vs. Step 6 `#1` and `−0.01044` vs. all-global Arm A at 9/9 checkpoints).

---

## 1. Research Questions

1. **500M-Token Scaling Behavior (Zero Token Repeats):** Does Arm B continue scaling cleanly to **500M unique tokens** (`30.3` tokens per non-embedding parameter — 2.5× total tokens and ~4× unique tokens vs. Step 7A's with-replacement 200M run) on the full `881,048,239`-token FineWeb-Edu shard 000 (`count_corpus.bin`, `sample_mode="epoch"`), breaking below **`1.20` exact BPB** (`~3.215` nats)?
2. **Long-Horizon Limbic & Attention Health:** Over `30,517` optimizer steps (2.5× longer than any prior Organos BPE run), do the Limbic homeostasis loop (`live`, `fire_rate`, `proto_abs_cos`, `Δno_theme`), the 3-pass looped core (`loop_gain`), and the per-head QK gains (`qk_gain ∈ (0.5, 3.0)`) stay stable without collapse, saturation, or non-finite skips?
3. **Opus Audit #7 Hazard Monitor (`||head.weight||_2` & Pre-Softcap Logits):** With untied `head.weight` trained by AdamW (`lr=0.008`, `wd=0.0`) under softcap `15.0`, does `||head.weight||_2` stay controlled across `30.5k` steps, and what fraction of pre-softcap logits exceed `±15` at 500M tokens?
4. **Reusable WSD Stable Trunk:** Using Warmup-Stable-Decay (`lr_schedule="wsd"`, `decay_ratio=0.10`) and saving `ckpt_pre_decay.pt` at step `27,465` (`450.0M` tokens), do we cleanly capture a reusable 450M stable trunk ready for zero-waste continuation to **881M (full shard 000)** or **2B+ tokens on Colab A100**?

---

## 2. Exact Run Specification & Pre-Launch Corpus Verification

- **Config:** `configs/step7_loop_hybrid_l0_local_global_qkgain_500m.json`
- **Model:** Exact Step 7A Arm B (`d_model=384, n_layer=6, n_head=6, loop_passes=3, loop_prelude=2, loop_coda=2, loop_anchor="gated", local_attn_window=128, full_attn_from=2, qk_gain_max=3.0, qk_gain_global_only=false, limbic_mode="mode_b", limbic_layer=0, limbic_nodes=64, limbic_micro_hidden=64`, **`16,479,850`** non-emb / `19,625,578` total params).
- **Training Data:** `/mnt/organos/data/count_corpus.bin` (`881,048,239` uint16 tokens, exact same FineWeb-Edu shard `000_00000.parquet` and `tokenizer_sha256: 6c93afdcbcb776d890f8460607cc0739f7206b7d4b7e048e4d638ed5eec1cc46` as `train.bin` / `val.bin`; verified via SHA-256 + `scripts/check_corpus_disjoint.py` before launch).
- **Sampling:** `sample_mode="epoch"` (`500M / 881M = 56.7%` of a single shuffled non-overlapping epoch → **0 duplicate tokens**).
- **Schedule:** `lr_schedule="wsd"`, `lr=0.008`, `min_lr_ratio=0.1`, `warmup_steps=200`, `decay_ratio=0.10` (`30,517` total steps = `499,990,528` tokens; stable trunk steps `0..27,464` = `450.0M` tokens → saves `ckpt_pre_decay.pt` at step `27,465` → linear cooldown `0.008 → 0.0008` over final `3,052` steps = `50.0M` tokens).
  - *Note on WSD mid-run curves:* Because LR remains flat at `0.008` through 450M tokens, intermediate checkpoints (e.g. 200M) naturally sit `~0.08–0.14` nats above a 200M cosine-annealed run until the 450M→500M cooldown drop!
- **Eval & Checkpoints:** `eval_every=3051` (~50M-token cadence on full `2,097,152`-token `val.bin`, exact `3.865417` B/tok, landing at step `27,459` right before cooldown + step `30,510` / final `30,517`), `ckpt_every=2000`, `log_every=50`, `seed=0`.
- **Hardware & Runtime Estimate:** LXC 110 RX 9060 XT (`38.3k tok/s` measured in Step 7A Arm B) → **`~3.7 hours`** wall time, **`~8.0 GiB`** peak VRAM (leaving ~8 GiB free for Frigate).
- **Attribution Follow-Up Note:** Per Claude Opus's pre-scale audit, if Step 7 clears all health & scaling bars, the matched equal-compute `loop_flat` (`L L | G G × 3 | G G + qk_gain`, 500M+ tokens) control is queued as Step 7B before committing Colab A100 credits to 1B–2B scaling.

---

## 3. Registered Health Bars & Verdict Tiers

**Health Bars (must ALL pass for clean 1B–2B Colab A100 promotion):**
1. `live_node_share >= 0.90` (all 64 Limbic specialists stay alive through 500M tokens)
2. `fire_rate ∈ [0.04, 0.14]` (no firing runaway or silencing)
3. `theme_ablation_delta (Δno_theme) >= +0.50` nats (Cortex maintains strong reliance on the Limbic theme stream at 500M)
4. `nonfinite_grad_skips == 0` (full numerical stability across `30.5k` steps)
5. **Diagnostics (flag for A100 tuning, not hard fail):**
   - Flag if `qk_gain_max > 2.95` (upper cap `3.0` binding at 500M → consider raising to `4.0` for A100 `ctx=1024–2048`).
   - Flag if `||head.weight||_2 > 1,200` OR pre-softcap logit share `|raw| > 15` exceeds `1.0%` (Opus audit #7 → consider adding `wd=0.1` on `head.weight` for 1B–2B runs).

**Verdict Tiers (in exact full-val nats / `3.865417` B/tok BPB vs. 200M Arm B `3.3320` nats / `1.2436` BPB):**
- **`SCALE_500M_STRONG`:** `final_val_loss <= 3.215` nats (`<= 1.200` exact BPB, `>= −0.117` nat scaling gain over 200M Arm B) AND passes all 4 health bars → architecture validated for 1B–2B scaling!
- **`SCALE_500M_PASS`:** `3.215 < final_val_loss <= 3.260` nats (`1.200–1.217` exact BPB, `−0.072` to `−0.117` nat gain) AND passes all 4 health bars → healthy scaling, investigate whether WSD cooldown length or `head` norm is limiting further gain.
- **`SCALE_500M_STALL`:** `final_val_loss > 3.260` nats OR any health bar fails → diagnose saturation / instability before A100 scaling.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Final 500M Val Loss (cooled-down):** **`3.145 – 3.215` nats** (point guess **`3.180` nats = `1.1869` exact BPB**, `−0.152` nats below 200M Arm B `3.3320`).
- **WSD Trajectory:**
  - 200M (Eval 4, stable `lr=0.008`): `~3.45 – 3.51` nats (higher than cooled-down Step 7A `3.332`, normal for WSD plateau).
  - 450M (Eval 9, end of stable trunk, `lr=0.008`): `~3.27 – 3.33` nats (already matching or beating 200M cooled-down Arm B before decay!).
  - 450M → 500M cooldown drop: **`−0.10` to `−0.14` nats** sharp plunge to `~3.18` nats.
- **Health & Internals:**
  - `live = 1.00`, `fire_rate ≈ 0.080`, `proto_abs_cos ≈ 0.052 – 0.065`, `Δno_theme ≈ +0.85 – +1.30` nats, `0` skips.
  - `qk_gain_max` settles at `~2.86 – 2.96` (may brush `2.95` on 1–2 Core heads, no instability).
  - `||head.weight||_2` rises from `488.8` (200M) to **`~680 – 850`** at 500M, with `< 0.5%` pre-softcap logit saturation (`|raw| > 15`).
- **Runtime & Memory:** `~3.70h` (`~38.3k tok/s`), `~8.0–8.1 GiB` peak VRAM.
