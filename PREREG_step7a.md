# Pre-Registration: Organos Step 7A (Bounded Per-Head QK Gain & Local-Prelude → Global-Core Attention Shootout, 200M Tokens)

**Date:** 2026-11-25
**Status:** Committed **strictly before launching** any Step 7A full training run on LXC 110.
**Peer Review:** Pre-scale architecture audit & pre-launch code review **SIGNED** by **Claude Opus** (`claude --model opus --effort high`, full read-only audit; verbatim logs in `notes/prescale_peer_audit_opus_2026-11-25.md` and `notes/step7a_code_review_opus_2026-11-25.md`).

---

## 1. Research Questions

Before scaling our `#1` overall BPE champion (`step6_loop_hybrid_muon_l0_200m`, `3.34572` nats at 200M tokens, `2 Prelude → 2 Looped Core × 3 → 2 Coda` + Mode B Hybrid L0) to 500M–2B+ tokens on LXC 110 and Colab A100, Claude Opus identified a hidden attention-sharpness ceiling (`model.py:59-61`): parameter-free QK-norm (`||q||₂ = ||k||₂ = √64 = 8`) with SDPA's `1/8` scale caps every attention logit to `±8.0`, limiting peak copying/retrieval focus to **~78% at `ctx=512`** and **~47% at `ctx=2048`**.

**Step 7A** tests two clean single-variable architectural upgrades on the RX 9060 XT at matched 200M-token BPE scale (`sample_mode="random"`, `cosine` LR, `seed=0`, identical data stream to Step 6 so comparisons are **100% single-variable apples-to-apples in nats**):

1. **Arm A (`step7a_loop_hybrid_l0_qkgain_200m`) — Opus #1:** Does adding a smoothly bounded per-head learnable QK gain (`gain ∈ (0.5, 3.0)`, exact `1.0` at init, fp32 multiply before casting to bf16, `+36` params total) beat Step 6 `#1` (`3.34572` nats) **without** eroding Limbic reliance (`Δno_theme`) or stability?
2. **Arm B (`step7a_loop_hybrid_l0_local_global_qkgain_200m`) — Nate's Local→Global Variation:** Restricting the **2 Prelude layers** to strictly causal local sliding-window attention (`W = 128`, `full_attn_from = 2`, effective pass schedule `L L | G G | G G | G G | G G`, exact same `+36` QK gains & `16,479,850` non-emb params as Arm A):
   - Does `Arm B − Arm A` hold parity (or beat Arm A) while giving us local-window memory savings for future `ctx=1024–2048` A100 scaling?
   - Does forcing the Prelude to stay local increase the early Cortex's reliance on the document-level Limbic theme stream (`Δno_theme` rising above Arm A's)?

---

## 2. Exact Arms & Hardware Verification

All pre-scale plumbing fixes (host-sync removal via `compute_aux`, branchless GPU `in_mean` centering, exact full-val `bytes_per_token()`, `Muon2D` Colab fallback, `EpochWindowSampler`, WSD schedule + `init_from` cooldown branching, alignment-free 64-gram `check_corpus_disjoint.py`) are implemented and verified (**85/85 unit tests pass**). Both Step 7A arms intentionally keep `sample_mode="random"` and `lr_schedule="cosine"` to stay single-variable vs. Step 6 `#1` (`3.34572` nats). All comparisons use **validation nats** (not old 200k-sample BPB vs. new exact `3.865417` B/tok BPB).

| Arm | Config | Effective Layer Schedule | Non-Emb Params | 30-Step RX 9060 XT Speed | 30-Step VRAM | Est. Wall |
|---|---|---|---:|---:|---:|---:|
| *Ref: Step 6 `#1`* | `configs/step6_loop_hybrid_muon_l0_200m.json` | `G G \| G G × 3 \| G G` (fixed QK=1.0) | 16,479,814 | 39.66k tok/s | 7,686 MiB | 1.46h (`3.34572` nats) |
| **Arm A** | `configs/step7a_loop_hybrid_l0_qkgain_200m.json` | `G G \| G G × 3 \| G G` (`qk_gain ∈ (0.5, 3.0)`) | **16,479,850** (+36) | **39.49k tok/s** | 7,805 MiB | ~1.45h |
| **Arm B** | `configs/step7a_loop_hybrid_l0_local_global_qkgain_200m.json` | `L L \| G G × 3 \| G G` (`W=128` prelude, `qk_gain ∈ (0.5, 3.0)`) | **16,479,850** (+36) | **38.17k tok/s** | 7,905 MiB | ~1.50h |

*(Total estimated wall time: ~2.95 hours on LXC 110. `seed=0`, 200M tokens = `12,207` steps × `batch 32` × `ctx 512`, `eval_every = 1525` for 8 checkpoints + final on full 2.1M-token `val.bin`.)*

---

## 3. Registered Decision Rules

**Health Bars (required for any arm to advance to 500M–2B+ scaling):**
- `live_node_share >= 0.90`
- `fire_rate ∈ [0.04, 0.14]`
- `theme_ablation_delta (Δno_theme) >= +0.50` nats (verifies sharp attention did **not** crowd out the Limbic theme layer, vs. Step 6's `+1.638`)
- `nonfinite_grad_skips == 0`
- **Upper-bound saturation check (diagnostic, not fail):** Flag if any head ends with `qk_gain > 2.90` (indicates the `3.0` cap is binding).

**Single-Seed Noise Floor (per Opus review):** Gaps `< 0.006` nats on a single seed are treated as a **tie** unless supported by consistent checkpoint dominance (`>= 6/8` checkpoints).

**Verdict Tiers (in val nats vs. Step 6 `#1` `3.3457`):**
- **`QKGAIN_WIN`:** Arm A `val_loss <= 3.3397` (`−0.0060` nats vs. Step 6) AND ahead at `>= 6/8` checkpoints AND passes all health bars → adopt `qk_gain_max=3.0` as the new default for 500M–2B scaling!
- **`QKGAIN_TIE`:** `|Arm A − 3.3457| < 0.0060` nats → marginal/noise at `ctx=512`; keep optional (likely still helpful at `ctx=1024–2048` on A100).
- **`QKGAIN_HURT`:** Arm A `val_loss >= 3.3517` OR `Δno_theme < +0.50` → revert QK gain cleanly!
- **`LOCAL_PRELUDE_WIN`:** Arm B `val_loss <= Arm A + 0.0030` AND passes all health bars (with `Δno_theme >= Arm A` confirming preserved/stronger Limbic reliance) → carry local-Prelude→global-Core into longer-context A100 scaling!
- **`LOCAL_PRELUDE_HURT`:** Arm B `val_loss > Arm A + 0.0060` → keep all-global attention at `ctx=512`.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

- **Claude Opus blind prediction (`notes/step7a_code_review_opus_2026-11-25.md`):**
  - **Arm A (`qkgain`):** **`3.339` nats** (range `3.333 – 3.345`, `−0.007` vs. Step 6), `qk_gain` mean `1.3–1.6` (core/coda `2.0–2.5`, prelude `0.8–1.1`), `Δno_theme ≈ +1.6` (`1.45–1.80`).
  - **Arm B (`L L | G G × 3 | G G` + `qkgain`):** **`3.341` nats** (range `3.335 – 3.348`, ≈ Arm A `+0.002`), **`Δno_theme` rising to `+1.75 – 2.0`**.
- **Our blind prediction:**
  - **Arm A (`qkgain`):** **`3.336 – 3.344` nats** (point guess **`3.340`**, `−0.0057` vs. Step 6 — right on the border of `QKGAIN_WIN`, ahead at 7–8/8 checkpoints once induction heads mature around 75M→200M; `Δno_theme ≈ +1.55`).
  - **Arm B (`local_global_qkgain`):** **`3.337 – 3.346` nats** (point guess **`3.341`**, `~+0.001` vs. Arm A → **`LOCAL_PRELUDE_WIN`**, with `Δno_theme ≈ +1.75–1.95` confirming that keeping the 2 Prelude blocks local makes the early Cortex lean even more on the Limbic theme stream).
  - Neither arm hits the `3.0` ceiling (`qk_gain_max` ends around `~2.1–2.6`), `0` non-finite skips, both finish in ~1.45–1.50h each.
