# Organos Step 10 — Stage 3A Judge Calibration Result (Pre-Registered Holdout Gate: FAIL)

**Date:** 2026-11-28  
**Branch / Worktree:** `posttrain` (`/home/nate/Projects/organos-posttrain`)  
**Policy Evaluated:** `step10_stage2_grpo_300/ckpt.pt` (`16.48M` non-emb / `19.63M` total params, `ctx = 512`), sampled at `τ = 0.7`, `max_new = 160`, zero repetition penalty (`local_stage3/stage3a_80_pairs.jsonl`, gitignored).  
**Human Rater:** Nate (`80/80` blind A/B ratings via `scripts/blind_ab_rater.py`, deterministic swap seed `42`, strictly local in `local_stage3/stage3a_nate_ratings.jsonl`).  
**Pre-Registered Bar (Claude Opus xhigh Audit Q4 #2):** Locked 50-pair `holdout` agreement `>= 75%` of human non-ties **AND** Wilson 95% lower bound `>= 60%` (requires `>= 29/37` on this holdout).

---

## 1. Human Baseline Audit (`N = 80`)

| Split | Rated | Non-ties | Ties | Display A / B | Spearman(human, length) |
|---|---:|---:|---:|---:|---:|
| `tune` | `30` | `23` (`76.7%`) | `7` (`23.3%`) | `12 / 11` (`52.2%` A) | `+0.2401` |
| `holdout` | `50` | `37` (`74.0%`) | `13` (`26.0%`) | `14 / 23` (`37.8%` A) | `+0.0696` |
| **All** | **`80`** | **`60` (`75.0%`)** | **`20` (`25.0%`)** | `26 / 34` (`43.3%` A) | `+0.1311` |

- `40.0%` (`64/160`) of raw candidate responses hit the `max_new = 160` cap mid-sentence without terminal punctuation; `36.3%` (`58/160`) tripped the 4-gram repetition detector (`30` one-looping pairs, `14` both-looping pairs).
- Qualitative rater summary: virtually no `16.48M` responses crossed a genuinely "good" threshold; non-tie choices favored whichever response was better structured or at least touched on answering the prompt, while ties reflected both candidates being equally bad.

---

## 2. Rubric Iteration Strictly on `tune` (`N = 30`, `23` Human Non-Ties)

All judges ran dual-order (`AB` + `BA`) via `scripts/stage3_judge.py`; position-inconsistent pairs collapsed to `tie`. The 50 `holdout` pairs remained strictly unopened during tuning.

| Judge & Rubric | Pos. Consistency | Judge Tie Rate | Strict Agreement (`non_tie_human`) | Non-tie-BOTH | Spearman(judge, len) |
|---|---:|---:|---:|---:|---:|
| `sonnet` + `v1_16m` | `24/30` (`80.0%`) | `20.0%` | `13/23` (`56.5%`) | `13/17` (`76.5%`) | `-0.1558` |
| `sonnet` + `v3_cot_balanced` | `22/30` (`73.3%`) | `26.7%` | `11/23` (`47.8%`) | `11/15` (`73.3%`) | `-0.3369` |
| `sonnet` + `v4_forced_clean` | `26/30` (`86.7%`) | `13.3%` | `14/23` (`60.9%`) | `14/19` (`73.7%`) | `-0.1057` |
| **`opus` + `v4_forced_clean` (frozen)** | **`28/30` (`93.3%`)** | **`6.7%`** | **`17/23` (`73.9%`)** | **`17/21` (`81.0%`)** | **`-0.0452`** |

Key tuning findings on `tune`:
- Emitting `verdict` before analysis (`v1`) caused primacy flips (`5/6` flips chose slot A).
- Heavy explicit negative checklists (`v3`) drove strong anti-length bias (`Spearman = -0.337`) because longer `16.5M` completions have more tokens to accumulate a tail loop or hallucination, biasing the judge toward empty 20–40 word stubs.
- Forced per-order `A`/`B` choice with brief analysis-before-verdict (`v4_forced_clean`) + Claude Opus achieved `93.3%` position consistency and near-zero length bias (`-0.045`), and was frozen without further `tune` iteration to avoid overfitting.

---

## 3. One-Shot Locked `holdout` Evaluation (`N = 50`, `37` Human Non-Ties)

Evaluated **once** with frozen `opus` + `v4_forced_clean`:

| Metric | Locked `holdout` (`N = 50`) | Pre-Registered Bar | Status |
|---|---:|---:|---|
| **Strict Agreement (`non_tie_human`)** | **`22/37` (`59.46%`)** | `>= 75.0%` | **FAIL** |
| **Wilson 95% CI** | **`[43.49%, 73.65%]`** | Lower bound `>= 60.0%` | **FAIL** |
| **Non-tie-BOTH Agreement** | `22/34` (`64.71%`), CI `[47.9%, 78.5%]` | — | — |
| **Position Consistency (`AB == BA`)** | **`46/50` (`92.0%`)** | — | Clean |
| **Human / Judge Tie Rate** | `26.0%` / `8.0%` | — | — |
| **Spearman vs. Length (Human / Judge)** | `+0.0696` / `-0.1154` | Near-matched | Clean |

### Holdout Breakdown by Prompt Category

| Category | Pairs | Human Non-Ties | Strict Agreement | Non-tie-BOTH | Pos. Consistency |
|---|---:|---:|---:|---:|---:|
| `dilemma` | `20` | `15` | **`7/15` (`46.7%`)** | `7/12` (`58.3%`) | `16/20` (`80.0%`) |
| `philosophy` | `16` | `15` | `10/15` (`66.7%`) | `10/15` (`66.7%`) | `16/16` (`100.0%`) |
| `practical` | `14` | `7` | `5/7` (`71.4%`) | `5/7` (`71.4%`) | `14/14` (`100.0%`) |

*(Combined 80-pair reference only: `39/60 = 65.0%`, Wilson CI `[52.4%, 75.8%]`, `74/80 = 92.5%` position-consistent.)*

---

## 4. Scientific Conclusion & Gate Decision

**Verdict: `STAGE3A_GATE_FAIL` — Do NOT proceed to on-policy Stage 3B DPO at `16.48M` scale.**

The failure is cleanly attributable to the **`16.48M` open-ended coherence floor**, not judge position or length bias:
1. Claude Opus was highly self-consistent across swapped display orders (`46/50 = 92.0%` on `holdout`, `100%` on `philosophy` and `practical`) with minimal length correlation (`-0.115`).
2. Yet inter-rater agreement against Nate landed at **`59.5%`** (`46.7%` on moral dilemmas, where even the 95% CI upper bound of `73.7%` sits below the `75%` bar).
3. When both candidate completions sit below a minimal competence threshold, pairwise preference degenerates into subjective tie-breaking across incommensurable failure modes (*fluent off-topic hallucination* vs. *on-topic verbatim loop* vs. *structured nonsense* vs. *empty prompt-parroting*). Training on-policy DPO on `~60–65%`-agreement synthetic judge labels over broken rollouts would optimize judge idiosyncrasies rather than Nate's preferences.

The pre-registered Stage 3A holdout gate worked as designed: **Stages 0–2 stand as a clean, verified post-training milestone for `16.48M` Organos**, and the Stage 3 judge + DPO + blind-rater harness (`scripts/stage3_judge.py`, `scripts/stage3_dpo.py`, `scripts/blind_ab_rater.py`) is built, tested, and ready for a larger Organos scale-up (`50M–150M+`) where open-ended outputs cross the coherence floor.
