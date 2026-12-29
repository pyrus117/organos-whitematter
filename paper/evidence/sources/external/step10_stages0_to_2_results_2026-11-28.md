# Organos Step 10 Post-Training Report — Stages 0, 1, and 2 Complete

**Date:** 2026-11-27 / 2026-11-28
**Worktree / Branch:** `/home/nate/Projects/organos-posttrain` (`posttrain`, clean isolation from `hyper-router llm` Ouro WIP)
**Hardware:** Homelab LXC 110, AMD Radeon RX 9060 XT 16 GiB (ROCm 7.2.4, bf16)
**Base Checkpoint:** Step 9 `4.0B` (`val_loss = 2.99217`, `1.1168` BPB; `phil_val_loss = 3.47285`, `1.3434` BPB; `Δno_theme = +2.1173`, `16.480M` non-emb / `19.626M` total params, `ctx = 512`).

---

## 1. End-to-End Trajectory Summary (Stages 0 → 2)

| Stage / Checkpoint | `val.bin` NLL (BPB) | `phil_val` NLL (BPB) | `val_sft` | `Δno_theme` (main / phil) | `live` / `fire` | `theta_mean` / `max` | `share(\|raw\|>15)` | Skips | Wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Step 9 Base (`4.0B`)** | `2.99217` (`1.1168`) | `3.47285` (`1.3434`) | — | `+2.117 / +1.851` | `100% / 8.02%` | `2.188 / 7.14` | `2.09%` | `0` | — |
| **Stage 0 Raw (`150M`, `lr=1.2e-3`)** | `3.05958` (`1.1419`) | **`2.99229` (`1.1575`)** | — | `+1.792 / +1.545` | `100% / 8.26%` | `2.026 / 6.52` | `1.71%` | `0` | `73.7m` |
| **Stage 0 WiSE-FT (`α=0.50`, promoted)** | **`3.01201` (`1.1242`)** | **`3.12867` (`1.2103`)** | `2.4717` | `+1.854 / +1.633` | `100% / 8.08%` | `2.107 / 6.83` | `1.98%` | `0` | `0.5m` |
| **Stage 1 SFT (`2 ep`, `1,990` steps)** | `3.13689` (`1.1708`) | `3.14421` (`1.2163`) | **`1.5301`** | `+1.947 / +1.650` | `100% / 8.10%` | `2.107 / 6.83` | `1.16%` | `0` | `12.7m` |
| **Stage 2 Dr. GRPO (`300` steps, `lr=1e-5`)** | `3.15772` (`1.1786`) | `3.16622` (`1.2248`) | — | **`+2.012 / +1.718`** | `100% / 8.10%` | **`2.107 / 6.83`** | `1.49%` | `0` | `65.2m` |

---

## 2. Key Scientific Findings

### 2.1 Stage 0 & WiSE-FT Linear Mode Connectivity Across the Limbic Router
- Raw Stage 0 (`10` philosophy + `22` unseen `train_4b` replay rows/step, `Muon lr=1.2e-3 → 0`, `wd=0.035`, `37.3k tok/s`, `7,992 MiB` peak VRAM) **broke `3.00` nats on held-out philosophy (`3.4729 → 2.9923`, `-0.4806` nats)**, but re-warming a `4.0B`-annealed model to `lr=1.2e-3` caused a `+0.0674` `val.bin` drift (missing the pre-registered `<= +0.025` bar).
- Testing **WiSE-FT linear weight interpolation** (`scripts/merge_wiseft.py`, preserving `w_in` unit-norm rows and zero `w_lat` diagonal) revealed **smooth linear mode connectivity across both the 64-node leaky-lateral Limbic router and Mode B micro-nets**:
  - `α = 0.25` actually **beat Step 9 on `val.bin` (`2.9854`, `-0.0068`)** while dropping philosophy `-0.243` nats (diagnostic 1M-token eval).
  - Full `2,097,152`-token eval at **`α = 0.50`** passed **all 3 PREREG bars**: `val.bin = 3.01201` (`+0.0198 <= +0.025`), `phil_val = 3.12867` (`-0.3442 <= -0.25`), `live = 100%`, `fire = 8.08%`, `Δno_theme = +1.854`, `share(|raw|>15) = 1.98%`.

### 2.2 Stage 1 Assistant-Masked SFT & Frozen Limbic Verification
- Built `/mnt/organos/data/sft_v1` (`27,881` train / `569` val, `mean_len = 186.3` tokens, exact tokenizer SHA-256 verified): `20,580` general (`smol-smoltalk`), `5,633` disjoint L1–L2 verifiable logic/arithmetic, `1,168` natural philosophy/ethics Q&As (supplemented from Apache-2.0 `smol-magpie-ultra` + `openhermes-100k`), and `500` identity-screened `moral_stories` (`29.97% <= 30%` cap per Opus Q2).
- `val_sft_loss` fell monotonically `2.4717 → 1.5301` (`-0.942` nats) over 2 epochs (`1,990` steps, `Muon lr=3e-4 → 0`, `wd=0`, 4 cropped unseen plain-LM replay rows/step).
- `limbic_post_step_frozen()` kept `mean_threshold = 2.107` and `theta_max = 6.83` **bit-identical** across all `1,990` SFT steps AND all `300` subsequent GRPO steps (`fire_rate` stayed within `8.08%–8.13%`), while `Δno_theme` **increased** from `+1.854 → +1.947` (SFT) → **`+2.012`** (GRPO).

### 2.3 Stage 2 Verifiable Dr. GRPO — Exact `N = 500`/Bucket Held-Out Evaluation (`seed = 3003`)
- **Mandatory ROCm bf16 Parity Gate:** `mean|Δ| = 0.00210`, `p99 = 0.0460`, `max = 0.0765`, **`0.0%` rows > 0.1** (PASS).
- **50-Step LR Sweep (`{1e-5, 3e-5, 1e-4}`):** `1e-5` won decisively (`+0.010` `val.bin` drift, `95.3% / 100.0%` 64-task syllogisms); `3e-5` regressed greedy (`+0.032` drift); `1e-4` blew up `val.bin` drift to `+0.222`.
- **Full 300-Step Dr. GRPO (`lr=1e-5`, `kl_beta=0.03`, `τ=1.0`, NO top-p/top-k/rep-penalty, `μ=1`, DAPO resampling, `500` held-out unseen-noun/unseen-problem tasks per bucket):**

| Held-Out Bucket (`N = 500`, Disjoint `EVAL_NOUNS`) | SFT Greedy `pass@1` | **GRPO Greedy `pass@1`** | Greedy Δ | SFT Sampled `pass@1` | **GRPO Sampled `pass@1`** | Sampled Δ | GRPO `pass@8` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`syllogism_l1`** (trained) | `76.8%` | **`98.0%`** (`490/500`) | **`+21.2%`** | `64.5%` | **`86.3%`** | **`+21.8%`** | `99.8%` |
| **`syllogism_l2`** (trained) | `89.8%` | **`98.2%`** (`491/500`) | **`+8.4%`** | `76.1%` | **`87.4%`** | **`+11.3%`** | `99.6%` |
| **`arith_l1`** (trained) | `11.8%` | **`15.2%`** (`76/500`) | **`+3.4%`** | `8.35%` | **`9.53%`** | **`+1.18%`** | `46.8%` |
| `arith_l2` (untrained transfer) | `2.8%` | `3.2%` | `+0.4%` | `1.80%` | `1.80%` | `0.00%` | `14.0%` |
| `arith_l3` (untrained transfer) | `2.8%` | `2.0%` | `-0.8%` | `1.85%` | `1.92%` | `+0.07%` | `13.4%` |
| **Trained 3-Bucket Mean** | `59.5%` | **`70.5%`** | **`+11.0%`** | `49.6%` | **`61.1%`** | **`+11.4%`** | `82.1%` |

- **Language & Health Retention:** `val.bin` drift only **`+0.0209`** (`3.1369 → 3.1577`, never tripped `+0.03` replay trigger); `phil_val` drift only `+0.0220` (`3.1442 → 3.1662`, still `-0.307` nats ahead of Step 9); `100%` greedy EOT, `0.0%` greedy loops, `0` non-finite skips.

---

## 3. Stage 3A Complete — Human-Calibrated Judge Holdout Gate (`STAGE3A_GATE_FAIL`)

- Locked 80-prompt suite (`30 tune` + `50 holdout`): `prompts/stage3_gold_80.jsonl`
- Generated 80 blind candidate pairs from `step10_stage2_grpo_300/ckpt.pt` at `τ = 0.7`, **no repetition penalty** (Opus Q4 #7):
  - Local path (gitignored): `/home/nate/Projects/organos-posttrain/local_stage3/stage3a_80_pairs.jsonl`
  - LXC path: `/mnt/organos/runs/step10_stage3_prep/stage3a_80_pairs_t07.jsonl`
  - Pair audit: `30/80` left-rep, `28/80` right-rep, `14/80` both-rep (`37.5%` clean-vs-looping contrast, strictly below Opus's `<= 50%` degenerate-reject cap; `56.3%` within `[0.67, 1.5]` length ratio; `40.0%` hit `max_new = 160` without terminal punctuation).
- **Nate's Blind Rating & Dual-Order Judge Calibration (`scripts/stage3_judge.py`):**
  - Nate rated all `80/80` pairs locally (`60/80` non-ties, `25.0%` ties, near-zero length bias `Spearman = +0.070` on holdout). Virtually no `16.48M` responses crossed a genuinely good quality threshold.
  - Tuned strictly on the 30 `tune` pairs (`opus` + `v4_forced_clean`: `93.3%` position consistency, `17/21 = 81.0%` non-tie-both, `17/23 = 73.9%` strict).
  - **One-shot locked 50-pair `holdout` result: `22/37` (`59.5%`, Wilson 95% CI `[43.5%, 73.7%]`, `22/34 = 64.7%` non-tie-both, `46/50 = 92.0%` position-consistent)** — **FAIL** vs. pre-registered `>= 75%` & Wilson LB `>= 60%` bar (`dilemma: 7/15 = 46.7%`, `philosophy: 10/15 = 66.7%`, `practical: 5/7 = 71.4%`).
- **Decision:** On-policy Stage 3B DPO deferred at `16.48M` (below open-ended coherence floor); Stages 0–2 stand as a clean milestone and the full Stage 0–3 stack is validated for scaling up to `350M`. See full write-up in `notes/step10_stage3a_calibration_2026-11-28.md`.
