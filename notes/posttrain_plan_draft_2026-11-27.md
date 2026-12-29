# Draft Plan for Opus Peer Audit: Organos Post-Training Stack (Mid-Training → SFT → GRPO → Human-Calibrated DPO) on RX 9060 XT

**Date:** 2026-11-27
**Base Checkpoint:** Step 9 (`step9_loop_hybrid_l0_local_global_qkgain_4b`, `4.00B` unique FineWeb-Edu tokens, `16.480M` non-emb / `19.626M` total params, `L L | G G×3 | G G`, `W=128`, `qk_gain ∈ (0.5, 3.0)`, Layer-0 Mode B `MicroNetBank` + 64-node leaky-lateral Limbic router, `ctx=512`, `vocab=8192`, `eot_id=0`).
**Base Metrics:**
- FineWeb-Edu `val.bin`: **`2.99218` nats (`1.1168` exact BPB, ppl `19.93`)**, `Δno_theme = +2.1173`, `live = 100%`, `fire = 8.02%`, `theta_max = 7.14`, `w_lat_max = 8.88`, `||head||₂ = 589.1`, `||embed||₂ = 795.0`, `share(|raw|>15) = 2.12%`, `0` skips.
- Zero-shot `val_philosophy_ethics.bin` (`0`-overlap `2.95M` val, `3.7294` B/tok): **`3.47285` nats (`1.3434` exact BPB)**, `Δno_theme = +1.8512`.
- Qualitative base behavior (`temp=0.7, top_k=40`): fluent biology/history paragraphs, noticeable repetition loops on moral philosophy (`"moral philosophy of moral philosophy"`), total collapse to word salad when `theme_ctx = 0`.
**Target Hardware:** Homelab LXC 110 **AMD Radeon RX 9060 XT (16 GiB VRAM; keep ≤ 14 GiB leaving ≥ 1 GiB for Frigate)**, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`, `~38.3k tok/s` training throughput (`~11–13 GiB` headroom available).

*(Note to reviewer: the working tree currently contains uncommitted Ouro-Organos WIP edits in `limbic.py`, `limbic_triton.py`, `optim.py`, `config.py`, and `ouro.py` from a separate parallel track; this post-training plan targets the committed Step 9 `4.0B` checkpoint on `main` commit `cfb6f3a` and should NOT depend on or disturb those uncommitted files.)*

---

## Stage 0 — Philosophy & Morality Continual Mid-Training (`4.0B → 4.15B`, ~1.1h on RX 9060 XT)

**Goal:** Close the `+0.481`-nat domain gap on `val_philosophy_ethics.bin` (`3.4729` vs. `2.9922`) before SFT so the model has genuine philosophical/ethical vocabulary and argument structures without forgetting FineWeb-Edu.

- **Data Mix (`150M` tokens total, zero repeats):**
  - **30% (`45M` tokens)** from `/mnt/organos/data/philosophy_ethics.bin` (`237.8M` curated tokens: 50 public-domain classics + 16,557 cleaned English PhilPapers, 63.9% ethics/morality).
  - **70% (`105M` tokens)** replay from unseen `/mnt/organos/data/train_4b.bin` starting strictly after Step 9's `4.0B` offset (`epoch_window_offset = 244,140 × 32 = 7,812,480` windows; `396M` unseen tokens remain in `train_4b.bin`!).
  - Implemented cleanly via a pre-mixed deterministic `uint16` shard or dual-stream batch mixer (sampling 10 windows from `philosophy_ethics.bin` + 22 windows from unseen `train_4b.bin` per `batch=32` step — avoids duplicating 300 MB on disk and preserves clean document boundaries!).
- **Optimizer & Schedule:**
  - Load weights & buffers from `step9/ckpt.pt`; **reset optimizer moments** (Step 9 ended at `lr = 0.0` so stale momentum buffers are zero/cold anyway) OR reload optimizer state? *Question for Opus: fresh optimizer vs. loaded moments for Stage 0 continual mid-training?*
  - Optimizer: `Muon` (`lr = 0.0012`, `adam_mult = 0.5`, `limbic_lr_mult = 0.25`, `micro_lr_mult = 0.25`, `weight_decay = 0.035`), Straight-to-Zero linear decay with `warmup_steps = 300` (`~9,155` steps = `150M` tokens, `~1.1h` on 9060 XT).
  - Keep `limbic.post_step_update()` ON during Stage 0 (standard causal LM pretraining distribution, no padding!).
- **Pass Bars:**
  - `val_philosophy_ethics.bin` drops `>= −0.25` nats (`3.473 → <= 3.22`)
  - FineWeb-Edu `val.bin` regresses `<= +0.025` nats (`<= 3.017`)
  - All 4 Limbic/numerical bars pass (`live >= 0.90`, `fire ∈ [0.04, 0.14]`, `Δno_theme >= +1.0`, `0` skips, `share(|raw|>15) <= 3.0%`).

---

## Stage 1 — Assistant-Masked SFT (`scripts/build_sft_data.py` + `scripts/sft.py`, ~25–45m on RX 9060 XT)

**Goal:** Teach clean single- and short-multi-turn instruction following, concise explanation, structured logic, and multi-perspective moral reasoning within `ctx = 512`, cleanly stopping on `<|eot|>` (id `0`), with zero tokenizer changes.

- **Prompt/Response Format (Zero Vocab Change):**
  ```
  User: {prompt}

  Assistant: {response}<|eot|>
  ```
  - Tokenize `prefix = "User: " + prompt + "\n\nAssistant:"` and `suffix = " " + response + "<|eot|>"` separately (avoiding BPE boundary drift via full-string offset or exact prefix token boundary check!), mask all prefix & right-padding target positions to `-100` (`F.cross_entropy(..., ignore_index=-100)` already handles this in `model.py:347`!).
  - Strict length filter: drop any example whose total length exceeds `512` tokens (or response `< 12` tokens) — **never truncate an `<|eot|>` off the end**!
- **Dataset Mix (`~50k–80k` examples, `~10M–18M` assistant tokens, 100% open/permissive HuggingFace datasets):**
  1. **General concise Q&A & helpfulness (~55%):** `HuggingFaceTB/smol-smoltalk` (specifically built for small LMs! Filter strictly `<= 512` tokens, single-turn + 2-turn, drop coding/giant markdown dumps).
  2. **Verifiable Logic, Syllogisms & Concise Math Reasoning (~20%):** Programmatically generated formal syllogisms & propositional logic + short arithmetic word problems (`GSM8K`-style short chains `<= 250` tokens) with clean `Answer: ...` endings (primes the exact format for Stage 2 GRPO!).
  3. **Ethics, Morality & Philosophy Q&A (~25%):** Open-license `demelin/moral_stories` + `hendrycks/ethics` scenarios converted into crisp natural-language ethical-reasoning Q&A (weighing consequences, duties, virtues, and trade-offs without preachy boilerplate) + clean philosophy concept Q&A.
  - Hold out a deterministic 2% validation split (`val_sft.jsonl`, ~1,000–1,500 examples) stratified across all 3 buckets!
- **Critical Organos-Specific Decisions (Questions for Opus!):**
  1. **Single-example right-padded batches vs. Packed batches:** Packing mixes unrelated `User/Assistant` dialogues across Limbic's leaky state (`decay_max = 0.97`, ~23-token half-life) and attention; right-padding each example to the batch max length (bucketed by length!) gives **zero cross-dialogue contamination** and wastes `< 15%` compute.
  2. **`limbic.post_step_update()` during SFT:** Right-padding with `eot_id = 0` would distort `limbic` firing-rate EMA & `in_mean` if `post_step_update()` runs on pad tokens. Proposed fix: **disable `limbic.post_step_update()` during SFT (and RL)** — freezing `theta`, `ema_rate`, and `in_mean` at their well-calibrated `4.15B` values while allowing gradient-trained parameters (`w_in`, `w_out`, `w_lat`, `micro_bank`, `theme_proj`, `theme_gate`) to update gently via backprop! *Is freezing homeostatic buffer updates safe for 2–3 SFT epochs (~3,000–5,000 steps), or should we mask pad tokens inside `post_step_update` instead?*
  3. **Optimizer for SFT (`AdamW` vs. `Muon`):** Proposed pure **`AdamW`** (`lr = 3e-4 → 0.0`, `wd = 0.01`, `betas = (0.9, 0.95)`, `batch = 32`, `warmup = 100`, 2 epochs) OR **`Muon`** (`lr = 5e-4`, `adam_mult = 0.5`)? Given Muon's orthogonalized RMS-matched updates on small SFT datasets, does AdamW preserve base-model weights more safely?
  4. **Repetition-loop mitigation:** Should SFT include a tiny fraction (~5%) of clean FineWeb-Edu/philosophy replay or keep pure SFT + modest inference repetition penalty (`1.10–1.15`)?
- **Pass Bars:**
  - Held-out `val_sft` assistant cross-entropy converges cleanly without overfitting (`epoch 2` < `epoch 1`).
  - `>= 95%` clean `<|eot|>` termination rate on 50 held-out prompts (no runaway gibberish).
  - Base `val.bin` NLL drift `<= +0.08` nats and `val_philosophy_ethics.bin` drift `<= +0.08` nats.
  - Limbic `live >= 0.90`, `fire ∈ [0.04, 0.14]`, `Δno_theme >= +1.0`.

---

## Stage 2 — Verifiable RL via GRPO (`scripts/rl_grpo.py`, ~30–60m on RX 9060 XT)

**Goal:** Prove genuine, non-reward-hacked RL improvement on a `16.48M` Organos model using deterministic Python verifiers, and test whether Organos's Limbic + Looped Core modularity gives superior RL stability / forgetting resistance.

- **Algorithm (GRPO with Frozen SFT Reference Model):**
  - Sample `P = 8` prompts per step × `G = 8` rollouts per prompt (`64` sequences, max `256` new tokens, `temp = 0.8`, `top_p = 0.95`) — fast on RX 9060 XT (~`1.5–2.5s` for batched KV-less or KV-cached generation; **note: `OrganosLM` currently has NO KV-cache**, so generating 256 tokens × 64 rollouts naively at `O(T²)` might be slow! *Should we add a simple inference KV-cache + Limbic recurrent state step for fast rollout generation, or benchmark naive batched generation at `max_new=128` first?*).
  - Compute group-normalized advantages $A_i = (r_i - \bar{r}) / (\text{std}(r) + \epsilon)$ (Dr. GRPO option: omit std division to avoid length/difficulty bias — ask Opus!).
  - Clipped PPO-style surrogate + token-level Schulman KL estimator against frozen `ref_model` (`β = 0.04`), masked strictly to completion tokens (up to & including first `<|eot|>`).
  - Optimizer: `AdamW` (`lr = 1e-5` to `3e-5`, `grad_clip = 1.0`, `limbic.post_step_update()` OFF).
- **Deterministic Verifiers (100% Unsupervised, Separate Train & Held-Out Val Seeds):**
  1. **Formal Syllogisms & Deductive Logic:** Procedural generator (`All X are Y; No Y are Z; Therefore...` / modus ponens / modus tollens / invalid fallacies — binary + strict `Answer: Valid/Invalid/Yes/No` format check). Directly tests reasoning relevant to philosophy!
  2. **Short Multi-Step Arithmetic / Word Problems:** Programmatically generated 2–3 step integer arithmetic (`<= 3` digits) with exact final numeric check.
  3. **Format & Conciseness Constraints:** Verifiable structural rules (e.g., exact sentence count, must include both a "For:" and "Against:" argument, clean `<|eot|>` stop, explicit **n-gram repetition penalty** `r -= 0.3` if any 4-gram repeats `>= 3` times).
- **Organos-Specific Research Ablation (Arm 1 vs. Arm 2):**
  - **Arm 1 (Full-Model GRPO):** Update all parameters with KL `β = 0.04`.
  - **Arm 2 (Limbic + Looped-Core GRPO):** Freeze `embed` + Local Prelude (`L0–L1`), update Limbic + Looped Core (`L2–L3`) + Coda/Head — tests whether restricting RL plasticity to Organos's thematic + iterative reasoning layers achieves equal `pass@1` with significantly less `val.bin` / `val_philosophy_ethics.bin` forgetting!
- **Pass Bars:**
  - Held-out unseen verifier `pass@1` improves `>= +10%` absolute over SFT baseline (with zero reward-hacking: format-only reward without accuracy gain does NOT count!).
  - `val.bin` & `val_philosophy_ethics.bin` NLL drift `<= +0.05` nats vs. SFT.
  - Zero entropy collapse & all Limbic bars intact.

---

## Stage 3 — Human-Calibrated Preference RL (`scripts/blind_ab_rater.py` + `scripts/rl_dpo.py`)

**Goal:** Align open-ended moral reasoning, nuance, and clarity to Nate's actual preferences without needing Nate to label thousands of pairs and without judge-hacking.

- **Step 3A — Nate's Gold Calibration & Blind Eval Set (~30–45 min human time once):**
  - Curate **80 diverse prompts** (40 moral dilemmas & applied ethics, 20 philosophical concepts/arguments, 20 general explanation/reasoning).
  - Sample 2 diverse responses (`temp = 0.75`) from the Stage 2 checkpoint for each prompt.
  - Serve a clean local single-file HTML/Python **Blind A/B Rater** (`scripts/blind_ab_rater.py`, randomized A/B, keyboard shortcuts `1/2/3`, optional 1-line note).
  - Split deterministically: **30 Calibration prompts** (used to tune judge rubric) + **50 Locked Blind Eval prompts** (NEVER touched during judge tuning or training!).
- **Step 3B — Calibrated Automated Judge + Offline DPO (~20m GPU):**
  - Prompt a frontier judge rubric (explicitly scored on *clarity, intellectual honesty / multi-perspective fairness, non-preachiness, non-repetition*) against Nate's 30 calibration pairs; require **`>= 80%` agreement** (excluding ties) before scaling up!
  - Generate `4` rollouts per prompt across `~2,500` fresh ethics/philosophy/general prompts (`10,000` rollouts), take best-vs-worst scored pairs (dropping low-margin ties) → `~2,000–3,000` clean `(chosen, rejected)` DPO pairs.
  - Train **DPO** (`β = 0.1`, `lr = 1e-5` AdamW, 1–2 epochs, optional `0.1` NLL anchor on `chosen` / RPO loss to prevent chosen-likelihood collapse!).
- **Step 3C — Final Blind Human Proof (~15 min human time):**
  - Load `Stage 2 (pre-DPO)` vs. `Stage 3 (post-DPO)` on the **50 locked blind eval prompts** in `blind_ab_rater.py` (randomized, anonymized!).
  - Require **blind win-rate `>= 65%`** (among non-ties) AND **4-Panel Automated Card clean** (`val.bin` NLL, `val_philosophy_ethics.bin` NLL, verifiable `pass@1` preserved, Limbic `live=100%`, `Δno_theme >= +1.0`).

---

## Specific Questions for Claude Opus (`--effort xhigh`)

1. **Architecture / Limbic / `model.py` Gotchas:** Are there any subtle bugs or failure modes in `OrganosLM` (`src/organos/model.py`), `Limbic` (`src/organos/limbic.py`), or `optim.py` when transitioning from pretraining to Stage 0 (mid-training), Stage 1 (masked SFT), Stage 2 (GRPO), and Stage 3 (DPO)? Specifically audit:
   - `limbic.post_step_update()` during right-padded SFT / GRPO / DPO (freeze completely vs. masked updates?).
   - `limbic_fast_lat` / `limbic_fast_every=8` behavior when sequences vary in length or during token-by-token autoregressive rollout generation (does fast-lat reset/match between generation and batched GRPO logprob recomputation?!). **CRITICAL CHECK!**
   - `model.py` local attention mask (`local_attn_window=128`) and RoPE during variable-length right-padded batches and rollout generation.
   - `Muon` vs. `AdamW` across Stages 0, 1, 2, 3, and fresh vs. loaded optimizer moments for Stage 0.
2. **16.48M Scale & `ctx=512` Realism Check:** Where will a `16.48M` parameter model realistically shine vs. hit a wall across Stages 0–3? Specifically, which SFT datasets and GRPO verifiers are appropriately sized for `16.48M` (avoiding impossible GSM8K-hard prompts where all 8 GRPO rollouts get `reward = 0` → zero gradient!), and is `50k–80k` SFT examples too many or too few?
3. **GRPO Rollout Speed & KV-Cache / Exact Logprob Parity:** Without a KV cache, how painful is GRPO rollout generation on RX 9060 XT for `16.48M` at `ctx=512`, and is there any subtle train/eval numerical discrepancy (e.g., bf16 autocast, `limbic_fast_every=8` chunking vs. single-token incremental decoding) that would corrupt importance ratios in GRPO?
4. **DPO / Human-Calibrated Judge Pitfalls:** Audit Stage 3 (calibration split size `30/50`, judge-hacking risks, DPO vs. RPO/SimPO, length bias in judge scoring, repetition penalty interaction).
5. **Recommended Concrete Modifications & Build Order:** Give a crisp verdict (`APPROVE` / `MODIFY_PLAN` / `RETHINK`) and the exact minimal, highest-leverage fixes before we start coding Stage 0 & Stage 1!
