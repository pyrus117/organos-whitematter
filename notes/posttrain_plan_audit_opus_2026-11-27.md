# Peer audit: Organos post-training plan (Stage 0 → Stage 3)

**Verification note:** My shell calls in this session returned no output. That means I could not inspect the working-tree diff, the tokenizer, the `.bin` prep scripts, or the existing untracked `notes/posttrain_plan_audit_opus_2026-11-27.md`. All line numbers below are counted from the committed-HEAD source you pasted. My count reproduces your own `model.py:347` citation, so the offsets line up. The items that need a live check are listed at the end. I changed no files.

---

## Verdict: **MODIFY_PLAN**

Several parts of the plan are right:
- The stage structure.
- Right-padding instead of packing.
- The instinct to freeze homeostasis.
- 70% unseen replay in Stage 0.
- Eot-preserving length filters.
- A frozen reference model.
- A locked blind eval set.

Four defects would silently corrupt results if built as written:

1. **"Disable `post_step_update()`" also disables the `w_in` unit-norm projection.** Firing would drift with no restoring force.
2. **eot = pad = stop = BOS = id 0.** Any mask built from token id deletes the stop signal.
3. **GRPO samples from a different distribution than it trains on.** The plan samples at temp 0.8 with top-p 0.95 (and floats a repetition penalty), but the logprobs it trains on are untempered.
4. **Running from this checkout imports the uncommitted Ouro edits.** The config-match guard cannot catch it.

Several pieces are also mis-sized:
- The "momentum is zero at lr=0" premise is false, though harmless.
- The GRPO speed estimate is about 5–10× optimistic without a KV cache.
- The binary syllogism verifier has a 50% chance floor.
- The 30-pair judge calibration is underpowered.
- The Arm 1 vs Arm 2 ablation cannot support any claim with one seed.

---

## Q1 — Architecture, Limbic and optimizer gotchas

### 1.1 [BLOCKER] `post_step_update()` does two different jobs
`HybridAssociativeLimbic.post_step_update` (`limbic.py:691–706`) does both of these:
- **Homeostasis:** it updates `ema_rate` and `theta` (`limbic.py:318, 321–323`) and `in_mean` (`694–704`).
- **Constraint projections:** it renormalises `w_in` rows to unit norm (`705`) and zeroes the `w_lat` diagonal (`706`).

`w_in` is a trainable Linear applied directly to the input (`limbic.py:739`). Its unit-norm rows are what keep the input current on the same scale as `theta`. If you disable the whole call, gradients and weight decay change the row norms, and nothing pulls them back because `theta` is frozen too. The firing rate then drifts silently. The `w_lat` diagonal is harmless, since it is masked in the forward pass at `744`, but keep that projection anyway.

**Freeze or mask? Freeze.**
- Masking would need plumbing. `OrganosLM.forward` has no mask argument (`model.py:302–308`) and calls the Limbic without one (`model.py:321`).
- Even correct masking would re-target `theta` to chat-format statistics, and it would do so quickly. At twice the target firing rate, `theta` moves about +1.6% per step (`exp(0.2·0.08)`). That changes the meaning of the features the Cortex reads.
- With the projection kept, Limbic LR at ×0.25, and SFT LR about 10% of pretraining peak, 3–5k frozen steps is safe. Check `fire`/`live` on `val.bin` every 500 steps.

**Spec:**
```python
@torch.no_grad()
def limbic_post_step_frozen(lim):  # Stages 1–3, call after every opt.step()
    lim._pending_fire_sum, lim._pending_tokens = None, 0   # pads are counted at limbic.py:305
    lim._pend_in_sum, lim._pend_in_count = None, 0         # pads are counted at limbic.py:727 (n_valid = b*t)
    lim.w_in.weight.copy_(F.normalize(lim.w_in.weight, dim=-1))
    lim.w_lat.mul_(lim.diag_mask)
```

Three shortcuts to avoid:
- **Setting `center_mom = 0`.** It gates centering inside the forward pass (`limbic.py:732–735`), so it changes the model.
- **Setting only `homeo_lr = 0`.** `ema_rate` still lerps and `in_mean` still updates.
- **Using `limbic.eval()` as the freeze switch.** `evaluate()` ends with `model.train()` (`train.py:146`), which silently turns accumulation back on.

**Test:** after 100 steps, `theta`, `ema_rate` and `in_mean` are bit-identical, and `w_in` row norms equal 1 ± 1e-6.

### 1.2 [CRITICAL CHECK] `fast_lat` parity
**Result:** parity is safe by construction for no-cache generation. It is fragile under left-padding or a KV cache.

**Why no-cache generation and right-padding are safe:**
- Every forward pass starts the recurrence from zero state (`limbic_triton.py:68–74`).
- Chunk boundaries are anchored at absolute position 0 (`limbic_triton.py:77, 114`; fallback `limbic.py:794`).
- `T_len` is a runtime argument (`limbic_triton.py:44`), so any length works without recompiling. `n_chunks = ceil(T/8)` handles lengths that aren't a multiple of 8.

So:
- **No-cache generation** re-runs the full prefix at every step. At every valid position it produces exactly the same `fast_lat` trajectory as the batched GRPO recompute. ✓
- **Right padding** is safe because pads come after the real tokens, and both the recurrence and attention are causal. ✓

**Left padding breaks it in three ways:**
- The chunk phase shifts by the pad count.
- Pad tokens give a constant input (the embedding of id 0, `limbic.py:739`). They fire nodes and write into `u`, `s`, `trace` and `fast_lat`.
- RoPE positions shift (`model.py:31–33`), and there is no key-padding mask (`model.py:96, 98`).

**Never left-pad.**

**A KV cache would have to:**
- Carry `(u, s, trace, fast_lat, chunk_fb, chunk_tr, t)` for each row.
- Reproduce the exact operation order in `limbic_triton.py:86–122`:
  - The `fast_lat` used at step t is the snapshot taken at the last chunk end.
  - `chunk_tr` accumulates the trace from *before* the update (`113`).
  - `trace` updates after the chunk update (`122`).
- Be reimplemented in PyTorch, because there is no single-step Triton entry point. That adds another parity surface.

**The remaining real risk is threshold flips.** JumpReLU jumps from 0 to at least 0.1 (`limbic.py:68–72`). bf16 GEMM rounding in `w_in` (`limbic.py:739`, under autocast) can change with the M dimension, which is B·T. That can flip a node, and the flip then propagates through `fast_lat` for the rest of the sequence.

Because the Limbic sits at layer 0, differences in attention kernels cannot reach it. For T ≤ 128 the code takes the `is_causal` path; for T > 128 it uses an explicit mask (`model.py:96–98, 156`). That switch only perturbs the Cortex, and only slightly. The fix is in Q3.

### 1.3 Local mask, RoPE and context length
- `model.py:156` applies the local mask only when T > 128. For T ≤ 128, `is_causal` is semantically identical. ✓
- `model.py:96` slices the mask as `[:t,:t]`. Every row keeps its diagonal, so no row is fully masked and no NaN rows appear. ✓
- RoPE counts from position 0, which is correct under right-padding. ✓
- `model.py:310` raises an error when T > 512. Rollout code must enforce prompt + `max_new` ≤ 512.

### 1.4 [BLOCKER] Id 0 is eot, pad, stop and BOS at once
- **Label masks.** `F.cross_entropy` ignores −100 by default (`model.py:347`). But `labels[ids == 0] = -100` would also delete the terminal eot target, so the model never learns to stop. Build every mask from positions and lengths, never from token ids. This applies to the GRPO completion mask too: it covers positions `[prompt_len, first_eot]`, inclusive.
- **BOS.** Prepend id 0 as a BOS token everywhere (SFT, RL, DPO, inference). In pretraining, a new document followed an eot.
- **Loss normalisation.** The `model.py:347` mean is taken per forward call. With accumulation over micro-batches, shorter micro-batches get more weight per token. Compute cross-entropy outside the model with `reduction='sum'` and divide by the step's total number of valid tokens.
- **Encoding the template.**
  - Encode the prefix and the suffix separately, then concatenate. Do not use a joint encoding plus an offset, because inference encodes the prompt on its own.
  - Append eot as id 0, not by encoding the string `"<|eot|>"`.

### 1.5 Optimizers and moments
- **The premise is false.** LR = 0 does not zero the moments. Muon's `momentum_buffer` and AdamW's `exp_avg`/`exp_avg_sq` are EMAs of gradients, so they are warm. It doesn't matter in practice: β=0.95 has a horizon of about 20 steps, versus 300 warmup steps.
- **Stage 0: load the moments.** The `init_from` branch in `run_training` already does this and re-applies `lr_mult`/`weight_decay`, so it costs no code. If loading fails (for example, Colab used the `Muon2D` fallback), start fresh; you lose nothing.

| Stage | Optimizer | Reason |
|---|---|---|
| 0 | Muon, same `build_optimizers` | This is continued pretraining. |
| 1 | Muon, lr 3e-4 → 0, wd 0 | Same optimizer as pretraining. `BatchedMuon3D` skips experts that didn't fire (`optim.py:99–101`). AdamW would keep moving those experts from stale `exp_avg` and decay them. Moonlight reported matched Muon→Muon SFT as best. |
| 2–3 | AdamW via `build_optimizers(optimizer="adamw")`, wd 0 | Keeps the ×0.25 Limbic groups. RL gradients have low signal-to-noise. Muon orthogonalises any gradient into a full-size step (`optim.py:24`), while Adam's per-element normalisation is generally expected to take smaller steps on noisy gradients (this is reasoning, not a published result). |

"Does AdamW preserve base weights more safely?" There's no evidence of that at matched update RMS (`match_rms_adamw`). The learning rate is the knob that matters, not the optimizer.

### 1.6 [BLOCKER] The working tree contaminates runs
Scripts run from this checkout import the modified `limbic.py`, `limbic_triton.py`, `optim.py` and `config.py`. `_assert_model_cfg_match` will not catch this. Any field missing from the Step 9 checkpoint resolves to the *current* default (`saved_mcfg.get(k, default_mcfg[k])`), so a new field that changes behaviour passes silently. The untracked `tests/test_ouro_and_decay_fix.py` hints that the WIP touches decay, which is exactly the Limbic forward.

**Fix:** `git worktree add ../organos-posttrain cfb6f3a -b posttrain` and run everything from there.

### 1.7 Stage 0 replay indexing
- **"Unseen" holds only under exact conditions.** You need `EpochWindowSampler(len(train_4b), 512, seed=0)` on a byte-identical file. `n_windows` is derived from the file length (`data.py:56`), and the permutation from `[seed, epoch]` (`data.py:64`). With a different seed or a re-tokenised copy, about 90% of the "unseen" windows are actually repeats. Compare the length or sha256 of the 9060 XT copy against the Colab copy.
- **The offset formula needs changing.** `train.py` indexes with `epoch_window_offset + step*batch`, which assumes all 32 rows come from the train stream. With the mixer:
  - Replay index = `7,812,480 + 22·step`. Stage 0 consumes windows [7,812,480, 8,013,890).
  - Philosophy index = `10·step` on its own sampler. That covers 91,550 windows, about 46.9M tokens.
- **Guard against wrap-around.** Assert that the end of the range is ≤ `n_windows`; otherwise the sampler silently wraps into epoch 1.
- **Save state and plan later replay.** Store both offsets in the checkpoint. Any later replay starts at window 8,013,890.
- **Philosophy eval.** `evaluate()` takes a single stream. Call it a second time for `val_philosophy_ethics.bin` and convert using its own 3.7294 B/tok.

### 1.8 Smaller issues
- **`compute_aux=False`** on every generation and logprob forward. `_build_aux` makes many `.item()` syncs.
- **Logits memory.** `model.py:341–343` materialises fp32 `(B,T,8192)` twice; at 64×356 that is about 750 MB per tensor. Add `return_hidden` on the post-training branch and apply the head only where you need it, or micro-batch in groups of 16–32.
- **Latency floor.** `limbic.py:129` (`bincount().tolist()`) forces a host sync on every forward, plus about 64 small expert GEMMs. This sets a floor on per-token latency.
- **Arm 2 needs a precise definition.** With `limbic_layer=0`, all six blocks carry `theme_proj`/`theme_gate` (`model.py:264`). "Freeze L0–L1" must say whether `blocks.{0,1}.theme_proj/theme_gate` are frozen, because they are the Limbic's read-in path.

---

## Q2 — How far 16.48M parameters and ctx=512 will go

**Where it will do well:**
- Format and stopping on eot.
- Register: concise, non-preachy, with a "consideration A / B / trade-off" scaffold.
- Copy-heavy tasks such as rewriting or summarising given text.
- Recognising syllogism form with pseudo-words.
- 1–2 step arithmetic with small numbers.

**Where it will hit a wall:**
- Factual accuracy; it will confabulate fluently.
- GSM8K. Don't include real GSM8K anywhere.
- Multiplication beyond single digits, or more than two operations.
- Coherent arguments longer than about 150 tokens.
- Multi-turn dialogue within 512 tokens.
- "Genuine" moral reasoning; it will imitate the scaffold. Evaluate style and structure, not reasoning.

**SFT size.** 50–80k examples is not a compute problem, but the real constraints are response complexity relative to capacity, and the forgetting budget.
- Start with 30–40k single-turn examples, with responses of 12–300 tokens.
- Select the checkpoint by `val_sft`.
- Scale up only if `val_sft` is still falling at the end of epoch 2 and `val.bin` drift is under +0.04.
- Drop 2-turn examples in v1.

**Data:**
- **smol-smoltalk:** single-turn only, no system prompt, total ≤ 512 tokens, no code and no tables.
- **Logic and math:** use the *same generators as GRPO*, with disjoint seeds and only the easy levels L1–L2. That leaves headroom for RL.
- **Ethics is the hidden cost.**
  - ETHICS provides labels only, and Moral Stories provides norms, actions and consequences. Neither provides rationales.
  - "Crisp reasoning without boilerplate" needs rationales from somewhere: templates (stilted, and they feed the repetition problem) or LLM-written text (distillation via an external API).
  - Decide which before building. Keep templates to about 30% of this bucket or less.

**Replay (SFT question 4): yes, but for forgetting, not repetition.**
- Add 4 plain-LM rows per step, cropped to the batch's bucket length. That is about 10–15% of loss tokens.
- Draw them from unseen `train_4b` windows (≥ 8,013,890) plus philosophy windows past Stage 0's range.

**Repetition** is fixed elsewhere: by SFT on short, eot-terminated answers, by GRPO repetition shaping, and by DPO candidates sampled without a penalty. At inference, avoid a global repetition penalty of 1.10–1.15. HF-style penalties also hit prompt tokens, so recurring topic words like "moral" or "duty" get suppressed. Use a 4-gram no-repeat rule on generated tokens only.

**GRPO verifiers:**
- **The binary Valid/Invalid format has a 50% floor.** Most variance within a group is coin flips, and +10% is reachable with surface heuristics.
  - Make the task generative instead: `Answer: All blickets are daxes` or `Answer: Nothing follows`. The chance rate drops to a few percent.
  - Use pseudo-words to kill belief bias, keep valid/invalid balanced, and randomise premise order.
  - Optionally hold out two valid forms entirely, to test rule learning against memorisation.
- **Arithmetic levels:**
  - L1: a±b, numbers ≤ 20.
  - L2: a±b±c, numbers ≤ 99.
  - L3: one ×≤9 step.
  - First check how the tokenizer splits numbers; irregular digit merges make this much harder.
- **Drop the standalone format/conciseness verifier** in v1; it's the most hackable. Apply the −0.3 repetition penalty and "must end in eot" to every task.
- **Zero-gradient groups:**
  - Calibrate pass@8 on the SFT model for each level, and train only on levels where pass@1 is between 0.2 and 0.8.
  - Drop groups with zero reward variance and resample them (DAPO dynamic sampling).
  - Promote to harder levels as accuracy rises.

---

## Q3 — Rollout speed and logprob parity

**Speed.** The plan's 1.5–2.5 s per step is a KV-cache figure.

Without a cache, each step runs 64·(N·L_p + N²/2) tokens forward, where L_p is the prompt length and N the number of new tokens. With L_p ≈ 64:

| max_new (N) | Tokens forwarded per step | Time per step at ~100k tok/s* | 300 steps |
|---|---|---|---|
| 128 | about 1.05M | about 10 s | about 50 min |
| 256 | about 3.1M | about 30 s | about 2.5 h |

\* ~100k tok/s forward-only is my guess at about 3× your 38.3k tok/s training rate; benchmark it.

**Recommendation for v1:**
- No KV cache, `max_new = 128`.
- Remove rows from the batch once they emit eot; expect a 1.5–3× gain.
- Build the cache only if GRPO becomes a repeated experiment. It needs 10 attention caches (2 prelude, 2 core × 3 passes, 2 coda), a 128-key sliding window for L0–L1, and the Limbic state step.

**Generator design (no left padding):**
- Keep a right-padded `(B,512)` buffer filled with zeros, and a cursor `c_b` for each row.
- At each step, run a forward on `ids[:, :max(c)]` under the same bf16 autocast as training.
- Read the logits at position `c_b − 1` for each row, sample, and write the token at `c_b`.

**Parity risks, ranked:**
1. **[BLOCKER] The sampled distribution differs from the trained one.**
   - Preferred: sample at τ = 1.0 with no top-p, no top-k, and no repetition penalty.
   - Otherwise: divide logits by τ in both the policy and reference logprobs, and still use no top-p.
2. **A repetition penalty in rollouts.** Never use one; it gives credit for behaviour the policy didn't produce.
3. Threshold flips (see §1.2).
4. The SDPA path switch at T = 128.
5. Different tensor shapes in generation versus the batched recompute.

**Fix:** set μ = 1, meaning one gradient step per rollout batch. Compute `ratio = exp(logp − logp.detach())` from the same batched training forward. The ratio is then exactly 1, clipping does nothing, and risks 3–5 cannot corrupt it.

**Parity gate before any training:**
- Record the generation-time logprob of each sampled token, then recompute it in the batched forward.
- Report the mean |Δ|, the p99, and the share of rows with any |Δ| > 0.1.
- Real bugs (left padding, an off-by-one position, a missing τ, a BOS mismatch) appear as 0.1–5 nats; float noise is around 1e-3.
- If the gap is real but no bug is found, add a truncated importance-sampling weight `min(π_train/π_gen, 2)`.

**Loss: use Dr. GRPO.**
- Advantage: `A_i = r_i − mean_group(r)`, with no division by std.
- Sum over completion tokens and divide by a constant, `G·P·max_new`. Don't normalise by each sequence's length; that favours long wrong answers and short right ones.
- Add a k3 KL term with β = 0.02–0.04 against the SFT reference, using the same τ.

---

## Q4 — Stage 3 judge and DPO pitfalls

1. **Labels are being wasted.** Nate rates all 80 pairs, but the plan only uses 30.
   - Use the 3A ratings on the 50 locked prompts as the judge holdout: tune on 30, then test once on 50.
   - Stage 3C still compares *different* model outputs on those 50 prompts, so they stay locked with respect to training.
2. **The calibration statistics are weak.**
   - 24 agreements out of 30 has a 95% Wilson interval of about [63%, 90%], and it gets worse after removing ties.
   - Iterating the rubric against the same 30 pairs inflates agreement further.
   - Bar: ≥ 75% on the 50-pair holdout, a Wilson lower bound ≥ 60%, and report the tie rate.
3. **Position bias.** Judge both orders and keep only consistent verdicts.
4. **Length bias.** Compare Spearman(score, length) for the judge and for Nate. Aim for at least 70% of pairs to have a length ratio between 0.67 and 1.5.
5. **Template exploitation.** A rubric that rewards "multi-perspective fairness" also rewards hedging phrases. Compare the top 50 n-grams in chosen versus rejected responses. If phrases like "on the other hand" dominate, the judge is grading boilerplate.
6. **Degenerate rejects can dominate.** With a 16M policy, "coherent vs looping" will be a common pair type. Cap rejected responses flagged for repetition at about 50%.
7. **No repetition penalty when sampling candidates.** Otherwise looping never shows up as a rejected example.
8. **Deduplicate the roughly 2,500 DPO prompts against the 80**, using both n-gram and embedding similarity.
9. **Use DPO plus an RPO-style anchor.**
   - DPO with β = 0.1, plus a per-token-mean NLL term on the chosen response with α = 0.2.
   - Raise α if the chosen log-probability per token falls more than 0.1 nats below the reference.
   - Skip SimPO; it has no reference, so it controls drift less well.
   - Sweep the AdamW LR over {1e-5, 3e-5}.
10. **Sanity gate:** at step 0, the DPO loss must be 0.6931 ± 1e-3. Otherwise there's a numerical mismatch between policy and reference, such as the reference being computed under a different autocast. Hold out 10% of pairs to track implicit-reward accuracy.
11. **Statistical power in Stage 3C.**
    - 50 prompts gives about 40 non-ties. 26/40 has a one-sided p of about 0.04 and a CI of about [49%, 78%].
    - Use 2 samples per model per prompt (100 comparisons, about 30 minutes).
    - Pass if the win rate is ≥ 65% of non-ties *and* the one-sided binomial p < 0.05.

---

## Q5 — Specs and build order

**Infra (before Stage 0)**
- Create the worktree.
- Write `posttrain/common.py` containing `load_step9`, `encode_chat`, `token_logprobs(model, ids, comp_mask, τ)`, `limbic_post_step_frozen`, `eval_all` (covering `val.bin`, philosophy val and the Limbic bars), and the generator.
- Add `tests/test_posttrain_invariants.py` with:
  - (a) A right-pad invariance test: a row's logits alone must match the same row inside a padded batch within bf16 tolerance, with identical firing captured via a Limbic hook. This one test validates the whole padding strategy.
  - (b) A check that the terminal eot label survives masking.
  - (c) A check that the frozen Limbic step leaves its buffers unchanged.
  - (d) The generation/recompute parity gate.

**Stage 0 — approved, with the §1.6 and §1.7 fixes**
- Training settings:
  - Muon, lr 1.2e-3, `wsd` schedule with `decay_ratio` 1.0 and `min_lr_ratio` 0, warmup 300.
  - 150,000,000 tokens, which is 9,155 steps.
  - `adam_mult` 0.5, `limbic_lr_mult` and `micro_lr_mult` 0.25, `micro_muon`, wd 0.035, gradient clip 1.0, bf16.
  - `init_from` Step 9 with moments loaded.
- Mixer: 10 philosophy rows (seed 1) and 22 replay rows (seed 0, from 7,812,480) per step.
- `post_step_update` stays on.
- Evaluate every 1,000 steps on `val.bin` and the full philosophy val set.
- Keep the plan's pass bars. My rough expectation is a philosophy gain of −0.20 to −0.35 nats and `val.bin` drift within ±0.015. Treat both as estimates.

**Stage 1**
- Sequence: `[0] + enc("User: "+p+"\n\nAssistant:") + enc(" "+r) + [0]`.
- Labels: −100 for everything up to the end of the prefix and for the pads. Mask by position.
- Batching: length buckets, padded on the right with 0.
- Loss: summed CE divided by the number of valid tokens in the step.
- Replay: 4 rows per step.
- Optimizer: Muon, lr 3e-4, warmup 100, linear decay to 0, wd 0, fresh state, 2 epochs. Evaluate every 250 steps and keep the best `val_sft`.
- Call `limbic_post_step_frozen` after every step.
- Step-0 sanity: the response loss should be close to the base model's NLL, not about 9.0 (ln 8192).
- Measure termination on 200 prompts rather than 50, and also report a distinct-4-gram/repetition rate.

**Stage 2**
- Generation as described in Q3: τ = 1.0, no truncation, `max_new` 128, μ = 1, Dr. GRPO.
- AdamW: sweep {1e-5, 3e-5, 1e-4} for 50 steps each and pick the largest stable LR. wd 0, clip via `_clip_and_check_grads`.
- Freeze the Limbic as in Stage 1.
- Tasks: the generative curriculum tasks from Q2.
- Evaluate on 500 held-out problems per task, reporting greedy pass@1 and sampled pass@1 (8 samples).
- Parity gate first.
- Add a replay LM loss only if `val.bin` drift exceeds +0.03.

**Ablation — defer until Arm 1 works**
- At least 3 seeds per arm.
- Compare on a Pareto plot of reward gain against `val.bin` drift and KL, not at a fixed step. Arm 2 may simply learn more slowly.
- Add a control arm that freezes the same number of non-Limbic parameters (for example, the coda). Without it, any result could just mean "fewer trainable parameters".

**Stage 3:** as in Q4.

### Privacy and org-context notes (Q-Youth)
- A "frontier judge" is an external service. Sending it prompts and outputs publishes them to the provider. Keep rater notes local, and make sure no participant or youth data ever enters a prompt set.
- Crowd labels in ETHICS (some from Reddit) can encode verdicts on gender, sexuality or identity scenarios that conflict with Safe Spaces and Advocacy. Screen that slice before converting it.
- A 16.5M model will confabulate. Keep it as a research artefact, not something youth interact with.

### Not verified (shell output didn't come back)
Please check these:
- `git diff src/organos/limbic.py`: does the WIP alter the Hybrid forward? Use the worktree regardless.
- Tokenizer:
  - How does it split `"47 385 1000"`?
  - Does split encoding of prefix and suffix equal joint encoding?
  - Does `<|eot|>` map to id 0?
- Does data prep insert id 0 between documents? This is the BOS rationale.
- The contents of the existing `notes/posttrain_plan_audit_opus_2026-11-27.md`.

If you'd like, I can save this audit to `notes/`. I'd look at the existing audit file first and ask before overwriting it.
