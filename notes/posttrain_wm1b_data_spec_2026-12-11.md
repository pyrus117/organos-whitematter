# Organos-WM 1B post-training data spec v1 (draft)

2026-12-11

## 0. Status and scope

This is draft v1, dated 2026-12-11. It covers the data for the three post-training stages of the planned model, which has about 1B total parameters and about 100-250M active parameters:

- Stage 1: SFT (supervised fine-tuning, meaning training on example conversations).
- Stage 2: verifiable RL with Dr. GRPO (the model tries answers and gets rewarded when a checker says they are right).
- Stage 3: preference tuning, which only starts if a gate is passed (section 7).

Facts that frame everything else:

- The 1B model does not exist yet. Its architecture is chosen after the 217M Z440 shootout (Arms 1-4) and Phase 2 (`notes/scale250m_finer_grained_moe_plan_2026-12-09.md`).
- Base pretraining is planned on `data_32k_20b`: 20,000,000,579 tokens. The mix is fineweb_edu 46%, stack_edu 15%, finemath 12%, books 10%, sci_med 8%, philosophy 5%, legal 4%.
- Engine: `src/organos_wm_torch/` (PyTorch).
- Tokenizer: `data_32k_20b/tokenizer_32k.json`, SHA-256 `c3503effb35dc32fa279b8a4a097f7449e2ef4b6cde59c2f80c16600cd0bff83`, vocab 32,768, digits split one per token.
- This spec builds on `notes/posttrain_plan_draft_2026-11-27.md`, `notes/posttrain_plan_audit_opus_2026-11-27.md`, and the Step 10 results on the 16.48M model (worktree `/home/nate/Projects/organos-posttrain`, `notes/step10_stages0_to_2_results_2026-11-28.md`, `notes/step10_stage3a_calibration_2026-11-28.md`).

Out of scope: the Nemotron cooldown (annealing) pack for the last 10-15% of pretraining. That has its own spec. The one link between the two: anything that goes into the cooldown pack must also pass the benchmark decontamination in section 8. The cooldown also overlaps the 8K and 16K pretraining stages, so read it together with `notes/wm1b_context_schedule_plan_2026-12-11.md`.

Who builds from this: the coding agents who will write `scripts/build_sft_wm_v1.py` and the RL task pool. Nate is the owner and the reader who needs the reasons, so each decision below says why.

## 1. What changes from the Step 10 (16.48M) plan, and why

1. **Context goes from 512 to 2048 tokens.** The length cap is now 2048 total tokens per conversation. Rows over the cap are dropped, never truncated. A cut-off conversation would teach the model to stop mid-thought. The base model is now planned to be pretrained up to 16K (2K, then 8K, then 16K; see `notes/wm1b_context_schedule_plan_2026-12-11.md`). SFT stays at 2048 on purpose for v1. Every fit measurement in section 2 was made at 2048, and ProLong (arXiv 2410.02660) found that short instruction data was enough for SFT after long-context training.
2. **The tokenizer now has real chat tokens.** In `tokenizer_32k`:
   - id 0 `<|endoftext|>`, id 1 `<|pad|>`, id 2 `<|im_start|>`, id 3 `<|im_end|>`, id 4 `<|system|>`, id 5 `<|user|>`, id 6 `<|assistant|>`, id 7 `<|think|>`, id 8 `<|/think|>`.
   - ids 9-12 are tool-call and tool-response tokens, ids 13-14 are code, ids 15-17 are FIM, ids 18-63 are reserved.
   - The Step 10 blocker "id 0 is eot, pad, stop and BOS at once" goes away. Pad is id 1 and the assistant stop token is `<|im_end|>` (id 3).
   - Caveat: the 20B pack has 0 special-ID leaks, so ids 2-17 were never seen in pretraining. Their embedding rows are untrained (see section 10).
3. **The WM engine isolates documents.** `compute_segment_and_reset()` in `src/organos_wm_torch/model.py` starts a new segment after every id 0. Attention masks are segment-aware and the Limbic leaky scan resets on that mask. So packing several conversations into one 2048 row, separated by id 0, should be contamination-free.
   - This must be proven by a test before it is used (section 10).
   - The reason for caution: Cyclic WhiteMatter splits query positions into g=4 interleaved groups by absolute position in the row (`model.py` line 1037: positions q, q+4, q+8, ...) and puts a learned dummy token at the start of the row. A conversation packed at offset 1501 is therefore grouped differently from the same conversation alone.
4. **The model is about 60x bigger.** Open-ended chat may now clear the coherence floor that sank Stage 3A at 16M. There, 40% of responses hit max_new mid-sentence and 36.3% tripped the 4-gram repetition check. Judge agreement on the locked holdout was 22/37 = 59.5%.
5. **Correction to the earlier 2026-12-11 chat advice.** The Nemotron post-training sets are less central than first suggested, because most Nemotron reasoning data is far longer than 2048 tokens (measured in section 2). The SFT backbone becomes `HuggingFaceTB/smol-smoltalk`, which was built for small models and used in Step 10. Nemotron slices are added where they fit.

## 2. Measured: what fits in 2048 tokens

Measured 2026-12-11 with `tokenizer_32k`, chat template rendered, random samples. "Fits" means the rendered conversation is at most 2048 tokens.

| Source | Sample | Mean tokens | p50 | p90 | Fits <=2048 |
|---|---|---|---|---|---|
| `nvidia/Nemotron-Post-Training-Dataset-v1`, chat split (reasoning=off, generator Qwen3-235B-A22B, prompts from lmsys-chat-1m) | 3,000 rows, shard 0; 1,000 rows, shard 4 | - | 451 / 415 | 1,904 / 1,946 | 90.9% / 90.9% |
| `nvidia/Nemotron-Post-Training-Dataset-v1`, math split (reasoning=on, DeepSeek-R1-0528) | 1,000 rows | - | 12,475 | 26,936 | 0.9% |
| `nvidia/Nemotron-Post-Training-Dataset-v1`, stem split (reasoning=on, DeepSeek-R1-0528), think block kept | 1,000 rows | - | 1,450 | 4,582 | 65.7% |
| Same stem rows with the `<think>...</think>` block stripped | 1,000 rows | 320 | 303 | 441 | 100% |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4`, response-length-control split, `reasoning_content` field dropped | 1,500 of 6,305 rows parsed from the first 40 MB | - | 322 | 1,105 | 96.9% |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4`, chat split | First row only: one assistant turn was 36,000+ characters | - | - | - | Not measured. The file is 24.7 GB for 167,112 rows (about 147 KB per row), so assume mostly too long |
| `HuggingFaceTB/smol-smoltalk` | 2,000 rows | 915 | 891 | 1,344 | 98.4% (assistant tokens are 71% of all tokens; about 60% of rows have 3 user turns) |
| `nvidia/OpenMathInstruct-2`, train_1M (problem + solution) | 1,000 rows | 463 | 403 | 847 | 100% (solution p50 324, p90 754; problem_source: 82% augmented_math, 14% augmented_gsm8k, 2% gsm8k, 2% math) |
| `nvidia/Nemotron-RL-ReasoningGym-v1` prompts | All 15,000 rows, 104 tasks | - | 125 | 402 | 96.7% fit <=1024 |

Not measured: `nvidia/Nemotron-Post-Training-Dataset-v2`. It is gated and this laptop has no Hugging Face token. The researcher's read of its card:

- Licence: CC-BY-4.0 "predominantly", with a per-row licence field. A small WildChat slice is ODC-BY.
- Generators: DeepSeek-R1-0528 (5.7M), Qwen2.5-14B-Instruct (3.9M), Qwen2.5-32B-Instruct-AWQ (1.0M), Qwen3-30B-A3B (628k), Qwen3-235B-A22B (628k).
- Categories include math 239k, code 175k, stem 355k, chat 628k, and about 5M multilingual (ja, de, it, es, fr).
- The card warns that models trained on it may be subject to the Qwen and DeepSeek licence terms.

Lesson: reasoning-on Nemotron data only fits if the reasoning block is stripped. Reasoning-off data and stripped data fit well.

## 3. Chat format (the data contract)

Decision: use a ChatML-compatible layout. Every piece of the template is one atomic special token, so there is no BPE ambiguity around role names.

```
[0] <|im_start|><|system|>{system}<|im_end|>        (only if the source has a non-empty system prompt)
    <|im_start|><|user|>{user turn}<|im_end|>
    <|im_start|><|assistant|>{assistant turn}<|im_end|>
    ... more turns ...
[0]
```

- No newlines between template tokens. Content starts right after the role token, like a document starting right after id 0 in pretraining.
- The leading id 0 acts as BOS and as the document separator when packing. The trailing id 0 closes the conversation.
- Special tokens are inserted as ids, never by encoding their strings. Drop any row whose text contains a literal special-token string (regex `<\|[a-z_/0-9]+\|>`). The reason: user text must never be able to forge a turn boundary.
- Loss mask: build it by position, never by token id. Train on assistant content tokens and on the `<|im_end|>` that closes each assistant turn. Mask (-100) everything else: the BOS, system and user turns, the `<|im_start|><|assistant|>` header, and the trailing id 0. For Nemotron rows with `metadata.train_turns_mask`, train only the assistant turns it marks.
- Generation stops on `<|im_end|>`. At inference the prompt ends with `<|im_start|><|assistant|>`.
- Final answers that can be checked go in `\boxed{...}` (math, procedural, logic). The big external sources (OpenMathInstruct-2, Nemotron RL math, ReasoningGym prompts as used by NVIDIA) already use `\boxed{}`, and FineMath in pretraining contains it. Our own Step 10 generators (`verifiers.py`, which used "Answer: ...") are code we control, so they switch format in one place.
- `<|think|>` and `<|/think|>` are not used in v1 (see section 5).

## 4. Stage 1 SFT (v1, "no-think"), staged general-first

### Why this shape

- SmolLM2-135M and 360M got SFT on a filtered SmolTalk, with complex tasks and hard Magpie-Ultra examples removed "to better align with the models' capacity" (arXiv 2502.02737). SmolLM2 1.7B used 2 epochs at lr 3e-4.
- Tulu 3 SFT used 939,344 samples for 2 epochs, and longer did not help (arXiv 2411.15124).
- MobileLLM-R1 (arXiv 2509.24945) found staged SFT (general first, then reasoning) beat joint training.

### Size

- Target for v1: about 250,000 conversations, about 150M tokens per epoch (about 100M assistant tokens), 2 epochs.
- Scale-up rule: grow toward 400,000 only if `val_sft` loss is still falling at the end of epoch 2 and the 5-domain forgetting drift is inside its PREREG bar.
- Compute: at the 217M Arm 1 speed of 5.73k tok/s, 2 epochs (300M tokens) would take about 14.5 hours. The 1B model will be slower. [TK: measured 1B tok/s once the preset exists]

### Mix

Share is of conversations. Token estimates use measured means where available.

| Bucket | Share | Conversations | Sources | Notes |
|---|---|---|---|---|
| A. General chat and instructions | 40% | 100,000 | smol-smoltalk about 70,000; Nemotron-Post-Training-Dataset-v1 chat (reasoning=off, English only) about 30,000 | Nemotron v2 chat (approved) can replace part of the Nemotron v1 slice after the same filters, once inspected |
| B. Instruction-following constraints | 7% | 17,500 | smoltalk smol-constraints about 10,000; Nemotron-SFT-Instruction-Following-Chat-v4 response-length-control, `reasoning_content` dropped, about 7,500 | smol-constraints was already 10-gram decontaminated vs IFEval by its authors; we re-run ours anyway |
| C. Math, short worked solutions | 15% | 37,500 | OpenMathInstruct-2 rows with problem_source in {gsm8k, augmented_gsm8k} about 25,000; smoltalk metamathqa-50k about 12,500 | Prefer GSM8K-level problems, because the base is weak (20B tokens). Solutions capped at 768 tokens |
| D. Procedural format priming | 5% | 12,500 | Our syllogism and arithmetic generators at easy levels (L1-L2) and reasoning-gym easy settings, answer in `\boxed{}` | Purpose: teach the answer format before RL. Seeds disjoint from RL train and RL held-out |
| E. Science and knowledge explanations | 10% | 25,000 | Nemotron-Post-Training-Dataset-v1 stem with the `<think>` block stripped (mean 320 tokens) | Drop rows whose visible answer is empty or points back at hidden reasoning ("as shown above", "from the analysis") |
| F. Philosophy and ethics | 8% | 20,000 | Rows from A's sources selected by the Step 10 PHIL_KW regex (`scripts/build_sft_data.py` in the posttrain worktree) | Project focus; matches the philosophy val domain |
| G. Summarise and rewrite | 7% | 17,500 | smoltalk smol-summarize, smol-rewrite | Copy-heavy tasks suit small models |
| H. Code | 5% | 12,500 | smoltalk self-oss-instruct, short Python only | Base has 15% Stack-Edu; keep code SFT small |
| I. Safety and identity | 3% | 7,500 | Nemotron-SFT-Safety-v2 (reasoning stripped) about 7,000; about 500 templated identity examples | Identity examples say the model is Organos, a small research model |

Multi-turn target: at least 15% of conversations with 2-4 user turns. `smol-smoltalk` alone is about 60% multi-turn, so this is met.

### Filters

Apply these to every row, in this order. Log a drop count for each.

1. **Length.** Rendered length at most 2048 tokens. Drop, never truncate.
2. **English only.** Run language-ID on user and assistant text. Nemotron v2's roughly 5M multilingual rows are excluded.
3. **Strip reasoning.** Remove `<think>...</think>` blocks and `reasoning_content` fields. Drop the row if the visible answer is then empty or under 8 tokens. Buckets C and D and short-answer tasks are exempt, because short is fine there.
4. **Empty user content.** Drop rows with empty user content. Some Nemotron chat and code prompts must be fetched from external sources, and we do not fetch them.
5. **Teacher self-identification.** Drop assistant turns that name themselves as another model or company (Qwen, Alibaba, DeepSeek, OpenAI, ChatGPT, GPT-4, Claude, Anthropic, Llama, Meta AI, Gemini, Gemma, Kimi, Nemotron, NVIDIA) in a self-identity sentence ("I am", "I'm", "as an AI developed by").
6. **Literal special-token strings** (section 3).
7. **Basic PII scrub.** Drop rows with email addresses or phone-number patterns. Nemotron v1 chat prompts come from real lmsys-chat-1m user chats.
8. **Exclusions by type.** Tool or function calling, agentic and SWE traces, ARC-AGI, long-context, vision, tables, and giant markdown dumps in bucket A.
9. **Exact dedup.** Normalise the first user turn (lowercase, collapsed whitespace) and keep one row per value.
10. **Benchmark decontamination** (section 8).

### Identity-term screen

Keep the Step 10 screen narrow. Apply it only to crowd-labelled moral-judgement sets (for example `moral_stories`, ETHICS), if any are used. Do not keyword-drop identity terms (gay, transgender, religion, race, and so on) from general sources. Doing that would leave the model unable to discuss those topics at all.

## 5. Stage 1b, optional "think" arm (experiment, not default)

Why it is optional. The evidence says long reasoning traces tend to hurt small models:

- arXiv 2502.12143 found that models of 3B and under learn better from short chain-of-thought than long. The long-minus-short gap was -4.7 at Qwen2.5-0.5B.
- arXiv 2506.07712 found long-CoT SFT degraded small models (Qwen2.5-0.5B 14% to 11%, not recovered at 220k examples without RL).
- MobileLLM-R1 made long CoT work at 140M-950M, but with 4.2T pretraining tokens and millions of 32k-context traces. That is far beyond this project's 20B tokens.

The arm:

- After Stage 1a, train on about 50,000 examples. Each has a `<|think|>...<|/think|>` block of at most 768 tokens, total at most 2048 tokens, then the visible answer with `\boxed{}`.
- Candidate sources are rows whose reasoning fits the cap. Examples: IF-Chat-v4 length-control `reasoning_content` [TK: measure its reasoning length], and OpenMathInstruct-2 solutions re-wrapped as thinking.
- Compare 1a-only against 1a+1b on the procedural held-out pass@1 and on GSM8K.
- Default: skip, unless Stage 2 stalls.

## 6. Stage 2 verifiable RL (Dr. GRPO) task pool

### Evidence

- GRPO gains exist at 0.5-1.5B (arXiv 2503.16219).
- arXiv 2604.06298 found that training on easier problems matched full-dataset accuracy in about 45% of the steps. Adding MATH Level 4-5 lowered a 0.5B model's Level 1-3 accuracy.
- Olmo 3 removes prompts solved more than 62.5% of the time and drops zero-variance groups.
- No study found covers RLVR on a from-scratch model with 20B pretraining tokens and 100-250M active parameters. Treat every expectation as an upper bound.
- Step 10 on 16.48M: syllogism_l1 greedy went from 76.8% to 98.0%, syllogism_l2 from 89.8% to 98.2%, and arith_l1 from 11.8% to 15.2%.

### Task sources

1. **Our own generators** from the posttrain worktree's `src/organos/posttrain/verifiers.py`: `generate_syllogism` levels 1-3 (with unseen nouns for held-out) and `generate_arithmetic` levels 1-3. Port them to the 32K tokenizer and `\boxed{}` answers. Digits are now single tokens, which may help arithmetic.
2. **The reasoning-gym library** (github `open-thought/reasoning-gym`, Apache-2.0). NVIDIA's `Nemotron-RL-ReasoningGym-v1` snapshot (CC-BY-4.0, 15,000 rows) has 104 tasks.
   - Use the library to generate fresh instances with our own recorded seeds.
   - Use the Nemotron file as the task menu and a format reference.
   - Keep tasks with prompt at most 512 tokens and answer at most 64 tokens.
3. **GSM8K train** (`openai/gsm8k`, MIT, 7,473 problems), only if the SFT model's pass@8 is above 0 on at least 20% of a 500-problem calibration sample. Otherwise defer. GSM8K test (1,319) is evaluation only.

Excluded:

- `nvidia/Nemotron-RL-Math-v2`: 7,732 olympiad-level problems with an LLM-judge verifier. A 1B model would score all zeros.
- Any task needing an LLM judge.
- NeMo Gym agentic, tool and SWE environments.

### Curriculum

- Measure per-task pass@8 on the SFT model. Pass@8 is the share of problems solved at least once in 8 tries.
- Train on the tasks and difficulty levels whose pass@1 sits between 0.2 and 0.6. Below that there is almost no reward to learn from. Above it there is little left to learn.
- Re-measure every 100 steps and promote levels as accuracy rises.
- Drop zero-variance groups and resample, as Step 10 did. A group where every try scores the same gives no learning signal.

### Prompt and rollout

- Same chat template. The user turn ends with "Put your final answer in \boxed{}."
- Prompt at most 1024 tokens, max_new 512.

### Reward

- 1 if the normalised content of the last `\boxed{}` matches the answer, else 0.
- The completion must end with `<|im_end|>`.
- Minus 0.3 if any 4-gram repeats 3 or more times (the Step 10 rule).
- No separate format reward.

### Held-out

500 problems per task from unseen seeds (and unseen nouns for syllogisms). Generate them once, write them to a sealed file, and never train on them.

## 7. Stage 3 preference data (gated)

### Gate

Do not build any Stage 3 data until both checks pass. The first check uses the 80 locked prompts in `prompts/stage3_gold_80.jsonl` (posttrain worktree; 30 tune + 50 holdout).

1. The Stage 2 model, sampled at tau=0.7 with no repetition penalty, must have at most 10% of responses hitting max_new and at most 10% tripping the 4-gram repetition check. Step 10 at 16M scored 40% and 36.3%.
2. The judge must then pass the Step 10 bar: at least 75% agreement on the 50 holdout pairs AND a Wilson lower bound of at least 60%.

### Data options, in order

1. **Off-policy public pairs first** (no judge, no external calls): `HuggingFaceTB/smoltalk2` Preference config, `llama_3.1_tulu_3_8b_preference_mixture_no_think` (230,501 pairs), filtered by the same length, English and identity filters. SmolLM3 used APO on 447k pairs. [TK: confirm the licence of this subset; smoltalk2 says existing datasets keep their original licences, and Tulu 3 preference data is ODC-BY with third-party model terms.]
2. **On-policy pairs scored by the calibrated judge**, only if option 1 fails to beat Stage 2 on Nate's blind A/B.

### Privacy

On-policy judging sends prompts and model outputs to the judge provider. Prompts are public or synthetic. Never put personal data in them. Rater notes stay local.

## 8. Splits, decontamination and sealing

This follows the `ml-data-and-splits` procedure. Decontamination means removing training rows that overlap with test material, so a good score cannot come from memorised answers.

- **Group key:** hash of the normalised first user turn. Split by group, so the same prompt never lands in both train and val. Example: Nemotron prompts that have both reasoning-on and reasoning-off versions.
- **`val_sft`:** 2% of conversations, stratified by bucket, about 5,000 conversations. Used for checkpoint choice.
- **Test** (never printed, read only by the eval harness): the benchmark suites (IFEval, GSM8K test, ARC-Easy, ARC-Challenge, HellaSwag val, PIQA val, MMLU test), the RL held-out files, and the 80 gold prompts.
- **Benchmark decontamination:** 13-gram overlap between each SFT row (user and assistant text) and every benchmark item in the test list. Drop a row on any hit. Report counts per source and per benchmark. For context, Tulu 3 used 8-gram matching on prompts with a 50%-of-tokens threshold, and SmolLM2 used 10-gram vs IFEval. 13-gram with drop-on-any-hit is the stricter, simpler choice here.
- **Pretraining val decontamination:** run `scripts/check_corpus_disjoint.py` (64-gram, the project's existing rule) between the tokenised SFT stream and each of the 5 `val_*.bin` files (fineweb, philosophy, code, math, books). Report the overlap share and remove hit rows.
- **RL:** train and held-out instances come from disjoint seeds by construction. Also exact-match check the held-out questions against SFT bucket D.
- **Seal:** `mlguard seal data-sft-wm-v1 <val_sft file> <manifest>`, plus a separate seal for the RL held-out files. After sealing, test data is read only through the eval harness.

## 9. Licence and provenance

| Source | Licence | Teacher / provenance notes |
|---|---|---|
| `HuggingFaceTB/smol-smoltalk` | Apache-2.0 | Built from SmolTalk. Smol-Magpie-Ultra parts were generated with Llama-3.1-405B-Instruct (whether Llama terms attach is unclear) |
| `HuggingFaceTB/smoltalk` subsets (smol-constraints, smol-summarize, smol-rewrite, self-oss-instruct, metamathqa-50k) | New subsets Apache-2.0; others keep their original licence | Check each subset's origin before any weights release |
| `nvidia/Nemotron-Post-Training-Dataset-v1` | CC-BY-4.0 | Responses from DeepSeek-R1-0528 (24.6M) and Qwen3-235B-A22B (1.06M); chat prompts from lmsys-chat-1m |
| `nvidia/Nemotron-Post-Training-Dataset-v2` (approved for Nate) | CC-BY-4.0 predominantly, per-row field | Card warns of Qwen and DeepSeek licence terms |
| `nvidia/Nemotron-SFT-Instruction-Following-Chat-v4` | OpenMDW-1.1 | Generated with Kimi-K2.6, Gemma4-E4B-it, Qwen3.5-397B-A17B; prompts from WildChat-1M (ODC-BY) and LMArena (CC-BY-4.0) |
| `nvidia/OpenMathInstruct-2` | CC-BY-4.0 | Solutions generated with Llama-3.1-405B. The Llama 3.1 licence asks that models trained on its outputs carry "Llama" at the start of the name. [TK: confirm wording before any release] |
| `nvidia/Nemotron-SFT-Safety-v2` | CC-BY-4.0 / Apache-2.0 / MIT mix | Per-row licence |
| `nvidia/Nemotron-RL-ReasoningGym-v1` | CC-BY-4.0 | Procedural, no teacher |
| reasoning-gym library | Apache-2.0 | Procedural |
| `openai/gsm8k` | MIT | Human-written |

Rule: every output row carries `source`, `source_revision` (the Hugging Face commit SHA pinned at download), `licence`, `teacher` and `bucket`.

Why this matters: a private research model can use all rows. If the weights are ever published, one filter on `licence` and `teacher` produces a clean build. Examples: no Llama-teacher rows, no CC-BY-SA rows, no Qwen/DeepSeek-teacher rows.

## 10. Trainer contract (data-side invariants the SFT/RL code must honour)

1. **Loss normalisation.** `model.chunked_cross_entropy()` in `src/organos_wm_torch/model.py` sums the cross-entropy (masked -100 labels are ignored) but divides by b*t, which counts all positions. SFT and RL code must instead divide the summed loss by the number of unmasked labels in the whole optimizer step, across micro-batches. Otherwise short conversations and padding change how much each real token counts.
2. **Packing gate.** Before packing, a test must show that a conversation's logits alone match the same conversation packed at offsets 0, 1, 2, 3 and one large offset such as 1501. That covers every position mod 4, because WhiteMatter's g=4 interleaved groups depend on absolute position. The match must be within bf16 tolerance, with Limbic state compared too.
   - If only offsets that are multiples of 4 pass, pack with conversation starts aligned to multiples of 4. Insert id-1 pads after each trailing id 0. They fall in their own segment and are masked.
   - If it fails outright, use one conversation per row, length-bucketed, right-padded with id 1, pads masked. Never left-pad.
   - If the 1B preset uses feedforward WhiteMatter (`ff_wm`, 1 pass) instead of cyclic, the grouping issue does not apply, but the test still runs.
3. **`kv_evict_train_frac = 0`** during SFT and RL. Synthetic KV eviction adds segment boundaries mid-conversation.
4. **MoE bias.** Freeze the DeepSeek-V3-style bias updates (`update_moe_biases_` with `bias_lr_scale` 0) by default, so chat-format token statistics do not re-target expert load. Log per-expert load on `val_sft` and revisit only if imbalance appears.
5. **New special-token rows.** Ids 2-6 (and 7-8 if Stage 1b runs) were never trained. Before SFT step 0, set their embedding rows and head columns to the mean of the trained rows. This is our own choice, because the research pass found no documented procedure. Step-0 check: report the loss on `<|im_end|>` targets separately and watch it fall.
6. **Limbic carried state.** `u_init=None` for every row. The EOT reset handles packed rows.
7. **Generation for RL.** Use the right-padded cursor generator, tau=1.0, no top-p, no top-k and no repetition penalty. Run a logprob parity gate before step 0. These are the Step 10 invariants (`notes/posttrain_plan_audit_opus_2026-11-27.md`).
8. **Train-vs-decode mismatch.** The cyclic WhiteMatter training forward is a 2-pass approximation of true autoregressive decoding.
   - In the 217M Arm 1 run (`apex_250m_64exp`), the 2-pass cyclic-to-AR perplexity gap at T=2048 was 5.72% (0.050% at 6 passes).
   - Generating text one token at a time is autoregressive by nature. So RL logprobs used for training must come from the same forward as generation, or pass the parity gate with the cyclic forward.
   - The engine has `model.forward_hidden_autoregressive_exact()`, a token-by-token parity checker for cyclic_wm. It has no AR text generator yet. The only generator is `generate_block_diffusion()`.
   - Stage 2 needs an AR generator written first. This also argues for checking the 1B preset's AR parity before Stage 2.

## 11. Build outputs

Script to write: `scripts/build_sft_wm_v1.py`. It covers download with pinned revisions, filters, buckets, splits, decontamination and tokenising. The download is a committed script, not a one-off command. A failed download stops the build. No substitute data is used.

Outputs (location [TK: local path vs /mnt/organos on Z440]):

- `sft_wm_v1/train.jsonl` and `sft_wm_v1/val.jsonl`: rendered messages plus `source`, `source_revision`, `licence`, `teacher`, `bucket`, `group_key`.
- `sft_wm_v1/train_ids.bin` (uint16 token ids), `sft_wm_v1/train_mask.bin` (uint8 loss mask), `sft_wm_v1/train_index.npy` (conversation offsets). The same three files exist for val.
- `sft_wm_v1/manifest.json`: per-bucket and per-source counts, token counts (total and assistant), drop counts for every filter, decontamination hit counts, the tokenizer SHA-256, and the sha256 of every output file.
- A data card in the `ml-data-and-splits` format.

Look at the data. Print 20 random train and 20 random val conversations, decoded with the loss mask shown (masked text dimmed or bracketed). Write down what was seen.

Loader check: at run start, the trainer prints and asserts conversation and token counts against `manifest.json`.

## 12. What the data is evaluated with

- `val_sft` assistant loss, for checkpoint choice.
- Forgetting: 5-domain val NLL (fineweb, philosophy, code, math, books) before vs after each stage. The bars go in the PREREG.
- Termination: the share of 200 val prompts that end with `<|im_end|>` before max_new. Target: at least 95%. Also the 4-gram repetition rate.
- Benchmarks that are informative at this size: IFEval, ARC-Easy/Challenge, HellaSwag, PIQA. GSM8K is likely near the floor but is tracked.
  - For scale, the SmolLM2-135M model cards report (not independently verified): HellaSwag 42.1, ARC 43.9, PIQA 68.4, GSM8K 5-shot 1.4, Winogrande 51.3 against a 50 chance level. The instruct model scored IFEval 29.9.
  - Olmo 3 found standard suites "too difficult" for a 1B/100B-token model and used bits-per-byte on held-out text. That matches this project's 5-domain NLL.
- Procedural held-out pass@1 (greedy and sampled) per RL task.
- The long-context checks from `notes/wm1b_context_schedule_plan_2026-12-11.md` (its checks 1, 3, 4 and 5: per-position loss on long validation documents, passkey likelihood, the cyclic-to-AR gap at length, Limbic readouts) are rerun after SFT to confirm the 16K ability survives.

## 13. Open items for Nate

1. Run `hf auth login` (or set `HF_TOKEN`) on whichever machine builds the data, so the approved `nvidia/Nemotron-Post-Training-Dataset-v2` can be measured the same way. This laptop has no token, so v2 is unmeasured.
2. Nemotron-CC-v2.1 and Nemotron-Pretraining-SFT-v1 are still pending manual approval. They affect the cooldown pack, not this spec.
3. Will the 1B weights ever be published? If yes, the licence and teacher columns decide which rows stay (section 9).
4. Stage 1b think arm: default skip. Decide after Stage 2.
5. Where to build and store the data: the laptop, or Z440 LXC 110 (`/mnt/organos/...`).
6. Whether to raise the SFT length cap above 2048 later (longer multi-turn chats, long-input summarise tasks); not v1.

## 14. Sources

- SmolLM2: arXiv 2502.02737. Tulu 3: arXiv 2411.15124. Olmo 3: arXiv 2512.13961. MobileLLM-R1: arXiv 2509.24945. Nemotron Nano 2: arXiv 2508.14444. Qwen3: arXiv 2505.09388.
- Small models and long CoT: arXiv 2502.12143; arXiv 2506.07712.
- Small-scale RL: arXiv 2503.16219; arXiv 2604.06298. Reasoning Gym: arXiv 2505.24760.
- Dataset cards on Hugging Face for every dataset named in section 9, read 2026-12-11.
- Project notes: `notes/posttrain_plan_draft_2026-11-27.md`, `notes/posttrain_plan_audit_opus_2026-11-27.md`, `notes/scale250m_finer_grained_moe_plan_2026-12-09.md`, `notes/wm_v1_results/FINAL_CAMPAIGN_REPORT.md`. In the posttrain worktree: `notes/step10_stages0_to_2_results_2026-11-28.md` and `notes/step10_stage3a_calibration_2026-11-28.md`.

## TL:DR

- Post-training has three stages: SFT on about 250,000 short chat conversations (2 epochs, about 150M tokens per epoch), verifiable RL on procedural tasks, and preference tuning that only runs if a gate passes.
- Every conversation must fit in 2048 tokens. Rows that don't fit are dropped, never cut. Reasoning blocks are stripped, because most Nemotron reasoning data is far too long.
- The backbone is `HuggingFaceTB/smol-smoltalk`, with Nemotron slices where they fit. Answers that can be checked use `\boxed{}`.
- Test data is sealed. Training rows with a 13-gram overlap with any benchmark item are dropped.
- Before packing several conversations per row, a test must prove it doesn't change the model's outputs. Loss is divided by the count of unmasked labels, and the new chat-token rows start from the mean of the trained rows.
- Open: `hf auth login` for the v2 measurement, whether weights get published, the Stage 1b decision, and where the data lives. The 1B speed and two licence checks are marked `[TK]`.
