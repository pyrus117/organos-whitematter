# Organos-WM 1B proof of concept: context schedule 2K -> 8K -> 16K (draft v1)

2026-12-11

## 0. Status and the decision

This is draft v1, dated 2026-12-11. Nothing in it is built or run yet. It plans how the 1B Organos-WM base model learns longer context during pretraining. That staged run is the proof of concept (PoC) for the 1B model.

Nate's decision, 2026-12-11:

> "OK we plan a 2k stage, then 8k stage and then a 16k stage. This will be the proof of concept for the 1B model."

Reading used here: the 1B pretraining run goes from 2048 to 8192 to 16384 tokens per window, and that staged run is the 1B PoC.

Facts that frame everything else:

- The 1B model does not exist yet. Its architecture is chosen after the 217M Z440 shootout (Arms 1-4) and Phase 2 (`notes/scale250m_finer_grained_moe_plan_2026-12-09.md`).
- Pretraining data is `data_32k_20b`: 20,000,000,579 tokens (mix in `notes/posttrain_wm1b_data_spec_2026-12-11.md`, section 0).
- Engine: `src/organos_wm_torch/` (PyTorch). The context length is a config field: `config.py:13` has `seq_len = 2048`, and nothing hard-codes 2048.
- The 217M model has 64-dim heads (`head_dim = 64`, 12 query heads, 4 KV heads). The 1B head size is not fixed [TK: 1B head dimension, 64 or 128]. It changes the RoPE numbers in section 2.
- Values marked "proposal" are mine. Nate confirms them in section 11.

Who builds from this: the coding agents who will do the code work in section 8. Nate is the owner and the reader who needs the reasons, so each decision below says why.

## 1. Why 16K needs no attention rewrite

Before each step the engine builds a full table of who may look at whom (the attention mask). `strict_causal_cyclic_mask` (`model.py:75`) returns a `(B, 1, T_q, T)` bf16 additive mask per query group. There are 4 groups, each with a local and a global mask. That comes to about 2 x T^2 x 2 bytes per sequence.

The table grows with the square of the window, so doubling the window quadruples the memory.

| Window | Mask memory per sequence |
|---|---|
| 2,048 | ~17 MB |
| 8,192 | ~268 MB |
| 16,384 | ~1.07 GB |
| 131,072 (128K) | ~69 GB |

The 16K row is about a gigabyte per sequence. That fits on a GPU. So 16K needs no attention-kernel rewrite. Far beyond 16K would.

The RoPE position tables are rebuilt on every forward for t+2 positions (`precompute_rope`, `model.py:28`, called for example at `model.py:927` and `model.py:1197`). They grow with the window, not with the square of it, and they need no change except the base value (section 2).

"No rewrite" does not mean "known to fit". VRAM use and speed at 8K and 16K are unmeasured. At 16K one sequence is 16,384 tokens per micro-batch, against 4,096 in the default 217M setting (2 x 2048). The 217M de-risk run (section 7) measures this first.

## 2. RoPE base

RoPE (rotary position embedding) tells attention how far apart two tokens are by rotating each token's query and key vectors by an angle that depends on position. The "base" sets how slowly the slowest rotations turn. If the base is too small for the window, the position signal cannot keep nearby-and-relevant tokens ranked above random ones at the longest distances, and the model cannot make good use of text that far back.

### The finding

`config.py:26` reads `rope_base: float = 50000.0  # extended RoPE base for T=2048-8192`. For 64-dim heads that comment is wrong. By the bound, 50,000 gives about 1,931 usable tokens, not 8,192.

The bound comes from Men et al. 2024, "Base of RoPE Bounds Context Length" (arXiv 2405.14591, NeurIPS 2024). It is the smallest base for which `sum_{i<d/2} cos(m * base^(-2i/d)) >= 0` holds for every distance m up to the window length L (their Eq. 15-16). Their Table 2 is computed for 128-dim heads. I recomputed the bound by grid scan. With 128-dim heads my numbers match their table within about 10%, so the method is sound. Then I ran it for our 64-dim heads.

### The bound goes up and down

The bound is not smooth in the base. As the base grows, the usable length (the longest window for which the bound still holds) jumps up and down. A bigger base can give a shorter usable length. For 64-dim heads, exactly 30,000 gives 1,875 tokens and 40,000 gives 1,806. Exactly 500,000 gives 9,936, but 1,000,000 gives only 6,234.

The paper's Table 2 reports the first base at which a length is reached on a scan. That is a first crossing, and a nearby base can fall back below it. My 128-dim first-crossing values (1.5e4, 2.9e4, 8.4e4 and 2.8e5 for 2K to 16K) still match the paper's (1.6e4, 2.7e4, 8.4e4 and 3.1e5). A safer figure is the smallest base above which every base meets the length.

Usable length by the bound, computed at the exact base (a dash means not listed):

| Base | 64-dim heads (ours) | 128-dim heads |
|---|---|---|
| 50,000 | 1,931 | 5,305 |
| 130,000 | 3,852 | - |
| 500,000 | 9,936 | 18,437 |
| 1,000,000 | 6,234 | - |
| 2,000,000 | 19,504 | - |

Smallest base above which every base meets the length:

| Context | 64-dim heads (ours) | 128-dim heads |
|---|---|---|
| 2K | 7.6e4 | 2.3e4 |
| 4K | 9.9e5 | 5.9e4 |
| 8K | 1.9e6 | 1.8e5 |
| 16K | 2.8e6 | 5.6e5 |

The two recommended bases below (2,000,000 for 64-dim, 500,000 for 128-dim) were checked at their exact values and meet the 16K bound. Both sit a little below the "every base above" figure for 16K, so a neighbouring base is not guaranteed to do the same. That is one more reason to test on the 217M first.

### The bound is cautious

Three pieces of evidence say the bound is conservative:

- The authors say it is not strict. Stacked layers let a model reach past what one layer can. In their experiments the bound approximated real usable context.
- 2K training has worked at 50,000 in every tested config, though the bound gives only about 1,931 usable tokens there.
- SmolLM2 has 64-dim heads and reached 8K with base 130,000 (arXiv 2502.02737). By the bound, 130,000 with 64-dim heads gives about 3,852 usable tokens. A model of our head size worked at about twice that length.

So the bound is a safe guide, and a lower base might also work. The 217M test (section 7) checks this instead of assuming it.

### Recommended per-stage values

Keep 50,000 for the 2K stage, so that stage matches every tested config. Switch once, at the start of the 8K stage, to a base that meets the bound for 16K, and keep it through the 16K stage. Raising the base at a stage switch is the standard "adjusted base frequency" move, and SmolLM2 did it when it switched to 130,000 for its 8K extension.

| Stage | 64-dim heads (the 217M; the 1B if unchanged) | 128-dim heads |
|---|---|---|
| 2K | 50,000 | 50,000 |
| 8K | 2,000,000 (usable about 19,500 by the bound) | 500,000 (about 18,400) |
| 16K | 2,000,000 | 500,000 |

Why one switch: it is one fewer change in the middle of the run, and the 8K stage already trains with the base the 16K stage will use.

Avoid 1,000,000 with 64-dim heads. The bound gives only about 6,234 there, less than at 500,000.

The 217M de-risk run compares two arms: (a) keep 50,000 throughout, and (b) switch to 2,000,000 at the start of the 8K stage. The 217M has 64-dim heads.

Winner metric (proposal, Nate to confirm): the arm with the larger gain on PoC check 1 wins, provided its 2K val loss is not worse than the other arm's by more than the check 2 margin (section 6).

## 3. Data

### What the corpus looks like

Measured on `data_32k_20b/shard_0000.bin`: 500,003,492 tokens in 360,723 documents.

- Document length: p50 645, p90 2,558, p99 11,848 tokens. The longest document is 804,241 tokens.
- Most documents are short, but most tokens sit in long documents.

| Documents longer than | Share of tokens |
|---|---|
| 2,048 | 58.2% |
| 8,192 | 28.4% |
| 16,384 | 16.0% |

Projected to the full 20B (x40, assuming the shard is representative): about 5.7B tokens in documents over 8K, and about 3.2B tokens in documents over 16K.

Long documents concentrate in books and philosophy. `val_philosophy` has a median document of 10,292 tokens. `val_books` has 96% of its tokens in documents over 2,048.

[TK: long-document supply per domain beyond books and philosophy. Measure it before fixing a per-domain quota for the long stages.]

### Why the current sampler fails at long windows

`sample_train_batch` (`train.py:33`) takes random windows from the token stream and ignores document boundaries. At 2K that is fine. At 8K and 16K, most windows would be several short documents joined by EOT (id 0).

The attention masks are segment-aware: attention stops at an EOT. A 16K window made of 20 short documents is really 20 separate short problems. It teaches nothing about long-range text, yet it costs the compute of a 16K window. The long stages need a sampler that knows document lengths.

### The mix in each long stage (proposal)

- 60% of windows are filled by one document at least as long as the window, spread across domains and not only books.
- 40% of windows are the normal short mix, packed.

Why 60/40. ProLong (Gao et al. 2024, arXiv 2410.02660) found that long-only training hurts, and that the best average came at 60% long and 40% short data. More long data steadily lowered short-context scores. Books and code repositories are strong long sources, but should be combined with high-quality short data. SmolLM2 used 40% long documents (8K tokens or more, from DCLM, FineWeb-Edu and Dolma books) and 60% of its stage-4 mix. This proposal follows ProLong's 60/40.

### Supply check

| Stage | Window tokens | Long share needed | Supply |
|---|---|---|---|
| 8K | 1.0B | 60% = 0.6B from documents of 8K or more | ~5.7B |
| 16K | 0.5B | 60% = 0.3B from documents of 16K or more | ~3.2B |

The supply is many times the need, so no repetition is required.

### Reserve a long-document pool

Set the long-document pool aside before the 2K stage starts. Otherwise the 2K stage will have seen the same books and essays in 2K slices, and the long stages would re-read text the model already knows. Building the pool is a scan for EOT positions: seconds per 500M-token shard.

### Evaluation data

`load_long_docs` (`train.py:67`) already pulls documents of `need_len` tokens or more from a val bin, so it can be reused for the long-context checks.

| Val set | Documents | Over 8K | Over 16K |
|---|---|---|---|
| `val_philosophy` | 78 | 49 | 19 |
| `val_books` | 137 | 19 | 14 |

That gives 33 validation documents of 16K or more (19 + 14). The project has 5 val sets and no separate test split, so every PoC number is reported "on the validation split".

## 4. Token budget and compute

### Proposal (Nate to confirm)

The total stays at 20B tokens. The unique-token count does not change.

| Stage | Window | Tokens | Share |
|---|---|---|---|
| 1 | 2K | 18.5B | 92.5% |
| 2 | 8K | 1.0B | 5% |
| 3 | 16K | 0.5B | 2.5% |

The long stages total 7.5%. That is the same order as published extension stages:

- Llama 3 went from 8K to 128K in six stages using about 800B tokens, about 5% of its roughly 15.6T pretraining tokens (arXiv 2407.21783).
- SmolLM2 ran its 8K extension inside the final 75B tokens of its run (arXiv 2502.02737).

Keep tokens per step constant across stages. Each step then sees the same amount of text, so the LR means about the same thing in every stage. For the 217M test: 32,768 tokens per step is 16 x 2K, or 4 x 8K, or 2 x 16K. For the 1B, tokens per step come from the 1B plan [TK: 1B tokens per step].

### Rough compute (estimate)

Attention cost grows with window length, so a token costs more at 8K and 16K than at 2K. The estimate uses the 250M config's attention width of 768 over 16 effective layers and 100-250M active parameters, and ignores the WM second pass. The 1B shape is not set, so treat it as a rough guide only.

- Cost per token against 2K: about 1.3-1.6x at 8K, about 1.6-2.4x at 16K.
- The whole schedule costs about 3-7% more than running the same 20B tokens all at 2K.

## 5. LR schedule and interactions

### The schedule

`lr_schedule_linear` (`optim.py:17`) does a linear warmup and then decays linearly to `min_lr_ratio` (default 0.0) over `total_steps`. If the long stages sit at the end of one run on that schedule, the 16K stage trains at close to zero LR and learns very little.

The fix is a warmup-stable-decay (WSD) shape:

- Warm up, then hold the LR constant through the 2K stage.
- Decay across the 8K and 16K stages.

SmolLM2 did the same: its extension ran inside the final decay. This needs a new schedule function. One continuous LR curve runs across all three stages, with no restart at a switch.

One side effect: under WSD the 2K stage holds the LR flat instead of decaying, so it no longer matches the existing linear-decay runs in LR shape. It still matches them in RoPE base.

### When kv_evict and the MoE freeze happen

- `kv_evict_train_frac` anneals from 0.12 to 0, starting at 75% of steps (`kv_evict_anneal_start = 0.75`).
- The MoE bias update is frozen at 80% of steps (comment on `moe_bias_lr`, `config.py:68`).

With 92.5% of tokens at 2K, both happen inside the 2K stage, before the long stages start. So the long stages train with synthetic KV eviction already off and the expert-load bias already frozen. The post-training spec uses the same two settings for SFT and RL (section 10, items 3 and 4). Whether this is the best setting for long windows is untested.

### Overlap with the cooldown pack

The post-training spec (section 0) says the Nemotron cooldown pack covers the last 10-15% of pretraining and has its own spec. The long stages are the last 7.5%, so they sit inside that window. The 40% short share of the long stages could be the cooldown pack material. That would merge the two plans into one final phase. This is a decision for Nate (section 11).

If they merge, the short share inherits the cooldown rule: anything in the cooldown pack must pass the benchmark decontamination in section 8 of the post-training spec.

## 6. PoC pass/fail checks

Pre-register these before the 1B run, as earlier runs did (for example `PREREG_whitematter_v1.md`). The thresholds are not set yet.

1. **Long context is used.** Use per-position loss on the 33 val documents of 16K or more. Compare the loss on positions 8K to 16K given the full 16K window against the same tokens given only the preceding 2K. Pass if the full window gives the lower loss, with a confidence interval taken over documents. Why: a model can accept a 16K window and still ignore everything but the last 2K. [TK: confidence level and minimum gain]
2. **Short context does not get worse.** Use the 5 val sets at 2K windows. For a clean control, branch at the end of the 2K stage. One branch continues at 2K for the same 1.5B tokens and the same LR. The other runs the 8K and 16K stages. Pass if the long branch is within a set margin of the control on all 5 sets. The control costs 1.5B extra tokens at 2K. [TK: margin in nats]
3. **Passkey retrieval at 4K, 8K and 16K depth.** A short key is hidden in filler text. Score the model's likelihood of the key (teacher-forced), so no generator is needed. [TK: pass level per depth]
4. **Cyclic-to-AR gap at 2K, 8K and 16K.** At T=2048 the 217M Arm 1 gap was 5.72% PPL at 2 passes and 0.050% at 6 passes. The plan's bar was under 0.5%. Record whether the gap grows with length. The exact AR forward (`forward_hidden_autoregressive_exact`, `model.py:1592`) is slow at 16K, so use a subset of documents. [TK: subset size, and how much growth counts as failing]
5. **Limbic criticality readouts stay in their 2K range at 8K and 16K.** The 217M Arm 1 readouts are `lif_kappa` 7.10, `lat_scale` 0.0161 and `slow_scale` 1.488 (85M Round 4: 7.30, 0.0206 and 1.509). That set held when context doubled from 1024 to 2048. Limbic's time constant is about 5,000 tokens (`beta_max = 0.9998`). That is longer than a 2K window and shorter than an 8K or 16K one, so this check has not been tested at those lengths. [TK: tolerance around the 2K values]
6. **Rerun all long-context checks after SFT.** This confirms the 16K ability survives post-training (section 9).

## 7. De-risk on the 217M first

The 217M run is free and local. Run it before committing 1B compute.

- **Start point:** the Arm 1 checkpoint `apex_250m_64exp`, trained at 2K on 500M tokens with base 50,000.
- **Stages:** a short 8K stage then a short 16K stage, for example 100M and 50M tokens (proposal).
- **Two arms:** (a) keep 50,000 throughout; (b) switch to 2,000,000 at the start of the 8K stage. The winner metric is in section 2.
- **Measures:**
  - VRAM and tokens per second at 8K and 16K on the 16 GB RX 9060 XT (unmeasured).
  - Per-position loss gain (check 1).
  - Cyclic-to-AR gap at length (check 4).
  - Limbic readouts (check 5).
  - The RoPE choice.

Time estimate. Arm 1 ran at roughly 5,700 tokens/s (from the 217M plan's progress line: 65.5% at 14:45, finishing about 23:05 on 9 Dec, so about 24 hours for 500M tokens). The two de-risk stages total 150M tokens, about 7.3 hours at that speed. With the long-window slowdown, call it about 12 hours per arm (estimate), or about 24 hours for both.

Where it runs: the Z440, after the current queue. Arm 3 is due about 15:30 on Fri 11 Dec. Arm 4 (block diffusion) is planned after it, due about Sat 12 Dec.

Block diffusion, a code fact: `block_diffusion_mask` builds a local and a global `(B, 1, 2T, 2T)` bf16 mask (`model.py:1207-1208`). If Arm 4 wins and the 1B uses block diffusion, the training layout is 2T, so the 16K stage is 32,768 positions. That is about 4.3 GB of mask per sequence, four times the 1.07 GB at 16K, because memory grows with the square of the length.

## 8. Code work needed (not started)

1. **Stage schedule in the trainer.** Per-stage `seq_len`, batch size, `rope_base` and data source, with one continuous LR curve. Why: today one config means one window length for the whole run.
2. **Warmup-stable-decay LR schedule.** A new function next to `lr_schedule_linear`. Why: the linear schedule would starve the 16K stage (section 5).
3. **Long-document pool builder and a document-length-aware sampler**, with the 60/40 mix. Why: the current sampler builds windows out of unrelated short documents (section 3).
4. **Long-context eval.** Per-position loss buckets and passkey likelihood, reusing `load_long_docs`. Why: these are PoC checks 1 and 3.
5. **Fix `config.py:26`.** Make the value per stage and correct the comment, which is wrong for 64-dim heads.

## 9. Effect on the post-training spec

The edits are made in `notes/posttrain_wm1b_data_spec_2026-12-11.md` (sections 0, 1, 12 and 13).

- **SFT keeps the 2048-token cap per conversation for v1.** Every fit measurement in that spec was made at 2048. ProLong found short instruction data enough for SFT after long-context training. Rows over 2048 are still dropped, never truncated.
- **Raising the SFT cap later** (longer multi-turn chats, long-input summarise tasks) is an option, not part of v1.
- **RL limits are unchanged:** prompt at most 1024 tokens, max_new 512.
- **Check 6 above** confirms the 16K ability survives SFT.
- **Cooldown pack.** The post-training spec treats it as out of scope. This note points out that it overlaps the 8K and 16K stages (section 5).

## 10. What was set aside

128K and 256K were discussed and are not in this plan. Reasons:

- **Memory.** Masks would be about 69 GB (128K) and about 275 GB (256K) per sequence with the current engine.
- **Compute.** About 7-14x per token against 2K at 128K, and about 13-27x at 256K.
- **Data.** Only about 4,200 documents over 128K exist in the 20B, mostly books and philosophy.
- **Precedent.** Gemma 3 held its 1B model to 32K, while the 4B and larger models got 128K (arXiv 2503.19786).
- **Usable context.** RULER shows usable context is usually well below the claimed context, and larger models hold up better (Hsieh et al. 2024, arXiv 2404.06654).

One possible later experiment: carry the Limbic state across 8K windows through `u_init` in `parallel_leaky_scan` (`limbic.py:36`). It is untested at that range.

## 11. Decisions for Nate

Nate to confirm (all are my proposals):

1. Token budget: 18.5B at 2K, 1.0B at 8K, 0.5B at 16K (section 4).
2. The 60/40 long/short mix in each long stage, and reserving the long-document pool before the 2K stage (section 3).
3. RoPE base: 50,000 at 2K, then one switch at the start of the 8K stage to 2,000,000 (64-dim heads) or 500,000 (128-dim heads), kept through the 16K stage, subject to the 217M test (section 2).
4. A warmup-stable-decay LR with the decay spread across the 8K and 16K stages (section 5).
5. Whether the long stages and the Nemotron cooldown pack merge into one final phase, with the 40% short share as the cooldown material (section 5).
6. **Confirmed (2026-12-11):** The 217M de-risk run (`100M` tokens at `8K` + `50M` at `16K`, two RoPE arms) is queued immediately after Arm 4 in `notes/scale250m_finer_grained_moe_plan_2026-12-09.md` (Section 6, item 1).
7. The 1.5B-token control branch at 2K for PoC check 2 (section 6).
8. The winner metric for the two 217M RoPE arms: the larger check 1 gain wins, provided its 2K val loss is not worse by more than the check 2 margin (section 2).

Open `[TK]` items:

1. 1B head dimension, 64 or 128 (sections 0 and 2).
2. 1B tokens per step (section 4).
3. Long-document supply per domain beyond books and philosophy (section 3).
4. PoC thresholds (section 6):
   - Check 1: confidence level and minimum gain.
   - Check 2: margin in nats.
   - Check 3: pass level per depth.
   - Check 4: subset size, and how much growth counts as failing.
   - Check 5: tolerance around the 2K readouts.

## 12. Sources

- RoPE base bound: Men et al. 2024, arXiv 2405.14591 (NeurIPS 2024), Table 2 and Eq. 15-16.
- ProLong: Gao et al. 2024, arXiv 2410.02660.
- SmolLM2: arXiv 2502.02737.
- Llama 3: arXiv 2407.21783.
- Gemma 3: arXiv 2503.19786.
- RULER: Hsieh et al. 2024, arXiv 2404.06654.
- Project files: `src/organos_wm_torch/config.py`, `model.py`, `train.py`, `optim.py`, `limbic.py`; `data_32k_20b/shard_0000.bin` (measured 2026-12-11); `notes/posttrain_wm1b_data_spec_2026-12-11.md`; `notes/scale250m_finer_grained_moe_plan_2026-12-09.md`.
- The RoPE bound table for 64-dim heads and the data length figures were computed in the 2026-12-11 session, not taken from a paper.

## TL:DR

- The 1B pretraining run goes 2K, then 8K, then 16K tokens per window. This is the 1B proof of concept. 16K needs no attention rewrite (about 1.07 GB of mask per sequence), but VRAM and speed are unmeasured.
- `rope_base` 50,000 is too small for 8K and 16K with 64-dim heads (about 1,931 usable tokens by the bound). Keep it for the 2K stage, then switch once at the start of the 8K stage to 2,000,000 (64-dim heads) or 500,000 (128-dim heads). The bound jumps up and down with the base and is cautious, so the 217M test checks it first.
- Long stages need a new sampler (the current one glues short documents together) and a warmup-stable-decay LR (the linear one would starve 16K). Proposed budget: 92.5% / 5% / 2.5% of the 20B, with a 60/40 long/short mix.
- The plan costs about 3-7% more compute than all-2K, which is an estimate. SFT stays at 2048 for v1.
- Nate decides the proposals in section 11. Several thresholds and the 1B head size are `[TK]`.
