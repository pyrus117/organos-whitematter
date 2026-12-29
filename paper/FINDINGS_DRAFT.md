# Organos and WhiteMatter: An Audited Empirical Study of Shared-KV Transformers and Persistent Limbic State

- **Author:** Nate Farrow (Independent Researcher, New Zealand)
- **Contact / ORCID:** https://github.com/pyrus117 · ORCID: https://orcid.org/0009-0002-2139-9148
- **Date:** 2026-12-20 (Preprint prepared for Zenodo publication; License: CC-BY-4.0)
- **Code & Evidence Archive:** https://github.com/pyrus117/organos-whitematter · Zenodo DOI: https://doi.org/10.5281/zenodo.25768043
- **Scope & Programme Closure:** This report documents the full Organos and Organos-WM experimental programme in this repository through its conclusion on 2026-12-20. The planned 1B-parameter pretraining run was not executed; the programme concludes at 50M–217M training scale plus 50M–1B GPU inference benchmarks so the verified systems results, mechanistic probes, and negative findings can be shared cleanly with the research community. Follow-up hippocampal experiments in the separate `organos-wm-v2` repository are outside the primary claim set, except for the 3-seed paired-difference standard deviation measured at 50M scale in `organos-wm-v2-ternlimbic1`, cited explicitly to calibrate single-seed uncertainty.
- **Machine-Verified Traceability:** Every numeric claim in this document is extracted from primary result files and verified by `paper/evidence/evidence.py --check-draft paper/FINDINGS_DRAFT.md` (written to `paper/evidence/findings_verified.json`). All 13 tables are generated directly by `paper/evidence/evidence.py` (`paper/evidence/tables.md`).
- **Units & Sign Convention:** Validation loss is cross-entropy in nats (lower is better). Unless otherwise stated, a difference is "Organos arm minus control", so a negative difference means the Organos arm has lower (better) loss.
- **AI Assistance:** Google Gemini 4 Neon (Google, 2026) and Anthropic Claude Opus 5.5 (Anthropic, 2026) were used to assist with research, planning, experiment setup, and results interpretation.

---

## Abstract

I report an audited, end-to-end empirical investigation of **Organos** and **Organos-WM**, a series of language-model architectures built on consumer and single-accelerator hardware (16.48M to 342.5M parameters) to test two main ideas: (1) adapting **WhiteMatter** (W. Zhang & Ren, 2026), a learned cross-layer shared key–value (KV) bus designed to cut KV cache memory by more than half, and (2) **Limbic**, a lightweight multi-timescale recurrent side-network intended to preserve document-level memory across hard KV cache wipes and steer Mixture-of-Experts (MoE) routing.

Across matched equal-token comparisons at 85M and 217M parameters, WhiteMatter matched standard full-KV Transformers on five-domain mean validation loss (-0.0015 and -0.0022 nats, single runs), while earlier cyclic and Limbic-equipped variants trained 8.8% to 30.3% slower. Real GPU inference benchmarks (BF16 on a 3,790 MiB RTX 3050 across 50M, 216M, and 1B presets) confirmed that one-pass feed-forward WhiteMatter (`ff_wm`, 7 of 16 KV channels) cuts real GPU KV memory by **-56.25%** (-57.13% with a ring-buffer local prelude), unlocks **2.0x to 3.0x** more concurrent 16K-context streams before out-of-memory (OOM), and raises peak aggregate decode throughput by **+6.0% to +20.7%**, while paying a -15.9% to -21.1% single-stream (`B=1`) PyTorch overhead that narrows to +3.0% to +3.3% at matched large batches (50M and 216M). A 49.19M-parameter rehearsal of the 1B layout completed 20B tokens across 2K, 8K, and 16K context stages with 0 skipped steps and achieved 100.0% / 99.2% / 94.2% passkey token accuracy (75.0% exact 5-digit match at 16K) and +0.2409 nats 16K context gain across 33/33 held-out documents.

Mechanistic probing and clean ablations, however, decisively falsified the bio-inspired side-components in pretraining. First, an independent-noise null test showed that my earlier "self-organized criticality" probe produced identical branching ratios and avalanche exponents on uncoupled leaky noise units, leading me to retract the criticality claim. Second, checkpoint probing of the 50M x 20B model showed that gradient descent bypassed the gated leaky integrate-and-fire (LIF) spiking gate (`theta_mean` collapsed to 0.085; 94.7%–95.3% firing rate; sweeping sharpness 57x moved 2K loss by only 0.00003 nats) and that scalar Limbic carry recovered only 2.61% (Philosophy), 2.26% (Books), and 0.10% (Code) of hard `4x512` KV-wipe damage, turning slightly negative (-0.39% to -1.04%) at `4x2048` after eviction-free long-context stages. Third, in a clean, eviction-free 3-arm 50M ablation (500M tokens, Seed 1836311903), removing Limbic entirely (`wm_no_limbic_50m`) cured permanent MoE dead-expert collapse seen with linear Limbic (`moe_min` 0.000 to 0.523), beat linear Limbic across 5/5 domains (-0.0340 nats), beat the matched full-KV control (-0.0264 nats, single seed; sibling 50M paired-seed standard deviation [SD] = 0.0167 nats), and reduced training throughput overhead to just **-5.3%**. Taken together, pure feed-forward WhiteMatter without Limbic emerges as a clean, practical shared-KV architecture, while scalar Limbic memory, LIF spiking gates, and the current criticality probe do not earn their keep in pretraining.

---

## 1. Summary

**WhiteMatter** (W. Zhang & Ren, 2026) is an architecture in which layers share a small learned pool of KV channels instead of maintaining one separate cache per layer. **Limbic** is a small recurrent side-network of leaky units intended to hold a running document summary even if the KV cache is wiped. A **single run** uses one random starting point (**seed**); **preliminary** means 2 seeds.

### Supported evidence

- **Real GPU KV savings and serving concurrency (Finding 11):** On a real 3,790 MiB GPU in BF16 across 50M, 216M, and 1B parameter layouts, exact incremental decode with feed-forward WhiteMatter (7 of 16 KV channels) cuts allocated GPU KV memory by **-56.25%** (-57.13% with a `W=256` ring-buffer local prelude), cuts matched-batch 16K peak VRAM by -18.2% to -52.7%, fits **2.0x to 3.0x** more concurrent 16K streams before OOM, and increases peak aggregate decode throughput by **+6.0% to +20.7%**.
- **Equal-token quality parity across three scales (Findings 1 and 13):** At equal training tokens, matched WhiteMatter models tie standard full-KV Transformers at 85M (-0.0015 nats at 262.1M tokens) and 217M (-0.0022 nats at 500M tokens), and pure Limbic-free feed-forward WhiteMatter beat the full-KV control by -0.0264 nats at 50M (500M tokens, `kv_evict=0`, Seed 1836311903) with only **-5.3%** training speed overhead. Each matched comparison is a single run; given the 0.0167-nat paired-seed noise floor measured at 50M in sibling `ternlimbic1`, these support parity rather than proven superiority.
- **16K long-context retrieval out of a 7-channel shared KV pool (Findings 6, 10, and 12):** A 49.19M feed-forward WhiteMatter model trained for 20B tokens across 2K, 8K, and 16K context stages finished all 152,588 steps with 0 skipped steps, improved 33/33 held-out 16K documents by +0.2409 nats (95% confidence interval [CI] [+0.1862, +0.3003]), and achieved 100.0% / 99.2% / 94.2% passkey token accuracy (100.0% / 95.8% / 75.0% exact 5-digit match; Mohtashami & Jaggi, 2023) across 24 trials per depth. At 217M, raising the rotary position embedding (RoPE; Su et al., 2024) base from 50,000 to 2,000,000 (Men et al., 2024) decisively unlocked 8K and 16K retrieval (Table 6).
- **Small, document-specific carried memory on a frozen backbone (Finding 5):** Adding a 2,524,739-parameter non-spiking Limbic module to a frozen LFM3-Omni-2B model (Liquid AI, 2026) produced reliable, document-specific carry across cache wipes over 2 seeds, with 95% bootstrap intervals excluding zero on Philosophy (+0.01371), FineWeb-Edu (+0.01621), and held-out ArXiv papers (+0.02535).
- **Looped core and local prelude gains at 16.48M (Finding 4):** At equal parameters and 200M tokens, looping the core trunk lowered loss by -0.0523 nats (at -36.9% training speed), and replacing the first two layers' global attention with a local sliding window lowered loss by -0.0104 nats against a query–key (QK) gain-only control.
- **Limbic did not show value through pretraining (Findings 12 and 13):** In the 50M x 20B model, gradient descent bypassed the LIF spiking gate (94.7%–95.3% firing; 0.00003-nat spread across a 57x sharpness sweep), and scalar Limbic carry recovered only 2.61% / 2.26% / 0.10% of `4x512` hard wipe damage (turning negative at `4x2048`). In the clean 50M 3-arm ablation, removing Limbic cured dead-expert MoE collapse (`moe_min` 0.000 to 0.523), beat linear Limbic on 5/5 domains (-0.0340 nats), and reduced training slowdown from -7.8% to -5.3%.

### What the evidence does not support

- **Proven superiority over a standard Transformer:** Early-run leads at 85M (-0.0334 at 78.6M tokens, -0.0394 at 131.1M tokens) vanished by 262.1M tokens (-0.0015). The single-seed -0.0264 lead of Limbic-free WhiteMatter at 50M is roughly 1.6 standard deviations against the measured 0.0167-nat 50M seed SD, and its final training loss tied the control (+0.0032).
- **Training or single-stream (`B=1`) speedups:** Every Organos arm trained slower than its matched control (-5.3% for pure Limbic-free `ff_wm`; -8.8% to -36.9% for cyclic, looped, or Limbic arms), and the 110M hybrid lost the only completed equal-wall-clock test (Table 1 row 6). In PyTorch at `B=1`, `ff_wm` decode is -15.9% to -21.1% slower per stream; its inference throughput win comes from fitting 2.0x to 3.0x more concurrent 16K streams.

---

## 2. Architecture Overview

The baseline is called the **control**, **flat**, or **full-KV** model: a standard causal Transformer (Vaswani et al., 2017) of matched parameter count keeping one KV cache per layer pass.

**WhiteMatter shared KV bus.** Adapting the WhiteMatter cross-layer KV source-mixing mechanism of W. Zhang and Ren (2026), layers read from and write into a smaller shared pool of learned KV channels via depth routers instead of maintaining one KV cache per layer. The 85M model uses 5 shared channels across 12 layers (58.3% smaller by design). The 217M, 50M, and 1B layouts use 7 of 16 effective layer passes (-56.25% KV memory; 7.0 KiB per token versus 16.0 KiB per token in BF16 at 1B). I tested two variants:
- **Cyclic WhiteMatter:** Refines the shared KV pool over two cyclic Gauss–Seidel depth passes during training (W. Zhang & Ren, 2026). This introduces an approximation gap against exact left-to-right autoregressive generation (Table 4).
- **Feed-forward WhiteMatter (`ff_wm`):** Computes the shared pool causally in a single pass with zero train-versus-autoregressive mismatch. This is the architecture benchmarked in Finding 11 and tested in Findings 10, 12, and 13.

**Trunk and Wide Cortex MoE.** Across the later WhiteMatter designs (50M, 217M, and 1B preset), tokens pass through an optional bigram lexical hash (adapted from Farrow, 2026), 2 local sliding-window prelude layers (`W=256`; Beltagy et al., 2020), and 4 global mid-trunk layers using grouped-query attention (GQA; Ainslie et al., 2023), RoPE (Su et al., 2024), QK normalization (Henry et al., 2020), root mean square layer normalization (RMSNorm; B. Zhang & Sennrich, 2019), and SwiGLU feed-forward blocks (Shazeer, 2020). They then enter a **looped core** (Dehghani et al., 2019)—2 trunk layers executed for 4 passes (3 passes at 85M) with shared weights, learned pass gains, and a prelude-anchored blend gate adapted from Inkling 2 Mini (Thinking Machines Lab, 2026) and prior small-model looping experiments (Farrow, 2026)—followed by 2 **Wide Cortex** sparsely-gated Mixture-of-Experts layers (Shazeer et al., 2017) with 16 or 64 experts at 217M and 24 experts at 50M and 1B (top-2 routed plus 1 shared expert), balanced with auxiliary-loss-free load-balancing biases (DeepSeek-AI, 2024; Wang et al., 2024).

**Limbic side-network.** A compact parallel bank of multi-timescale leaky integrators—combining a fast stateless sigmoid linear unit (SiLU; Elfwing et al., 2018) path with a slow leaky scan with decay constants up to 0.9998—that summarizes context into a fixed-width theme vector, feeds back into upper layers, and biases MoE routing. Because the state is recurrent, it persists when the KV cache is cleared. Early lines (16.48M in PyTorch; 110M and 350M [342.5M parameters] in JAX) used a Limbic router to wake banks of micro-nets at layer 0; later lines added a gated leaky integrate-and-fire (**gated-LIF**) threshold with surrogate gradients (Neftci et al., 2019) and a lateral cascade before Findings 12 and 13 motivated testing linear Limbic and removing Limbic altogether.

**Optimization, corpora, and software.** Hidden-layer matrices were optimized with Muon (Jordan et al., 2024), while embeddings, output heads, normalizations, and routing scalars used AdamW (Loshchilov & Hutter, 2019; following the optimizer-routing split of Farrow, 2026) under linear or Warmup–Stable–Decay (WSD; Hu et al., 2024) learning-rate schedules. Text was tokenized with byte-pair encoding (BPE; Sennrich et al., 2016). Early 16.48M runs trained on FineWeb-Edu (Lozhkov et al., 2024; Penedo et al., 2024), whereas the multi-domain corpus and five-domain validation suite (FineWeb, Philosophy, Code, Math, and Books) combined FineWeb-Edu (Lozhkov et al., 2024; Penedo et al., 2024), FineMath (Ben Allal et al., 2025), the PhilPapers subset of The Pile (L. Gao et al., 2020), and openly licensed code, book, scientific, and legal subsets of the Common Pile v0.1 (Kandpal et al., 2025). All training and benchmarks ran in PyTorch 2 (Ansel et al., 2024) and JAX (Bradbury et al., 2018), using FlashAttention-2 (Dao, 2024) on CUDA GPUs and SplashAttention on TPUs.

---

## 3. Empirical Findings

Table 1 lists every comparison against a matched control across the entire programme. The 13 findings below trace the evidence in sequence.

### Table 1. Every comparison against a matched control

Loss is validation cross-entropy in nats; lower is better. Difference = Organos arm minus control, so a negative number means the Organos arm is better. Every row is one seed per arm. Training speed is tokens per second.

| # | Model size | Training tokens | Organos arm vs control | Loss (arm vs control) | Difference | Training speed vs control | Verdict as registered |
|---|---|---|---|---|---|---|---|
| 1 | 16.48M | 200M | Sparse micro-nets with learned router vs flat | 3.3884 vs 3.4103 | -0.0219 | -24.1% | `SCALE_WIN` |
| 2 | 16.48M | 200M | Same micro-nets with a frozen random router vs flat | 3.3934 vs 3.4103 | -0.0169 | not compared | `MIXED_ATTRIBUTION` |
| 3 | 16.48M | 200M | Looped core, no Limbic, vs flat | 3.3580 vs 3.4103 | -0.0523 | -36.9% | `LOOP_CORTEX_CONFIRMED` |
| 4 | 16.48M | 200M | Looped core with Limbic vs looped core without | 3.3457 vs 3.3580 | -0.0123 | -15.8% | Missed `LOOP_ORGANOS_WIN` by 0.0027 |
| 5 | 110M | 1.50B, equal tokens | Hybrid vs looped flat | 3.1662 vs 3.1735 | -0.0074 | not compared | Secondary reading; row 6 is the registered test |
| 6 | 110M | Equal wall-clock: 2.00B vs 2.42B | Hybrid vs looped flat | 2.9723 vs 2.9494 | +0.0229 | -17.4% tokens in the same time | Gate 2 failed (bar: 0.015 better) |
| 7 | 85M | 78.6M | Cyclic WhiteMatter + gated-LIF Limbic vs full-KV control | 3.7591 vs 3.7926 | -0.0334 | -23.9% | Equal-token bar met |
| 8 | 85M | 131.1M, mid-run | Same arm vs control | 3.5400 vs 3.5794 | -0.0394 | -23.9% | Equal-token bar met |
| 9 | 85M | 262.1M | Same arm vs control | 3.3228 vs 3.3243 | -0.0015 | -23.9% | Equal-token bar not met |
| 10 | 85M | 262.1M | Feed-forward WhiteMatter + gated-LIF Limbic vs control | 3.3341 vs 3.3243 | +0.0098 | -8.8% | Equal-token bar not met |
| 11 | 217M | 500M | Cyclic WhiteMatter + Limbic vs control, both 64 experts | 3.1388 vs 3.1410 | -0.0022 | -30.3% | Plan gate of 0.020 not met |
| 12 | 217M | 500M | Same arm with 16 experts vs the 64-expert control | 3.1121 vs 3.1410 | -0.0289 | -27.4% | Not matched: expert layout differs |
| 13 | 50M | 500M | Feed-forward WhiteMatter + linear Limbic vs full-KV control (`kv_evict=0`) | 3.2135 vs 3.2059 | +0.0076 | -7.8% | Dead MoE (`0.000`); lost 5/5 domains to row 14 |
| 14 | 50M | 500M | Feed-forward WhiteMatter, no Limbic, vs full-KV control (`kv_evict=0`) | 3.1795 vs 3.2059 | -0.0264 | -5.3% | Parity bar met (Seed 0; 1 seed) |

Rows 5 and 6 report the FineWeb validation set; the other four domains agree in sign (see Finding 3). Rows 7 to 14 report the mean of five validation domains.

### Finding 1. Equivalent loss at equal training tokens

Table 1 rows 9, 11, and 14 are the matched comparisons across three model scales. At 85M and 262.1M tokens, cyclic WhiteMatter scored 3.3228 against 3.3243 for the control (-0.0015). At 217M and 500M tokens, with the same 64-expert layout in both arms, cyclic WhiteMatter scored 3.1388 against 3.1410 (-0.0022; -0.0038 at the 250M midpoint). Parameter counts are matched: 85.56M against 85.02M, 216.87M against 214.55M, and 48.92M against 49.05M at 50M. Row 12 sets a 16-expert WhiteMatter arm against the 64-expert control and is therefore not a matched comparison. Row 14 (50M, Limbic-free feed-forward WhiteMatter, `kv_evict=0`, detailed in Finding 13) scored 3.1795 against 3.2059 (-0.0264).

### Table 2. Per-domain differences

Difference = WhiteMatter arm minus full-KV control, in nats. Negative means the WhiteMatter arm is better.

| Comparison | FineWeb | Philosophy | Code | Math | Books | Mean |
|---|---|---|---|---|---|---|
| 85M model, 262.1M tokens (Table 1 row 9) | -0.0254 | -0.0407 | +0.0234 | +0.0094 | +0.0261 | -0.0015 |
| 217M model, 500M tokens (Table 1 row 11) | +0.0105 | -0.0408 | -0.0066 | +0.0181 | +0.0078 | -0.0022 |
| 50M model, 500M tokens, no Limbic (Table 1 row 14) | +0.0118 | -0.0864 | -0.0568 | +0.0094 | -0.0102 | -0.0264 |

The mean hides a striking domain pattern: **Philosophy is lower in the WhiteMatter arm at all three scales** (-0.0407, -0.0408, and -0.0864), whereas **Math is slightly worse at all three scales** (+0.0094, +0.0181, and +0.0094). FineWeb, Code, and Books change sign across scales and variants.

In the 85M and 217M comparisons, WhiteMatter arms trained with 12% random KV eviction while controls used 0%. Speculation: eviction training may have penalized or regularized those arms; Finding 13 removed that confound completely by setting `kv_evict=0` in all three 50M arms.

What this does not show: superiority over a standard Transformer. Every row is a single seed, and the paired-seed noise floor at 50M (0.0167 nats, measured in sibling `ternlimbic1`) is comparable to or larger than the differences observed.

### Finding 2. Early-training leads

In the 85M model, cyclic WhiteMatter led the control by -0.0334 at 78.6M tokens and by -0.0394 at 131.1M tokens (Table 1 rows 7 and 8), but the lead shrank to -0.0015 by 262.1M tokens (row 9). Speculation: WhiteMatter may optimize faster early in training before the full-KV control catches up. Tables 3 and 4 record the registered bars and plan gates for the 85M and 217M lines.

### Table 3. The registered bars of the 85M campaign and what happened

| Registered bar (`PREREG_whitematter_v1.md`) | Outcome |
|---|---|
| Beat the control by at least 0.010 nats after 15 minutes of equal wall-clock time | Not met. Best non-control arm minus control: +0.0261 (round 1), +0.0289 (round 2a), -0.0012 (round 2b). Rounds 3 and 4 used fixed steps and did not test this bar. |
| Beat the control by at least 0.020 nats at equal tokens (registered at 150M tokens) | Met at 78.6M tokens (-0.0334) and at 131.1M tokens (-0.0394). Not met at 262.1M tokens (-0.0015). |
| Carry at least +0.005 nats and swap penalty at least +0.002 nats after a KV wipe | Met at 262.1M tokens: carry +0.0204 (Philosophy) and +0.0241 (Books); swap penalty +0.0580 and +0.0287. 32 documents per domain, no interval. |

### Table 4. The gates in the 217M plan and what happened

The plan (`notes/scale250m_finer_grained_moe_plan_2026-12-09.md`) was written while the first arm was still training, so it is a plan and not a sealed pre-registration.

| Gate in the plan | Outcome |
|---|---|
| WhiteMatter arm beats the full-KV control by at least 0.020 nats at 500M tokens | Not met: -0.0022 |
| Carry above +0.020 nats after a KV wipe, Philosophy and Books | Not met: +0.0107 and +0.0109 |
| 2-pass cyclic mode within 0.5% of exact autoregressive perplexity, and within 0.15% at 6 passes | 2-pass not met: 5.72%. 6-pass met: 0.05% |
| 64 experts beat 16 experts by at least 0.015 nats | Not met, opposite sign: the 64-expert arm is +0.0267 worse |
| Block diffusion (Arriola et al., 2025) within +0.25 nats of the autoregressive arm | Not met: +3.33 at 250M tokens; the arm was stopped |
| Criticality statistics inside the stated ranges | Readings were inside the ranges, but Table 7 shows the probe cannot tell a critical system from a non-critical one |

The cyclic variant's 2-pass autoregressive perplexity gap (4.64% to 5.72% at 217M) motivated switching to exact one-pass feed-forward WhiteMatter (`ff_wm`). At 85M (with gated-LIF Limbic), `ff_wm` trailed control by +0.0098 at 262.1M tokens (Table 1 row 10). At 217M, `ff_wm` (215.86M) beat an unmatched cyclic arm with +42.7% more parameters (307.94M) by -0.0659 at 80M tokens, leaving `ff_wm` without a clean matched control until Finding 13 at 50M.

What this does not show: whether equal-token parity holds past 500M tokens against a matched control, as no controlled WhiteMatter run exceeded 500M tokens.

### Finding 3. Organos training speeds

Every Organos arm trained slower than its matched control in tokens per second: -23.9% (85M cyclic), -8.8% (85M feed-forward with Limbic), -30.3% and -27.4% (217M cyclic), -24.1%, -36.9%, and -15.8% (16.48M), -7.8% (50M feed-forward with linear Limbic), and **-5.3%** (50M pure feed-forward without Limbic). At 217M, cyclic WhiteMatter took +43.4% more wall-clock time and +35.8% more peak training VRAM (9.8 GiB against 7.2 GiB).

In the only completed registered equal-wall-clock test (110M, Table 1 rows 5 and 6), the hybrid led on 5/5 domains at equal tokens (1.50B, -0.0074 to -0.0247 nats) before learning-rate decay, but in equal wall-clock time the flat control processed more tokens (2.42B against 2.00B; -17.4% tokens for hybrid) and won 5/5 domains (+0.0160 to +0.0794 nats). Seed 0 failed the 0.015-nat Gate 2 bar with the wrong sign, and Seed 1 was stopped early.

Inference-time memory and speed were not measured in these earlier campaigns; those measurements were completed later and are reported in Finding 11.

### Finding 4. Component attribution in the 16.48M model

All comparisons below are single runs at 200M tokens (Table 1 rows 1–4):
- **Sparse micro-nets & routing:** Micro-nets with a learned Limbic router beat flat by -0.0219 (`SCALE_WIN`), but identical micro-nets with a frozen random router beat flat by -0.0169. Most of the gain came from sparse capacity; learned routing added -0.0050 (inside the 0.006-nat tie convention, though consistent across 8/8 checkpoints; `MIXED_ATTRIBUTION`).
- **Looped core:** Looping the core without Limbic (Dehghani et al., 2019; Farrow, 2026; Thinking Machines Lab, 2026) beat flat by -0.0523 at equal parameters (`LOOP_CORTEX_CONFIRMED`), the largest single architectural gain in the 16.48M line, at -36.9% training speed. Adding Limbic on top gave -0.0123 more, missing `LOOP_ORGANOS_WIN` (0.015) by 0.0027.
- **Local prelude:** Replacing the first two global layers with a local sliding window (Beltagy et al., 2020) plus per-head QK gain (Henry et al., 2020) beat the previous best arm by -0.0137 (`LOCAL_PRELUDE_WIN`), and beat a QK-gain-only control (`QKGAIN_TIE`) by -0.0104.
- **85M Limbic gating comparison:** At 78.6M tokens, gated-LIF versus linear Limbic was mixed: -0.0391 with a feed-forward trunk and +0.0065 with a cyclic trunk.

What this does not show: that these 200M-token gains persist at larger scale or longer horizons.

### Finding 5. A minor recurrent state surviving KV cache wipes

To test cross-wipe memory, a long document is split into segments and the attention KV cache is wiped between segments. **Carry** compares loss with the Limbic state reset minus loss with it carried across the wipe; **swap penalty** compares carrying another document's state minus the true document's state (proving document specificity).

### Table 5. Persistent memory surviving cache wipe

Carry = loss with the Limbic state reset, minus loss with it carried across the wipe. Swap penalty = loss with another document's state swapped in, minus loss with the right one. Positive means the carried state helps.

| Setting | Seeds | Documents | Carry (nats) | Swap penalty (nats) | Interval |
|---|---|---|---|---|---|
| Frozen LFM3-Omni-2B plus a 2,524,739-parameter Limbic module, Philosophy | 2 | 211 works | +0.01371 | positive | 95% [+0.01300, +0.01445] |
| Same, FineWeb-Edu | 2 | 147 docs | +0.01621 | positive | 95% [+0.01530, +0.01705] |
| Same, ArXiv papers held out from all training and tuning | 2 | 128 scientific papers | +0.02535 | positive | 95% [+0.02407, +0.02658] |
| 85M WhiteMatter model, 262.1M tokens, Philosophy / Books | 1 | 32 each | +0.0204 / +0.0241 | +0.0580 / +0.0287 | none |
| 217M WhiteMatter model, 64 experts, 500M tokens, Philosophy / Books | 1 | 16 each | +0.0107 / +0.0109 | +0.0227 / +0.0176 | none |
| 217M WhiteMatter model, 16 experts, 500M tokens, Philosophy / Books | 1 | 16 each | +0.0131 / +0.0147 | +0.0211 / +0.0152 | none |

The strongest evidence comes from a frozen LFM3-Omni-2B backbone (Liquid AI, 2026) with an added 2,524,739-parameter non-spiking Limbic module trained for 25M tokens across 2 seeds (preliminary): paired bootstrap 95% intervals (Efron & Tibshirani, 1993) exclude zero across Philosophy, FineWeb-Edu (Lozhkov et al., 2024), and held-out ArXiv scientific papers (Cohan et al., 2018). In that experiment's pilot, the dense non-spiking module carried nearly twice as much as the spiking variant (0.00656 against 0.00353 nats).

**Methodological caution on eval-time ablation:** Switching off the slow Limbic path at evaluation causes large loss spikes (+0.1630 and +0.2577 at 85M, +0.2295 at 217M, +1.3096 at 110M, and +0.1150 at 50M x 20B). This proves only that trained weights co-adapted to the branch—not that the branch improves the model: the 16.48M frozen random-router control suffered +1.0004 on the exact same test.

The 85M and 217M carry evaluations did not log the unwiped loss alongside the wiped loss, leaving the percentage of wipe damage recovered unknown until Finding 12 measured it directly on the 50M x 20B model (2.26%–2.61% on Philosophy and Books and 0.10% on Code at `4x512`).

### Finding 6. Context use in the 217M WhiteMatter models tested to 16K tokens

### Table 6. Long context after a short staged fine-tune

All three runs start from a model trained at a 2K context and fine-tune it at 8K and 16K. Gain = loss on the second half of a 16K document when the model sees only a 2K window, minus the loss on the same tokens when it sees the whole document, on 33 held-out long documents. Passkey retrieval accuracy (Mohtashami & Jaggi, 2023) uses 8 trials per depth.

| Model | Fine-tune tokens | 16K gain (nats) | 95% interval | Documents improved | Passkey accuracy at 4K / 8K / 16K |
|---|---|---|---|---|---|
| Cyclic WhiteMatter, RoPE base 2,000,000 | 150M | +0.1752 | [+0.1312, +0.2191] | 33/33 | 100.0% / 92.5% / 57.5% |
| Cyclic WhiteMatter, RoPE base 50,000 | 150M | +0.1067 | [+0.0708, +0.1426] | 33/33 | 85.0% / 5.0% / 5.0% |
| Feed-forward WhiteMatter, RoPE base 2,000,000 | 45M | +0.2033 | [+0.1526, +0.2540] | 33/33 | 100.0% / 97.5% / 40.0% |

Consistent with the RoPE base-frequency context bound of Men et al. (2024; Su et al., 2024), raising the RoPE base from 50,000 to 2,000,000 prevented 8K–16K passkey collapse (5.0% to 92.5% / 57.5% in cyclic, and 97.5% / 40.0% after only 45M fine-tune tokens in feed-forward WhiteMatter). The RoPE 50,000 results file omitted its 8K stage summary, though its step log confirms identical step counts. No full-KV control was fine-tuned on the same 16K schedule, so this proves WhiteMatter uses 16K context, not that it outperforms a full-KV model at 16K.

### Finding 7. Criticality claims

Early internal notes reported that gated-LIF Limbic spontaneously converged to biological "self-organized criticality" (branching ratio near 1.00, avalanche size exponent 1.5–1.7; Beggs & Plenz, 2003; Wilting & Priesemann, 2018). Across 18 probe measurements from the 85M and 217M lines, those readings fell inside narrow bands.

On 2026-12-17, I ran the exact same probe code (`paper/evidence/criticality_null.py`) on a synthetic surrogate that cannot be critical: 512 independent leaky units driven by random white noise with zero coupling between units, matched to an 82% firing fraction (matching the models' 0.80 to 0.88). Half of the 10 surrogate runs added a weak common input. The non-critical surrogate reproduced all three criticality statistics (Table 7), consistent with critiques showing that simple stochastic processes can mimic avalanche and branching signatures without collective critical dynamics (Beggs, 2022).

### Table 7. The criticality probe

Model = 18 probe measurements across the 85M and 217M runs. Surrogate = 10 runs of leaky units driven by random noise, with no connections between units; half of the runs add a weak common input.

| Statistic | Trained models | Non-critical surrogate | Does the probe separate them? |
|---|---|---|---|
| Branching ratio, conditional estimate (`sigma_cond`) | 1.0001 to 1.0023 | 1.0000 to 1.0006 | No |
| Branching ratio, multistep regression estimate (`sigma_mr`) | 0.9335 to 0.9714 | 0.9220 to 0.9707 | No |
| Avalanche size exponent (`tau`) | 1.453 to 1.653 | 1.409 to 1.662 | No |
| Share of units firing | 0.80 to 0.88 | 0.82 (set to match) | n/a |
| Spectral slope of the slow state | 0.77 to 0.92 | 1.63 | Yes, they differ |

For the conditional branching ratio, the artifact is simple arithmetic: when more than 80% of units are active at every token, the ratio of active counts at consecutive steps is close to 1 for any steady signal. The slow-state spectral slope did differ (0.77 to 0.92 versus 1.63), but without an initialization baseline, shuffled-time null, and formal power-law goodness-of-fit test (Clauset et al., 2009), it is not evidence of criticality. Because the probe cannot distinguish critical dynamics from independent leaky noise, all self-organized criticality claims from this programme are retracted.

### Finding 8. Pretraining the 16.48M model to 4.0B tokens (no control)

### Table 8. The 16.48M model trained on more data

| Training tokens | Validation loss (nats) | Verdict as registered |
|---|---|---|
| 200M | 3.33204 | `LOCAL_PRELUDE_WIN` |
| 500M, first recipe | 3.34237 | `SCALE_500M_STALL` |
| 500M, learning rate straight to zero | 3.16402 | `SCALE_500M_STRONG` |
| 1.0B, wd = 0.10 | 3.09901 | `SCALE_1B_STRONG` |
| 1.0B, wd = 0.035 | 3.08755 | `WD035_WIN` |
| 4.0B | 2.99218 | `SCALE_4B_STRONG` |

Replacing the stalled flat-LR 500M recipe with a linear cooldown straight to zero gained -0.1784 nats at equal tokens; lowering weight decay to `wd = 0.035` improved 1.0B loss further; and 4.0B tokens (243 tokens per parameter, 10.16 hours on a Colab A100) reached 2.99218. No flat baseline was trained past 200M tokens.

### Finding 9. Post-training findings

On the 16.48M 4.0B checkpoint (single run, N = 500 held-out tasks per bucket), supervised fine-tuning (incorporating SmolTalk dialogue data; Ben Allal et al., 2025) followed by verifiable reinforcement learning via Group Relative Policy Optimization (GRPO; Shao et al., 2024; using the unbiased Dr. GRPO formulation of Liu et al., 2025) lifted greedy accuracy on syllogisms from 76.8% to 98.0% (level 1) and 89.8% to 98.2% (level 2), and arithmetic from 11.8% to 15.2%. For open-ended responses, however, the automated judge agreed with blind human ratings on only 22/37 non-tied holdout pairs (59.46%, Wilson 95% CI 43.49% to 73.65%; Wilson, 1927), failing `STAGE3A_GATE_FAIL`. Preference training was halted, leaving open-ended quality unmeasured.

### Finding 10. The 50M rehearsal of the 1B layout completed 20B tokens of pretraining

To test end-to-end training stability of the feed-forward WhiteMatter layout (`organos_wm_50m`, 49.19M parameters, 7 of 16 KV channels, 24 experts per MoE layer, gated-LIF Limbic), I ran a full 20B-token (152,588 steps, 407 tokens/parameter) 3-stage context rehearsal on one Colab TPU v6e-1 in Pure-JAX (`JAX 0.11.2`; Bradbury et al., 2018), adopting the 60% long-document share of ProLong (T. Gao et al., 2025), the 2,000,000 RoPE base bound (Men et al., 2024), and a WSD learning-rate schedule (Hu et al., 2024). This run is exploratory, single-seed, and has no 20B full-KV control.

### Table 9. The 50M run: 20B tokens in three context stages (single run, no control)

Feed-forward WhiteMatter with a gated-LIF Limbic, 49.19M parameters, 152,588 steps. Training speed is tokens per second on one Colab TPU v6e-1, measured inside each session so that start-up time is left out.

| Stage | Context (tokens) | Training tokens | RoPE base | Long-document share of the mix | Training speed |
|---|---|---|---|---|---|
| 1 | 2,048 | 18.5B | 50,000 | 0% | 116.9k |
| 2 | 8,192 | 1.0B | 2,000,000 | 60% | 51.6k |
| 3 | 16,384 | 0.5B | 2,000,000 | 60% | 29.1k |

### Table 10. Validation loss of the 50M run at the end of training (single run, no control)

Loss in nats, computed after the run from the final checkpoint, with bf16-rounded weights in float32. The 16K column covers the first 128 windows of 16,384 tokens in each validation file. The 8K column covers the first 32 windows of 8,192 tokens, which is one eighth of that text. The two columns cover different text, so their difference is not a context-length effect. The interval is a normal 95% interval from the standard error over windows. It shows the sampling error of the estimate, not run-to-run noise. For Books the log holds 126 of the 128 window losses, and the standard error uses those.

| Domain | Loss at 16K context | 95% interval | Loss at 8K context |
|---|---|---|---|
| FineWeb | 3.1782 | [3.144, 3.213] | 3.1625 |
| Philosophy | 2.9960 | [2.943, 3.049] | 3.1014 |
| Code | 2.4945 | [2.420, 2.569] | 2.2708 |
| Math | 2.2664 | [2.188, 2.345] | 2.4596 |
| Books | 2.3041 | [2.200, 2.409] | 2.4689 |
| Mean of five | 2.6478 | [2.615, 2.680] | 2.6927 |

The run logged 54.2 TPU hours across 3 resumed sessions (Colab's 24-hour VM limit ended sessions at steps 75,000 and 145,000; 2 additional VMs died within half an hour before first save, from session records). Peak learning rate was 0.004 through stage 1, decaying linearly to zero across stages 2 and 3; 12% KV eviction held until step 105,800, annealed to 0% by stage 1 end, and stayed 0% in stages 2 and 3. Across 1,526 logged steps, gradient norm exceeded 1 on 11 steps (max 17.62 at step 114,900) with 0 skipped steps; after step 800, median least-used expert load held at 0.71 of uniform (dropping below 0.05 on only 1 step). Because validation files were absent on the final VM, Table 10 was evaluated post-run from the saved bf16 checkpoint. The LIF gate sharpness started at 3.5, hit its 12.0 upper bound by step 6,300, and remained at 12.00 through the end—a mystery resolved directly in Finding 12.

### Finding 11. GPU inference benchmarks indicating -56.25% KV memory and 2.0x–3.0x 16K serving concurrency

To replace theoretical KV byte counts with real hardware measurements, I implemented exact incremental KV-cached decoding (`scripts/bench_kv_inference.py`, fp32 prefill-versus-decode logit parity within `2.98e-06` across all four modes including end-of-text state resets) and benchmarked BF16 memory and decode throughput on a 3,790 MiB (3.70 GiB) RTX 3050 Laptop GPU across the 50M, 216M (the 215.86M 16-expert `ff_250m_16exp` layout), and 1B parameter layouts (32 timed decode steps per operating point).

### Table 11. GPU KV cache and 16K decode benchmark (BF16 on RTX 3050, 3,790 MiB VRAM)

Exact incremental KV-cached decode (`scripts/bench_kv_inference.py`, 32 timed steps per point, fp32 prefill-vs-decode logit parity within `2.98e-06`). Full-allocation mode compares feed-forward WhiteMatter (7/16 KV) against standard full-KV controls (16/16 KV). Ring-buffer Local Prelude (`W=256`) pushes KV savings to `-57.13%`.

| Model scale (16K context) | KV bytes/tok (WM vs ctrl) | Matched-batch peak VRAM | Max 16K batch before OOM | B=1 decode tok/s | Peak aggregate decode tok/s |
|---|---|---|---|---|---|
| 50M (`organos_wm_50m`) | 3,584 vs 8,192 (-56.25%) | B=16: 1,036 vs 2,190 MiB (-52.7%) | 48 vs 16 (3.0x) | 69.1 vs 82.8 (-16.5%) | 771.2 vs 700.9 (+10.0%) |
| 216M (`ff_250m_16exp`) | 7,168 vs 16,384 (-56.25%) | B=8: 1,417 vs 2,570 MiB (-44.9%) | 24 vs 8 (3.0x) | 61.3 vs 77.7 (-21.1%) | 364.9 vs 302.3 (+20.7%) |
| 1B (`organos_wm_1b`) | 7,168 vs 16,384 (-56.25%) | B=4: 2,559 vs 3,129 MiB (-18.2%) | 8 vs 4 (2.0x) | 59.2 vs 70.4 (-15.9%) | 190.2 vs 179.5 (+6.0%) |

The memory win transfers cleanly to real GPU allocations: persistent Limbic state takes only 2 to 96 KiB, and enabling a rolling ring-buffer cache on the 2 local prelude layers (`W=256`; Jiang et al., 2023) raises KV savings to -57.13%, yielding +9.8% (50M), +20.0% (216M), and +8.6% (1B) peak aggregate decode throughput.

**Nuance:** At `B=1` in PyTorch, `ff_wm` pays +2.39 ms/step (50M), +3.45 ms/step (216M), and +2.69 ms/step (1B) of extra kernel-launch, router, and Limbic overhead (-15.9% to -21.1% per stream). At matched large batches, the per-step latency gap shrinks to +3.3% (50M, B=16) and +3.0% (216M, B=8), and +10.2% at 1B (B=4), because all 16 layers still execute 16 separate scaled dot-product attention (SDPA) reads over the 7 shared KV buffers. WhiteMatter's verified inference win is **memory-bound batched concurrency** (multi-user serving and long-context rollouts), not unbatched `B=1` latency.

### Finding 12. Mechanistic probes of the 50M x 20B checkpoint

I ran a five-probe CUDA diagnostic suite (`scripts/probe_wm50m.py`) on the finished 50M x 20B checkpoint after verifying exact Gate 0 JAX-to-PyTorch numerical parity (`8.94e-08` absolute loss difference on 32 windows of FineWeb 8K).

### Table 12. Mechanistic and long-context probes on the finished 50M x 20B checkpoint

Evaluated in float32 from the final bf16-rounded checkpoint (`scripts/probe_wm50m.py`, Gate 0 JAX parity `8.94e-08` on FineWeb 8K). Wipe damage = reset loss minus unwiped loss; recovery share = carry divided by wipe damage.

| Probe | Measured outcome |
|---|---|
| 16K context gain (2K window vs full 16K, second half) | +0.2409 nats, 95% CI [+0.1862, +0.3003], 33/33 docs improved (2.7682 vs 3.0092) |
| Passkey retrieval (24 trials/depth, 4K / 8K / 16K) | Token acc: 100.0% / 99.2% / 94.2%; 5-digit exact: 100.0% / 95.8% / 75.0% |
| KV-wipe recovery at 4x512 (Phil / Books / Code, 32 docs each) | Carry +0.0063 / +0.0073 / +0.0004 of 0.2432 / 0.3225 / 0.3694 wipe damage (2.61% / 2.26% / 0.10%); swap +0.0125 / +0.0084 / +0.0079 |
| KV-wipe recovery at 4x2048 (Phil / Books / Code) | Carry -0.0023 / -0.0010 / -0.0020 (-1.04% / -0.39% / -0.77%); swap +0.0027 / +0.0024 / +0.0018 |
| Eval-time slow Limbic ablation / MoE bias ablation | Slow path: +0.1150 (2K), +0.1103 (16K); MoE bias: +0.0128 (2K), +0.0127 (16K) |
| LIF gate diagnostics & 57x sharpness sweep (`kappa` 3.5 to 200.0) | `theta_mean` = 0.085, `u1_rms` = 2.14–2.90, fire rate 94.7%–95.3%; 2K val spread 0.00003 nats (2.73963–2.73966) |

Three decisive findings emerged:
1. **The 7-channel shared KV pool handles long-context retrieval:** Every single one of the 33 held-out 16K documents improved (+0.2409 nats), and 24-trial passkey accuracy (Mohtashami & Jaggi, 2023) reached 100.0% at 4K, 99.2% at 8K, and 94.2% at 16K (75.0% exact 5-digit match).
2. **Gradient descent bypassed the LIF spiking gate:** Inspecting learned internals solved the `lif_kappa = 12.0` ceiling mystery from Finding 10. The model drove the firing threshold `theta_mean` down to 0.085 against membrane RMS of 2.14 (2K) to 2.90 (16K), holding 94.7% to 95.3% of units permanently open. Sweeping `kappa` 57x from 3.5 to 200.0 moved five-domain 2K validation loss by only 0.00003 nats (2.73963 to 2.73966). The surrogate-gradient spiking nonlinearity (Neftci et al., 2019) was effectively decorative.
3. **Scalar Limbic recovers a tiny fraction of hard KV-wipe damage:** Although zeroing the slow Limbic path inside intact sequences hurt loss by +0.1150 nats at 2K (+0.1103 at 16K; MoE router bias alone +0.0128 / +0.0127, domain routing total variation distance [TVD] 0.321 / 0.421), measuring the unwiped baseline revealed that carrying the 256-dimensional state across a `4x512` hard wipe healed only **2.61%** (Philosophy), **2.26%** (Books), and **0.10%** (Code) of the 0.2432 to 0.3694 nats of wipe amnesia. At `4x2048`—after 1.5B tokens of `kv_evict = 0` long-context training—carry flipped slightly negative (-1.04%, -0.39%, -0.77%) even while swap penalties remained slightly positive (+0.0027, +0.0024, +0.0018). A single 256-unit vector behaves as a coarse thematic prior, not a working-memory replacement.

### Finding 13. Clean 3-arm 50M ablation: stripping Limbic cures MoE collapse, beats linear Limbic across 5/5 domains, and drops training overhead to -5.3%

To resolve both the feed-forward WhiteMatter control gap and whether a simplified non-spiking Limbic earns its keep, I pre-registered a clean 3-arm 50M comparison (`notes/gap11_wm50m_limbic_ablation_plan_2026-12-20.md`): 500M tokens at 2K context (400M stable + 100M linear cooldown, 3,815 steps), `kv_evict_train_frac = 0.0` in every arm (eliminating the eviction confound), matched parameters within 0.28%, and Seed 1836311903 on a single Colab TPU v6e-1.

### Table 13. Clean 3-arm 50M ablation (Seed 1836311903, 500M tokens at 2K)

All three arms trained on one Colab TPU v6e-1 with `kv_evict_train_frac = 0.0`, 400M stable + 100M linear cooldown (3,815 steps), and 0 skipped steps total. Single seed; measured 50M paired-seed SD in sibling `ternlimbic1` is 0.0167 nats.

| Arm | Parameters | 5-domain val (diff vs ctrl) | Final train loss | TPU speed (vs ctrl) | End `moe_min` (steps > 0.01) | Max grad norm |
|---|---|---|---|---|---|---|
| `ctrl_std_50m` (16/16 KV) | 49.05M | 3.2059 (baseline) | 3.2665 | 131.6k (63.3m) | 0.572 (35/39) | 1.10 |
| `wm_linear_limbic_50m` (7/16 KV) | 49.15M | 3.2135 (+0.0076) | 3.3050 | 121.3k (-7.8%) | 0.000 (0/39) | 0.89 |
| `wm_no_limbic_50m` (7/16 KV) | 48.92M | 3.1795 (-0.0264) | 3.2698 | 124.6k (-5.3%) | 0.523 (27/39) | 0.60 |

Standout findings:

1. **Pure Limbic-free WhiteMatter won cleanly on Seed 0:** `wm_no_limbic_50m` beat `ctrl_std_50m` by **-0.0264 nats** (clearing the pre-registered +0.010 parity bar comfortably), beat `wm_linear_limbic_50m` by **-0.0340 nats across 5/5 domains** (decisively failing the -0.010 keep-Limbic bar in the opposite direction), logged the lowest peak gradient norm (0.60), and narrowed TPU training slowdown against full-KV control to just **-5.3%** (66.9 versus 63.3 minutes).
2. **Linear Limbic caused silent MoE starvation:** Despite 0 skipped steps and smooth gradients, `wm_linear_limbic_50m` hit `moe_min = 0.000` at step 400 and never recovered on a single logged step (0/39 above 0.01) before auxiliary-loss-free MoE biases (DeepSeek-AI, 2024; Wang et al., 2024) froze at step 2,442. During Stage 2 cooldown, its training loss gap behind `wm_no_limbic_50m` widened from +0.0085 at step 3,000 to +0.0352 at step 3,815. Removing Limbic restored healthy routing (`moe_min = 0.523`, 27/39 logged steps above 0.01).
3. **Train-loss tie and domain split caveat:** On final training loss, `wm_no_limbic_50m` and `ctrl_std_50m` were essentially tied (3.2698 versus 3.2665, +0.0032), mirroring FineWeb (+0.0118) and Math (+0.0094) validation. The -0.0264 five-domain mean advantage was driven by Philosophy (-0.0864), Code (-0.0568), and Books (-0.0102), matching the cross-scale Philosophy trend in Table 2.
4. **Seed-variance calibration:** Because the programme closed after Seed 0, this remains a single-seed comparison. In a separate sealed 3-seed paired experiment at the same 50M scale (`organos-wm-v2-ternlimbic1`, `TERNLIMBIC1_INCONCLUSIVE`, mean difference -0.0059, 90% interval [-0.0340, +0.0222]), real paired-seed standard deviation was **0.0167 nats**. Against that noise floor, -0.0264 is ~1.6 SD: strong confirmation of equal-token parity at -56.25% KV and -5.3% training overhead, not yet multi-seed proof of superiority.

---

## 4. Lessons Learned

Negative Results:

- **Limbic side-network retired from V1 pretraining:** LIF spiking was bypassed by gradient descent (Finding 12), scalar carry recovered only 2.26%–2.61% of hard `4x512` wipe damage and turned negative at `4x2048` (Finding 12), and linear Limbic starved MoE expert(s) to 0.000 while losing 5/5 domains to Limbic-free WhiteMatter (Finding 13). Only the frozen-backbone LFM3-Omni-2B sidecar finding (Finding 5) stands as a verified carry result.
- **Self-organized criticality retracted:** Independent leaky noise reproduces `sigma_cond`, `sigma_mr`, and `tau` identically (Finding 7, Table 7).
- **110M Gate 2 equal-wall-clock loss:** Flat control processed more tokens in equal time and won 5/5 domains (+0.0229 on FineWeb); Seed 1 was stopped early (Finding 3).
- **350M scale-up stopped at 2.0B of 20B tokens:** Missed its registered 0.05-nat kill check against the 110M proxy (+0.0260: 2.998304 versus 2.972314). That check was confounded because the 110M proxy had decayed its learning rate while 350M remained constant (350M had led by -0.0573 to -0.1309 from 0.250B to 1.501B tokens), but I chose to stop rather than fund a corrected rerun.
- **85M and 217M missed bars:** 85M missed its equal-wall-clock bar and its final equal-token bar (Table 3); 217M missed its loss, carry, 2-pass cyclic parity, 64 versus 16 expert, and block-diffusion gates (Table 4).
- **Block diffusion (BD3-LM; Arriola et al., 2025) dropped:** Trailed autoregressive by +3.33 nats at 250M tokens (6.7021, gate +0.25); stopped at step 11500/15258.
- **Byte-level H-Net (Hwang et al., 2025) parked:** Scored 1.3041 bits per byte versus 1.2487 for BPE (Sennrich et al., 2016; +0.0554, `HNET_PROGRESS`); follow-ups failed (`EMA_HURT`, `HOMEO_FAIL`, `BYPASS_CONFOUND`).
- **Early Limbic and optimizer failures:** `MODEB_FAIL` (Step 2), `MULTITOKEN_NULL` (Step 5b), and the unpatched Step 5 micro-net run (3.4241 versus flat 3.4103) before optimizer routing was fixed.
- **Open-ended judge failed calibration (`STAGE3A_GATE_FAIL`, Finding 9)** and a multimodal frozen-backbone pilot was shelved due to a shard formatting confound.

---

## 5. Reproducibility Audit

1. **Run accounting:** The repository has no unified ledger covering early exploratory eras. From the notes and result folders: 25 runs in the 85M campaign (all finished), plus documented stopped/failed runs (BD3, 350M at 2.0B, Gate 2 Seed 1, unpatched Step 5). The 50M x 20B run finished across 3 resumed sessions; `GAP-11` completed Seed 1836311903 across all 3 arms and stopped before Seeds 1–2 upon programme closure.
2. **Pre-registration deviations:** The 85M pre-registration targeted TPU equal-wall-clock runs, ran instead on a rented RTX 4090, switched to fixed steps in rounds 3 and 4, read the 150M bar at 131.1M, and expanded from 4 registered arms to 25 exploratory runs. The 217M plan was written while Arm 1 was training. The 50M x 20B run had no pre-registration. `GAP-11` was pre-registered for 3 paired seeds; only Seed 0 was executed before closing the programme.
3. **Infrastructure errors & workarounds:** Two Colab 24-hour VM timeouts and 2 early VM losses on the 50M x 20B run (session records); missing `val_*.bin` on the final 50M VM required post-run evaluation from the saved bf16 checkpoint; two ROCm faults on the RX 9060 XT required workarounds; the RoPE 50,000 results file lacks its 8K stage summary.
4. **Subsampling:** Carry tests used 16–32 documents; 217M passkey used 8 trials/depth (50M x 20B expanded this to 24 trials/depth); 85M, 217M, and 50M GAP-11 validation losses use fixed domain batch samples rather than full validation files; the 50M 8K eval covers one eighth of the 16K eval text.
5. **Hyperparameter tuning:** Arms in 85M, 217M, and 50M comparisons share one peak learning rate rather than per-arm sweeps; at 110M, LR was swept on hybrid and reused on flat.
6. **Test split reuse:** There is no held-out final test split across the main language-modeling evaluations; the same five validation domains guided architectural choices across rounds. Only the LFM3-Omni-2B ArXiv split (Finding 5) was strictly held out.
7. **Seeds & noise floor:** Every main-repository comparison is single-seed except frozen LFM3-Omni-2B (2 seeds). Sibling 3-seed runs at 50M measured paired-seed SD = 0.0167 nats, showing that single-seed differences below 0.033 nats (two standard deviations) cannot establish superiority.
8. **Uncontrolled confounds in earlier rounds:** 12% KV eviction in WhiteMatter arms only (85M and 217M; resolved in Finding 13 with `kv_evict=0`), 16 versus 64 experts in Table 1 row 12, parameter mismatch in 217M feed-forward vs cyclic (+42.7%), and LR-schedule mismatch in the 350M kill check.
9. **Verification boundary:** 16.48M numbers (Steps 1–9) are verified by literal string match against result notes rather than re-reading raw training logs; 50M session-loss causes come from session records; 50M post-run eval and probes use bf16-rounded weights in float32 (verified to `8.94e-08` against JAX). All JSON-backed numbers in Findings 1–3, 6–7, and 10–13 are recomputed directly from raw files by `paper/evidence/evidence.py`.
10. **Hardware & precision:** AMD RX 9060 XT 16 GB (PyTorch/ROCm; Ansel et al., 2024) for 16.48M and 217M; NVIDIA RTX 3050 Laptop 3,790 MiB (PyTorch/CUDA) for `GAP-09` KV benchmarks and `GAP-10` probes; Colab A100 for 16.48M 4.0B; rented RTX 4090 (JAX; Bradbury et al., 2018; FlashAttention-2; Dao, 2024) for 85M; Colab TPU v6e-1 (JAX 0.11.2) for 110M, 350M, 50M x 20B (54.2 logged hours), and 50M `GAP-11` (3.3 hours across 3 arms). Mixed precision (bf16) throughout.
11. **Speculation:** All interpretations not isolated by a control are marked "Speculation:".

---

## 6. Open Invitation

Because this programme concludes here, four high-leverage questions remain open for follow-up researchers:

1. **Multi-seed verification of Limbic-free `ff_wm`:** Repeating `wm_no_limbic_50m` versus `ctrl_std_50m` (Table 13) across 3–5 paired seeds—and running a matched 217M or 1B `ff_wm` (no Limbic) versus full-KV control—would establish whether the -0.0264 Seed 0 lead is real or parity, and whether the cross-scale Philosophy gain (Table 2) persists.
2. **Fused decode kernels for `B=1` latency:** Benchmarking `use_limbic=False` with CUDA Graphs or fused multi-layer SDPA reads over the 7 shared KV buffers could close much of the PyTorch -15.9% to -21.1% single-stream overhead seen in Table 11 while preserving the verified 2.0x–3.0x 16K concurrency win.
3. **Beyond scalar $O(d)$ cross-wipe memory:** Finding 12 demonstrates why a single 256-dimensional vector recovers only 2.26% to 2.61% of hard prose wipe damage. Future persistent-memory work should target matrix-valued fast weights (capacity scaling as $O(d^2)$; Ba et al., 2016; Schlag et al., 2021) or hard/discrete retrieval rather than soft-blended vectors.
4. **Null-calibrated mechanistic probes:** Any revisit of criticality or neural-dynamics claims in recurrent LMs should build initialization baselines, shuffled-time nulls, and formal power-law goodness-of-fit tests (Beggs, 2022; Clauset et al., 2009; Wilting & Priesemann, 2018) before interpreting raw probe statistics.

---

## 7. Reproducibility & Verification Manifest

To regenerate every table and verify every numeric claim in this manuscript from primary result files:

```bash
python3 paper/evidence/evidence.py --check-draft paper/FINDINGS_DRAFT.md
```

Key evidence artifacts included in the archive:
- `paper/evidence/evidence.py` — claim extraction, derived statistics, table generator, and draft number checker
- `paper/evidence/findings_verified.json` — machine-verified claim ledger (all values, kinds, and source paths)
- `paper/evidence/tables.md` — auto-generated Markdown tables (Tables 1–13)
- `paper/evidence/criticality_null.py` & `criticality_null_output.json` — synthetic independent-noise null test for Finding 7
- `paper/evidence/sources/kv_inference_bench.json` — `GAP-09` RTX 3050 BF16 KV cache and decode benchmark
- `paper/evidence/sources/wm50m_20b/probes_wm50m.json` — `GAP-10` 50M x 20B 16K retrieval, wipe-recovery, and LIF bypass probes
- `paper/evidence/sources/gap11_50m_ablation/` — `GAP-11` Seed 1836311903 3-arm 50M ablation logs and evaluations

---

## References

Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing* (pp. 4895–4901). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.emnlp-main.298

Ansel, J., Yang, E. Z., He, H., Gimelshein, N., Jain, A., Voznesensky, M., Bao, B., Bell, P., Berard, D., Burovski, E., Chauhan, G., Chourdia, A., Constable, W., Desmaison, A., DeVito, Z., Ellison, E., Feng, W., Gong, J., Gschwind, M., ... Chintala, S. (2024). PyTorch 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems* (Vol. 2, pp. 929–947). Association for Computing Machinery. https://doi.org/10.1145/3620665.3640366

Anthropic. (2026). *Claude Opus 5.5* [Large language model]. https://www.anthropic.com

Arriola, M., Gokaslan, A. K., Chiu, J. T., Yang, Z., Qi, Z., Han, J., Sahoo, S. S., & Kuleshov, V. (2025). Block diffusion: Interpolating between autoregressive and diffusion language models. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.2503.09573

Ba, J., Hinton, G. E., Mnih, V., Leibo, J. Z., & Ionescu, C. (2016). Using fast weights to attend to the recent past. In *Advances in Neural Information Processing Systems* (Vol. 29). https://doi.org/10.48550/arXiv.1610.06258

Beggs, J. M. (2022). Addressing skepticism of the critical brain hypothesis. *Frontiers in Computational Neuroscience*, *16*, Article 703865. https://doi.org/10.3389/fncom.2022.703865

Beggs, J. M., & Plenz, D. (2003). Neuronal avalanches in neocortical circuits. *Journal of Neuroscience*, *23*(35), 11167–11177. https://doi.org/10.1523/JNEUROSCI.23-35-11167.2003

Beltagy, I., Peters, M. E., & Cohan, A. (2020). *Longformer: The long-document Transformer*. arXiv. https://doi.org/10.48550/arXiv.2004.05150

Ben Allal, L., Lozhkov, A., Bakouch, E., Martín Blázquez, G., Penedo, G., Tunstall, L., Marafioti, A., Kydlíček, H., Piqueres Lajarín, A., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Fourrier, C., Burtenshaw, B., Larcher, H., Zhao, H., Zakka, C., Morlon, M., ... Wolf, T. (2025). *SmolLM2: When Smol goes big—Data-centric training of a small language model*. arXiv. https://doi.org/10.48550/arXiv.2502.02737

Bradbury, J., Frostig, R., Hawkins, P., Johnson, M. J., Leary, C., Maclaurin, D., Necula, G., Paszke, A., VanderPlas, J., Wanderman-Milne, S., & Zhang, Q. (2018). *JAX: Composable transformations of Python+NumPy programs* [Computer software]. GitHub. https://github.com/google/jax

Clauset, A., Shalizi, C. R., & Newman, M. E. J. (2009). Power-law distributions in empirical data. *SIAM Review*, *51*(4), 661–703. https://doi.org/10.1137/070710111

Cohan, A., Dernoncourt, F., Kim, D. S., Bui, T., Kim, S., Chang, W., & Goharian, N. (2018). A discourse-aware attention model for abstractive summarization of long documents. In *Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies* (Vol. 2, pp. 615–621). Association for Computational Linguistics. https://doi.org/10.18653/v1/N18-2097

Dao, T. (2024). FlashAttention-2: Faster attention with better parallelism and work partitioning. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.2307.08691

DeepSeek-AI. (2024). *DeepSeek-V3 technical report*. arXiv. https://doi.org/10.48550/arXiv.2412.19437

Dehghani, M., Gouws, S., Vinyals, O., Uszkoreit, J., & Kaiser, Ł. (2019). Universal Transformers. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1807.03819

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall/CRC. https://doi.org/10.1007/978-1-4899-4541-9

Elfwing, S., Uchibe, E., & Doya, K. (2018). Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. *Neural Networks*, *107*, 3–11. https://doi.org/10.1016/j.neunet.2017.12.012

Farrow, N. (2026). *From connectome wiring to counted memory and recurrent depth: Pre-registered tests of Drosophila mushroom-body principles in small language models*. Zenodo. https://doi.org/10.5281/zenodo.24296168

Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. arXiv. https://doi.org/10.48550/arXiv.2101.00027

Gao, T., Wettig, A., Yen, H., & Chen, D. (2025). How to train long-context language models (effectively). In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics* (Vol. 1, pp. 7376–7399). Association for Computational Linguistics. https://doi.org/10.18653/v1/2025.acl-long.366

Google. (2026). *Gemini 4 Neon* [Large language model]. https://gemini.google.com

Henry, A., Dachapally, P. R., Pawar, S. S., & Chen, Y. (2020). Query-key normalization for Transformers. In *Findings of the Association for Computational Linguistics: EMNLP 2020* (pp. 4246–4253). Association for Computational Linguistics. https://doi.org/10.18653/v1/2020.findings-emnlp.379

Hu, S., Tu, Y., Han, X., He, C., Cui, G., Long, X., Zheng, Z., Fang, Y., Huang, Y., Zhao, W., Zhang, X., Thai, Z. L., Zhang, K., Wang, C., Yao, Y., Zhao, C., Zhou, J., Cai, J., Zhai, Z., ... Sun, M. (2024). *MiniCPM: Unveiling the potential of small language models with scalable training strategies*. arXiv. https://doi.org/10.48550/arXiv.2404.06395

Hwang, S., Wang, B., & Gu, A. (2025). *Dynamic chunking for end-to-end hierarchical sequence modeling*. arXiv. https://doi.org/10.48550/arXiv.2507.07955

Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., Lavaud, L. R., Lachaux, M.-A., Stock, P., Le Scao, T., Lavril, T., Wang, T., Lacroix, T., & El Sayed, W. (2023). *Mistral 7B*. arXiv. https://doi.org/10.48550/arXiv.2310.06825

Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., & Bernstein, J. (2024, December 8). *Muon: An optimizer for hidden layers in neural networks*. https://kellerjordan.github.io/posts/muon/

Kandpal, N., Lester, B., Raffel, C., Majstorovic, S., Biderman, S., Abbasi, B., Soldaini, L., Shippole, E., Cooper, A. F., Skowron, A., Kirchenbauer, J., Longpre, S., Sutawika, L., Albalak, A., Xu, Z., Penedo, G., Ben Allal, L., Bakouch, E., Pressman, J. D., ... Murray, T. (2025). *The Common Pile v0.1: An 8TB dataset of public domain and openly licensed text*. arXiv. https://doi.org/10.48550/arXiv.2506.05209

Liquid AI. (2026). *LFM3 technical report*. arXiv. https://doi.org/10.48550/arXiv.2612.00514

Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., & Lin, M. (2025). *Understanding R1-Zero-like training: A critical perspective*. arXiv. https://doi.org/10.48550/arXiv.2503.20783

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1711.05101

Lozhkov, A., Ben Allal, L., von Werra, L., & Wolf, T. (2024). *FineWeb-Edu: The finest collection of educational content* [Data set]. Hugging Face. https://doi.org/10.57967/hf/2497

Men, X., Xu, M., Wang, B., Zhang, Q., Lin, H., Lu, Y., Han, X., & Chen, W. (2024). Base of RoPE bounds context length. In *Advances in Neural Information Processing Systems* (Vol. 37). https://doi.org/10.48550/arXiv.2405.14591

Mohtashami, A., & Jaggi, M. (2023). Landmark attention: Random-access infinite context length for transformers. In *Advances in Neural Information Processing Systems* (Vol. 36). https://doi.org/10.48550/arXiv.2305.16300

Neftci, E. O., Mostafa, H., & Zenke, F. (2019). Surrogate gradient learning in spiking neural networks: Bringing the power of gradient-based optimization to spiking neural networks. *IEEE Signal Processing Magazine*, *36*(6), 51–63. https://doi.org/10.1109/MSP.2019.2931595

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. In *Advances in Neural Information Processing Systems* (Vol. 37). https://doi.org/10.48550/arXiv.2406.17557

Schlag, I., Irie, K., & Schmidhuber, J. (2021). Linear Transformers are secretly fast weight programmers. In *Proceedings of the 38th International Conference on Machine Learning* (PMLR Vol. 139, pp. 9355–9366). https://doi.org/10.48550/arXiv.2102.11174

Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. In *Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics* (Vol. 1, pp. 1715–1725). Association for Computational Linguistics. https://doi.org/10.18653/v1/P16-1162

Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., & Guo, D. (2024). *DeepSeekMath: Pushing the limits of mathematical reasoning in open language models*. arXiv. https://doi.org/10.48550/arXiv.2402.03300

Shazeer, N. (2020). *GLU variants improve Transformer*. arXiv. https://doi.org/10.48550/arXiv.2002.05202

Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In *International Conference on Learning Representations*. https://doi.org/10.48550/arXiv.1701.06538

Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced transformer with rotary position embedding. *Neurocomputing*, *568*, Article 127063. https://doi.org/10.1016/j.neucom.2023.127063

Thinking Machines Lab. (2026). *Inkling 2 Mini* [Large language model]. Hugging Face. https://huggingface.co/thinkingmachines/Inkling-2-Mini

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems* (Vol. 30, pp. 5998–6008). https://doi.org/10.48550/arXiv.1706.03762

Wang, L., Gao, H., Zhao, C., Sun, X., & Dai, D. (2024). *Auxiliary-loss-free load balancing strategy for mixture-of-experts*. arXiv. https://doi.org/10.48550/arXiv.2408.15664

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, *22*(158), 209–212. https://doi.org/10.1080/01621459.1927.10502953

Wilting, J., & Priesemann, V. (2018). Inferring collective dynamical states from widely unobserved systems. *Nature Communications*, *9*, Article 2325. https://doi.org/10.1038/s41467-018-04725-4

Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization. In *Advances in Neural Information Processing Systems* (Vol. 32, pp. 12360–12371). https://doi.org/10.48550/arXiv.1910.07467

Zhang, W., & Ren, X. (2026). *WhiteMatter: All-to-all cross-layer connections via KV source mixing*. arXiv. https://doi.org/10.48550/arXiv.2608.18486


