# Organos Step 5 pre-launch audit — peer debate with Gemini

Peer model: gemini-4-neon-xhigh. Verbatim, one section per message.

## Round 1 - question

### Peer review brief: "Organos" Step 5 — pre-launch audit of code and experiment logic

#### Your role
You are an academic peer. Your task is to disagree with me where I am wrong. Do not edit files. Do not write code. Answer in plain text only. You may read `./files` and search the web. Any tool that needs permission is denied.

#### Rules
- Tag every factual claim `[LIT]` with an arXiv ID or DOI, or `[CONJ]` for conjecture.
- Maximum 900 words.
- Give numbers: predicted val loss per arm, and a probability for each registered verdict.

#### Goal and win conditions
A small language model with a "limbic" theme layer must beat a plain GPT of the same Cortex at 200M training tokens. The owner will then spend more compute (a 500M-token run). The audit goal: find bugs and logic errors BEFORE the 3-hour Step 5 run starts. A win for this debate = a list of defects I did not see, or a confirmed statement that my list is complete and correctly ranked.

#### Hardware and measured baselines
- AMD RX 9060 XT 16 GB (ROCm), bf16, one seed (seed 0) per arm, identical data order across arms (I verified the sample stream is the same).
- Cortex: 6-layer, d=384, 6 heads, ctx 512, BPE vocab 8192, Muon lr 8e-3 for 2D matrices, AdamW for the rest. 12,207 steps of 32×512 tokens.
- Step 4 results at 200M tokens (val nats): flat GPT 3.4103 (13.76M non-embedding params). Mode A Hebbian 3.4025. Mode B Hebbian 3.4120. Mode B Hybrid 3.4097 with zero-theme ablation delta +0.388 nats.

#### The design (see `files/`)
1. Router ("limbic"): 64 leaky threshold nodes with lateral links run a 512-step causal recurrence over the sequence. `hybrid` = JumpReLU nodes trained by surrogate-gradient BPTT plus a fast within-sequence Hebbian lateral matrix. `hebbian_oja` = zero-backprop WTA prototypes.
2. Mode B: each fired node wakes its own micro-net (384→64→128, squared leaky ReLU). Outputs are summed, weighted by firing amplitude, into a 128-d theme vector.
3. Each Cortex block at or after `limbic_layer` adds `gate * theme_proj(theme)` to the residual stream. The gate is zero-initialised.
4. Step 5 change A: the 3D micro-net bank moves from AdamW (lr 2e-3, wd 0) to `BatchedMuon3D` (per-expert Newton-Schulz orthogonalised update, lr 8e-3, wd 0.1).
5. Step 5 change B: `limbic_layer=2`. The router and micro-nets read the residual stream after Cortex blocks 0–1. Micro-net gradients flow back into blocks 0–1. The router input is detached.
6. Step 5 change C: the recurrence runs in one fused Triton kernel (forward + hand-written BPTT backward). The fast lateral matrix updates every 8 tokens (was every token).
7. Arms: `hybrid_muon_l0` (A + C), `hybrid_muon_l2` (A + B + C), `hebbian_muon_l2` (A + B + C, Hebbian router).
8. Registered rules: `MUON_BOTTLENECK_CONFIRMED` if l0 arm ≤ 3.3997. `MIDCORTEX_CONFIRMED` if l2 ≤ l0 − 0.010. `SCALE_WIN` ≤ 3.3953. `SCALE_STRONG_WIN` ≤ 3.3803. Health bar: zero-theme ablation delta ≥ +0.010.

#### Evidence I collected today
- E1. Triton vs pure-PyTorch parity, real Step 5 configs, B=4, T=512, fp32, NVIDIA GPU: loss identical to 1e-6, every parameter gradient relative error ≤ 4e-6 (w_lat, w_in, decay, all Cortex blocks). I also derived the backward kernel by hand and found no error.
- E2. Under bf16 autocast the OLD Python loop ran the lateral matmuls in bf16. The Triton kernel runs fp32. Gradient cosine old-vs-new for `w_in` = 0.995, one threshold flip in 1,048 firings.
- E3. `BatchedMuon3D` matches `torch.optim.Muon` per slice (test passes, tolerance 5e-4).
- E4. Parameter counts: flat 13.763M. l0 arm 16.183M. l2 arm 16.085M. Micro-bank = 2.097M total, about 8% active per token.
- E5. Config diff Step 4 hybrid → Step 5 l0: optimizer type, micro LR 2e-3 → 8e-3, wd 0 → 0.1, fast lateral update interval 1 → 8, recurrence precision bf16 → fp32.
- E6. Config diff l0 → l2: layer 0 → 2, `detach_input` true → false (micro-nets now train blocks 0–1 and the embedding), `detach_router` false → true, theme-conditioned blocks 6 → 4.
- E7. The parity test never ran on the AMD target under pytest. The runner checks only that Triton imports.

#### My findings, ranked (attack these)
- F1. `MIDCORTEX_CONFIRMED` is not a clean attribution. The l2 arm changes layer position, opens a new gradient path into blocks 0–1, and removes two conditioned blocks. More basic: a Mode B bank at layer 2 is a gated extra FFN. No arm separates "routing helps" from "17% more parameters help".
- F2. The zero-theme ablation is not a valid health bar for Mode B. Step 4 already shows +0.388 nats of reliance with a −0.0006 net gain. Reliance is not benefit. I propose an eval-only routing-shuffle ablation (permute which node fires, keep rate and amplitude) and one control arm: a single dense micro-net with the same active parameter count and no router.
- F3. `MUON_BOTTLENECK_CONFIRMED` bundles five changes (E5). A 4× LR change alone can give 0.010 nats.
- F4. One seed. The thresholds are 0.010–0.015 nats. The seed noise floor is not measured.
- F5. No parity gate on the real device (E7).
- F6. Hebbian l2 arm: the WTA prototypes cluster hidden states that the micro-nets now reshape by backprop. Step 4 named "moving target" as the cause of Mode B Hebbian's loss of trust. This arm adds a second moving target.
- F7. `BatchedMuon3D` gives every expert a full-size orthogonal step from ~1,200 tokens, where a Cortex matrix sees 16,384. Same step size, about 3.7× lower gradient SNR. No LR sensitivity arm exists.
- F8. Muon on the zero-diagonal `w_lat` writes non-zero values to the masked diagonal (harmless in forward, pollutes the unmasked `w_lat_max` diagnostic).
- F9. With an 8-token update interval the fast Hebbian rule credits "i recent → j fired" even when j fired earlier in the same chunk. It is still causal for the forward pass.

#### My doubts
- (a) Is F7 real? Does orthogonalised-update theory say sparse experts need a lower LR or higher momentum, or is Muon indifferent to per-expert batch size?
- (b) Is the routing-shuffle ablation in F2 the right control, or does it only measure co-adaptation again?
- (c) The registered 70% probability for `SCALE_STRONG_WIN` (−0.030 vs flat). My estimate is far lower. What is yours?
- (d) Did I miss a defect in `limbic_triton.py` backward (for example the fast lateral matrix treated as a constant, the surrogate term at non-fired units, the step-0 boundary)?
- (e) Mode B gives the router a gradient only at units that fired. Is homeostasis alone a sufficient recruiter, or is this a known dead-expert failure mode?
- (f) Is the squared leaky ReLU micro-net under Muon with wd 0.1 and an unnormalised summed output a stability risk at lr 8e-3?

#### What I ask from you
1. Objections to F1–F9, ranked, each with a predicted failure if I am wrong.
2. A position on each doubt (a)–(f).
3. Any bug in the files that I did not list. Cite file and line.
4. One structural idea I did not consider.
5. The first experiment you would run before the 3-hour launch, and its kill rule.
6. Predicted val loss for the three arms and a probability for each registered verdict.

## Round 1 - peer reply

1. OBJECTIONS TO F1-F9 (RANKED)

1) F2: Zero ablation causes out-of-distribution shocks [LIT arXiv:2409.09951] and misses self-repair [LIT arXiv:2307.15771], yet both fixes you propose fail. Eval-only routing-shuffle still measures co-adaptation [CONJ], while a dense micro-net controls active FLOPs, not sparse capacity [LIT arXiv:2402.07871] or random hash routing [LIT arXiv:2106.04426]. Failure: l2 beats the dense control and drops on shuffle, falsely crediting routing when fixed hash routing matches it [CONJ].

2) F9: Severely under-ranked. Boolean-OR chunk_fb (limbic.py:591, limbic_triton.py:111) paired with geometric fast_lr_chunk = 5.695*fast_lr (limbic.py:570, limbic_triton.py:328) over-credits single firings 5.7x-11.9x. After L1 renorm (limbic.py:596), fast_lat retention drops from ~40-47% to ~5-7%, turning fast weights [LIT arXiv:1610.06258] into an 8-token overwrite buffer [CONJ]. Failure: corrupted fast memory drags l0/l2 downward, confounding MUON_BOTTLENECK_CONFIRMED [CONJ].

3) F4: Beyond single-seed noise, init_weights (model.py:198-210) draws theme_proj from RNG g inline, giving flat, l0, and l2 different Cortex weights in blocks 1-5 (l0) and 3-5 (l2). Failure: unpaired init adds ~0.005-0.010 nats noise, flipping 0.010-nat verdicts [CONJ].

4) F1: You treat l2 only as an upside confound, missing opposing drags: l2 drops conditioning on blocks 0-1 (model.py:129) and feeds uncentered Muon states into its first MoE layer, doubling bias span and overloading top experts 4x-7x [LIT arXiv:2610.37914]. Failure: early routing imbalance depresses l2 gains [CONJ].

5) F3: Blaming 4x LR alone is backward. Step 4 AdamW (wd=0) let weights drift while gate_rms fell to 0.0095 (step4_result_2026-11-24.md:47); 4x AdamW LR at wd=0 breaks rotational equilibrium [LIT arXiv:2305.17212], whereas wd=0.1 plus Muon RMS matching [LIT arXiv:2502.16982] drives gains [CONJ]. Failure: an unregularized 4x-LR AdamW control destabilizes and falsely credits Muon [CONJ].

6) F7: Mean SNR (3.7x) misses the spike mechanism. BatchedMuon3D (optim.py:99-119) gives any single-token expert a full spectral step, inflating rank-k noise into MoE Muon loss spikes [LIT arXiv:2610.37062]. Failure: uniform LR cuts hurt active experts while rare experts still spike [CONJ].

7) F5: Too low. _hybrid_bwd_kernel keeps five 64x64 fp32 tensors (80 KB) live per workgroup (limbic_triton.py:157-180) under experimental ROCm flags (PREREG_step5.md:22). Failure: VGPR spills erase the 4x speedup or silently miscompile reductions [CONJ].

8) F6: Valid, yet HebbianOjaLimbic alone centers router inputs (limbic.py:368), countering Muon first-MoE-layer overload [LIT arXiv:2610.37914]. Failure: dismissing Hebbian hides hybrid_muon_l2's uncentered imbalance [CONJ].

9) F8: Low priority, yet diagonal drift inflates w_lat_max cited as learned association (step4_result_2026-11-24.md:47). Failure: spurious qualitative lateral-link claims [CONJ].

2. DOUBTS (a)-(f)

(a) F7 is real. Muon convergence and critical batch size depend on gradient noise variance, momentum, and weight decay [LIT arXiv:2507.01598]; optimal LR varies with batch size via curvature-to-noise ratio [LIT arXiv:2610.08975], and lower LR or energy-calibrated steps stabilize MoEs [LIT arXiv:2610.37914] [LIT arXiv:2610.37062]. Use micro_lr_mult 0.4-0.5 [CONJ].

(b) Routing-shuffle only re-measures co-adaptation/OOD shock [LIT arXiv:2409.09951] [CONJ]. Train a frozen hash-routed Mode B control [LIT arXiv:2106.04426] instead [CONJ].

(c) 70% for SCALE_STRONG_WIN is far too high. Chinchilla and fine-grained MoE scaling laws [LIT arXiv:2203.15556] [LIT arXiv:2402.07871] predict ~0.015-0.025 nats for +17% total / +3% active params at 200M tokens [CONJ]. My estimate: 12% [CONJ].

(d) Algebraic backward (limbic_triton.py:168-227) matches detached-fast_lat PyTorch. Two hidden defects: fast_lr_chunk above, and BPTT instability at limbic_triton.py:194,218 where j1=1.1 near threshold gives Jacobian beta - reset_scale*theta*j1 < -1 once theta > 2.91 (cap 50.0, limbic.py:226) [LIT arXiv:1901.09948] [CONJ].

(e) MicroNetBank (limbic.py:118-137) zeroes d_act on non-fired units, starving JumpReLU's sub-threshold surrogate [LIT arXiv:2407.14435] of readout credit while passing lateral/reset gradients via ds_next (limbic_triton.py:183,218). Homeostasis prevents dead nodes like loss-free bias balancing [LIT arXiv:2408.15664], but recruits blindly; ReLU routing [LIT arXiv:2412.14711] fixes this [CONJ].

(f) Real risk. Under Muon wd=0.1 [LIT arXiv:2502.16982] [LIT arXiv:2305.17212], w1 RMS can rise 3x-6x, scaling squared leaky ReLU [LIT arXiv:2109.08668] by 9x-36x before summing 0-37 experts without RMSNorm (limbic.py:134-137, model.py:106). Worse, theme_gate uses AdamW lr=8e-3 (optim.py:201-208, step5_modeb_hybrid_muon_l2_200m.json:45,47) near 0.0095 (~84% step/magnitude) [CONJ].

3. UNLISTED BUGS

- limbic.py:566-570,591-596 & limbic_triton.py:111-116,324-328: OR chunk_fb plus geometric fast_lr_chunk over-credits 5.7x-11.9x and wipes ~93% of fast_lat [CONJ].
- model.py:198-210: inline theme_proj RNG draws break Cortex init parity across arms.
- model.py:96,106 & optim.py:173-174,201-208: theme_gate uses AdamW lr=8e-3 on unnormalized theme_ctx.
- limbic.py:226 & limbic_triton.py:194,217-218: theta ceiling 50.0 allows exploding BPTT (theta > 2.91) [CONJ].
- limbic.py:533-535 vs 367-370: Hybrid omits router input centering [LIT arXiv:2610.37914].

4. STRUCTURAL IDEA

Add a dense shared expert [LIT arXiv:2401.06066], RMS-normalize theme_ctx, and feed routed micro-nets a causal leaky EMA of h_t instead of raw h_t, forcing multi-token theme computation rather than redundant token-local FFNs [CONJ].

5. FIRST EXPERIMENT AND KILL RULE

Run a 30s RX 9060 XT Triton parity/speed gate (kill if fp32 rel grad err > 1e-4 or speed < 40k tok/s). Fix fast_lr_chunk and RNG parity, then run 25M tokens (~7 min each): l2 at micro_lr_mult 1.0 vs 0.5 plus frozen hash-routed l2_hash [LIT arXiv:2106.04426]. Kill the 3h launch if 1.0 trails 0.5 by >=0.005 nats or spikes >0.2 nats, max(theta) > 2.9, or l2 fails to beat l2_hash by >=0.005 nats [CONJ].

6. PREDICTIONS (AS CODED)

200M val loss [CONJ]:
- hybrid_muon_l0: 3.399 (3.392-3.408)
- hybrid_muon_l2: 3.390 (3.381-3.401)
- hebbian_muon_l2: 3.397 (3.389-3.409)

Verdict probabilities [CONJ]:
- MUON_BOTTLENECK_CONFIRMED: 52%
- MIDCORTEX_CONFIRMED: 45%
- SCALE_WIN: 68% (l2 65%, hebbian_l2 35%, l0 25%)
- SCALE_STRONG_WIN: 12%
- SCALE_PASS only: 22%; SCALE_FAIL (all arms): 10%


## Round 2 - question

### Round 2 (closing round). Maximum 600 words. Plain text only. Same tagging rules.

#### Citation check (a separate agent fetched all 18 IDs from the live arXiv API)
- All 18 IDs exist. 16 support the claim you attached.
- PARTLY: arXiv:2610.37062 — the abstract confirms Muon loss spikes in sparse MoE and the energy fix. It does not state your "full spectral step from very few tokens" mechanism. Treat that as [CONJ].
- PARTLY: arXiv:2409.09951 — the abstract does not mention zero ablation or out-of-distribution shock. Treat as [CONJ].

#### Accepted (each confirmed by my own measurement)
1. Init parity (your bug 2). Confirmed: vs flat, the l0 arm differs in blocks 1–5 and both l2 arms differ in blocks 3–5. Embedding and earlier blocks are identical.
2. Chunked fast rule over-credit (your F9 upgrade). Confirmed in direction, smaller in size. On bursty 7.4% firing: fast_lat cosine per-token vs chunked = 0.86, column mass 0.275 vs 0.200, old content kept per chunk in fired columns = 12% (your estimate 5–7%, decay-only is 43%). Functional effect: 6% of firings change, where the whole fast path changes 12–20%.
3. BPTT instability (your bug 4). My first test (iid inputs, theta up to 25) showed clean decay, and I was ready to dispute. A second test with persistent inputs proved you right: effective lateral std 0.18, theta 12 → gradient inf then NaN with a FINITE loss. At theta 6 the gradient at lag 128 exceeds lag 0. The training loop guards only the loss. Step 4 measured theta = [0.05, 2.75, 7.07] (min, mean, max) for Mode B hybrid at layer 0, with zero NaN.
4. F5 raised. F7 raised (see new evidence).

#### Disputed
- Your "84% step/magnitude" for theme_gate pairs the peak LR 8e-3 with the end-of-run gate 0.0095. At the end the LR is 8e-4. Measured pairs: gate 0.035 at LR ≈ 7.6e-3 (22%), gate 0.0095 at 8e-4 (8%). The mechanism stands, the number does not. Defend or concede.
- Frozen hash control: I propose a config-only version with no new code — the same hybrid router with `limbic_lr_mult = 0` (random frozen `w_in`, `w_lat`, decays; homeostasis still runs), `fast_scale = 0`. Is this an acceptable stand-in for hash routing, or does leaky integration over a random projection give it real context information?

#### New evidence: the l0 arm is LIVE now (launched before this audit finished)
Step 5 `hybrid_muon_l0`, val loss vs flat vs Step 4 hybrid (AdamW micro-nets) at the same token counts:
- 25M: 4.2923 vs 4.0586 vs 4.0607 (gap to flat +0.234)
- 50M: 4.1925 vs 3.8945 vs 3.9117 (+0.298)
- 75M: 3.9288 vs 3.8000 vs 3.8208 (+0.129)
Other live numbers: 57k tok/s. fire_rate 0.050–0.064 (target 0.08). mean theta 1.49 → 1.32 → 1.34 (Step 4 was about 3.2 at this point). active_max 28. theme_gate_rms 0.016 / 0.020 / 0.012. zero-theme delta +0.09 / +0.13 / +0.21. No NaN. LR is on cosine decay: 8e-3 peak, about 5.5e-3 at 82M.
The l2 hybrid arm starts automatically in about 35 minutes with the same code and micro LR.

#### Questions
- (g) Rank the causes of the +0.13 to +0.30 deficit: micro-net Muon LR too high for sparse experts, the chunked fast rule, squared-activation scale growth with a tiny gate, other. Give a probability for each.
- (h) Predict the l0 final val loss at 200M now, given this trajectory. Step 4 hybrid closed a +0.031 gap between 100M and 200M.
- (i) Decision: let the l2 arm launch as registered, or stop the chain after l0 and relaunch l2 with a lower `micro_lr_mult`? State the cost of each error.
- (j) For the BPTT risk in l2: which single safeguard is smallest and does not change the forward pass — detach the reset path in backward, a finite-gradient guard that skips the step, or a separate clip for limbic parameters?

#### Closing asks
1. Sign or do not sign this finding list as complete and correctly ranked: (1) micro-net LR under Muon, shown by the live deficit; (2) BPTT non-finite gradient risk with a loss-only guard; (3) no routing or capacity control, so no attribution; (4) zero-theme delta is not a health bar; (5) chunked fast rule bias; (6) unpaired init plus one seed; (7) no parity gate on the AMD device. Name the smallest change that gets your signature.
2. Every remaining dissent, one line each, with the probability that your alternative is right.
3. The one measurement that would most change your mind.
4. Updated probabilities for the registered verdicts.

## Round 2 - peer reply

CITATION NOTE
Re-tagging single-token spectral-kick (beyond MoE Muon spikes in [LIT arXiv:2610.37062]) and zero-ablation OOD shock (beyond optimal ablation in [LIT arXiv:2409.09951]) as [CONJ].

DISPUTED POINTS
- theme_gate ratio: I concede the 84% error (pairing peak LR 8e-3 with final gate 0.0095). Yet live l0 strengthens the mechanism: contemporaneous cosine LR/gate ratios hit 49% at 25M (7.8e-3/0.016), 35% at 50M (7.0e-3/0.020), and 49% at 75M (5.9e-3/0.012), double Step 4's 22% [CONJ].
- Frozen hash control: Frozen hybrid (limbic_lr_mult=0, fast_scale=0) retains beta in [0.60,0.97] and lateral links, making it a Liquid State Machine reservoir with fading context [LIT DOI:10.1162/089976602760407955], not stateless hash routing (it tests learned vs untrained reservoir). For zero-code stateless hash routing, use hebbian_oja with decay_min=decay_max=0.0, hebb_lr=0, repel=0, lateral_scale=0, reset_scale=0 (limbic.py:145-147,373,400) [CONJ].

QUESTIONS (g)-(j)
(g) Primary cause of live l0's +0.13 to +0.30 deficit [CONJ]:
1. Micro-net Muon LR too high for ~820-1,050 tokens/expert (16-20x smaller batch than Cortex) [LIT arXiv:2507.01598] [LIT arXiv:2610.08975]: 55% (explains noisy d_act holding theta at 1.34 vs 3.2 and the -0.169 snap-back as cosine LR fell to 5.9e-3).
2. Squared-activation scale growth plus tiny theme_gate jitter (35-49% step/mag; rising zero-theme delta while gate shrinks): 30%.
3. Other (unverified AMD ROCm Triton drift or global grad_clip throttling Cortex): 12%.
4. Chunked fast rule (only 6% firing change): 3%.

(h) Live l0 200M val loss: 3.422 (range 3.405-3.445) [CONJ]. As LR decays toward 8e-4, transient turbulence should dissipate and Muon micro-nets recover fast [LIT arXiv:2502.16982], but ~35-45M wasted high-LR tokens leave a permanent ~0.01-0.02 nat lag behind flat [LIT arXiv:2203.15556] [CONJ].

(i) Stop after l0 finishes, run the 30s ROCm parity gate, and relaunch l2 at micro_lr_mult=0.5 [CONJ]. Letting registered l2 launch backpropagates LR=8e-3 turbulence into blocks 0-1 (detach_input=false), wasting ~2 GPU-hours and risking BPTT NaN; stopping costs one prereg addendum plus ~1h if re-running l0 at 0.5 [CONJ].

(j) Detach the reset path in backward (drop -d_u0*(reset_scale*theta) at limbic_triton.py:218; detach s in reset at limbic.py:579). One line, zero forward change, cures theta-driven negative-eigenvalue blowup, and stabilizes SNN surrogates [LIT DOI:10.1162/neco_a_01367]. Separate limbic clipping fails after kernel inf/NaN; step-skipping merely stalls [CONJ].

CLOSING ASKS
1. DO NOT SIGN. Smallest fix for my signature: add unnormalized theme_ctx plus high theme_gate LR (and missing Hybrid L2 centering [LIT arXiv:2610.37914]), and promote the 30s AMD parity gate from item 7 to top-3 before relaunch [CONJ].

2. Remaining dissents [CONJ]:
- theme_gate LR/scale coupling materially contributes to live l0's deficit: 65%.
- Frozen hybrid is a spiking reservoir [LIT DOI:10.1162/089976602760407955], not stateless hash routing; zero-decay frozen hebbian_oja is the clean control: 85%.
- Uncentered Hybrid L2 suffers Muon first-MoE-layer imbalance [LIT arXiv:2610.37914] even after lowering micro LR: 60%.
- Stopping after l0 beats launching registered l2 unchanged: 85%.

3. Decisive measurement: a 25M-token l0 rerun at micro_lr_mult=0.5 right after a 30s ROCm parity pass; if parity passes yet a >+0.10 gap persists at 25M, my top cause ranking is falsified in favor of gate/scale instability [CONJ].

4. Updated probabilities (as-registered code) [CONJ]:
- MUON_BOTTLENECK_CONFIRMED: 8%
- MIDCORTEX_CONFIRMED: 50%
- SCALE_WIN: 22% (l0 3%, hybrid_l2 12%, hebbian_l2 15%)
- SCALE_STRONG_WIN: 2%
- SCALE_PASS only: 48%; SCALE_FAIL (all arms): 30%
(If relaunched at micro_lr_mult=0.5 with detached reset and fixed fast_lr_chunk: SCALE_WIN ~55%, SCALE_STRONG_WIN ~10% [CONJ].)

