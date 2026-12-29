# Ouro-Organos design audit (read-only, 2026-11-26)

## Context

Nate wants to graft the Organos Limbic layer onto frozen `ByteDance/Ouro-1.4B` and test it on the RX 9060 XT before he spends Colab A100 hours. This file is the audit. I changed no repo files. Confidence tags: **[H]** I read the code or did the arithmetic. **[M]** strong inference. **[L]** conjecture, measure first.

**The verdict:** the plan as written (in-window, T=512, FineWeb-Edu, final-pass CE) will most likely produce a "win" that a stateless adapter also gets. Ouro sees all 512 tokens with 96 full-attention layers. The Limbic reads `h_0`, and `h_0` is already a function of that same prefix. The only place where the Limbic can give information that attention does not have is **state that outlives the attention window**. Pilot 1 must test that claim, and the current code cannot carry state that far (finding F1).

---

## Q1. Scientific validity

### Does the graft fix the l0 and l2 problems?
- **l0 capacity confound:** partly. Mode A has no micro-nets, so the "sparse token-FFN capacity" (77 % of the l0 gain, `notes/step5a_result_2026-11-24.md:63`) goes away. A new confound replaces it: any trainable map from `h_0` into passes 1–3 lowers CE (adapter capacity plus domain shift). Only a matched stateless adapter control removes it. [H]
- **Router input:** fixed. `h_0` is contextual (24 full-attention layers), not `rms_norm(embed(tok))`. [H]
- **l2 shallow tail:** fixed for depth. Tap 0 conditions 72 effective layers. [H]

### The full-attention question (direct answer)
- Within the window, the Limbic adds **zero new information**. It is a deterministic causal function of `h_0[≤t]`, and Ouro's attention reads `h[≤t]` exactly, 96 times. [H]
- It can add only two things in-window: (1) trainable capacity, and (2) an inductive bias (a sparse, slow, thresholded summary). A 1.4B model trained on 7.7T tokens already builds topic summaries in its residual stream. So expect in-window `L − stateless ≈ 0 ± 0.003` nats. [M]
- **The one defensible niche:** a constant-size associative state that persists **past the attention window**. Ouro sees a 512-token segment. The Limbic sees the 2,048+ token stream. Attention cannot compete there by construction, and frozen Ouro with full context gives a clean upper bound.

### #1 false-positive path
- **Adapter capacity plus domain shift, credited to Limbic dynamics.** A learned map `h_0 → δ` lowers CE on any training corpus. [H]
- Two smaller paths, both caused by the harness:
  - If the injected `h_k + δ` is the tensor stored in `hidden_states_list[k]`, the adapter gets a direct linear path to `lm_head` (`modeling_ouro.py:606-608, 745-747`). It can then learn a logit bias that never goes through the cortex. Record `h_k` **before** the injection. [H]
  - If you train on the `expected_logits` loss, the adapter can move gate probabilities (`modeling_ouro.py:722-733`). It can then lower CE by changing the weight of each pass, with no improvement to any pass. [H]

### #1 false-negative path (ranked)
1. **The decay cap (F1).** The cross-segment state decays to almost nothing (×4e-4 after 512 tokens). The carry test then fails because the code cannot hold state, not because the idea is wrong. [H]
2. **Read-port bottleneck.** Frozen Ouro may not read an additive vector at the pass boundary with enough fidelity. The oracle-port arm (Q5) measures this. [L]
3. **Homeostasis does not settle.** Pilot 1 has ~1,526 optimizer steps. Step 8 had ~61k. Calibrate theta at init (Q4). [M]
4. **The gap is too small.** On FineWeb-Edu, the CE gap between a 512 window and a 2,048 window may be only a few hundredths of a nat. Measure it first (pre-flight P0). [L]

---

## Q2. Loss and Ouro's loop mechanics

**Use (a): CE on `lm_head(h_3)` only. Freeze the gate. Use no KL term.**
- (b) `expected_logits`: rejected. It is not the inference path (threshold 1.0 picks the last step), and the gate-reweight path is open (see above). [H]
- (c) per-pass average: rejected. It pays the Limbic to improve `h_1` and `h_2`, which inference does not use, and it dilutes the signal. [M]
- (d) KL to frozen Ouro: not needed. The backbone is frozen and the port is zero-init and additive, so `gate = 0` gives back base Ouro exactly. A KL term would penalise the very shift you want to measure. Keep KL for a later LoRA arm.
- **Log but do not optimize:** CE at `h_0..h_3` (pre-injection) and the expected-logit CE with the frozen gate. These are diagnostics.

### Traps in `OuroModel.forward`
- **T1. The pass-boundary scale.** [H] `h_k = self.norm(h)` (`modeling_ouro.py:606`) is the **lm_head input space** and also the start of pass k+1. Its RMS is about `rms(norm.weight)`, not the embedding scale. Pass 0 starts from raw embeddings (likely RMS ~0.01–0.05). Passes 1–3 start from normed vectors (likely RMS ~1 or more). Measure both values. Inside a pass, each of the 48 sublayers adds a sandwich-normed output (`input_layernorm_2`, `post_attention_layernorm_2`, lines 414, 421), so the boundary injection is strongest at the first layer of the pass. It thins out after that.
  - **The fix:** `δ_k = g_k · s_k · theme_proj(theme_ctx)`, where `s_k` is a fixed buffer equal to the measured `rms(h_k)`, and `g_k = 0.5·tanh(a_k)` with `a_k` zero-init and one per pass. Then `g_k` is the injection size as a fraction of the residual, and it can never exceed 0.5. Init `theme_proj` so that its output RMS is about 1 at the typical firing level. Do not RMS-normalise the theme per token, because that would remove the firing-strength information.
- **T2. bf16 early exit at `threshold = 1.0`.** [M] `stacked_exit_pdf` and its `cumsum` (line 781) are bf16. The bf16 spacing just below 1.0 is 2⁻⁸, so a cumulative value ≥ 0.998 rounds to 1.0 and the code exits early on confident tokens. Always evaluate with an explicit pass index (or compute the gate in fp32). Never use the threshold path for scoring.
- **T3. Cache.** [H] `config.use_cache = true` (`config.json:59`) makes a 96-slot `UniversalTransformerCache` during training forwards (lines 542-549). Pass `use_cache=False`. Your own loader probably bypasses this already. Check it.
- **T4. Ouro's training objective.** [L] I recall that the Ouro paper uses an expected per-step loss with an entropy term. The HF code takes CE of mixed logits. They are not the same. This does not matter if you use (a).

---

## Q3. Tap, injection, and plasticity

- **Tap 0, inject at the start of passes 1, 2, and 3. Use one shared `theme_proj` and per-pass bounded gates.** [M]
  - Tap 2 doubles throughput but conditions only 24 layers. In the carry design, the frozen model needs depth to turn a compact state into token predictions. The 2× speed does not pay for 3× fewer conditioned layers.
- **No injection inside layers for Pilot 1.** [H/M]
  - The layers are shared across passes. An in-layer site also perturbs pass 0, unless you gate it per (pass, layer). With tap 0 that is circular: the Limbic reads `h_0`, so pass 0 must stay clean.
  - Each extra site adds adapter capacity, which makes the confound bigger and harder to match.
  - `h_k` is a clean, documented interface: the same space as the lm_head input.
- **Cortex: 100 % frozen.** LoRA adds domain-adapting capacity to the arm you test, and the LoRA weights in the shared layers also change pass 0. Add LoRA only if the oracle port (below) shows that the frozen read is the bottleneck.
  - **The diagnostic that tells you frozen Ouro blocks the read:** the oracle-port arm. A stateless adapter reads `h_0` computed with the **full 2,048-token context** and injects it into the 512-window run. If even this oracle recovers < 25 % of the gap G, the port is the bottleneck, not the Limbic.
- **Iterative Limbic across passes: no.** It triples the serial kernel time, makes the Limbic input depend on its own injection, and tests nothing that the main claim needs.

---

## Q4. Scaling math, kernel, homeostasis, optimizer

### F1 (must fix): the decay range is capped at 0.984 [H]
- `HybridAssociativeLimbic`: `beta = 0.30 + 0.685·sigmoid(decay_logit)` (`limbic.py:672, 741`), so β < 0.985. The init clamp `p ≤ 1 − 1e-3` gives β_max ≈ 0.984, a half-life of about 44 tokens. The planned "0.50 → 0.995" becomes 0.50 → 0.984 with no warning.
- Step 8 used `decay_max = 0.97`, a half-life of about 23 tokens. Every Organos result so far used a phrase-scale memory, not a passage-scale one.
- After 512 tokens: 0.97⁵¹² ≈ 2e-7, 0.984⁵¹² ≈ 4e-4, 0.999⁵¹² ≈ 0.60.
- **The fix:** parameterise in log space, `β = 1 − exp(ℓ)`, with `ℓ` learnable and log-spaced at init for half-lives from 2 to ~700 tokens (β up to 0.999). The sigmoid form also has almost no gradient near 0.999.
- **`fast_lat` has the same problem:** `fast_decay = 0.9` per token, a half-life of 6.6 tokens. With `fast_every = 8` it keeps 0.43 per chunk. For the carry design, set `fast_decay = 0.998`.

### `fl` VRAM: `bytes = B · G · (T/fast_every) · M² · 4` [H]

| Layout | T | fe=8, per sequence | fe=1, per sequence |
|---|---:|---:|---:|
| 8 × 128 | 1,024 | 64 MiB | 512 MiB |
| 8 × 128 | 2,048 | 128 MiB | 1 GiB |
| 16 × 64 | 1,024 | 32 MiB | 256 MiB |
| 16 × 64 | 2,048 | 64 MiB | 512 MiB |

- Multiply by the number of sequences in the micro-batch. Keep `fe = 8`. `fe = 1` at 8 × 128 with 8 sequences of 2,048 tokens needs 8 GiB.
- `act/u0/u1/s0/dir` cost `B·T·1024·4` bytes each: 8 MiB per 2,048-token stream. This is trivial.

### Register pressure: choose 16 × 64, not 8 × 128 [M]
- The forward keeps `w_slow`, `diag`, `fast_lat`, and `w_eff` as full M×M fp32 tiles. The backward adds `dw_acc`.
- At M = 128 that is 4–5 × 64 KiB per program. With Triton's default 4 warps (128 lanes in wave32), each tile needs 128 VGPRs per lane, so 512–640 in total. That is above the 256-register limit, so the kernel spills.
- At M = 64 it needs about 32 registers per tile, which fits. All past runs used M = 64. M = 128 passes `triton_limbic_available` but was never benchmarked. Measure it before you use it.
- A 2D `(B, G)` grid with G = 16 also fixes pre-scale audit #6. One 2,048-token document then gives 16 programs, not 1.
- **The cost:** W_lat becomes block-diagonal, so lateral spreading happens only inside a nucleus. That is a change to non-negotiable #3. Write it into the PREREG.

### Rates and inputs
- **`target_rate = 0.04`:** about 41 active nodes per token, or 2.6 per 64-node nucleus. A rate of 0.08 at 1,024 nodes gives about 82 active nodes, which is a dense code and not a "theme". [M]
- **`w_in` 2048 → 1024:** unit rows, about 2.1M parameters. This is fine. Keep `in_mean` centering. `center_mom = 0.99` gives a time constant of 100 steps out of ~1,526, which is fine. [H]
- **Outlier channels:** LLM residual streams often carry a few massive channels. If the top 8 channels of centred `h_0` hold > 25 % of the energy, add a per-channel running-variance divisor. Otherwise the cosine routing sees mostly those channels. [L]

### Homeostasis: per-token parity with Step 8 [H]
- Step 8 used `batch 32 × ctx 512 = 16,384 tokens/step` and `homeo_lr = 0.20`. Keep **16,384 tokens per step** and `homeo_lr = 0.20`, and the per-token homeostasis is identical.
- 25M tokens is then 1,526 steps. That is too few for a cold theta (`1.8` init). **Calibrate theta at init:** run 16 documents through, set θ_m to the (1 − target) quantile of u_m, and repeat 3 times so that reset and lateral effects settle.

### Optimizer [M]
- Trainable parameters, about 2.95M:
  - `w_in`: 2.10M
  - `theme_proj`: 0.52M
  - `w_out`: 0.26M
  - block `w_lat`: 65k
  - decays: 1k
  - gates: 3
- **Muon** (match_rms) for `w_in`, `w_out`, and `theme_proj`. **BatchedMuon3D** for the `(16, 64, 64)` block W_lat (it already exists in `optim.py`). **AdamW** for the decay parameters and gates.
- `lr = 3e-3`, `limbic_lr_mult = 1.0` (there is no cortex to protect), warmup 50, linear decay to 0 (the proven Straight-to-Zero), `wd = 0`.
- **Every arm uses the same pre-registered LR. Tune no arm.** That is fairer than tuning only L.

### Mode A on a frozen 2048-d backbone [H/M]
- The injection is `δ_t = Σ_m a_{t,m} · v_m`, a rank ≤ 256 dictionary of fixed steering vectors. It depends on the current token only through which nodes fire.
- So Mode A can deliver only slowly-changing **topic offsets**. The frozen layers must turn those offsets into token-specific predictions. Steering-vector results suggest that frozen LMs do read additive topic directions, so Mode A is a fair first test.
- **The specific failure mode:** a static offset is exactly what domain adaptation produces. That is why the C1 control is mandatory.
- Keep Mode A for Pilot 1. Mode B on 2048-d micro-nets is expensive and brings back the capacity confound.

---

## Q5. Pilot 1 pre-registration blueprint

### Design: "Limbic as memory beyond the window"
- Each training item is one document of ≥ 2,048 Ouro tokens, split into 4 consecutive **512-token segments**.
- Frozen Ouro sees each segment alone: positions 0–511, full attention inside the segment.
- The Limbic recurrence runs over the **concatenated 2,048-token `h_0` stream**, with full BPTT through the Triton kernel. Its theme is injected into passes 1–3 of each segment.
- Segment 1 has no carried state, so it is a built-in in-window control.
- The compute is identical to the measured `B=4, T=512, tap 0` benchmark: **1,106 tok/s, 4.3 GiB**.

### Pre-flight (forward-only plus one short arm)
- **P0. Measure the gap.** Run frozen Ouro on held-out long documents and compute `G = CE(512 window) − CE(full 2,048 context)` on segments 2–4. Measure it on FineWeb-Edu long docs and on the philosophy val set, both re-tokenized with Ouro's tokenizer.
  - Train on the corpus with the larger G, and use the other one as OOD eval.
  - **Gate:** G ≥ 0.04 nats. If no corpus reaches this, stop: this backbone leaves no room for the hypothesis.
  - Also log `rms(h_k)` for k = 0..3, `rms(embed)`, and the outlier-channel energy.
- **P1. Smoke test.** Run arm L for 3M tokens (~45 min). Check the health bars and theta calibration.
- **P2. Oracle port.** Run arm O for 5M tokens (~1.3h): a stateless adapter fed `h_0` from full context.
  - **Gate:** `R_O = (CE_C0 − CE_O) / G ≥ 0.25` on segments 2–4. If it is lower, fix the port before you run any Limbic arm.

### Arms (each 25M tokens, ~6.3h, so about 19h for all three)

| Arm | Description |
|---|---|
| **L** | Hybrid Limbic, Mode A, 16 × 64, carried across segments. |
| **C1 stateless** | Same parameters, same port, same tokens, same optimizer. No recurrence: `u_t = inp_t`, no lateral, no `fast_lat`. Same thresholds and homeostasis. This control absorbs adapter capacity, domain shift, and static bias. |
| **C2 segment-reset** | Identical to L, except that all Limbic state (u, s, trace, `fast_lat`) resets at each segment boundary. This isolates the beyond-window claim. |
| C0 | Frozen Ouro, eval only. |

- **Deferred to the A100:** C4, a dense leaky integrator (same carry, no threshold, no lateral). It tests whether the *Limbic* mechanism matters, beyond "any recurrent memory".

### Hyperparameters

| Parameter | Value |
|---|---|
| tap | 0 |
| injection | start of passes 1, 2, 3; `g_k = 0.5·tanh(a_k)`; residual-relative scale `s_k` |
| G × M | 16 × 64 = 1,024 nodes, block-diagonal W_lat |
| theme_dim | 256 |
| target_rate | 0.04 |
| decay | log-space, half-life 2 → 700 tokens (β 0.71 → 0.999) |
| fast_decay | 0.998 |
| fast_every | 8 |
| fast_scale | 0.25 |
| fast_lr (`hebb_lr`) | 0.05 |
| lateral_scale / reset_scale | 0.5 / 0.5 |
| homeo_lr | 0.20, plus theta calibration at init |
| center_mom | 0.99 |
| segment | 512 tokens; stream 2,048 tokens (4 segments) |
| micro / accumulation | 1 document (4 × 512) / 8, so 16,384 tokens per step |
| tokens | 25M (1,526 steps) |
| optimizer | Muon (2D), BatchedMuon3D (block W_lat), AdamW (decays, gates) |
| lr | 3e-3, warmup 50, linear to 0, wd 0 |
| loss | CE on `lm_head(h_3)`, gate frozen |
| val | ~2M tokens of held-out long documents; paired per-token Δ; 1,000× bootstrap over documents |

### Pass/fail bars (all on segments 2–4 unless noted)

1. **Health:**
   - live ≥ 95 %
   - mean fire rate within 0.5–2 × target
   - < 5 % of nodes with theta at a clamp
   - `proto_abs_cos ≤ 0.10`
   - `lateral_share ≥ 1 %`
   - ≥ 10 % of firing from slow nodes (β ≥ 0.995)
   - 0 non-finite skips
   - injection RMS ratio between 0.01 and 0.5
2. **Carry (primary):** `Δ_carry = CE_C2 − CE_L ≥ +0.008` nats, the 95 % CI excludes 0, and `Δ_carry ≥ 0.10 · G`.
3. **Beats the adapter:** `CE_C1 − CE_L ≥ +0.010`.
4. **Sanity:** on segment 1, `|CE_C2 − CE_L| ≤ 0.003`. Neither arm has carried state there.
5. **State content (eval only, on L):** a state carried from a *different* document must cost ≥ 0.003 more than a reset. This shows that the state holds document-specific content.
6. **Report, do not gate:** the cost of `fast_lat` off, of `W_lat = 0`, and Δ for each segment (2 → 3 → 4).
7. **No damage:** `gate = 0` reproduces C0 bit for bit. On the OOD corpus, segment 1 of L is ≤ C0 + 0.005.
8. **Counterfactual steering:** qualitative only, never a gate.

- **Go to the A100** only if bars 1–4 pass. On the A100:
  - 200M tokens
  - 8-segment (4,096-token) streams
  - add C4 and a second seed
- **Kill the line** if `Δ_carry < 0.005`, or if its CI includes 0.

### Blind prior (for the record)
- G ≈ 0.03–0.08 on FineWeb-Edu long docs. The philosophy val set is likely larger.
- R_O ≈ 0.3–0.6.
- Δ_carry ≈ 0.002–0.010.
- **The most likely outcome is a marginal result.** That is why P0 and P2 come before the 19h of arms.
- If you keep the original in-window plan, I predict `L − C1 = 0 ± 0.003` nats.

---

## Code changes that Pilot 1 needs (for the implementation session)
- `src/organos/limbic.py`: log-space decay parameterisation (F1); a `stateless` mode flag (C1); a `reset_every` segment-reset flag (C2); a carry-in/carry-out state API for eval ablations; theta calibration.
- `src/organos/limbic_triton.py`: a 2D `(B, G)` grid with a per-nucleus pointer offset; `fl` shape `(B, G, n_chunks, M, M)`; segment-boundary reset support.
- A new Ouro wrapper: pure-PyTorch passes, pre-injection `h_k` record, per-pass bounded gate, `use_cache=False`, scoring by explicit pass index.
- Reuse `BatchedMuon3D` and the build logic in `optim.py:197-290`, and the `_build_aux` health stats.

## Verification
- Triton parity gate for the 2D grid against the PyTorch loop (G = 16, M = 64, T = 2048, `fe = 8`). Use the same tolerances as Step 5a (`loss_diff ≤ 1e-6`, `rel_grad ≤ 2e-5`).
- `gate = 0` gives the same logits as C0 bit for bit. A segment-1 CE match between L and C2 at init.
- A kernel microbenchmark at M = 64 and M = 128 to confirm or reject the spill finding.
