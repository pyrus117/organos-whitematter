# Organos pre-scale audit: findings and checklist

I kept this read-only and changed no files. There are no correctness bugs in the core forward/backward paths: I checked the Triton backward line by line. What I did find are four confirmed scaling hazards and two training-loop problems that will waste A100 hours. The biggest strategic risk isn't in the code: nothing so far compares the architectures at equal compute.

## 1. Ranked issues

### Confirmed (code or arithmetic)

**1. Attention sharpness is capped by the parameter-free QK-norm** (`model.py:57-61`)
- `rms_norm(q)` and `rms_norm(k)` have no gain, so each has length exactly √64 = 8. SDPA's default scale of 1/8 then limits every attention logit to the range ±8. Unrelated keys land at roughly N(0,1).
- So the most weight one token can get is e⁸/(e⁸ + 511·e^0.5) ≈ **0.78 at ctx 512** and **≈0.47 at ctx 2048**. This limits copying and induction heads, which matter more as models get bigger.
- It affects every arm equally, so your relative rankings still hold. It is a ceiling on absolute loss, and it gets worse at d=768 or longer context.

**2. Too many host syncs, plus a Python loop that blocks `torch.compile`**
- `_build_aux` makes about 7 `.item()` calls on **every training forward** (`limbic.py:357-366`), even though you only log every 50 steps.
- Other syncs:
  - `.tolist()` (`limbic.py:129`)
  - `in_mean_ready.item()` (`limbic.py:723`)
  - `isfinite(loss)` and `loss.item()` on every micro-batch (`train.py:306,310`)
  - `cuda.synchronize` every step (`train.py:355`)
- The 64-iteration expert loop (`limbic.py:132-143`) forces a graph break.
- On the A100 the dense part will speed up 3–5× but this overhead won't. l0 is already at 39.3k tok/s against flat's 74k.
- There's no TF32 enabled anywhere, so the fp32 MicroNetBank and smoothing matmuls miss free A100 speed.

**3. The cosine schedule is tied to `total_steps`** (`train.py:41-49, 243`)
- A 500M run can't be extended to 2B, and every token budget needs its own run.
- With 40 GPU-hours, a warmup-stable-decay schedule is better: one 2B run with short cooldown branches at 500M and 1B.

**4. Training windows are sampled with replacement** (`train.py:301`)
- On the 881M-token `count_corpus.bin`:
  - At **500M** tokens, only about 43% of the corpus is ever seen, and about 24% of compute goes to repeated tokens.
  - At **2B** (2.27 epochs), about 10% of tokens are never seen (e^-2.27) while others are seen 5+ times.
- Separately, nothing in the code checks that `count_corpus.bin` (tokenised on the laptop) uses the same `tokenizer.json` or is disjoint from `val.bin`.

**5. Limbic homeostasis runs per optimizer step, not per token**
- Theta's EMA (lerp 0.1) and multiplicative update are at `limbic.py:318-323`; the `in_mean` momentum of 0.99 is at `limbic.py:694`.
- If you raise the batch size on the A100, all of this adapts at a different rate per token. Either keep batch = 32 sequences or rescale these hyperparameters.

**6. The Triton launch only gets one program per sequence** (`limbic_triton.py:330,378`)
- Each sequence runs serially over T, so micro = 32 gives 32 programs on 108 SMs.
- Use a larger micro-batch on the A100.

### Hazards and conjectures (measure before acting)

**7. Head and logit scale can grow without limit**
- The setup:
  - The head starts at zero and is untied (`model.py:305`).
  - The final norm has no gain (`model.py:262`).
  - The head is trained by AdamW at lr 0.008 with **no weight decay** (`optim.py:12,201-209`).
- Adam's normalised updates keep pushing logits that are already saturated by the softcap, so ‖head‖₂ ≈ 490 is likely to keep rising over 10× more steps.
- This mirrors the modded-nanogpt setup, which works at about 1B tokens, so I rate it **monitor**, not must-fix. Log the share of pre-softcap logits above 15 and the per-row head norms.

**8. Muon orthogonalises the fused QKV matrix as one** (`model.py:52` + `optim.py:167`)
- Q, K and V share a single spectral normalisation instead of being treated separately. This is a minor, known inefficiency.

**9. `results.json` still reports BPB from the 200k-token estimate** (`data.py:54-71` → `train.py:391`)
- That estimate is 3.8838 B/tok, not the exact 3.865417. Make sure the Colab runs use the exact value.

## 2. Strategy

### l0 vs l2

**l0 isn't doing semantic routing.**
- With `limbic_layer=0` and `detach_input=True`, the router only sees the centred `rms_norm(embed(token))` (`model.py:236,243`, `limbic.py:722-729`).
- In `token` mode the micro-nets read the raw token embedding (`limbic.py:238`).
- So l0 is a sparse bank of token-embedding add-ons, switched by the recurrent firing state. That fits your random-router control (about 77% of the gain is capacity) and Δno_theme = 1.64: the Cortex has handed token identity off to the bank.
- This kind of capacity usually still helps at scale, but the gain shrinks relative to the model. At 125M parameters, 2.4M of sparse parameters is about 2%.

**l2 has the only path to real contextual routing, but barely uses it.**
- Its Δno_theme is just 0.096, and there is no random-router control for l2, so its −0.0075 gain can't be attributed to routing.

**The l0 vs l2 gap (0.0048) is a single seed.**
- It is likely inside seed noise, so you haven't shown that either one has a higher ceiling.

**The question that matters at scale is equal compute.**
- l0 runs at about half flat's speed, so in the same A100 hours flat sees about 1.9× the tokens. Doubling data at this scale is often worth about the −0.065 nats l0 gains.
- Compare at equal wall-clock or equal FLOPs, not equal tokens.

**My recommendation:**
- Carry **l0 plus `loop_flat` as the required control**, using your rule's "clear winner" clause.
- Bring l2 back only if a seed-1 pair reverses the order. Without the flat control at 500M+, a scaled l0 result can't be attributed to anything.

**The single biggest architectural fix is a learnable per-head QK temperature** (item 1).
- It applies to every arm and is a proven ceiling.
- Don't add per-pass limbic re-querying to l2 first: it triples the serial recurrence cost for an effect you haven't measured.
- Re-injecting themes on every loop pass (`model.py:105-106,164-166`) is standard input injection for looped models. Leave it.

### H-Net: park it

Fixing the cosine ceiling only moves the arms race:
- The router weights get CE gradient through the straight-through scale (`hnet.py:239-241`) and through the smoothing p (`hnet.py:224`). Both reward more boundaries.
- The threshold controller adds at most ±0.05 per step (`hnet.py:127-128`), so it falls behind an optimizer that is actively pushing the other way.
- An unbounded −q·k/√d score just lets the router weights grow until p saturates and the gradient dies.

The `max_chunks` cap (`hnet.py:173-175`) also merges every later byte into the last chunk once it's hit. H-Net is 0.055 BPB behind BPE at equal data, and 6C is regressing. Validate the BPE loop models at 500M–2B first.

## 3. Checklist

### (a) Must fix before 500M+ or A100 runs
1. Check that `count_corpus.bin` uses the same tokenizer and is disjoint from `val.bin`, by hashing windows.
2. Replace with-replacement sampling with a shuffled permutation of non-overlapping windows each epoch.
3. Switch to a WSD schedule and get the 500M, 1B and 2B results from one run.
4. Cut per-forward syncs: build aux stats only on log and eval steps, defer finiteness checks, and keep `in_mean_ready` as a Python bool.
5. Enable TF32 and compile per Cortex block.
6. Freeze the batch size at 32 sequences, or rescale the homeostasis hyperparameters.
7. Pin a PyTorch version of 2.9 or later on Colab, since `torch.optim.Muon` is checked by `hasattr` at `optim.py:155`, and test-load one RX checkpoint there.
8. Run `loop_flat` alongside l0 at equal wall-clock.

### (b) Quick 200M ablation on the RX 9060 XT
- **Main:** l0 with a learnable per-head QK gain, against the existing l0 run.
- **Optional, in this order:**
  - seed 1 for l0 and l2
  - head weight decay of 0.1
  - Muon with Q, K and V split

### (c) Don't touch
- **Triton hybrid kernel:** the backward matches the forward (`limbic_triton.py:187-225`).
- **BatchedMuon3D:** it matches Muon's semantics. The active-expert mask (`optim.py:99`) is always all-true, since each node fires about 1,300 times per step, so it does nothing but is harmless.
- **Separate limbic and Cortex gradient clipping:** Muon ignores gradient scale anyway.
- **Init and anchor:** the loop gain/gate initialisation and the gated anchor.
- **Precision:** fp32 MicroNetBank, and the fp32 residual stream.
- **Theme injection:** re-injecting themes on every loop pass.
- **Hyperparameters:** softcap 15, `limbic_lr_mult` 0.25, and each arm's detach settings.
- **H-Net:** parked.
