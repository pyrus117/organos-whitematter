# Pre-launch review: Organos Step 7A and the pre-scale upgrades

I read all of this directly: `model.py`, `config.py`, `limbic.py`, `train.py`, `optim.py`, `data.py`, the H-Net wiring, `scripts/train.py`, the checker, the tests, and both new configs diffed against the Step 6 config. Apart from the new fields, both arms match Step 6 exactly. I made no edits and ran nothing.

## 1. Bugs and edge cases

**High: the corpus-overlap checker can't reliably find overlaps** (`scripts/check_corpus_disjoint.py:51-58`)
- The checker hashes val windows only at multiples of 512, and train windows only every 256 tokens.
- A copied passage is only caught if its position in train lines up with a multiple of 256. A randomly placed copy has about a 1-in-256 chance of being detected.
- So "0 overlaps" is weak evidence, and shouldn't be cited.
- Fix: hash val n-grams (about 64 tokens) at every val position, and scan train in steps no larger than the shortest duplicate length you care about.
- This doesn't block the shootout: every arm uses the same split.

**High, but it only matters when you use it: `init_from` is not a real cooldown branch** (`train.py:318-320`)
- Optimizer state isn't loaded. The AdamW groups (embed, head, `loop_gain`, the QK logits) restart cold at full LR, so the first steps are roughly sign-sized moves of 0.008 per element. Expect a loss spike at the start of the cooldown.
- The step counter, RNG and sampler position aren't carried over. With the same seed, the branch replays the trunk's earliest batches in random mode, or epoch 0 from window 0 in epoch mode. The test hides this by using `seed=1` (`test_prescale_upgrades.py:308`).
- The checkpoint's `config` is never compared with the current one. `local_attn_window`, `full_attn_from` and `qk_gain_max` all change behaviour without changing any parameter shapes, so `strict=True` loads a mismatched model silently. The same gap exists on normal resume (`train.py:310-312`).
- Fix: load optimizer states, offset the data position by `ckpt["step"] * batch`, and assert the model configs are equal. Don't use `init_from` until this is done.

**Medium: the gain is rounded to bf16 before it's applied** (`model.py:94`)
- `gain.to(q.dtype)` rounds the gain itself to bf16, which moves in steps of about 0.8% near 1.0.
- After 30 steps your gains are 0.9993–1.0067, smaller than one step. So the forward pass is mostly still using exactly 1.0, while the fp32 parameter drifts underneath it.
- Fix: `q = (q.float() * gain.view(1, -1, 1, 1)).to(q.dtype)`. Do this before launch, because it changes the numbers.

**Low**
- **Settings that silently do nothing** (`model.py:162-168`, `183-187`): `local_attn_window > 0` with `full_attn_from = 0`, or `window >= ctx`, quietly runs fully global. These should raise an error.
- **BPB isn't comparable across write-ups:** with the new bpt of 3.865417, Step 6 is **1.2487** BPB, not the 1.2428 in `HANDOVER.md`. Compare in nats only.
- **TF32 on A100** (`train.py:292-295`): it changes the precision of fp32 matmuls compared with ROCm, and the jump_relu thresholds amplify small differences. Use `tf32=false` for the first A100 replication of a ROCm number.
- **Chunked decode in `data.py:113-116`** can split a multi-byte character at the ten chunk edges. The error is around 1e-6, so "exact" is very nearly true.

**Checked and found clean:**
- The `torch.where` centering gives the same forward result, and its unused branch is always finite.
- Skipping the aux statistics doesn't touch `_record_firing` or the pending centering statistics.
- The Muon2D fallback matches native Muon (same update rule, NS iteration and checkpoint state keys).
- `qk_gain_logit` is initialized to 0 without using the RNG, so initialization is identical to Step 6.
- The local mask always lets each token see itself, so no query row is fully masked.
- The epoch sampler resumes correctly.

## 2. Step 7A design

**Arm A is a clean single change. Keep it.**

**Arm B doesn't test the hypothesis it's meant to test.** Because the loop repeats the core blocks, `full_attn_from=3` gives this effective layer order:

`L L | L G | L G | L G | G G`

That's local and global interleaved, not "local then global". Half of the 10 effective layer passes lose global attention, and at ctx 512 there's no speed benefit to show for it (−2%).

On top of that, `qk_gain_global_only=true` means Arm B differs from Arm A in two ways: the local mask, and losing the gain on the local layers. B − A then isn't a clean measure of locality.

Smallest fix:
- **`full_attn_from=2`**: the prelude is local, the looped core and coda are global. That gives `L L G G G G G G G G`, which is what the local→global idea actually describes.
- **`qk_gain_global_only=false`**: then B − A isolates locality alone.
- Keep the window at **128**. Try 64 as a later follow-up.

**Sampling:** keep `sample_mode="random"` for this shootout. Epoch mode changes the data distribution and would add a second difference against 3.3457. Switch to epoch only at the next scale, with a fresh baseline.

**Noise:** each arm is a single seed. If you don't have a measured seed-to-seed spread, decide in advance that a gap under about 0.006 nats is a tie.

## 3. Verdict and predictions

**Verdict: SIGN, on three conditions.**
1. Use the fp32 gain multiply at `model.py:94`.
2. Change Arm B to `full_attn_from=2` and `qk_gain_global_only=false`.
3. Don't rely on `init_from` or the disjointness result until they're fixed.

Arm A can launch as soon as fix 1 is in. As currently configured, I would not sign Arm B.

**Blind predictions (200M val_loss, nats; Step 6 = 3.3457):**

| Arm | Point | Range | vs Step 6 |
|---|---|---|---|
| A (`qkgain`) | **3.339** | 3.333–3.345 | −0.007 |
| B as configured | **3.349** | 3.342–3.356 | +0.003 |
| B with my fix | **3.341** | 3.335–3.348 | ≈ A + 0.002 |

- **Final gains:** mean about 1.3–1.6. The core and coda heads reach about 2–2.5 and the prelude stays near 0.8–1.1. If any head ends above 2.9, the 3.0 upper bound was limiting it.
- **Δno_theme:** Step 6 was +1.638. I expect Arm A at about +1.6 (1.45–1.80). For Arm B I expect it to rise to **+1.75–2.0**, because in the local layers the limbic theme stream is the only path to context beyond 128 tokens. This is a zero-ablation (out-of-distribution) measure, so read it as a direction, not a precise amount.
