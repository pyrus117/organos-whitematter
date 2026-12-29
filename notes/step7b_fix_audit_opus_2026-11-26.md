I've read all the notes, configs and source files. The audit is below.

# Organos Step 7 / 7B peer audit (read-only)

## Bottom line

Nothing in the code explains the stall. But your diagnosis blames the wrong parameters. The plateau was held up mainly by the **Muon learning rate itself**, together with a **cooldown that was too short**. The three AdamW tensors are a minor part of it. Two of your three proposed knobs (embed decay, head decay) would do little or would backfire, and the "PLATEAU_COOKED" label isn't supported by your own Diag data.

---

## 1. Bugs and hidden confounds (Q1)

**Nothing explains the 7A → 7 regression.** I checked the WSD maths (`train.py:61-68`), the pre-decay snapshot (`train.py:360-373`), the Diag `init_from` window offset (`train.py:348`: 0 + 27,465×32, so the Diag really did see the same final 50M windows), `EpochWindowSampler` and the parameter routing (`optim.py:232-246`). All are correct. `count_corpus.bin` comes from the same shard and tokenizer as `train.bin`/`val.bin` (`PREREG_step7.md:22`), so there's no distribution shift.

**Two latent bugs you should fix before any branch or 4B work:**

- **`init_from` silently overrides new optimizer settings** (`train.py:342-344`). `Optimizer.load_state_dict` restores the saved hyperparameters (`lr_mult`, `weight_decay`) for each param group. `train.py:387` then reads `lr_mult` from the restored group. Any branch from `ckpt_pre_decay.pt` with a new `adam_mult` or `weight_decay` would quietly keep the old values. This didn't affect the Diag because its settings matched, but it would ruin any "branch with `adam_mult=0.25`" test. Fix: after loading, re-apply `lr_mult` and `weight_decay` from the new config, or skip loading optimizer state when they differ.
- **The `train_4b.bin` shuffle doesn't match `count_corpus.bin`** (`data.py:62-66`). The shuffle order depends on `n_windows`, which depends on file length. A checkpoint trained on `count_corpus.bin` and continued on `train_4b.bin` with `epoch_window_offset` gets a completely different order, so about 11% of the continuation would re-show tokens already trained on. Start 1B–4B runs from scratch on `train_4b.bin`.

**Unfair baseline.** 7A also stopped at `min_lr_ratio=0.1` (step7a config line 56). Your Diag shows that floor alone costs about 0.024 nats in a short decay. So 3.3320 is not a fully cooled 200M reference.

**Limbic growth is a symptom, not a second cause.**
- `w_lat` is updated by Muon at `lr×0.25` with wd, and nothing else limits it (`limbic.py:705-706`).
- Its effective strength is `w_lat × 0.5/√64` (`limbic.py:744`), so `w_lat_max = 6.82` means about 0.43 per connection.
- `theta` rising to 10.4 is the homeostasis loop (`limbic.py:318-323`) correctly offsetting extra lateral drive to hold the 8% firing rate. Firing rate, `proto_abs_cos` and `Δno_theme` all stayed healthy.
- Like the Muon norms, it settles at a higher level when LR is held high. Monitor it rather than change it: alarm if `lateral_share > 12%` or `theta_max > 25`.

## 2. Is `lr = 0.008` too hot for Muon itself? Yes (Q2)

- **Muon at 0.008 behaves like AdamW at 8e-3.** The fallback optimizer (`optim.py:185-193`) and the native call (`optim.py:257`) use `adjust_lr_fn="match_rms_adamw"`: the step size is `lr·0.2·√max(r,c)`, giving an update RMS of `0.2·lr`, which is AdamW-sized by design. Decay is `p *= 1 − lr·wd` on the **raw** lr, the same as native `torch.optim.Muon`. So the Muon matrices, which are most of the 16.5M non-embedding params, were also running at an AdamW-equivalent 8e-3. Your diagnosis singled out three small AdamW tensors and missed this.
- **The `b2.qkv` growth is expected and mostly harmless.**
  - With wd fixed at `lr·wd = 8e-4` per step, the weights "forget" on a timescale of about 1,250 steps (~20M tokens), and their norm settles at a level that rises with LR. On a flat plateau it sits at that high level; during decay it shrinks again, which is why it went 136 → 101.
  - q and k pass through RMSNorm (QK-norm) right after the projection (`model.py:90-91`), so the q/k part of `qkv`'s norm doesn't change the forward pass. Only the v part's scale matters.
- **The Diag disproves "cooked by head/embed".** Loss fell **0.395 nats** while ‖head‖ barely moved (900 → 869), ‖embed‖ went **up** (2,158 → 2,198) and saturation stayed at 4.53%. The fall is almost exactly linear in LR, about 0.045–0.05 nats per 1e-3 of LR at every 5M-token step. That is the signature of LR-proportional noise across most of the model, not of damaged head or embed weights.
- **The cooldown was still steep when it ended** (−0.029 nats in the last 5M tokens), so 10% linear was too short. Training was nowhere near settled at LR = 0.
- **The plateau itself shows small data gains.** Plateau loss improved only about 0.02–0.03 nats from 200M to 450M. This model (about 30 tokens per parameter at 500M) is getting limited returns from more data. Your 3.18 forecast, and the 3.305 "cooked" threshold built on it, were too optimistic. Relabel the Diag "HOT_PLATEAU + SHORT_COOLDOWN".

## 3. Your proposed knobs (Q3)

| Knob | Verdict | Why |
|---|---|---|
| `adam_mult` 0.25–0.30 | **Change to 0.5** | It's reasonable, but there's no causal evidence for it. 0.25 at a lower `lr` puts the head at about 1.2e-3. The head is zero-initialised and is the model's only temperature control (`head(rms_norm(x))`, no learnable gain, `model.py:341`), so starving it slows early learning. |
| `head_weight_decay = 0.1` | **Drop for 7B** | Needs a code change, and the Diag shows head norm wasn't what held the plateau up. Decay would fight the logit scale the model needs under softcap 15. If saturation is still above 3% after 7B, try a lower head LR or z-loss (1e-4) next. |
| Embed decay | **Reject** | `x = rms_norm(self.embed(idx))` (`model.py:313`), so each embedding row's scale has no effect. Norm growth with wd=0 just slowly lowers the embedding's effective LR, which is harmless. Adding decay would *raise* the effective LR, the opposite of what you want. |
| WSD 0.005 / 20% / to 0 | Acceptable | Linear decay to 0 over 20% is still short given the Diag slope. |
| Cosine 0.006 to 0 | Acceptable | |
| **Better than both** | **Linear decay to zero over the whole run** | Bergsma et al. 2025 ("Straight to Zero") found linear decay-to-zero beats both cosine and short WSD, and the advantage grows with tokens per parameter. You're at about 30 now and about 240 at 4B. It needs **no code change**: `lr_schedule="wsd"`, `decay_ratio=1.0`, `min_lr_ratio=0.0`. This is the same path the Diag config already used. |
| Cooldown shape (1-sqrt) | Skip | Needs code. Full-length linear decay makes the shape question mostly moot. |

## 4. Step 7B config (Q4)

Copy `configs/step7_loop_hybrid_l0_local_global_qkgain_500m.json` and change **only** these `train` fields. Keep `count_corpus.bin` and `seed=0` so the window order matches Step 7 exactly:

```json
"lr": 0.006,
"lr_schedule": "wsd",
"decay_ratio": 1.0,
"min_lr_ratio": 0.0,
"adam_mult": 0.5,
"weight_decay": 0.1,
"warmup_steps": 200
```

This gives a linear warmup to Muon 6e-3 and AdamW 3e-3, then a straight linear decay to 0 over steps 200 → 30,517.

- **Why 0.006:** Bjorck et al. 2024 found the best LR falls with training length, roughly ∝ tokens^-0.3. Scaling from 200M to 500M gives 0.008 × 0.76 ≈ 0.006.
- **No code changes.** The pre-decay snapshot will harmlessly save at step 200.
- **Cost:** about 3.7 hours on the RX 9060 XT.

**Scaling to 1B–4B on `train_4b.bin`:** start fresh runs (because of the shuffle mismatch above), use the same recipe, and scale peak `lr` by (tokens/500M)^-0.3:

| Run | Peak `lr` |
|---|---|
| 1B | 0.005 |
| 2B | 0.004 |
| 4B | 0.0033 |

- Keep `adam_mult` at 0.5.
- Keep batch at 32×512. If you raise the batch on the A100, re-tune `lr` with a short 100M sweep; don't carry 0.006 over.
- At 4B, `lr·wd` makes the weight-decay timescale only about 1% of the run. Test `weight_decay` 0.03 vs 0.1 at 1B before committing.
- Honest expectation: at about 240 tokens per parameter, 4B buys maybe −0.08 to −0.12 nats over 500M. After 1B, model size is the bigger lever.

**Blind prediction for Step 7B:**

- **Final val loss: 3.272 nats**, 80% interval 3.250–3.295, about 1.221 bits per byte.
- **Diagnostics:** ‖head‖ 520–650, `|raw|>15` at 1.8–2.8%, `loop_gate_bias_mean` above +0.3, `w_lat_max` 3–4.5, 0 skips.
- **Suggested pre-registered pass bar:** below 3.300.

## Verdict: **MODIFY_FIX**

1. Lower the **Muon** LR, not just the AdamW one: `lr` 0.008 → 0.006.
2. Replace the short WSD cooldown with linear decay to zero over the full run (`decay_ratio=1.0`, `min_lr_ratio=0.0`).
3. Set `adam_mult = 0.5`, not 0.25.
4. Drop `head_weight_decay` for 7B and reject embed decay.
5. Fix the `init_from` override bug before any branch experiments, and start 1B+ runs fresh on `train_4b.bin`.
