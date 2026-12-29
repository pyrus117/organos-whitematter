# Ouro-Organos Pilot 1: pre-launch review

**Verdict: `FIX_BEFORE_COLAB`.** The core maths is sound. The gate=0 path, the C2 reset in forward and backward, the micro-batch homeostasis, the Muon routing, the resume state and the arm RNG order all check out. Five items are blockers, and they take about an hour to fix in total:

- **Bar 5 measures the wrong thing.** It can trigger a false KILL.
- **The Cell 4 fallback crashes with out-of-memory (OOM) on a 40 GB A100.**
- **The notebook's memory comments are about 2× too low.**
- **The Triton kernel has no GPU parity check at batch size above 1.**
- **The code on Drive is not tied to a git commit.**

I changed no files. Tags: confidence **[H]** = I read the code or did the arithmetic, **[M]** = strong inference, **[L]** = conjecture. Severity is HIGH, MED or LOW.

---

## R1. Code and correctness

### F1. Bar 5 swap metric is confounded — HIGH [H]
`train_ouro_organos.py:680-723` and Cell 5 `bar5`/`kill` compute `swap − reset` averaged over segments 2–4. The two runs differ in more than the state content:

| Run | Seg-2 start state | Seg 2→3 and 3→4 boundaries |
|---|---|---|
| `ev_swap` | donor's end-of-seg-1 state | **carried** (correct document) |
| `ev_reset` | zero | **reset** |
| `ev_final` (L) | own state | carried |

So `swap − reset` = (cost of the wrong state on seg 2) **minus** (carry benefit on segs 3–4). Any real carry pushes Bar 5 down.

The P1 numbers fit this. Take `reset − L = +0.00032` per segment and solve `(x − 2·0.00032)/3 = −0.00029`. That gives a seg-2 swap−reset of about −0.0002 and a seg-2 swap−L of about +0.0001. So the "warm-up amplitude" reading in the PREREG is mostly this artifact. Bar 5 is also a **kill trigger**, so a real carry effect can kill the line.

**Fix:**
- Make Bar 5 `CE_swap − CE_L` on **Segment 2**. Both runs are equally warm (512 tokens processed) and differ only in content.
- Save per-document arrays for `ev_swap` and `ev_reset`.
- Compute the seg-2 contrast in Cell 5.
- Report `swap − reset` on seg 2 as the "any warm state" effect.

### F2. Cell 4 fallback crashes with OOM on 40 GB — HIGH [H]
- Cell 4 falls back to `no_ckpt=(vram_gb >= 38.0)` with `micro_docs=4` whenever `/content/ouro_a100_hw.json` is missing.
- That file lives on the VM disk, and a disconnect wipes it.
- The notebook says to re-run Cells 1, 2 and 4 after a disconnect, which skips Cell 3.
- On a 40 GB card, B_doc=4 without checkpointing needs about 55 GiB (see R2). It crashes at the first step.

**Fix:**
- Set the fallback to `no_ckpt=False`.
- Write `hw.json` to `DRIVE_RUNS`, keyed by GPU name, and reload it only when the GPU name matches.

### F3. The Triton 2D kernel has no GPU parity check at B > 1 — MED [H]
- `check_ouro_triton_parity.py:131-132` runs `bsz=1` only.
- `test_ouro_batched_micro_docs_matches_grad_accum` runs on CPU, so it tests the PyTorch loop, not the kernel.
- The A100 run will use B=2 or B=4 on a path that nobody ran.

I read the indexing: `pid_b*stride_ib`, `bg_idx = pid_b*G + pid_g`, and the `d_w_bg.sum(0)` reduction. I expect it to pass. Add `check_parity(dev, 16, 64, 2048, 0, bsz=4)` and the same call with `reset_every=512`. Each is a one-line change and runs in Cell 3.

### F4. theme_proj calibration gives each arm a different effective LR — MED [M]
- `ouro.py:345-346` divides `theme_proj.weight` by each arm's own `proj_rms`.
- Muon's update RMS is fixed at `0.2·lr`, so the relative step on `theme_proj` scales with `proj_rms_arm`.
- L has `r = 0.364`. C1 has a different activation distribution, because there is no integration (`act = jump_relu(inp−θ)`), so its `r` will differ.
- If `r_C1/r_L = 0.8`, C1 learns `theme_proj` 20% slower. That is a confound in Bar 3.

**Fix:** keep `theme_proj` at `std = 1/√256` and put `1/proj_rms` in a non-trainable buffer `port_scale` that multiplies the projection output. Every arm then gets the same relative function-space step. See R3.1, which also wants this. The minimum alternative is to compare `init_proj_rms_before_scale` across all three arms before launch and apply the fix if the ratio falls outside [0.9, 1.1].

### F5. No code provenance — MED [H]
- `ouro.py`, `train_ouro_organos.py`, the parity script and the tests are **untracked**. `limbic.py`, `limbic_triton.py`, `optim.py` and `config.py` are modified and not committed.
- Cell 2 runs `rsync` from `MyDrive/organos/repo/`. If Drive gets its copy from git, these files are missing or stale.

Commit first, stage that exact tree to Drive, and record the hash in the PREREG. A pre-registration with no locked code version is weak.

### F6. TF32 adds noise to the ablation contrasts — LOW–MED [H]
- `train_ouro_organos.py:315-317` turns TF32 on.
- `ev_final` uses the Triton kernel in exact fp32.
- `ev_swap`, `ev_nofast` and `ev_nowlat` use `_run_pytorch_recurrence`, whose `torch.bmm` lateral products run in TF32 (about 5e-4 relative error). Over 2,048 threshold steps this can flip crossings.

The fp32 Limbic GEMMs are tiny next to the bf16 backbone, so TF32 buys nothing. Turn it off. This also matches the RX 9060 XT pre-flight numerics.

### F7. The parity check runs in training mode and leaks into step 1 — LOW [H]
- `model` is never put in eval mode before `train_ouro_organos.py:468-474`, so the Limbic runs in training mode.
- `_record_firing` and `_prepare_router_input(update_stats=True)` then record **validation doc 0**, at the pre-calibration `θ=1.5`.
- These pending sums are flushed at the first `post_step_update`.
- The effect on the numbers is negligible, but it is a val→train leak.

Fix: call `model.eval()` before the check, or clear the `_pend*` fields after calibration.

### F8. Step count is off by one — LOW [H]
`25_000_000 // 16_384 = 1,525`, not 1,526. That is 24,985,600 tokens. Pass `--tokens 25001984` or change the PREREG.

### F9. Wrong-document donor is the next document — LOW [M]
- `donor = (di+1) % n`. The val pack keeps the source file's document order (`ouro_preflight_p0.py:229`).
- If neighbours are related, for example consecutive chapters or encyclopaedia entries, the swap cost shrinks.
- Use `(di + n//2) % n`.

### F10. Swap sanity check — LOW [H]
Add one run with donor = the document itself. It must reproduce `ev_final` to about 1e-5. This checks the PyTorch-path, state-API and batch-size differences in one step. `ev_swap` uses batch 1 and `ev_final` uses batch 4.

### F11. `_` keeps the logits alive — LOW [H]
`_, loss, aux = model.forward_segments(...)` keeps the bf16 logits through backward and into the next forward. That costs 0.75 GiB at B4 and 1.5 GiB at B8. Discard them with `del` or a flag.

### F12. Checkpoint interval — LOW [H]
At 250 steps, one disconnect can lose about 16% of an arm. Drive also uploads lazily, so the newest checkpoint can lag. The checkpoint is about 25 MB. Use `--ckpt-every 100`.

### F13. Segment-start sink tokens feed the carried state — LOW [L]
The first token of each 512 window probably has an attention-sink `h_0` direction. That gives a routing spike at every boundary, and the spike goes into the carried state. Check the fire rate at positions 0, 512, 1024 and 1536. Mask the first 1–4 tokens per segment from the Limbic input only if they spike.

### Checked and clean [H]
- **Micro-batch invariance:** loss scaling, homeostasis and `in_mean` sums are the same at any `micro_docs`.
- **BatchedMuon3D on (16,64,64):** update RMS = `1.6·lr·(1/8) = 0.2·lr`. Diagonal is re-zeroed after the step. Momentum handling is correct.
- **Muon2D:** matches native `torch.optim.Muon` (`match_rms_adamw`, Nesterov lerp, bf16 Newton–Schulz).
- **Parameter routing:** `theme_proj` goes to `mat_cortex`. That does no harm because `l_mult=1`.
- **Checkpoint resume:** restores parameters, all buffers (θ, `ema_rate`, `in_mean`, `in_var`, `in_mean_ready`, `pass_res_rms`), optimizer state including `lr_mult`, cursor and `val_history`. A crash after step 1525 resumes into the final evals.
- **Data split:** training uses 12,200 streams, below `calib_offset = 15,984`. There is no reuse, and the calibration streams never train.
- **Arm fairness:** init RNG order is identical, and C1 still draws its frozen `w_lat`/`decay_log`. Parameter counts match (2,950,147 and 2,883,587). The C1 vs recurrent scaling is safe because θ is a per-arm quantile.
- **`evaluate_pack`:** batched eval is correct, and the per-arm `force_reset_every` is restored in `finally`.

---

## R2. Colab notebook

### Activation memory, no checkpointing [H on arithmetic, M on the save model]
Inputs: d=2048, inter=5632, 16 heads, T=512 per window, 72 conditioned layers (3 passes × 24). The weights are frozen, so modern autograd does not save the inputs of the frozen linear layers.

Saved bytes per token per layer:

| Item | Bytes |
|---|---:|
| 4 RMSNorms × fp32 `xf` (4d each) | 32,768 |
| SDPA q, k, v, out (bf16) | 16,384 |
| SwiGLU: silu input, silu output, up (bf16, 6·inter) | 33,792 |
| **Total** | **82,944 (81 KiB)** |

- 72 layers + 3 pass-end norms = **5.72 MiB per token**.
- If the linear inputs are saved after all, the figure is 8.2 MiB per token.

Memory at each batch size (B_doc = documents per micro-batch):

| Config | Activations | + weights 2.7 + CE/logits + Limbic | **Peak** |
|---|---:|---|---:|
| B2, no ckpt | 23.4 GiB | +2.7 +2.5 +0.2 | **~29 GiB** (upper ~38) |
| B4, no ckpt | 46.8 GiB | +2.7 +5 +0.5 | **~55 GiB** (upper ~73) |
| B8, no ckpt | 93.7 GiB | +2.7 +10 +1 | **~107 GiB** (upper ~145) |
| B4, ckpt | 2.4 (layer inputs) + 0.6 (recompute) | +2.7 +5 +0.5 | **~11 GiB** |
| B8, ckpt | 4.9 + 1.3 | +2.7 +10 +1 | **~20 GiB** |

**Sanity check:** the model predicts ~4.9 GiB at B1 with checkpointing. P1 measured 5,453 MiB. ✓

**CE/logits notes:** fp32 log-softmax saved at 1.5 GiB at B4, plus held bf16 logits, plus backward transients.

### Cell-by-cell
- **Cell 1:** OK. Native Muon or Muon2D are equivalent.
- **Cell 2:** OK, apart from F5. `snapshot_download` gets a single `model.safetensors`, which the loader needs.
- **Cell 3 comments are wrong.** They say B4 no-ckpt is "~24–28 GiB" and B8 is "~45–52 GiB". The real figures are ~55 and ~107 GiB.
- **What Cell 3 will choose:**
  - On 80 GB, B8 no-ckpt fails with OOM, then B4 no-ckpt (~55 < 75 GiB) passes.
  - On 40 GB, B4 no-ckpt fails with OOM, then B2 no-ckpt (~29 GiB, limit 35.4) probably passes but is tight.
  - The probe catches all of this. Each failed candidate still costs about 3–5 minutes of startup.
- **Better candidate order:**
  - 80 GB: `[B4 no_ckpt, B8 ckpt]`.
  - 40 GB: `[B2 no_ckpt, B4 ckpt]`.
- **Allocator setting:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` helps the no-checkpoint configs.
- **Cell 3 speed figure:** `tps` includes Triton JIT time, so it reads a little low. Not a problem.
- **Cell 4:** F2. Resume and the skip-when-`results.json`-exists logic are correct. A resumed run on a different GPU with different `micro_docs` keeps the same tokens per step, which is acceptable.
- **Cell 5 maths:** the paired bootstrap is correct because document indices align across arms. Change these:
  - `bar5`/`kill`: per F1.
  - `bar4`: per R3.2.
  - `bar2_10g`: descriptive only.
  - Add the difference-in-differences (DiD) figure.
- **Wall time:**
  - The frozen backbone makes backward about 1× forward, so no-checkpoint is about 1.4× faster than checkpointed.
  - Estimate: about 50–62 min per arm without checkpointing on 80 GB.
  - About 70–90 min per arm with checkpointing on 40 GB, plus evals. [M]
  - The PREREG's "2.5–3.0 h" is the 80 GB best case.

---

## R3. Science and hyperparameters

### R3.1 Why `w_out` and `theme_proj` "barely moved" in P1, and the Muon step maths [H]
Muon `match_rms_adamw` gives an update RMS of about **0.2·lr = 6.0e-4** at peak for every matrix, whatever its shape. Newton–Schulz singular values of about 0.7–1.1 make it slightly less.

Relative step per optimizer step at peak:

| Matrix | Weight RMS | Relative step |
|---|---:|---:|
| `w_in` (1024×2048, unit rows) | 0.0221 | **2.7%** (~1.6° row rotation, then renorm) |
| `w_lat` (16×64×64) | 0.0310 | **1.9%** |
| `w_out` (256×1024) | 0.156 | **0.38%** |
| `theme_proj`, post-calib | 0.172 | **0.35%** |
| `theme_proj` at `1/√256` | 0.0625 | 0.96% |
| *Oracle `w2` (256×1024)* | *0.031* | *1.9%* |

**Learning-rate area** = Σ lr_t:
- P1: 92.5 × 3e-3 = **0.278**.
- Pilot: 764 × 3e-3 = **2.29**, which is 8.3× P1.

**What that allows:**
- Maximum coherent movement = 0.2 × area: P1 0.056 RMS, about 32–36% of `w_out`/`theme_proj`. Pilot 0.46, about 270–290%.
- So **lr = 3e-3 is not the limit for 1,525 steps.** Keep it, and keep it the same for every arm.

**Why "barely moved" does not follow from the std numbers:**
- **The std is the wrong measure.** Muon steps with little direction act like a random walk. Over P1 that walk is √Σ(0.2·lr_t)² = 0.0047 RMS, about 3% of `w_out`. It changes the std only at second order (~0.05%), so a weight can move 3% and keep its std to four digits. Measure ‖W−W₀‖/‖W₀‖ instead. W₀ can be regenerated from seed 0 and the 0.364 factor.
- **The singular-value result shows no structure yet.** The top-1 energy of `M = theme_proj @ w_out` is 1.06%. Marchenko–Pastur predicts about 1% for a random product of this shape, which matches untrained weights.
- **The injection did not grow.** The injection ratio was 0.028 and the average |gate| was 0.030, so `rms(proj)` was about 0.92, which is flat. In the oracle, an injection of 0.104 with gates around 0.024 means `rms(proj)` was about 4.3. The oracle grew its output norm through its matrices.
- **L can grow its output only slowly.** `w_in` is re-normalised every step. `act` is bounded and its rate is fixed by homeostasis. So the only path to output growth is `w_out` and `theme_proj`, and these have the **smallest** relative steps (0.35–0.38% against 1.9% for the oracle's `w2`).

**The 2.75× factor.** Yes, it slows `theme_proj` 2.75× in function space. Do not put that scale on `w_out`, which is already the slowest matrix. Put it in a fixed `port_scale` buffer. That fixes F4 and brings `theme_proj` to 0.96%. Optionally, also move `w_out`'s `1/√41` init scale into the same buffer (std `1/√1024`, 1.9%) to match the oracle's readout speed. If you change the parameterisation, run a 20-step local smoke test to check gate=0 parity and the calibration print. A full P1 re-run is not needed.

### R3.2 Bar #2 to lock
The `0.10·G` term came from my old prior (G ≈ 0.03–0.08). With the measured G, `0.10·G = 0.0391`:
- That is 52% of the 5M oracle's pure recovery (0.0755).
- It is about 35% of my extrapolated 25M oracle ceiling. That ceiling is about 0.10–0.12, from a gain of ~5.5% of G per step doubling. [L]

A perfect-information dense adapter on the same port is an upper bound for a 1,024-node sparse state. A bar at 35–50% of that bound tests "near-oracle", not "carry exists". **Drop `0.10·G` as a gate.**

**Text to lock:**

> **Bar 2 (primary carry). All must hold:**
> (a) `Δ_carry = mean_doc[CE_C2 − CE_L]` on segments 2–4 is **≥ +0.008 nats**. This equals 2.0% of G and 10.6% of `Δ_O_pure(5M)`.
> (b) The 95% paired document-bootstrap CI (1,000×, seed 0) has a lower bound **> 0**.
> (c) **Within-model carry:** `CE_L(eval reset@512) − CE_L` is **≥ +0.005**, CI lower bound > 0. This shows that L's gain depends on its carried state, without training-seed noise.
>
> **Descriptive, no gate:** `Δ_carry/G`, `Δ_carry/0.07549`, per-segment Δ, and DiD = `Δ_carry − (CE_C2 − CE_L)_seg1`.
> **Tiers:** 0.008–0.020 = PASS. **≥ 0.020** (≈26% of the 5M oracle) = STRONG.
> **Seed rule:** the CI covers document sampling only. If 0.005 ≤ Δ_carry < 0.012, re-run L and C2 with seed 1 before the 200M GO. GO needs a two-seed mean ≥ 0.008 and both seeds > 0.
> **Kill:** unchanged. Δ_carry < 0.005, or the CI includes 0.

> **Bar 4 (one-sided):** `CE_C2(seg1) − CE_L(seg1) ≤ +0.003`. Report the two-sided value with its CI.
> Reason: L sees a cold seg 1 only 25% of the time in training, so it can lose seg 1 to C2 by design. The two-sided bar would block a real result. The confound is the other direction: L winning seg 1.

> **Bar 5:** on **Segment 2**, `CE_swap − CE_L ≥ +0.003`, CI lower bound > 0, donor `(i + ⌊N/2⌋) mod N`. Kill if this is ≤ 0.

**Updated prior [L]:** Δ_carry has a median of about 0.006 and an 80% interval of 0.001–0.020. A miss is slightly more likely than a pass. That makes the seed rule worth its cost of about 2 arms.

### R3.3 Final verdict: `FIX_BEFORE_COLAB`

**MUST fix before launch (ranked):**
1. **F1:** change Bar 5 to seg-2 `swap − L`. Save per-document arrays. Fix Cell 5 `bar5` and `kill`.
2. **Lock the Bar 2 / Bar 4 / Bar 5 text and the seed rule** in `PREREG_ouro_pilot1.md`.
3. **F2:** set the Cell 4 fallback to `no_ckpt=False`. Keep `hw.json` on Drive, keyed by GPU. Fix the Cell 3 comments and candidate order.
4. **F3:** add the `bsz=4` parity checks to `check_ouro_triton_parity.py`.
5. **F5:** commit, stage that exact tree to Drive, and record the hash. Also fix **F8** (`--tokens 25001984`).

**SHOULD fix (cheap, and they make the result cleaner):**
6. **F4 / R3.1:** add the `port_scale` buffer. At minimum, compare per-arm `init_proj_rms_before_scale`.
7. **F6:** turn TF32 off.
8. **F7:** call `model.eval()` before the parity check.
9. **F9 and F10:** donor offset N/2, and the self-donor check.
10. **F12:** `--ckpt-every 100`. **F11:** release the logits. Add `expandable_segments`.

**OPTIONAL:**
- F13: the segment-start sink check.
- Move `w_out`'s init scale into `port_scale`.
- Log ‖W−W₀‖/‖W₀‖ for `w_in`, `w_out`, `theme_proj` and `w_lat` at each eval.
