# Organos-WM 217M Scaling, Finer-Grained MoE & Block-Diffusion Plan (2026-12-09)

**Hardware:** HP Z440 homelab (`root@192.168.1.18`, Proxmox LXC 110 `rocm`), AMD Radeon RX 9060 XT 16 GB (`gfx1200`), ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `--compile-trunk` (`8.68 GB` peak VRAM alongside Frigate on GPU).  
**Engine:** `src/organos_wm_torch/` (`14/14` unit tests passing in `tests/test_organos_wm_torch.py`).  
**Data & Budget:** Full `500.0M` unique tokens (`shard_0000.bin`, 32K BPE multi-domain stream), **`15,258` fixed steps** × `32,768` tok/step (`bs=16`, **`T=2048`**), midpoint 5-domain validation at step `7,629` (`250.0M` tok), `kv_evict_train_frac` annealed `0.12 → 0.0` over the final `25%` cooldown (`steps 11,444 → 15,258`), DeepSeek-V3 MoE bias freeze at `80%` (`step 12,206`).

---

## 1. Scientific Goal: Clean 4-Arm Factorized Decomposition

In the initial Z440 launch, two upgrades over 85M Round 4 were bundled into `apex_250m_64exp`:
1. **Architecture scale-up of Original Apex:** Cyclic WhiteMatter (`k=7 / 16` eff layers = **`56.25%` KV cache cut**, `g=4` groups of `512` tok, `1+1` passes) + Post-Loop Critical Gated-LIF Limbic (`β_max = 0.9998`, `T=2048`).
2. **Finer-Grained Wide Cortex MoE:** Splitting coarse `16`-expert Wide Cortex into fine-grained **`64×320` (`top-8`) + `1536` shared** (`4096` active FFN width).

We also add a fourth experimental axis:
3. **Semi-Autoregressive Block Diffusion (BD3-LM style):** Testing whether Apex's `56.25%` WhiteMatter KV pool, streaming Critical Gated-LIF theme state, Looped Core, and 64-expert Wide Cortex MoE transfer cleanly to parallel block-diffusion generation (`B_blk = 32`).

To cleanly **separate** all three effects at exact **iso-parameter (`~217M`) and iso-FLOP (`4096` active FFN)** scale without wasting a single GPU hour, the Phase 1 Z440 shootout runs **four arms** on the exact same `500M`-token stream:

| Arm (`PRESETS` key) | Paradigm / Trunk / KV / Limbic | Wide Cortex MoE | Total Params | Non-Embed | Wide Cortex | Active FFN | Status / ETA (NZDT) |
|---|---|---|---:|---:|---:|---:|---|
| **Arm 1: `apex_250m_64exp`** | AR · Cyclic WM (`43.75%` KV) + Critical Gated-LIF (`12%→0%` KV cut) | **`64×320` (`top-8`) + `1536` shared** | `216.87M` | `166.54M` | `104.55M` | `4096` | **RUNNING** (`65.5%` @ 14:45; finishes **~23:05 Wed Dec 9**) |
| **Arm 2: `control_250m_64exp`** | AR · Standard (`100%` KV), no Limbic, `0%` KV cut | **`64×320` (`top-8`) + `1536` shared** | `214.55M` | `164.22M` | `104.69M` | `4096` | **QUEUED NEXT** (auto-starts in PID 4638; finishes **~15:30 Thu Dec 10**) |
| **Arm 3: `apex_250m_16exp`** | AR · Cyclic WM (`43.75%` KV) + Critical Gated-LIF (`12%→0%` KV cut) | **`16×1280` (`top-2`) + `1536` shared** *(coarse original)* | `216.76M` | `166.43M` | `104.44M` | `4096` | **READY** (`config.py` synced; launches after Arm 2 → finishes **~15:30 Fri Dec 11**) |
| **Arm 4: `apex_250m_64exp_bd3`** | **Block Diffusion (`B=32`)** · FF-WM (`43.75%` KV) + Prefix Critical Gated-LIF + `t`-cond | **`64×320` (`top-8`) + `1536` shared** | `~217.0M` | `~166.7M` | `104.55M` | `4096` | **PLANNED** (build & test during Arms 1–3; launches after Arm 3 → finishes **~15:00 Sat Dec 12**) |

### Clean Pairwise Attribution
- **Axis A — Apex WM + Critical Gated-LIF vs. Standard Transformer (`Arm 1` vs `Arm 2`):**
  - Identical `64×320` Wide Cortex MoE in both arms.
  - Purely tests whether Cyclic WM (`56.25%` KV cut) + Post-Loop Critical Gated-LIF beats 100%-KV Standard Control at `217M` / `500M` tokens / `T=2048`.
- **Axis B — Finer-Grained `64`-Expert vs. Coarse `16`-Expert Wide Cortex (`Arm 1` vs `Arm 3`):**
  - Identical Cyclic WM + Critical Gated-LIF trunk, identical `4096` active FFN width, and identical `216.8M` total parameters (`0.11M` / `0.05%` delta — solely router gate row count).
  - Purely tests whether fine-graining the Wide Cortex (`64×320 top-8` vs `16×1280 top-2`) delivers stronger 5-domain validation loss and sharper Limbic-steered domain specialization (`TVD`) at equal compute and capacity.
- **Axis C — Autoregressive vs. Semi-Autoregressive Block Diffusion (`Arm 1` vs `Arm 4`):**
  - Identical `D=768`, `k=7` WhiteMatter KV (`56.25%` cache cut), Critical Gated-LIF, Looped Core, and `64×320` (`top-8`) Wide Cortex MoE.
  - Tests whether Apex transfers cleanly to `B_blk = 32` masked block diffusion — quantifying the exact NELBO-vs-AR perplexity gap, parallel decoding speedup (`4–8` steps per `32`-token block), Limbic theme carry into masked blocks, and emergent **noise-level expert specialization** inside the 64-expert Wide Cortex.

---

## 2. Live Telemetry Already Recorded (`apex_250m_64exp`)

### Step-5,000 Checkpoint Diagnostics (`163.8M` tokens)
- **64-Expert MoE Health:** `64/64` experts live in Wide L1 (`moe_bias ∈ [0.62, 2.95]`); `59/64` live in Wide L0 (`5/64` pinned at `+4.0`).
- **Limbic Steering Dominance:** `moe_limbic_gate_w` RMS (`0.075–0.081`) is **2.5× larger** than token content gate `moe_gate_w` (`0.030–0.034`), confirming Critical Gated-LIF heavily routes all 64 fine-grained experts.
- **6-for-6 Criticality Attractor Replication at 2.5× Scale & 2× Context:** `lif_kappa = 7.10`, `lat_scale = 0.0161`, `slow_scale = 1.488` (matching 85M Round 4's `7.30`, `0.0206`, `1.509`).
- **Looped Core Scaling Discovery:** Under `n_global_mid = 4` at `D = 768`, `loop_gain` shrank near zero (`[0.0151, 0.0096, -0.0014, 0.0013]` vs `[0.32, 0.16, 0.12]` at 85M with `n_global_mid = 2`). Important design signal for Phase 2.

### Step-7,629 Midpoint 5-Domain Eval (`250.0M` tokens, `LR = 0.00153` = `51%` peak, `ev = 0.12`)
- **5-Domain Mean:** **`3.3689`** (`FineWeb 3.6532`, `Philosophy 3.7242`, `Code 3.0542`, `Math 2.8197`, `Books 3.5931`)
- Zero skipped steps / zero NaNs, steady `5.7k tok/s`, `gnorm = 0.31–0.36`.

---

## 3. Pass/Fail Scaling Gates & Decision Tree

### Axis A Gates (`apex_250m_64exp` vs `control_250m_64exp` at `500M` tokens)
1. **5-Domain Quality Win:** `apex_250m_64exp` beats `control_250m_64exp` by **`≥ 0.020` nats** at `500M` tokens while cutting KV cache by **`56.25%`**.
2. **Streaming Memory Survival (`4×512` KV wipe):** Positive `eval_carry > +0.020` nats and clear `swap_penalty` on Philosophy & Books.
3. **AR Fixed-Point Parity (`T=2048`):** 2-pass Cyclic-to-AR PPL gap **`< 0.5%`** (and `< 0.15%` at 6 passes).
4. **Criticality Health:** Reproducible critical manifold (`σ_cond ≈ 1.00`, `σ_mr > 0.90`, `1/f^α ≈ 0.85–1.05`, `τ ≈ 1.5–1.7`, `κ < 11.0`).

### Axis B Gates (`apex_250m_64exp` vs `apex_250m_16exp` at `500M` tokens)
1. **Granularity Win:** `apex_250m_64exp` beats `apex_250m_16exp` by **`≥ 0.015` nats** on 5-domain mean (especially FineWeb / Philosophy / Code / Math diversity).
2. **Domain Specialization (`TVD`):** Wide Cortex cross-domain routing `TVD > 0.46` and meaningfully higher than `apex_250m_16exp` without expert collapse (`≥ 60/64` active experts per layer).
3. **Throughput Trade-Off:** Verify wall-clock `tok/s` gap between `64×320` (`top-8`) and `16×1280` (`top-2`) on RX 9060 XT (`gfx1200`) to quantify intelligence-per-second as well as intelligence-per-token.

### Axis C Gates (`apex_250m_64exp_bd3` vs `apex_250m_64exp` at `500M` tokens)
1. **Valid Tight NELBO (`K=16` MC upper bound):** 5-domain exact Monte Carlo NELBO within **`≤ +0.25` nats** of Arm 1's AR NLL at equal `500M` tokens (confirming no catastrophic diffusion training tax at `B_blk = 32`).
2. **Exact Zero-Leak & Cache Parity:** Unit-verified `0.000` leakage from clean block `b` into noisy block `b`, and bit-exact (`< 1e-3` bf16) match between vectorized `[x_clean | x_noisy]` training and sequential block-cached inference using the 7-channel WM KV pool (`56.25%` KV reduction preserved).
3. **Limbic-Into-Mask Steering & Noise Specialization:** Disabling prefix Limbic `theme_ctx` hurts masked-block NELBO (`> +0.015` nats), `4×512` KV-wipe carry remains positive, and 64-expert Wide Cortex exhibits measurable **noise-level specialization (`TVD_noise > 0.15` between high-noise `t > 0.7` and low-noise `t < 0.3`)** alongside domain specialization (`TVD_dom`).
4. **Parallel Inference Speedup:** Iterative confidence-based unmasking at `8` steps per `32`-token block achieves **`≥ 2.5×` tokens/sec** over token-by-token AR decoding at `T=2048` on RX 9060 XT while maintaining coherent multi-domain samples.

### Decision Tree
- **Both Axis A and Axis B pass:** Lock `64`-expert (or `128`-expert) Finer-Grained Wide Cortex + Critical Gated-LIF + WM KV as the flagship Organos v2 design; advance to Phase 2 fixes (`n_global_mid=2` / L0 expert balance / FF-vs-Cyclic test) and `500M–1B` scaling.
- **Axis A passes, Axis B ties or `16exp` wins:** Keep coarse `16`-expert (or test `32×512` preset) for higher throughput and cleaner load-balancing; invest saved budget into deeper Wide Cortex (`3–4` layers) instead of narrower experts.
- **Axis A ties/loses while `kv_evict` annealing helps:** Check whether `ff_250m_64exp` (1-pass Feedforward WM, faster and zero AR gap) overtakes both `apex_250m_64exp` and `control_250m_64exp` at `500M` tokens.
- **Axis C passes:** Promote **Apex Block-Diffusion** as a parallel track for Phase 2 — testing cross-step Limbic state carry (denoising working memory) and hybrid AR-warmup → Block-Diffusion fine-tuning (eliminating most of the from-scratch diffusion token tax!).

---

## 4. Arm 4 Technical Specification: `apex_250m_64exp_bd3` (Block Diffusion)

Built inside `src/organos_wm_torch/` as a clean, opt-in mode (`diffusion_mode: str = "none" | "block_mdlm"`, `diffusion_block_size: int = 32`) sharing `TrunkBlock`, `WhiteMatterKVPool`, `CriticalGatedLIFLimbic`, and `WideCortexBlock` with Arms 1–3:

1. **Vectorized BD3-LM Sequence Layout (`2T = 4096` packed forward pass):**
   - Concatenate `[x_clean (0..T-1) | x_noisy (T..2T-1)]` with identical RoPE positions `pos_ids = [0..T-1, 0..T-1]` and document `segment_ids` duplicated cleanly across both halves.
   - **Block Staircase Attention Mask (`B_blk = 32`, `64` blocks/seq, precomputed `bf16` additive for AOTriton SDPA):**
     - `x_clean` block `b` attends to `x_clean` blocks `≤ b` (bidirectional inside block `b`, causal across blocks, document-isolated; local prelude uses window `256` within `≤ b`).
     - `x_noisy` block `b` attends to `x_clean` blocks `< b` (**strictly earlier blocks only — zero target leak!**) AND bidirectionally to `x_noisy` block `== b` (document-isolated).
2. **WhiteMatter KV (`ff_wm`, `k = 7` channels = `56.25%` KV reduction, 100% Train/Inference Parity):**
   - Uses single-pass `ff_wm` (`WhiteMatterKVPool.project_ff_channel`) across `[x_clean | x_noisy]` instead of 2-pass cyclic `q_groups`:
     - Why: Eliminates the `2×` cyclic overhead on top of BD3-LM's `2T` forward pass (keeping speed at **`~5.5k–6.5k tok/s`** and `~21–25h` for `500M` tok on RX 9060 XT!) AND guarantees **exact 0.00% train-vs-inference cache parity** (each newly unmasked 32-token block commits its 7-channel WM KV once, matching the `x_clean` half identically).
3. **Mask Embedding, Noise Conditioning & Bigram Guard (`+0.15M` params total):**
   - Dedicated learned `mask_emb: (D,)` replaces token embeddings on masked positions (`self.head` stays `(D, 32768)` — no wasted `[MASK]` output logit!).
   - Sinusoidal + 2-layer MLP noise-level embedding `t_emb(t_b)` (`D=768` + projection into `limbic_theme_dim=384`) injected into `pass_emb` (Looped Core) and added to the Wide Cortex MoE Limbic router signal so the 64 experts can specialize by **both topic and noise level `t`**.
   - Bigram hash gated off whenever `tok[i]` or `tok[i-1]` is masked (`x_clean` keeps standard bigram hash).
4. **Leak-Free Critical Gated-LIF Theme Carry:**
   - `CriticalGatedLIFLimbic` runs its exact `O(log T)` causal `parallel_leaky_scan` over the post-loop **`x_clean`** representations only.
   - Every noisy token in block `b` receives the `theme_ctx` snapshot from the **last token of clean block `b - 1`** (zero vector for block `0`, reset cleanly on EOT boundaries) — zero target leakage, and bit-exact with inference where `u_last` streams from block `b - 1` into block `b`.
5. **Objective, VRAM & Schedule:**
   - **Stratified antithetic block noise:** Each of the `64` blocks per sequence draws `t_b ∈ [0.05, 1.0]` stratified (`(b_perm + U(0,1)) / 64`, scaled to `[0.05, 1.0]`), masks tokens i.i.d. with probability `t_b`, and computes exact continuous-time NELBO loss `mean_all_tokens(1[masked] * CE / t_b)` (no 1-token shift; target at position `i` is token `i`).
   - **VRAM safety on RX 9060 XT (`16 GB` with Frigate):** `batch_size = 16`, `micro_batch_size = 4`, `accum = 4` → `4 × 4096 = 16,384` packed tokens/microbatch (identical token footprint to Arm 1's `micro=8 × 2048 = 16,384`, well below the `2^19` `gfx1200` GEMM limit; expected peak `~10–11.5 GB` VRAM with `grad_checkpoint=True`).
   - **Zero-downtime build window:** Implement + unit-test (`test_block_diffusion.py`: zero-leak gradient test, vectorized-vs-cached block parity, MC NELBO check, parallel confidence sampler) locally during **Wed Dec 9 – Fri Dec 11** while Z440 runs Arms 1–3; run a 60-second `--bench-only` sanity check on Z440 right before launching Arm 4.

---

## 5. Exact Z440 Execution Commands (Arms 3 & 4)

### Arm 3 (`apex_250m_16exp`) — Launch immediately after PID `4638` completes Arms 1 & 2 (`~15:30 NZDT` Thu Dec 10)
Run inside LXC 110 (`pct exec 110`); outputs go into the same `/mnt/organos/wm_runs/scale250m_500mtok` directory:

```bash
setsid env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  PYTHONPATH=/mnt/organos/wm_repo/src \
  /root/venv/bin/python -u -m organos_wm_torch.train \
  --data-dir /mnt/organos/wm_data_32k \
  --out-dir /mnt/organos/wm_runs/scale250m_500mtok \
  --presets apex_250m_16exp \
  --total-steps 15258 \
  --midpoint-step 7629 \
  --batch-size 16 \
  --micro-batch-size 8 \
  --peak-lr 0.003 \
  --log-every 100 \
  --ckpt-every 2500 \
  --compile-trunk \
  > /mnt/organos/wm_runs/scale250m_arm3_16exp.log 2>&1 < /dev/null &
```

### Arm 4 (`apex_250m_64exp_bd3`) — Launch immediately after Arm 3 completes (`~15:30 NZDT` Fri Dec 11)
After syncing the verified Block-Diffusion code to `/var/lib/vz/organos/wm_repo/src/organos_wm_torch/` and running a 12-step `--bench-only` VRAM/speed check:

```bash
setsid env TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 \
  PYTHONPATH=/mnt/organos/wm_repo/src \
  /root/venv/bin/python -u -m organos_wm_torch.train \
  --data-dir /mnt/organos/wm_data_32k \
  --out-dir /mnt/organos/wm_runs/scale250m_500mtok \
  --presets apex_250m_64exp_bd3 \
  --total-steps 15258 \
  --midpoint-step 7629 \
  --batch-size 16 \
  --micro-batch-size 4 \
  --peak-lr 0.003 \
  --log-every 100 \
  --ckpt-every 2500 \
  --compile-trunk \
  > /mnt/organos/wm_runs/scale250m_arm4_bd3.log 2>&1 < /dev/null &
```

---

## 6. Phase 2 Backlog (After the 4-Arm 217M Shootout)

1. **217M Long-Context De-Risk Tests (`2K → 8K → 16K`, RUNNING on Z440 as of 2026-12-13):**
   - Arm 4 (`apex_250m_64exp_bd3`) was dropped on 2026-12-13; `derisk_long_ctx` launched from `final_apex_250m_16exp_bf16.pt` for `100M` tokens at `8K` + `50M` tokens at `16K` across two RoPE arms: `(a)` keep `rope_base = 50,000` vs. `(b)` switch once to `rope_base = 2,000,000` at the start of `8K` (see `notes/wm1b_context_schedule_plan_2026-12-11.md`, Section 7).
   - **Required risk measurements:**
     - Real VRAM and `tok/s` at `8K` and `16K` on RX 9060 XT (`16 GB`),
     - Per-position loss gain on tokens `8K–16K` (full `16K` context vs. `2K` context on the 33 val docs ≥ `16K`) + teacher-forced passkey retrieval at `4K / 8K / 16K`,
     - **Cyclic-to-AR parity gap** at `2K / 8K / 16K`,
     - **Limbic criticality stability** when `T > 5,000` (`beta_max = 0.9998`), confirming `lif_kappa`, `lat_scale`, and `slow_scale` stay in their `2K` band.
2. **85M MiniMax MSA2 + MFlashKV Evaluation (QUEUED NEXT — planned 2026-12-13, see `notes/msa2_mflashkv_85m_plan_2026-12-13.md`):**
   - **Stage 1 (`78.6M` tok, `2,400` steps):** 85M shootout comparing `apex_85m_base` (`41.7%` KV) vs `msa2_std_85m` (`50%` KV, `4 KiB`/16-tok FP8) vs `msa2_wm_85m` (`20.8%` KV = `4.8×` cut, stacked with WhiteMatter) + optional `msa2_ff_wm_85m`.
   - **Stage 2 (`2K → 8K → 16K`):** Add MSA2 exp-free `B=16` block indexer (Max-Max + Softmax Pool + sparse KL loss) + `2`-layer lookahead + MFlashKV exact-LRU HBM/NVMe cache-planner probe.
3. **85M Closed-Loop Interoception / Interocognition Pilot (`apex_85m_base` vs `apex_85m_intero`, QUEUED — presets already in `src/organos_wm_torch/config.py:250-334`):**
   - Shares the exact same `apex_85m_base` (`78.6M` tok, `2,400` steps, `T=1024`) baseline run as MSA2 Stage 1, so we only pay for `apex_85m_base` once and compare `apex_85m_intero` (`use_interoception=True`, `+0.08M` params) head-to-head on 5-domain val loss, `4×256` KV-wipe carry/swap, AR parity, and criticality.
4. **Feedforward vs. Cyclic WM at `500M` tokens (`ff_250m_64exp`):** Preset already defined in `src/organos_wm_torch/config.py`; directly tests whether 1-pass FF-WM overtakes Cyclic-WM on both quality and wall-clock speed at `217M / 500M` tok (and eliminates the Cyclic-to-AR parity gap).
5. **Fix Wide L0 Straggler Experts before `128`-Expert Scaling:** Investigate why `5/64` experts sat at `+4.0` bias in Wide L0 (while L1 reached `64/64`), e.g. higher early `moe_bias_lr` (`0.015 → 0.005 → 0.0`), wider bias cap (`6.0`), or decoupling `moe_limbic_gate_w` init scale so Limbic doesn't lock out cold experts during warmup.
6. **Fix Looped Core Under-Utilization (`loop_gain → 0`):** Drop `n_global_mid` back from `4` to `2` (matching 85M's active `loop_gain = [0.32, 0.16, 0.12]`) OR reallocate those 2 mid layers directly into **2 additional Wide Cortex MoE layers** (`4` Wide MoE layers total, doubling sparse memory capacity while keeping active FLOPs nearly flat).
7. **Next Scale Jump (`500M–1B` total params / `~100M` active, `2K → 8K → 16K` PoC):** Choose between multi-day Z440 run or Vast.ai RTX 4090 / H100 burst once Phase 1, the 217M `8K/16K` de-risk tests, the 85M MSA2+MFlashKV & interoception pilots, and Phase 2 winners are locked.
