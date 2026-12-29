# Organos-WM Pre-1B Wart-Fix Stories

## ff-250m-16exp: Add 1-pass Feedforward WhiteMatter 16-expert preset for zero AR parity gap and higher throughput
Status: done
Acceptance criteria:
1. `PRESETS["ff_250m_16exp"]` exists in `src/organos_wm_torch/config.py` with `kv_mode="ff_wm"`, `wm_num_channels=7`, `use_limbic=True`, `limbic_tap="post_loop"`, `limbic_mode="gated_lif"`, `wide_mode="moe"`, `wide_n_experts=16`, `wide_top_k=2`, `wide_expert_dim=1280`, `wide_shared_dim=1536`, `wide_use_wm_kv=True`, `kv_evict_train_frac=0.12`, `kv_evict_anneal_start=0.75`.
2. `OrganosWMModel(get_preset_config("ff_250m_16exp"))` has identical parameter counts to `apex_250m_16exp` in every non-WhiteMatter group (differing only in `wm_pool` and `dummy_emb`; total delta is 0.417%).
3. A tiny `ff_wm` model (same flags as `ff_250m_16exp` scaled down for CPU) runs `compute_loss_and_diags` forward + backward cleanly with finite gradients on all trainable parameters, and `forward_hidden` produces identical outputs across repeated eval calls (deterministic single-pass, zero cyclic fixed-point drift) and `run_ar_parity_check` cleanly reports skipped (`{"skipped": 1.0}`).
4. `train.py` CLI accepts `--presets ff_250m_16exp` without error.
Manual checks: none
Assumptions: `ff_250m_16exp` mirrors `ff_250m_64exp` except for the winning coarse `16x1280 (top-2)` Wide Cortex MoE from Arm 3.

## mid2-w4-loop-wake: Support n_wide_cortex > 2 in WM KV routing and add apex_250m_16exp_mid2_w4 preset
Status: done
Acceptance criteria:
1. `OrganosWMModel` supports arbitrary `n_wide_cortex >= 1` (including `n_wide_cortex = 4`) without hardcoded 2-layer assumptions in `forward_hidden` (`ff_wm`, `cyclic_wm`, and `standard`), `forward_hidden_autoregressive_exact` (`cyclic_wm`), and `forward_hidden_block_diffusion` (`ff_wm`), mapping Wide Cortex layer `i` to WM KV channel `max(0, k_ch - n_wide_cortex + i)` when `wide_use_wm_kv=True` (clamped safely within `[0, k_ch - 1]`).
2. `PRESETS["apex_250m_16exp_mid2_w4"]` exists in `src/organos_wm_torch/config.py` with `n_global_mid=2`, `n_wide_cortex=4`, `n_loop_layers=2`, `n_loop_passes=4`, `wm_num_channels=7`, `kv_mode="cyclic_wm"`, `use_limbic=True`, `limbic_tap="post_loop"`, `limbic_mode="gated_lif"`, `wide_mode="moe"`, `wide_n_experts=16`, `wide_top_k=2`, `wide_expert_dim=1280`, `wide_shared_dim=1536`, `wide_use_wm_kv=True`, keeping `n_total_effective == 16` (`56.25%` KV cache cut).
3. A tiny `n_global_mid=2, n_wide_cortex=4` model runs forward + backward cleanly for both `cyclic_wm` and `ff_wm`, emits non-zero finite gradients on `loop_gain` and all 4 `wide_loads_l0..l3` diagnostics, and `forward_hidden_autoregressive_exact` matches 6-pass `forward_hidden` on `cyclic_wm` (finite, close loss) without IndexError.
4. `train.py` diagnostics (`run_domain_expert_probe`, `update_moe_biases_`, and training loop `wide_loads_l{i}` logging) work cleanly when `n_wide_cortex == 4`.
Manual checks: none
Assumptions: Reallocating 2 mid layers (`n_global_mid: 4 -> 2`) to 2 additional Wide MoE layers (`n_wide_cortex: 2 -> 4`) follows Section 6 item 4 of `notes/scale250m_finer_grained_moe_plan_2026-12-09.md` ("4 Wide MoE layers total, doubling sparse memory capacity while keeping active FLOPs nearly flat") while preserving `n_total_effective = 16`.

## minor-cyclic-own-kv-eot: Fix pre-existing EOT leak when cyclic_wm is paired with wide_use_wm_kv=False
Status: todo
Acceptance criteria:
1. `cyclic_wm` with `wide_use_wm_kv=False` preserves strict EOT document isolation across Wide Cortex layers (zero post-EOT diff).
Manual checks: none
Assumptions: Pre-existing edge case discovered by Story 2 test agent; no current preset uses `cyclic_wm` + `wide_use_wm_kv=False`.

---

# Organos-WM 1B Pre-Launch Sprint Stories (Option A Locked)

## wm1b-presets: Lock Option A 1B preset (organos_wm_1b) and matched 100%-KV control (control_wm_1b)
Status: done
Acceptance criteria:
1. `PRESETS["organos_wm_1b"]` exists in `src/organos_wm_torch/config.py` with `d_model=1536`, `n_head=24`, `n_kv_head=4`, `head_dim=64`, `n_local_prelude=2`, `local_window=256`, `n_global_mid=4`, `n_loop_layers=2`, `n_loop_passes=4`, `trunk_ffn_dim=4608`, `kv_mode="ff_wm"`, `wm_num_channels=7`, `use_limbic=True`, `limbic_tap="post_loop"`, `limbic_mode="gated_lif"`, `limbic_n_fast=512`, `limbic_n_slow=1024`, `limbic_lat_rank=128`, `limbic_theme_dim=512`, `limbic_query_rank=128`, `n_wide_cortex=2`, `wide_mode="moe"`, `wide_n_experts=24`, `wide_top_k=2`, `wide_expert_dim=2816`, `wide_shared_dim=3072`, `wide_use_wm_kv=True`, `rope_base=50000.0`, `kv_evict_train_frac=0.12`, `kv_evict_anneal_start=0.75`. Under meta-device instantiation (`OrganosWMModel(get_preset_config("organos_wm_1b"))`), `total` is ~988.7M (`980M..1000M`), `n_total_effective == 16`, and `kv_bytes_per_token(2) == 7168` (`7.0 KiB/tok`, `56.25%` KV cut vs standard).
2. `PRESETS["control_wm_1b"]` exists in `src/organos_wm_torch/config.py` matching `organos_wm_1b` in trunk & Wide Cortex MoE dimensions (`d_model=1536`, `n_head=24`, `n_kv_head=4`, `head_dim=64`, `n_local_prelude=2`, `n_global_mid=4`, `n_loop_layers=2`, `n_loop_passes=4`, `trunk_ffn_dim=4608`, `n_wide_cortex=2`, `wide_mode="moe"`, `wide_n_experts=24`, `wide_top_k=2`, `wide_expert_dim=2816`, `wide_shared_dim=3072`, `rope_base=50000.0`) with `kv_mode="standard"`, `use_limbic=False`, `wide_use_wm_kv=False`, `kv_evict_train_frac=0.0`, so `kv_bytes_per_token(2) == 16384` (`16.0 KiB/tok`, exact 16/7 = 2.286x KV vs `organos_wm_1b`).
3. A tiny scaled-down CPU model with `organos_wm_1b`'s exact structural flags (`kv_mode="ff_wm"`, `wide_n_experts=24`, `wide_top_k=2`, `wide_use_wm_kv=True`, `use_limbic=True`, `limbic_tap="post_loop"`, `limbic_mode="gated_lif"`) runs `compute_loss_and_diags` forward + backward with finite gradients on all trainable parameters and preserves strict EOT document isolation (zero post-EOT diff when earlier document tokens change).
4. `train.py` CLI accepts `--presets organos_wm_1b control_wm_1b` without error.
Manual checks: none
Assumptions: Option A (`D=1536, h=64, 24q/4kv, 24x2816 top-2 + 3072 shared`, `988.7M` total / `417.7M` active) was locked by Nate on 2026-12-14 after Phase 2 (`ff_250m_16exp` swept `mid2_w4`). `rope_base` defaults to `50000.0` for Stage 1 (2K) and switches to `2000000.0` at Stage 2/3 (8K/16K).

## lif-kappa-smooth-and-moe-min: Add backward-compatible smooth lif_kappa bound, live lif_kappa & all-layer moe_min logging, and detached moe_bias guard
Status: done
Acceptance criteria:
1. `WMTorchConfig` adds `limbic_kappa_bound: str = "clamp"` supporting `"clamp"` (legacy hard `.clamp(1.0, 12.0)` for checkpoint backward compatibility) and `"smooth"` (smooth differentiable bijection mapping raw `lif_kappa` strictly inside `(1.0, 12.0)` with non-zero finite gradient even when raw `lif_kappa` is large, initialized so effective kappa at init equals `3.5` within `1e-4`), and rejects unknown values with `ValueError`. `PRESETS["organos_wm_1b"]` sets `limbic_kappa_bound="smooth"`.
2. Both `CriticalGatedLIFLimbic.forward` and `theme_from_carried_state` (and criticality probes in `train.py` and `long_context.py`) use a single shared effective-kappa helper so reported `lif_kappa` and runtime `kappa` are identical in both `"clamp"` and `"smooth"` modes, and `CriticalGatedLIFLimbic.forward` emits `"limbic_kappa"` in `aux` (when `limbic_mode == "gated_lif"`).
3. `train.py` step logging and `history` records compute `moe_min` / `moe_min_load_rel` as the minimum relative expert load across ALL `wide_loads_l0..l{n_wide_cortex-1}` layers (not only `l0`), and include `kap=<val>` in the log line (and `"lif_kappa"` in `history`) whenever `limbic_kappa` is present in `last_diags`.
4. `OrganosWMModel.update_moe_biases_` leaves every `moe_bias` buffer detached (`requires_grad=False`, `grad_fn is None`) even when called with non-detached load tensors requiring grad.
Manual checks: none
Assumptions: Closes GAP-04 and `minor-moe-min-all-layers`. Smooth parameterization uses `kappa_min + (kappa_max - kappa_min) * sigmoid(raw_logit)` initialized at `logit((3.5 - 1.0) / (12.0 - 1.0))` when `limbic_kappa_bound == "smooth"`, preserving exact legacy raw `lif_kappa = 3.5` init when `limbic_kappa_bound == "clamp"` so all existing 217M checkpoints load bit-identically. Debug pass found major resume-mismatch gap (queued as `fix-resume-cfg-mismatch`).

## fix-resume-cfg-mismatch: Guard checkpoint resume against semantic WMTorchConfig mismatch (limbic_kappa_bound et al.)
Status: done
Acceptance criteria:
1. When `train.py` (`run_preset(..., resume=True)`) loads a rolling checkpoint containing `ck["cfg"]`, it validates semantic parameter-interpretation fields (`limbic_kappa_bound`, `limbic_mode`, `limbic_tap`, `kv_mode`, `attn_mode`, `wide_mode`, `wide_use_wm_kv`, `diffusion_mode`, `use_limbic`, `use_bigram_hash`, `use_interoception`, `logit_softcap`, `qk_gain_max`) against the active `cfg` (defaulting missing keys in legacy `ck["cfg"]` to `WMTorchConfig`'s default, e.g. `limbic_kappa_bound="clamp"`), and raises `ValueError` naming every mismatched field instead of silently misinterpreting saved weights.
2. Resuming when semantic fields match (including legacy checkpoints omitting `limbic_kappa_bound` resumed under `"clamp"`, and allowed runtime overrides like `grad_checkpoint`, `compute_dtype`, `kv_evict_train_frac`, `moe_bias_lr`, `moe_chunk_tokens`, `ce_chunk_tokens`) continues to succeed cleanly.
Manual checks: none
Assumptions: Front-of-queue fix story from Story 2 (`lif-kappa-smooth-and-moe-min`) fresh debug pass finding 1. Exposed via a reusable helper (e.g. `validate_resume_cfg(saved_cfg, active_cfg)`) so `staged_train.py` can share it.

## multishard-staged-trainer: Multi-shard streaming, pre-reserved disjoint long-doc pool, and unified 2K->8K->16K WSD staged trainer
Status: done
Acceptance criteria:
1. A multi-shard memmap stream reader discovers sorted `shard_*.bin` files in `data_dir` (supporting 1 or N uint16 shards), exposes total token length and slice reads spanning or within shards cleanly, and raises a clear `FileNotFoundError` / `ValueError` if no shards exist or a shard is empty.
2. A pre-reserved long-document pool (`ReservedLongDocPool` or extension of `LongDocPool`) partitions EOT-delimited documents across shards BEFORE Stage 1 begins into a disjoint `short_train_pool` (for Stage 1 `2K` sampling, excluding every document reserved for long stages) and `long_reserved_pool` (documents >= `min_long_len` reserved for Stages 2–3 `8K`/`16K`), with deterministic seeding and zero document overlap between Stage 1 windows and reserved long documents.
3. A unified multi-stage pretraining runner (`run_staged_pretrain` + CLI entrypoint, defaulting to `18.5B @ 2K -> 1.0B @ 8K -> 0.5B @ 16K`, `524,288` tok/step, `60/40` long/short mix in long stages, `rope_base=50k` in 2K and `2M` in 8K/16K) runs all stages on a single continuous `lr_schedule_wsd` curve (decaying across Stages 2–3), switches `model.cfg` `rope_base` and `seq_len` cleanly at stage boundaries, anneals `kv_evict_train_frac` over global `75%->100%` of Stage 1 (0 in long stages) and freezes MoE bias at `80%` of Stage 1 (0 in long stages), and supports rolling checkpoint save & exact auto-resume across stage boundaries.
4. A tiny CPU end-to-end test runs a 3-stage (`seq_len` 16 -> 32 -> 64) multi-shard pretraining run from scratch, interrupts and resumes mid-Stage-2 from rolling checkpoint, verifies final step count, stage-boundary `rope_base` switch, finite loss, and valid saved results JSON + `final_*_bf16.pt` checkpoint.
Manual checks: none
Assumptions: Implements Section 8 of `notes/wm1b_context_schedule_plan_2026-12-11.md` with Nate's confirmed defaults (`18.5B@2K -> 1.0B@8K -> 0.5B@16K`, `60/40` long/short mix, `524,288` tok/step). Long-doc reservation targets the exact token demand needed by Stages 2–3 (with a small safety margin, capped at available long docs so tiny test corpora work cleanly). Debug pass caught overly strict `micro_batch_size` resume fingerprint (queued as `fix-resume-microbatch-fingerprint`).

## fix-resume-microbatch-fingerprint: Allow micro_batch_size changes when resuming staged pretraining
Status: done
Acceptance criteria:
1. Resuming `run_staged_pretrain` when only `micro_batch_size` differs in any stage succeeds cleanly, finishes with the same `total_steps` and finite losses matching an uninterrupted reference within float32 accumulation tolerance (e.g. when `kv_evict_train_frac=0.0`).
2. Resuming `run_staged_pretrain` when any math-affecting stage field (`name`, `seq_len`, `tokens`, `batch_size`, `rope_base`, `long_frac`) or `seed` differs still raises `ValueError`.
Manual checks: none
Assumptions: Front-of-queue fix story from Story 3 (`multishard-staged-trainer`) debug pass finding 1. Prevents OOM recovery (`--micro-8k 2 -> 1`) from being blocked on resume during the 1B run.

## ddp-multi-gpu: Add torchrun DDP support with rank-sharded batches and synced MoE expert bias updates
Status: done
Acceptance criteria:
1. A clean distributed helper module (`src/organos_wm_torch/dist.py`) detects `torchrun` env (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`), initializes/destroys process groups cleanly (`nccl` on CUDA/ROCm, `gloo` on CPU), and provides no-op single-process fallbacks (`world_size=1, rank=0, is_main=True`) so existing single-GPU/CPU runs have zero overhead or behavior change.
2. Both `train.py` and the staged trainer (`run_staged_pretrain`) support multi-rank DDP: global `batch_size` is validated to be divisible by `world_size * micro_batch_size`, each rank consumes its disjoint slice of each global step's deterministic batch (`rank`'s microbatches), gradients are averaged across ranks via `DistributedDataParallel` (with `no_sync()` on intermediate microbatches), `wide_loads_l{i}` are all-reduced (mean across ranks) before `update_moe_biases_` so `moe_bias` stays bit-identical across all ranks after every step, and only rank 0 writes logs, checkpoints, evals, and result JSONs.
3. A 2-rank CPU `gloo` multiprocessing unit test runs both single-rank (`world_size=1`) and 2-rank DDP (`world_size=2`) for multiple training steps on the exact same global batch size, seed, and tiny `ff_wm` model, verifying: (a) both ranks have identical weights and identical `moe_bias` buffers after every step, (b) 2-rank DDP matches single-rank parameter updates within tight float32 numerical tolerance, and (c) only rank 0 writes the output checkpoint/results files.
4. `train.py` and the staged trainer CLI both fail fast with a clear `ValueError` if `batch_size` is not divisible by `world_size * micro_batch_size`.
Manual checks: none
Assumptions: Uses standard PyTorch `torch.distributed` + `DistributedDataParallel` (no external framework dependencies). `model.module` unwrapping is handled cleanly in `post_step_constraints_`, `update_moe_biases_`, checkpoint save/load, and `torch.compile`.

## minor-smooth-kappa-fp32-clamp: Keep smooth raw lif_kappa logit within fp32 non-saturating range ([-15, 15])
Status: todo
Acceptance criteria:
1. In `smooth` mode, raw `lif_kappa` is constrained inside `[-15.0, 15.0]` post-step so fp32 sigmoid never saturates to exact `1.0` or `12.0` with zero gradient under AdamW.
Manual checks: none
Assumptions: Minor finding 2 from Story 2 debug pass.

## minor-long-context-kap-logging: Emit kap= and moe_min in long_context.py step logs/history
Status: todo
Acceptance criteria:
1. `long_context.py` training step logs and history include `kap=` / `lif_kappa` and `moe_min` consistent with `train.py`.
Manual checks: none
Assumptions: Minor finding 3 from Story 2 debug pass.

## minor-save-final-ckpt-before-eval: Save final_staged_*_bf16.pt before running final 16K eval in staged_train.py
Status: todo
Acceptance criteria:
1. `run_staged_pretrain` saves `final_staged_{preset}_bf16.pt` before running `run_eval_domains` so a final-eval OOM cannot lose trained steps since the last rolling checkpoint.
Manual checks: none
Assumptions: Minor finding 2 from Story 3 debug pass.

## minor-reserved-pool-ram-footprint: Trim peak host RAM in ReservedLongDocPool document index on 20B-token corpora
Status: todo
Acceptance criteria:
1. `ReservedLongDocPool.__init__` avoids holding 7 simultaneous per-document int64 arrays (or caches EOT index to disk) to cut peak host RAM on ~20M-document corpora.
Manual checks: none
Assumptions: Minor finding 3 from Story 3 debug pass (non-blocking on >=32 GB cloud hosts).

## minor-ddp-rank-rng-offset: Offset per-step torch RNG seed by ctx.rank under DDP for independent stochastic forward draws
Status: todo
Acceptance criteria:
1. Under DDP (`world_size > 1`), `train.py` and `staged_train.py` keep model init and NumPy batch sampling rank-invariant while offsetting per-step `torch` RNG seed by `ctx.rank` so `kv_evict` and diffusion draws are independent across ranks.
Manual checks: none
Assumptions: Minor finding 1 from Story 4 (`ddp-multi-gpu`) debug pass (`ddp-correlated-rank-rng`).

---

# Organos-WM 50M Scale-Down & Colab TPU v6e-1 Stories

## wm50m-presets-and-jax-smooth-kappa: Add Option-A 50M scale-down presets (PyTorch + JAX) and port smooth lif_kappa bound to JAX
Status: done
Acceptance criteria:
1. `PRESETS["organos_wm_50m"]` in `src/organos_wm_torch/config.py` and `ARM_PRESETS["organos_wm_50m"]` in `src/organos_wm/config.py` define the exact Option-A ~50M scale-down: `seq_len=2048`, `d_model=256`, `n_head=4`, `n_kv_head=2`, `head_dim=64`, `n_local_prelude=2`, `local_window=256`, `n_global_mid=4`, `n_loop_layers=2`, `n_loop_passes=4`, `trunk_ffn_dim=768`, `kv_mode="ff_wm"`, `wm_num_channels=7`, `use_bigram_hash=True`, `bigram_buckets=16384`, `bigram_dim=64`, `use_limbic=True`, `limbic_tap="post_loop"`, `limbic_mode="gated_lif"`, `limbic_kappa_bound="smooth"`, `limbic_n_fast=128`, `limbic_n_slow=256`, `limbic_lat_rank=32`, `limbic_theme_dim=128`, `limbic_query_rank=32`, `limbic_beta_min=0.80`, `limbic_beta_max=0.9998`, `n_wide_cortex=2`, `wide_mode="moe"`, `wide_n_experts=24`, `wide_top_k=2`, `wide_expert_dim=640`, `wide_shared_dim=512`, `wide_use_wm_kv=True`, `rope_base=50000.0`, `moe_bias_lr=0.005`, `kv_evict_train_frac=0.12`, `kv_evict_anneal_start=0.75`. Matched `control_wm_50m` exists in both `PRESETS` and `ARM_PRESETS` with identical trunk & Wide MoE dimensions and `kv_mode="standard"`, `use_limbic=False`, `wide_use_wm_kv=False`, `kv_evict_train_frac=0.0`.
2. `WMConfig` in `src/organos_wm/config.py` adds `limbic_kappa_bound: str = "clamp"` (validating `"clamp"` or `"smooth"`, raising `ValueError` otherwise), `kv_evict_anneal_start: float = 0.75`, and `kv_bytes_per_token(dtype_bytes: int = 1) -> int` matching `WMTorchConfig.kv_bytes_per_token`. Under both PyTorch (meta device) and JAX (`jax.eval_shape(init_model, ...)`), `organos_wm_50m` has ~49.19M total params (`48M..51M`), `n_total_effective == 16`, and `kv_bytes_per_token(2) == 3584` (`56.25%` KV cut vs `control_wm_50m`'s `8192` B/tok).
3. `src/organos_wm/limbic.py` adds `effective_lif_kappa(raw_kappa, bound="clamp")`, raises `_LOG_ONE_MINUS_MIN` to `math.log(1.0 - 0.9999)` so `limbic_beta_max=0.9998` is not clipped, initializes `lif_kappa` to `logit((3.5 - 1.0) / 11.0)` when `limbic_kappa_bound == "smooth"` (so `effective_lif_kappa == 3.5` within `1e-4`, while `"clamp"` keeps legacy `3.5`), uses `effective_lif_kappa` in `limbic_forward` (passing `limbic_kappa_bound` from `cfg` in `src/organos_wm/model.py`), and emits `"limbic_kappa"` in `aux` (and `diags` in `model.py`) when `limbic_mode == "gated_lif"`.
4. A tiny CPU JAX forward + backward test with `organos_wm_50m`'s exact structural flags (`ff_wm`, `limbic_kappa_bound="smooth"`, `wide_n_experts=24`, `wide_top_k=2`) produces finite gradients on all trainable parameters including non-zero gradient on `lif_kappa` even when raw `lif_kappa` is pushed large (e.g. `10.0`), and preserves strict EOT document isolation; `train.py` (PyTorch) CLI accepts `--presets organos_wm_50m control_wm_50m`.
Manual checks: none
Assumptions: `D=256, 4q/2kv (head_dim=64), 24x640 top-2 + 512 shared` (`49.19M` total / `27.56M` active) was locked by Nate for the Colab `v6e-1` 50M dress rehearsal. All matrix dimensions are multiples of 128 for TPU v6e MXUs.

## jax-staged-tpu-trainer: Add Pure-JAX multi-shard 2K->8K->16K WSD staged TPU trainer with Drive-safe atomic resume and Colab v6e launcher
Status: done
Acceptance criteria:
1. `src/organos_wm/optim.py` adds `lr_schedule_wsd(step, total_steps, warmup_steps, decay_start_step, peak_lr, min_lr_ratio=0.0)` matching `organos_wm_torch.optim.lr_schedule_wsd` (linear warmup, flat peak, linear decay to `min_lr_ratio`).
2. `src/organos_wm/staged_train_tpu.py` provides pure-NumPy/JAX (zero `torch` imports) `MultiShardStream`, `ReservedLongDocPool` (disjoint `short_train_pool` vs `long_reserved_pool`, zero document overlap, deterministic seeding, `60/40` long/short mix), `PretrainStage`, `default_wm50m_stages` (`18.5B @ 2K rope=50k -> 1.0B @ 8K rope=2M 60/40 -> 0.5B @ 16K rope=2M 60/40` at `131,072` tok/step: `bs=64/16/8`), `validate_resume_cfg` (guarding semantic `WMConfig` fields including `limbic_kappa_bound`), and `run_staged_pretrain_tpu(...)` + CLI entrypoint.
3. `run_staged_pretrain_tpu` runs all stages on a single continuous `lr_schedule_wsd` curve (decaying across long stages), switches `cfg` (`seq_len`, `rope_base`, `kv_evict_train_frac`) cleanly at stage boundaries, anneals `kv_evict_train_frac` over `75%->100%` of Stage 1 (`0.0` in long stages), freezes MoE bias at `80%` of Stage 1 (`0.0` in long stages), logs live `kap=` and all-layer `moe_min`, writes atomic rolling checkpoints (`tmp` + `os.replace`) and saves `final_staged_{arm}_bf16.pkl` BEFORE running final domain eval, and supports exact auto-resume across stage boundaries while rejecting semantic config or stage-schedule mismatches with `ValueError`.
4. A tiny CPU JAX end-to-end test runs a 3-stage (`seq_len` 16 -> 32 -> 64) multi-shard pretraining run from scratch, interrupts and resumes mid-Stage-2 from rolling checkpoint, verifies final step count, stage-boundary `rope_base` switch, finite loss, valid results JSON + `final_staged_*_bf16.pkl` checkpoint, and that `scripts/run_wm50m_colab.py` (in-process Colab TPU launcher) parses CLI args cleanly.
Manual checks: none
Assumptions: Designed for single-chip Colab TPU `v6e-1` (`32 GB` HBM, `918 TFLOPs` BF16) with Google Drive checkpoints (`/content/drive/MyDrive/...`) and `data_32k_20b/shard_0000..0039.bin`. Uses pure numpy/pickle checkpointing (zero `orbax` or `torch` dependency) with atomic `os.replace`.

---

# Organos-WM 50M Serving Stories

## wm50m-serve: Serve the trained 50M checkpoint on CPU with a local streaming text-continuation web page
Status: todo
Acceptance criteria:
1. `src/organos_wm/generate.py` provides `load_model(path)`: it reads a `final_staged_*_bf16.pkl` checkpoint (`params_dtype == "bf16_u16"`) into float32 `(params, aux_state, cfg)` with `cfg.compute_dtype == "float32"`, as `scripts/wm50m_eval_cpu.py` does. It raises `FileNotFoundError` for a missing path and `ValueError` for any other `params_dtype`.
2. `next_token_logits(model, token_ids)` returns a float32 `(vocab_size,)` array of logit-softcapped logits (`cap * tanh(raw / cap)`) for the position after the last real token. It equals (abs diff `<= 1e-4`) the same position taken from `forward_hidden` plus `params["head"]` plus softcap on the unpadded ids, even when the ids are right-padded to a compile bucket (padding must not leak into the result). Empty `token_ids` raises `ValueError`.
3. `sample_token(logits, *, temperature, top_k, top_p, repetition_penalty, seen_ids, rng)` returns one token id. `temperature == 0` is argmax. `top_k = k` samples only from the `k` largest logits (`0` = off). `top_p = p` samples only from the smallest set whose probability mass reaches `p`. `repetition_penalty > 1` divides positive logits and multiplies negative logits of every id in `seen_ids` (`1.0` = off). A fixed-seed `rng` is reproducible. `temperature < 0`, `top_k < 0`, `top_p` outside `(0, 1]` or `repetition_penalty < 1` raises `ValueError`. `generate_tokens(model, prompt_ids, *, max_new_tokens, max_context, seed, ...sampling args)` is a generator of new ids: at most `max_new_tokens`, stops without yielding the end-of-text id (`cfg.eot_id`), feeds the model only the last `max_context` ids, and is reproducible for a fixed seed.
4. `scripts/wm50m_serve.py` provides `make_server(model, tokenizer, host="127.0.0.1", port=...)` and a CLI (`--ckpt`, `--tokenizer`, `--host`, `--port`, default tokenizer `data_32k_20b/tokenizer_32k.json`). `GET /` returns an HTML page with a prompt box, sampling controls and a Generate button. `POST /generate` takes JSON `{prompt, max_new_tokens, temperature, top_k, top_p, repetition_penalty, seed}` and streams newline-delimited JSON: `{"text": "<new text>"}` lines, then `{"done": true, "n_tokens": N, "seconds": S}`. Streamed pieces never contain a partial UTF-8 character (`U+FFFD`) that the next token would complete. Invalid JSON or out-of-range parameters return HTTP 400 `{"error": "..."}`. A second request while one generates returns HTTP 503 `{"error": "busy"}`. The server binds `127.0.0.1` by default.
Manual checks: With the real checkpoint (`~/.cache/wm50m-eval/final.pkl`), the page opens in a browser, generation streams, and the text reads as English-like continuation. Nate judges quality and speed.
Assumptions: Base pretrained model, not chat: the page is prompt continuation. The model runs on CPU through JAX (the project `.venv` has CPU jaxlib only; the GPU has 4 GB). There is no KV cache: each new token re-runs the forward pass over the last `max_context` ids (default 512), right-padded to a bucket (64, 128, 256, 512), compiled once per bucket. The prompt is prefixed with `cfg.eot_id` (document start, as in training). The `tokenizers` library reads the tokenizer JSON. Default port 8765. Tests use a tiny random model; the real checkpoint is manual-check only.

## fix-resume-microbatch-kv-evict-test: Trunk test `test_resume_allows_micro_batch_size_change_with_default_kv_evict_mid_stage2_matches_reference` is red
Status: todo
Acceptance criteria:
1. On trunk `7e36b72`/`f042413` the test fails deterministically on its final-val assertion (`4.246013879776001 == 4.262649655342102 ± 0.001`). Find whether the cause is a trainer defect or a test premise, and fix the cause.
Manual checks: none
Assumptions: Found 2026-12-20 while baselining the suite for `wm50m-serve`. It fails on a rerun alone. It is a PyTorch trainer test, unrelated to JAX serving. Not started: `wm50m-serve` carries on with this one test as a known baseline failure.

---

