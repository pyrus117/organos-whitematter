# Pre-Registration — Organos-WM v1 Small-Scale TPU `v5e-1` Shootout

**Date:** 2026-12-07  
**Workspace:** `/home/nate/Projects/hyper-router llm`  
**Code Package:** `src/organos_wm/` (pure JAX, TPU `v5e-1` native)  
**Target Accelerator:** Google Colab TPU `v5e-1` (16 GiB HBM, 128×128 MXU, bf16 compute + fp32 optimizer state)

---

## 1. Research Question

Does Nate's proposed synthesis — **(1) contextualized `DualPathLeakyLimbic` carry + (2) 6-layer WhiteMatter trunk with the last 2 layers looped `R = 3` times (`10` effective trunk layers) + (3) 2 Wide Cortex layers (`16`-expert top-4+shared Limbic-primed MoE) placed *outside* the cyclic fixed-point boundary** — beat a matched **LoopFlat-Wide** control on:
1. **Equal-token** multi-domain validation loss (FineWeb, Philosophy, Code, Math, Books),
2. **Equal-wall-clock** multi-domain validation loss (the Gate 2 hurdle where Organos-110M previously lost), and
3. **Bounded-KV / Long-Context Eviction Carry** (4×256-token streaming segments with KV reset between segments while Limbic state persists, measuring `eval_carry` and `swap_penalty`)?

And crucially: **how much of WhiteMatter's gain survives with 1×-speed Feedforward-Only KV mixing (`0..ℓ`) + Limbic carry vs. Full Cyclic Gauss–Seidel WhiteMatter (`2.5×` trunk FLOPs)?**

---

## 2. Locked Architecture Specification (`D = 512`, `T = 1024`, `V = 32,768`)

Shared across **all 4 arms** (exact same tokenizer `data_32k_20b/tokenizer_32k.json`, SHA-256 `c3503eff...`, `eot_id = 0`, `shard_0000.bin` 500M tokens, 5 held-out validation domains `~2.1M` tokens each):

- **Input Embedding + Lexical Reflex:**
  - `embed`: `(32768, 512)` untied (`16.78M` params).
  - **Bigram Hash Embedding** (borrowing `connectome-lm` Stage 2A/2M lexical offload): `(16384, 128)` table hashed from `(tok_{t-1}, tok_t)` (masked to `0` at token 0 and `eot_id`), projected `128 -> 512` with zero-init scalar gate (`2.16M` params).
- **Trunk (`6` unique layers → `10` effective layers):**
  - `L0, L1`: **Local Sliding-Window Prelude** (`W = 128`, Step 7A `LOCAL_PRELUDE_WIN`).
  - `L2, L3`: **Global Middle Layers**.
  - `L4, L5`: **Looped Global Core (`R = 3` passes → `6` effective layers)** with Inkling-style prelude-anchored blend gate, per-pass `loop_gain` (init `0.5`), and learned `pass_emb` (`3 × 512`).
  - Attention: GQA `H_q = 8`, `H_kv = 4`, `head_dim = 64` (`kv_dim = 256`), interleaved reshape RoPE, QK RMSNorm, bounded per-head `qk_gain ∈ (0.5, 4.0)` (raised from `3.0` per Step 9 `L1` cap hit).
  - Trunk FFN: SwiGLU `hidden = 1536` (`3× D`, `3 × 512 × 1536 = 2.36M`/layer).
- **Organos Limbic System (`Arm A` & `Arm B` only; disabled on `Control` & `Arm C`):**
  - **Tap site:** contextualized output of **Local Prelude `L1`** (fixes Step 5a L0 bag-of-words confound!).
  - **Architecture:** `DualPathLeakyLimbic` (Phase 1 confirmed winner): `n_fast = 256` stateless SiLU + `n_slow = 512` continuous multi-timescale leaky bank (`β ∈ [0.80, 0.9993]`, exact `lax.associative_scan` with `eot_id` document reset) + rank-64 multiplicative query gate `2·sigmoid(q_t)` → `theme_dim = 256` (`~0.92M` params).
  - **Injection sites:** Gated residual injection into `L2, L3, L4, L5` (each loop pass) + **direct router bias into the 2 Wide Cortex MoE layers** (`router_logits = W_gate(x_norm) + W_limbic_gate(theme_ctx)`, zero-init).
- **WhiteMatter Cross-Layer KV Pool (`k = 5` channels = 50% KV cache of 10 effective trunk layers):**
  - Pre-mix RMSNorm + learned `pre_mix_k/v_weight` (`10, 512`), signed dynamic router (stride `p = 2`, `5` sampled layers → `5 × 10` weights, zero-init weight + `cyclic:0.25` bias), post-mix RMSNorm (`eps = 1e-4`) + `post_mix_k/v_gain`, per-channel `k_proj / v_proj` (`5, 512, 256`), per-channel `k_norm` + RoPE.
  - **Feedforward-Only KV (`Arm A`):** `5` KV channels constructed at depth checkpoints `{0, 2, 4, 6, 8}` using strictly causal depth mixtures (`0..0`, `0..2`, `0..4`, `0..6`, `0..8`); shared by layer pairs `(0,1)..(8,9)` and Wide Cortex reads channels `3, 4`. **Zero cyclic iteration (`1×` speed!).**
  - **Full Cyclic WhiteMatter (`Arm B`, `Arm C`):** Strictly causal `s < i` with learned boundary token at slot `0`. All `10` effective trunk layers read channel `j = ℓ mod 5`; solved via **Cyclic Gauss–Seidel (`g = 8` strided groups of `128` tokens, `1` no-grad pass + `2` gradient passes, truncated BPTT)**. The **2 Wide Cortex layers run `1×` ONLY after the final pass** and read channels `3, 4` from the converged KV pool (zero extra KV cache!).
- **Wide Cortex (`2` layers, OUTSIDE cyclic loop — runs `1×` on ALL 4 arms):**
  - Same residual width `D = 512`.
  - Attention: Global attention (`Control` uses own KV; `Arm A/B/C` read WhiteMatter KV pool channels `3, 4`).
  - **Wide FFN:** Fine-Grained Sparse MoE via native `jax.lax.ragged_dot` — **`16` routed experts (`hidden = 512`, top-`4` active) + `1` shared expert (`hidden = 1024`)** (`6× D = 3,072` active FFN width, `18× D = 9,216` total capacity, `14.15M` FFN params/layer × 2 = `28.3M` params running `1×` only!), DeepSeek-V3 aux-free load-balancing bias update.
- **Output Head:** RMSNorm → untied `head` `(512, 32768)` (`16.78M` params) + logit softcap `30.0 * tanh(raw / 30.0)`, chunked CE (`2048` tokens/chunk).

---

## 3. Four-Arm Equal-Wall-Clock Shootout Matrix

| Arm | Limbic (`DualPathLeaky` @ L1) | Trunk KV Mechanism | Wide Cortex (`2` MoE layers) | Expected Train Speed |
|---|---|---|---|---|
| **`Control` (`loop_flat_wide`)** | No | Standard same-depth KV (`10` + `2` = `12` caches) | `1×` MoE (no Limbic bias) | Baseline (`1.0×`) |
| **`Arm A` (`limbic_ffkv_wide`)** | Yes | Feedforward-Only WM KV (`k = 5`, `0..ℓ`, **0 cyclic passes**) | `1×` Limbic-primed MoE (reads WM KV) | ~`0.92–1.0×` |
| **`Arm B` (`limbic_cyclic_wm_wide`)** | Yes | Full Cyclic WM KV (`k = 5`, all depths, `g=8`, `1+2` passes) | `1×` Limbic-primed MoE (**outside** cyclic loop) | ~`0.45–0.55×` |
| **`Arm C` (`cyclic_wm_wide`)** | No | Full Cyclic WM KV (`k = 5`, all depths, `g=8`, `1+2` passes) | `1×` MoE (**outside** cyclic loop) | ~`0.47–0.57×` |

**Locked Optimization & Protocol:**
- **Optimizer:** `Muon` (5-step quintic NS in bf16, fp32 momentum `0.95`, `wd = 0.035`) on all 2D/stacked-3D hidden matrices including WhiteMatter KV projections and MoE expert banks (`BatchedMuon3D` with active-expert skip); `AdamW` (`betas=(0.9, 0.95)`, `wd = 0.0`, `adam_mult = 0.5`) on `embed`, `head`, bigram table, norms, `qk_gain`, `loop_gain`, Limbic `β`/gates, and WhiteMatter routers.
- **Schedule:** Linear **straight-to-zero** (`warmup = 200` steps, `min_lr_ratio = 0.0`), `peak_lr = 0.004`, `grad_clip = 1.0`, global batch `B = 32 × T = 1024 = 32,768` tokens/step.
- **Two-Stage Evaluation per Arm:**
  1. **Equal-Token Checkpoint:** Exact matched `150M` tokens (`4,578` steps) logged mid-run / calibrated run — isolates pure sample efficiency.
  2. **Equal-Wall-Clock Final:** Exact matched **15 minutes of post-compile TPU training wall-clock** per arm (total ~`65–75` min for all 4 arms + evals ≈ `~2–3` Colab CU on `v5e-1`!), with linear LR decay anchored to each arm's calibrated `total_steps` for that 15-minute budget so every arm lands cleanly at `lr = 0.0`!
- **Evaluations on Every Final Checkpoint:**
  1. Full 5-domain document-aligned validation loss (nats & exact BPB): `fineweb`, `philosophy`, `code`, `math`, `books`.
  2. **KV-Eviction Carry Benchmark** (`4 × 256` segments on `val_philosophy.bin` and `val_books.bin`, resetting KV cache at every 256-token boundary while carrying Limbic state vs. zero-reset vs. cross-document swapped Limbic state -> `eval_carry`, `swap_penalty`).
  3. **Cyclic vs. Exact Autoregressive Parity Check** on `Arm B` & `Arm C` (confirming `< 1%` PPL gap).
  4. **Health Monitors:** `0` NaN/Inf skips, `share(|raw| > 15) <= 2.5%`, MoE expert load balance (`min_load > 0.25×` uniform), Limbic `disable_slow` ablation delta, WhiteMatter router depth entropy.

---

## 4. Decision Bars

- **Equal-Wall-Clock Winner Bar:** Beat `Control` on 5-domain mean validation loss by **`>= 0.010` nats** at equal wall-clock time (`15 min` post-compile).
- **Equal-Token Sample-Efficiency Bar:** Beat `Control` by **`>= 0.020` nats** at equal tokens (`150M` tokens).
- **Eviction-Proof Carry Bar (Limbic Arms A & B):** Positive `eval_carry >= +0.005` nats AND `swap_penalty >= +0.002` nats on evicted `4×256` Philosophy/Books streams.
- **KV Memory Reduction:** Verified `50%` trunk KV cache reduction (`k = 5` vs `10` trunk + `2` cortex = `12` -> **`58.3%` total KV cache reduction!**).
