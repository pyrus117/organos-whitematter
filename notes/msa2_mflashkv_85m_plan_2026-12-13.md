# Organos-WM 85M MiniMax MSA2 + MFlashKV Evaluation Plan (2026-12-13)

**Goal:** Before committing to the **1B (`2K → 8K → 16K`)** pretraining run, test whether MiniMax's **MSA2** (`arXiv:2612.07395`, `MiniMax-AI/MSA`) and **MFlashKV** (`MiniMax-AI/MFlashKV`) co-design improves KV efficiency, long-context scaling, and offloadability at **85M** (`apex_85m_base` geometry: `D=512`, `10` eff trunk + `2` Wide MoE = `12` eff layers) — both standalone and stacked with Organos-WM's WhiteMatter KV pool + Critical Gated-LIF + Wide MoE.

**Engine:** `src/organos_wm_torch/` (PyTorch ROCm/CUDA, Z440 RX 9060 XT `16 GB` for all algorithmic & storage-proxy tests; optional Hopper+ burst if native `MiniMax-AI/MFlashKV` GPUNetIO/DOCA kernel throughput is later desired).
**Queue Position:** Queued immediately after the currently running 217M `derisk_long_ctx` (`rope50k` + `rope2M`) job on Z440.

---

## 1. Stage 1 — 85M Main Branch Shootout (`78.6M` Unique Tokens, `2,400` Steps)

Isolate **MSA2 Shared-KV MQA** (`H_kv = 1`, single `256`-dim shared vector per token split into `64`-dim rotary K + `192`-dim rotary-free V) before introducing sparse top-`k` masking noise.

- **Protocol:** Exact Round 3A/3B benchmark (`shard_0000.bin`, `2,400` steps × `32,768` tok/step = `78.6M` tokens, `T=1024`, 5-domain validation: `FineWeb`, `Philosophy`, `Code`, `Math`, `Books`, plus `4×256` KV-wipe `eval_carry` / `swap_penalty` and AR parity).
- **Why `head_dim = 256` (`d_rope = 64`, `d_v = 192`) at 85M:**
  1. Preserves exact `16 tokens × 256 B (FP8) = 4 KiB` NVMe page alignment for MFlashKV.
  2. Gives the shared `K/V` vector enough capacity so `K = V` doesn't bottleneck quality.
  3. Keeps `d_rope = 64`, matching our already-characterized RoPE base bounds (`50,000` at `2K`, `2,000,000` at `8K/16K`).

| Arm (`PRESETS` key) | Attention / KV Design | Per-Token KV vs Std | 16-tok FP8 Block | What It Isolates |
|---|---|---:|---:|---|
| **Arm 0: `apex_85m_base`** | GQA (`8` Q, `4×64` KV) + Cyclic WM (`k=5`) + Critical Gated-LIF + `16×512` Wide MoE | `41.7%` | — | Known reference (`3.7591` nats at `78.6M` tok) |
| **Arm 1: `msa2_std_85m`** | MSA2 Shared-KV MQA (`H_kv=1`, `256` = `64` RoPE + `192` V), per-layer KV + LIF + Wide MoE | `50.0%` | **4 KiB exact** | Standalone MSA2 Main Branch vs WhiteMatter |
| **Arm 2: `msa2_wm_85m`** | **Stacked:** MSA2 Shared-KV MQA *inside* Cyclic WM (`k=5` shared channels, unified single `c_proj` router) + LIF + Wide MoE | **`20.8%` (`4.8×` cut)** | **4 KiB exact** | Whether Shared-KV MQA + WhiteMatter stack cleanly |
| **Arm 3: `msa2_ff_wm_85m`** *(if Arm 2 passes or shows AR gap)* | Same as Arm 2 with 1-pass `ff_wm` | **`20.8%`** | **4 KiB exact** | Zero AR parity gap + clean 2-layer lookahead path |

### Stage 1 Gate
- Winner (`msa2_wm_85m` or `msa2_std_85m`) stays within **`≤ +0.015` nats** of `apex_85m_base` on 5-domain mean while maintaining positive `eval_carry` / `swap_penalty` and healthy Critical Gated-LIF (`σ_mr > 0.90`, `κ < 11`).

---

## 2. Stage 2 — Long-Context (`2K → 8K → 16K`) + MSA2 Indexer + MFlashKV Co-Design Probe

`T=1024` (`64` blocks of `16` tokens) is too short to stress top-`k` block retrieval or SSD offloading. Take the Stage 1 winner (plus `apex_85m_base` control) through `src/organos_wm_torch/long_context.py` (`8K → 16K`, `512–1,024` blocks):

1. **Exp-Free Index Branch (`B = 16`):**
   - Low-precision **Max-Max** block scoring (no softmax/exp in the indexer) + learned **Softmax Pool** key compression (`4:1`) + **sparse KL divergence alignment loss** (shared LSE normalizer) against main-branch attention weights.
   - Dense-to-sparse transition during the `8K → 16K` continuation (matching MiniMax's recipe).
2. **2-Layer Lookahead (`n-2 → n`):**
   - Feed layer `n`'s indexer from layer `n-2`'s pre-FFN residual (mapped cleanly across effective trunk/loop passes).
   - Compare **oracle (`L`) vs lookahead (`L-2`)** top-`k` attention-mass recall, `8K–16K` per-position loss gain, and `4K/8K/16K` passkey retrieval.
3. **MFlashKV Storage & Cache Planner Probe:**
   - Implement an exact-LRU shared HBM pool over `4 KiB` page-aligned `16`-token blocks at `10%`, `25%`, and `50%` HBM budgets.
   - Measure **WhiteMatter × MFlashKV channel-reuse synergy**: when multiple layers share `k=5` WhiteMatter channels, a `4 KiB` page fetched from SSD/DRAM for channel `c` stays hot in the shared HBM pool for subsequent layers/passes.
   - Measure real async prefetch overlap on Z440 (local NVMe / pinned host DRAM proxy); reserve native `MiniMax-AI/MFlashKV` GPUNetIO/DOCA testing for a Hopper+ box if Stage 2 passes.

### Stage 2 Gates (for 1B Architecture Lock)
- **Sparsity + Lookahead Quality:** `≥ 90%` attention-mass recall at `16K`, within **`≤ +0.02` nats** of dense `16K` on `8K–16K` positions, and no passkey collapse.
- **MFlashKV Prefetch:** At `25%` HBM budget, `2`-layer lookahead hides **`> 85%`** of cold block fetches (and quantifies the extra HBM hit-rate boost from WhiteMatter channel reuse).

---

## 3. Build Checklist (Zero-Downtime While Z440 Finishes `derisk_long_ctx`)

1. Add `attn_mode: str = "gqa" | "msa2_shared_kv"`, `msa2_rope_dim: int = 64`, `msa2_v_dim: int = 192`, and Stage 1 presets (`msa2_std_85m`, `msa2_wm_85m`, `msa2_ff_wm_85m`) to `src/organos_wm_torch/config.py`.
2. Implement `SharedKVMQA` support in `TrunkBlock`, `WideCortexBlock`, and unified single-projection `WhiteMatterKVPool` in `src/organos_wm_torch/model.py`.
3. Add unit tests in `tests/test_msa2.py` (shapes, rotary-free V invariance, causal mask / zero leak, KV byte count = `4 KiB / 16 tok`, cyclic-to-AR parity, backward grad check).
4. Run a 60-second `--bench-only` speed/VRAM check on Z440 once `derisk_long_ctx` completes, then launch Stage 1.
