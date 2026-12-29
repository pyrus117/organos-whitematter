# Organos — Architecture & Experiment Design

**Code name:** Organos
**Workspace:** `/home/nate/Projects/hyper-router llm`
**Primary training machine:** Homelab Proxmox Z440 (`pve`, `192.168.1.18`), **LXC 110 (`rocm`, `192.168.1.124`)**, AMD Radeon RX 9060 XT (16 GiB VRAM, `gfx1200`, ROCm 7.2.4, PyTorch 2.14.1+rocm7.2).

---

## 1. The Core Vision (Non-Negotiables)

Organos models language in three distinct biological-inspired stages instead of forcing everything through one monolithic stack or choking the output logits through a concept bottleneck:

```text
Raw text (BPE tokens, or raw bytes via H-Net Dynamic Chunker)
   │
   ├─────────────────────────────────────────────────────────────────┐
   ▼                                                                 ▼
1. Limbic / Associative Theme Layer (parallel, sparse, CPU-friendly) Token / Chunk Stream
   • Leaky per-token decay (weak repeated noise fades out)           │
   • Threshold-based firing (0..N active themes — NO forced top-k)   │
   • Lateral threshold connections (active themes wake neighbors:    │
     e.g. "slave" + "freedom" + "Rome" → stimulates "liberty")       │
   │                                                                 │
   └────────────────► Active Theme / Concept Context ────────────────┘
                                     │
                                     ▼
               2. Cortex: Conventional Transformer (GPU)
           (attends over tokens/chunks + live active themes)
                                     │
                                     ▼
          3. Efferent Decoder (+ H-Net Dechunker in byte mode)
                          → Next token / byte
```

### Non-Negotiable Architectural Rules
1. **Themes feed *into* the Cortex, not as an output bottleneck.** The GPU Transformer keeps a full, unconstrained efferent decoder head. Active themes act as live associative priming/context, not a logit choke point.
2. **Threshold firing + leaky decay.** Every theme unit tracks an internal stimulation potential `u_t` that decays each step (`0 < β < 1`) so weak repeated stimulation fades instead of falsely firing. Units fire only when `u_t ≥ θ`, giving variable sparsity (`0..N` active themes per token).
3. **Lateral theme-to-theme spreading activation.** Strongly stimulated themes stimulate connected themes via threshold-gated lateral weights, allowing multi-hop conceptual priming across context.
4. **H-Net Dynamic Chunking (`arXiv:2507.07955`) as an explicit research axis.** We test both BPE tokens and end-to-end learned dynamic byte chunking (`p_t = 0.5 · (1 − cos(x_t, x_{t-1}))`) in matched runs so we can directly measure whether feeding whole semantic chunks instead of BPE fragments strengthens theme formation.
5. **CPU-friendly sparse execution.** Even if batched training runs on the RX 9060 XT for speed, the limbic graph must stay structurally sparse/event-driven so inference (and potentially local-plasticity training) can run cleanly on CPU cores.

---

## 2. Design Dimensions Under Test

### Dimension A — What Lives Inside Each Limbic Unit?
- **Mode A (Lightweight Theme Nodes — Baseline Vision):** `M` leaky-integrate-and-fire theme nodes (e.g., 256–1,024 nodes) with input projections, per-node decay `β`, threshold `θ`, and lateral spreading matrix `W_lat`. Each firing node contributes a learned theme vector (weighted by its above-threshold activation) into the Cortex conditioning context.
- **Mode B (Threshold-Woken Specialist Micro-Nets — Curiosity Upgrade):** The same threshold + lateral graph acts as the wake-up system, and crossing threshold wakes a small dedicated specialist micro-net (e.g., 50k–250k param mini-MLP/block) that processes the current input before feeding its output into the Cortex.

### Dimension B — How Does the Limbic Graph Learn? (Step 1 Smoke Tests)
We test three distinct learning mechanisms head-to-head on identical data and compute:

| Arm | Mechanism | How Input & Lateral Weights Learn | Trade-Off |
|---|---|---|---|
| **`lif_surrogate`** | End-to-End Surrogate-Gradient LIF | Backprop through time using a smooth fast-sigmoid pseudo-derivative around `u_t − θ`, with adaptive homeostatic threshold so nodes stay alive without saturating. | Directly aligned with next-token prediction; sequential time loop needs care for speed. |
| **`hebbian_oja`** | Local Hebbian / Oja Associative Graph | Zero backprop into the limbic graph. Theme prototypes and lateral theme-to-theme links update locally from co-firing + Oja normalization/decay. Only the Cortex learns how to read the active themes. | Truly biological, CPU-native even during training; risk that Cortex ignores unsupervised themes. |
| **`hybrid`** | Fast Associative Spreading + Learned Slow Coupling | Online leaky lateral spreading within each sequence combined with learned slow input/readout projections (cleanly supports both Mode A and Mode B). | Combines biological fast spreading with end-to-end task alignment. |

### Dimension C — Tokenizer vs. H-Net Dynamic Chunking (Step 3)
- **Token mode:** Existing FineWeb-Edu 8,192-vocab BPE (`uint16` `train.bin` / `val.bin`).
- **H-Net byte mode:** Pure-PyTorch ROCm-native 1-stage dynamic chunker (no CUDA-only `mamba_ssm` dependency): lightweight causal byte encoder → cosine-similarity boundary router → smoothing module + target compression ratio loss → Limbic + Cortex over chunks → causal byte dechunker predicting UTF-8 bytes.
- Decoded from the **exact same FineWeb-Edu `train.bin` / `val.bin`** via `tokenizer.json` so bits-per-byte (BPB) comparisons between BPE and H-Net are 100% apples-to-apples!

---

## 3. Homelab Hardware Budget (`LXC 110` on `pve`)

Verified 2026-11-23:
- **GPU:** AMD Radeon RX 9060 XT — **15.92 GiB VRAM** (`gfx1200`, RDNA 4), ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`.
  - Shares GPU with Frigate (`LXC 105`, MIGraphX yolov9-t, ~0.84 GiB used). With ComfyUI stopped (`15.08 GiB` free), leave a **≥ 1 GiB VRAM safety margin** for Frigate (up to **~14 GiB** usable for training).
  - Always set `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (measured 2.0× faster, ~81k tok/s on 13.8M bf16 Cortex, -570 MiB VRAM).
- **Host RAM:** **15 GiB total** on Z440 (`LXC 110` cap 12 GiB). Keep training host RAM **under 2 GiB** using zero-copy `np.memmap` datasets and no giant host-RAM lookup tables.
- **Storage:** LXC 110 root disk has only 11 GiB free; host `/var/lib/vz` has 41 GiB free. Store corpus and runs in `/var/lib/vz/organos` on `pve`, bind-mounted into LXC 110 at `/mnt/organos`.
- **ROCm Attention Check:** Benchmark `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` in Step 0 to test Flash/Mem-Efficient SDPA speed and numerical stability on `gfx1200`.

---

## 4. Phased Roadmap & Measurement Discipline

Every run logs: **validation loss (nats & bits-per-byte)**, **wall-clock time**, **tokens/sec**, **peak VRAM**, **peak host RAM**, and (for limbic arms) **firing rate / sparsity**, **% live theme nodes**, **lateral-spread contribution**, and **theme-zeroing ablation delta** (proving the Cortex actually uses the themes).

| Step | Goal | Runs | Exit Check |
|---|---|---|---|
| **Step 0** *(Current)* | Clean standalone codebase, homelab ROCm benchmark, & `flat` Cortex baseline | `rocm_bench.py` + `flat` baseline (40M tokens, ~13.8M non-emb params) | NaN-free bf16 training on RX 9060 XT, known tok/s, solid flat validation loss yardstick. |
| **Step 1** | Mode A Limbic learning-rule smoke tests (BPE tokens) | `lif_surrogate` vs `hebbian_oja` vs `hybrid` vs `flat` (20M–40M tokens) | Pick winner(s) that keep themes alive & sparse, show real lateral spread, and actually help (or match with inspectable themes) the Cortex. |
| **Step 2** | Mode A vs Mode B (threshold graph waking specialist micro-nets) | Winning limbic rule: Mode A vs Mode B (matched active compute) | Does waking small specialist micro-nets beat lightweight theme nodes? |
| **Step 3** | H-Net Dynamic Chunking (`2507.07955`) 2×2 | `(Flat vs Organos) × (BPE vs H-Net Dynamic Chunks)` scored in bits-per-byte | Does dynamic chunking improve BPB and yield cleaner, less fragmented themes? |
| **Step 4** | Theme inspection, lateral-chain steering, & scale-up | Context-based theme inspection + counterfactual theme priming ("Rome" → "liberty") + longer runs | Verifiable theme causality and creative concept-bridging tests. |
