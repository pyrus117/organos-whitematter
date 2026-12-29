# Pre-Registration: Organos Step 3 (H-Net Dynamic Chunking — Flat, Hebbian & Hybrid)

**Date:** 2026-11-23
**Status:** Committed **strictly before preparing byte data, syncing, or launching** any Step 3 run on LXC 110.

---

## 1. Research Question

Does replacing rigid BPE sub-word tokenization with **1-stage H-Net Dynamic Chunking** (`arXiv:2507.07955`, pure-PyTorch ROCm-native implementation in `src/organos/hnet.py`) — so the Organos limbic theme layer operates over **learned whole-word/morpheme chunks** instead of broken sub-word fragments (`-ia`, `-ical`, `-ates`) — improve compression (bits-per-byte, BPB) and yield cleaner, more semantic limbic themes?

We run a clean **2×3 comparison** across the exact same raw FineWeb-Edu text (~77.66M UTF-8 bytes = 20.0M BPE tokens @ 3.884 bytes/token, scored on matched ~4.10M validation bytes ≈ 1.05M BPE tokens):

### BPE Reference Baselines (Already Completed, 20M Tokens)
| Arm | Tokenizer | Val BPB (lower is better) |
|---|---|---:|
| `step0_flat_muon_20m` | 8,192 BPE | **1.4719 BPB** (`3.9627` nats) |
| `step1b_hebbian_wta_20m` | 8,192 BPE | **1.4703 BPB** (`3.9582` nats) |
| `step1b_hybrid_v2_20m` | 8,192 BPE | **1.4806 BPB** (`3.9860` nats) |

### Step 3 H-Net Test Arms (77.66M Bytes = 2,370 steps @ `batch=32, micro=16, ctx=1024`, `Muon 8e-3`)
| Arm | Config | Chunk-Level Limbic Layer |
|---|---|---|
| **`step3_hnet_flat_80mb`** | `configs/step3_hnet_flat.json` | None (H-Net Flat Cortex baseline) |
| **`step3_hnet_hebbian_80mb`** | `configs/step3_hnet_hebbian.json` | Mode A `hebbian_oja` (WTA + centered + multi-timescale, zero backprop into graph) |
| **`step3_hnet_hybrid_80mb`** | `configs/step3_hnet_hybrid.json` | Mode A `hybrid` (slow JumpReLU + fast L1-bounded lateral spreading) |

---

## 2. Primary Metric & Diagnostics

- **Primary metric (cross-tokenizer apples-to-apples):** `final_val_bpb` (`val_loss_nats_per_byte / ln(2)`), computed on pure next-byte cross-entropy (auxiliary ratio loss is excluded during validation).
- **H-Net health checks:** `compression_ratio` (bytes per chunk; target ~`4.0`, healthy band `2.5 – 6.0`).
- **Limbic health checks (for `hebbian` & `hybrid`):** `live_node_share >= 0.75`, `0.015 <= fire_rate <= 0.15`, `proto_cos <= 0.25`, `theme_ablation_delta >= +0.005` nats/byte (≈ `+0.007` BPB), and `lateral_share`.

---

## 3. Registered Decision Rules

Two independent questions are scored:

### Question A — Does Pure-PyTorch 1-Stage H-Net Work Cleanly vs. BPE? (`step3_hnet_flat_80mb` vs `1.4719` BPB)
- **`HNET_WIN`:** `val_bpb <= 1.460` (beats BPE flat by ≥ `0.012` BPB) with healthy `compression_ratio ∈ [2.5, 6.0]`.
- **`HNET_VIABLE`:** `val_bpb <= 1.520` (within `~0.05` BPB of BPE at this tiny 20M-token-equivalent scale, since H-Net must learn tokenization from scratch!) with healthy `compression_ratio ∈ [2.5, 6.0]`.
- **`HNET_COLLAPSE`:** `compression_ratio < 1.5` (failed to compress) or `> 10.0` (over-collapsed chunks), or `val_bpb > 1.65`.

### Question B — Inside H-Net, Do Organos Limbic Themes Help (`step3_hnet_hebbian` & `step3_hnet_hybrid` vs `step3_hnet_flat`)?
- **`HNET_LIMBIC_WIN`:** Beats `step3_hnet_flat_80mb` by ≥ **`0.005` BPB** AND passes all limbic health bars (`live >= 75%`, `fire_rate ∈ [1.5%, 15%]`, `proto_cos <= 0.25`, `Δno_theme >= +0.002` nats/byte).
- **`HNET_LIMBIC_PASS`:** Within `±0.005` BPB of `step3_hnet_flat_80mb` AND passes all limbic health bars.
- **`HNET_LIMBIC_FAIL`:** Trails `step3_hnet_flat_80mb` by `> 0.005` BPB OR violates a health bar.

---

## 4. Blind Predictions (Committed Strictly Before Launch)

| Arm | Predicted `val_bpb` | Predicted `compression_ratio` | Predicted `fire_rate` | Predicted `Δno_theme` (nats/byte) |
|---|---|---|---|---|
| `step3_hnet_flat_80mb` | **1.44 – 1.56** (best guess ~**1.49**) | 3.2 – 4.8 | — | — |
| `step3_hnet_hebbian_80mb` | **1.43 – 1.55** (best guess ~**1.48**, beats H-Net flat slightly) | 3.2 – 4.8 | 3% – 8% | +0.003 – +0.025 |
| `step3_hnet_hybrid_80mb` | **1.44 – 1.57** (best guess ~**1.495**) | 3.2 – 4.8 | 3% – 9% | +0.008 – +0.040 |

- **Key qualitative prediction:** Because H-Net feeds *context-encoded byte chunks* (2 causal encoder layers deep!) into the limbic layer instead of raw Layer-0 BPE embeddings, both `hebbian` and `hybrid` will show **noticeably cleaner, higher-level chunk themes** (less latching onto bare punctuation/single suffixes), and H-Net's learned boundaries will visibly align with spaces and word/morpheme boundaries.
- **Honest scale caveat:** At only 77.6M bytes (single pass over ~20M words), H-Net starts from raw ASCII bytes with zero prebuilt BPE vocabulary, so it may trail BPE slightly on raw BPB at 20M scale while catching up rapidly under longer/overtrained runs (Step 4).
