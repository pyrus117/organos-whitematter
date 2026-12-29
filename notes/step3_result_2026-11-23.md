# Step 3 Result — Organos + Pure-PyTorch H-Net Dynamic Chunking (2026-11-23)

**Headline Verdicts (vs. `PREREG_step3.md`):**
- **Question A (H-Net vs. BPE on matched raw text ~77.7M bytes ≈ 20M BPE tokens):** `step3_hnet_flat_80mb` learned clean **3.91×** dynamic word/phrase chunks from raw ASCII bytes (target `4.0×`) with zero instability, but scored **`1.5870` BPB** vs BPE flat's **`1.4719` BPB** (+0.115 BPB behind; missed the `<= 1.520` `HNET_VIABLE` bar, well clear of `HNET_COLLAPSE > 1.65`).
- **Question B (Organos Limbic inside H-Net):** Both `step3_hnet_hebbian_80mb` (`1.5966` BPB) and `step3_hnet_hybrid_80mb` (`1.6019` BPB) ended **`HNET_LIMBIC_FAIL` (`BYPASS_CONFOUND`)**: although the chunk-level limbic layers stayed alive, sparse, diverse, and hit **16.1% lateral recruitment** in Hebbian, zeroing out `theme_ctx` barely moved byte loss (`Δno_theme ≈ 0.0000`).

---

## 1. Official Scoreboard vs. `PREREG_step3.md`

Commit run on LXC 110: `12b20b4` (strictly pre-registered before byte prep/sync/launch). Matched raw FineWeb-Edu text: `77.66M` bytes = `20.0M` BPE tokens, evaluated on `4.10M` validation bytes ≈ `1.05M` BPE tokens.

| Arm | Tokenizer / Input | Params | Val BPB (lower better) | Comp. Ratio | `live%` | `fire_rate` | `active/chunk` | `proto_cos` | `lateral%` | `Δno_theme` | Speed | VRAM | **Verdict** |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `step0_flat_muon_20m` | 8k BPE (`ctx 512`) | 13.76M | 1.4719 | 3.88 B/tok | — | — | — | — | — | — | 74.1k tok/s | 2.8 GiB | BPE Baseline |
| `step1b_hebbian_wta_20m` | 8k BPE (`ctx 512`) | 14.09M | **1.4703** | 3.88 B/tok | 100% | 4.1% | 10.5 | 0.030 | 4.4% | +0.0158 | 32.3k tok/s | 5.3 GiB | BPE Champion |
| **`step3_hnet_flat_80mb`** | H-Net bytes (`ctx 1024`) | 13.37M | **1.5870** | **3.91×** | — | — | — | — | — | — | 77.9k B/s | 2.9 GiB | Miss `HNET_VIABLE` |
| **`step3_hnet_hebbian_80mb`** | H-Net bytes (`ctx 1024`) | 13.70M | 1.5966 | **3.98×** | **100%** | **3.7%** | 9.4 (`0–90`) | **0.010** | **16.1%** | **−0.0001** | 43.5k B/s | 3.0 GiB | `BYPASS_CONFOUND` |
| **`step3_hnet_hybrid_80mb`** | H-Net bytes (`ctx 1024`) | 13.87M | 1.6019 | **3.95×** | **98.4%** | **1.9%** | 4.9 (`0–85`) | **0.001** | 1.5% | **+0.0000** | 15.6k B/s | 5.7 GiB | `BYPASS_CONFOUND` |

---

## 2. Blind Predictions vs. Reality (`PREREG_step3.md`)

- **Hits:** Compression ratios landed dead-on target (`3.91×`, `3.98×`, `3.95×` vs predicted `3.2–4.8×`); Hebbian/Hybrid prototype diversity (`0.010` and `0.001`) and firing rates (`3.7%` and `1.9%`) stayed clean and sparse; learned chunks visibly grouped whole English words and multi-word phrases (e.g., `Non-communicable di|seases| such as| hear|t disease| and| diab|etes| require| long-term| me|dical m|on|itor|ing|.`).
- **Misses:**
  - Predicted H-Net BPB around `1.44–1.56` (`1.49` guess); actual was `1.587–1.602` (about `+0.115` BPB behind BPE at 20M-word scale).
  - Predicted strong Cortex reliance on chunk themes (`+0.003` to `+0.040`); actual `Δno_theme` was essentially zero (`0.0000`).

---

## 3. Root-Cause Diagnosis

1. **Why H-Net trailed BPE by +0.115 BPB at 77.7M bytes:**
   - **Half the context window:** `ctx = 1024` bytes is only ~264 BPE tokens (half of BPE's 512-token context!).
   - **Cold start from raw ASCII bytes:** Learning spelling and word segmentation from scratch takes more than a single 77.7M-byte pass to catch up to a prebuilt 8,192-vocab BPE tokenizer.
2. **Why `Δno_theme` dropped to `0.0000` inside H-Net (unlike BPE's `+0.016` to `+0.185`):**
   - Our pure-PyTorch `CausalByteBlock` gave both the 2-layer byte Encoder and 2-layer byte Decoder **full 1024-byte causal self-attention** connected by a direct residual skip (`x_dec = x_enc + main_to_dec(z_up)`). That 4-layer byte Transformer handled most local prediction directly around the chunk-level Cortex/Limbic stage, starving the chunk themes of causal leverage.
   - *(Note: despite the bypass, chunk-level `Hebbian` still self-organized cleanly with `proto_cos = 0.010`, **16.1% lateral theme spreading** — nearly 4× higher than on BPE! — and shifted Theme `#181` by 7.4× when `"In ancient Rome, "` was prepended.)*
