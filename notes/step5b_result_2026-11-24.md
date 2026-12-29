# Step 5b Result — Multi-Token Causal EMA Micro-Net Inputs at Layer 0 (200M Tokens) — 2026-11-24

**Headline Verdict (`PREREG_step5b.md` §3):** **`MULTITOKEN_NULL`**
- Neither Layer-0 causal EMA variant beat our Step 5a Layer-0 plain-token champion (`step5a_modeb_hybrid_muon_l0_200m = 3.3884` nats), and the routing gap over a stateless frozen random router did not widen (`+0.0040` nats for `ema_cat` vs. `+0.0050` nats in Step 5a).
- **Engineering win:** Caught and fixed a ROCm `gfx1200` (RX 9060 XT) bf16 skinny-GEMM page fault (`GCVM_L2_PROTECTION_FAULT` on `d_in=768, hidden=32` in `MicroNetBank` backward) by running `MicroNetBank.forward` in fp32 (`bc9ee17`), which ran all three 200M arms with **zero GPU faults, zero non-finite skips, and slightly higher throughput (`56.9k–58.6k tok/s`)**.

---

## 1. Official 200M Scoreboard (Step 5a vs. Step 5b, Full 2.1M Val, RX 9060 XT)

| Arm | Micro-Net Input (`hidden`) | Non-Emb Params | `val_loss` | `val_bpb` | Δ vs. Flat (`3.4103`) | Δ vs. Step 5a L0 (`3.3884`) | `fire_rate` (`ema` range) | `proto_abs_cos` | `w_lat_max` | `Δno_theme` | Speed / Wall |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `step4_flat_200m` | — | 13.76M | 3.4103 | 1.2668 | — | +0.0219 | — | — | — | — | 74.0k / 46.7m |
| `step5a_ctrl_randhash_muon_l0_200m` | `token` (64) | 16.15M | 3.3934 | 1.2605 | −0.0169 | +0.0050 | 8.08% | — | 0.00 | +1.000 | 58.3k / 59.4m |
| **`step5a_modeb_hybrid_muon_l0_200m`** *(Still #1)* | **`token` (64)** | **16.18M** | **3.3884** | **1.2586** | **−0.0219** | **—** | **7.99%** (`7.1–9.0%`) | **0.0744** | **4.19** | **+1.209** | **56.2k / 61.5m** |
| `step5b_modeb_hybrid_ema_cat_l0_200m` | `[tok, ema]` (32) | 15.92M | 3.3943 | 1.2608 | −0.0161 | +0.0059 | 8.02% (`7.2–9.1%`) | 0.0787 | 3.79 | +1.010 | 56.9k / 60.9m |
| `step5b_ctrl_randhash_ema_cat_l0_200m` | `[tok, ema]` (32) | 15.89M | 3.3983 | 1.2623 | −0.0121 | +0.0099 | 7.91% | — | 0.00 | +1.077 | 58.6k / 58.9m |
| `step5b_modeb_hybrid_ema_only_l0_200m` | `ema` (64) | 16.18M | 3.4010 | 1.2633 | −0.0093 | +0.0126 | 7.99% (`7.5–8.8%`) | 0.0639 | 1.68 | +0.851 | 57.2k / 60.4m |

---

## 2. Scaling Curves (25M → 200M Tokens)

| Tokens | Flat | Step 5a L0 (`token`) | Step 5b `ema_cat` | Step 5b `ctrl_ema_cat` (`Δ` vs `ema_cat`) | Step 5b `ema_only` |
|---:|---:|---:|---:|---:|---:|
| **25M** | 4.0586 | **4.0467** | **4.0467** | 4.0519 (`+0.0052`) | 4.0514 |
| **50M** | 3.8945 | **3.8768** | 3.8770 | 3.8859 (`+0.0089`) | 3.8834 |
| **75M** | 3.8000 | 3.7820 | **3.7781** | 3.7901 (`+0.0120`) | 3.7856 |
| **100M** | 3.7082 | **3.6910** | 3.6920 | 3.7001 (`+0.0081`) | 3.6958 |
| **125M** | 3.6150 | **3.5951** | 3.5997 | 3.6030 (`+0.0033`) | 3.6049 |
| **150M** | 3.5241 | **3.5029** | 3.5089 | 3.5138 (`+0.0049`) | 3.5132 |
| **175M** | 3.4490 | **3.4289** | 3.4342 | 3.4385 (`+0.0043`) | 3.4409 |
| **200M** | 3.4103 | **3.3884** | 3.3943 | 3.3983 (`+0.0040`) | 3.4010 |

---

## 3. Diagnosis & Next Action

1. **Why Layer-0 EMA lost to plain `token`:**
   - Pure EMA (`3.4010`, `+0.0126` behind `step5a_l0`) blurred isolated token embeddings into an unlearned bag-of-words average, throwing away sharp lexical detail without adding true syntax/semantics.
   - Bilinear `[token, ema_prev]` (`3.3943`) tracked `step5a_l0` dead-even through 100M (even leading at 75M: `3.7781` vs `3.7820`), then fell `+0.0059` behind in the second half — consistent with halving `micro_hidden` (`64 → 32`, `-262k` params) to keep params matched.
   - Routing attribution remained real and consistent across all 8/8 checkpoints (`ema_cat` beat `ctrl_randhash_ema_cat` by `+0.0040` nats at 200M, up to `+0.0120` at 75M), but an unlearned Layer-0 EMA does not widen the routing gap beyond Step 5a's `+0.0050`.
2. **Proceeding directly to Step 6 (`PREREG_step6.md`):**
   - True multi-token semantic context comes from **self-attention in Prelude Cortex blocks**, not a bag-of-words Layer-0 EMA.
   - Step 6 splits the 6-layer Cortex Inkling-2-Mini style (**`2 Prelude → 2 Looped Core (×3) → 2 Coda` = 10 effective layers**), giving Layer-2 contextualized Hybrid Mode B **8 effective conditioned layers** (instead of 4) alongside a matched Looped Flat GPT baseline and Looped Layer-0 Mode B (`token`, `hidden=64`).
