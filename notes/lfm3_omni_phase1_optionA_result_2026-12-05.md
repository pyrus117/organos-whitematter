# LFM3-Omni-2B Organos Phase 1 — Option A (`DualPathLeakyLimbic`) Results & Verdict

**Date:** 2026-12-05  
**Backbone:** Frozen `LiquidAI/LFM3-Omni-2B` (`bf16`, `2,048` d_model, `22` layers, tap `L10`, inject `L11/L14/L18`, `theme_dim=128`, BOS-pinned)  
**Architecture:** `DualPathLeakyLimbic` (`n_nodes=960`: `320` stateless `SiLU` fast + `640` continuous leaky slow `β ∈ [0.80, 0.9993]` + `rank=64` zero-init context-queried multiplicative readout gate `2·sigmoid(q_t)` + init-calibrated `slow_scale`)  
**Train Corpus:** `/mnt/organos/runs/lfm3_omni_p0/lfm3_mixed_train_2049_16k.npy` (`15,984` train + `16` balanced calib streams, 50% Philosophy + 50% FineWeb-Edu, native `uint32` LFM3 tokens, `0 / 2,000,000` (`0.00000%`) 64-gram overlap against combined Phil + FineWeb val).  
**Hardware:** Homelab LXC 110 — AMD Radeon RX 9060 XT (`15.92 GiB` VRAM, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`). **Total Colab CU spent: `0`.**

---

## 1. Verdict: **SEED 0 PASSES ALL 7 PHASE 1 HARD-STOP BARS ON BOTH PHILOSOPHY AND FINEWEB-EDU**

Option A (`A_dual_carried_s0`, `2,524,739` params, `0` skips, `F10 = 0.0`) cleared **every single locked Phase 1 bar** on both held-out validation sets at 25M tokens — **4.1× `L_persist` and 2.2× `C4_dense` on Philosophy carry**, **6.8× `L_persist` on `Δ_carry vs C2`**, **5.7× `L_persist` on doc-specific `swap`**, beating the parameter-matched nonlinear stateless control `C1_dual_stateless` on **both** domains, and improving unseen Bar 7 chat NLL by **`-0.12219` nats** (`1.00180 → 0.87961`).

Per our pre-registered gate discipline:
- **Seed 0 Gate:** **PASS (7/7 bars)**
- **Recommended Final Phase 1 Step Before Phase 2:** Run **Seed 1 confirmation** (`A_dual_carried_s1` + `C2_dual_reset_s1`, ~4.4h on RX 9060 XT, `0` CU) to confirm reproducibility across random seeds, then lock `DualPathLeakyLimbic` as the Phase 1 winner and advance to **Phase 2 (Multimodal Vision/Audio/Speech)**.

---

## 2. 25M-Token Option A Full Results (Seed 0, `1,526` steps, `25,001,984` mixed tokens)

All 3 arms ran with `batch_docs=8`, `micro_docs=2`, `warmup_steps=100`, `skipped_steps=0`, `max_vram = 8,625 MiB`, and `F10 handover max_diff = 0.00e+00`.

### 2.1 Philosophy Validation (`211` unique works, `4×512` segs; stock `CE_zero_s24 = 3.073763`, `CE_zero_s1 = 2.879524`)

| Arm | Params | `CE_self_s24` | `CE_reset_s24` | `gain_raw` (segs 2–4) | `eval_carry` (segs 2–4) [95% CI] | `seg1` gain | `swap` penalty [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A_dual_carried_s0`** | `2,524,739` | **`2.908966`** | `2.923353` | **`+0.16480`** `[+0.16088, +0.16856]` | **`+0.01439`** `[+0.01356, +0.01520]` | `+0.13474` | **`+0.00703`** `[+0.00645, +0.00766]` |
| **`C2_dual_reset_s0`** | `2,524,739` | `2.923267` | **`2.923074`** *(native)* | `+0.15050` *(native `+0.15069`)* | `-0.00019` `[-0.00035, -0.00003]` | `+0.13556` | `+0.00005` `[-0.00011, +0.00021]` |
| **`C1_dual_stateless_s0`** | `2,524,099` | `2.919062` | `2.919062` | `+0.15470` `[+0.15069, +0.15885]` | `+0.00000` | `+0.13888` | `+0.00000` |

**Per-segment carry (`CE_reset - CE_self`) on Philosophy (`A_dual_carried_s0`):**
- `Seg 1: +0.00008` → `Seg 2: +0.01310` → `Seg 3: +0.01513` → `Seg 4: +0.01492`

**Training trajectory (`eval_carry` / `swap` at 8.34M → 16.68M → 25.00M):**
- `A_dual_carried_s0`: `+0.00800 / +0.00316` → `+0.01179 / +0.00569` → **`+0.01439 / +0.00703`** (already cleared both Bar 2a and Bar 5 by **8.34M tokens** and kept climbing through 25M!)

### 2.2 FineWeb-Edu Validation (`147` held-out docs, `4×512` segs; stock `CE_zero_s24 = 2.940949`) & Bar 7 Chat (`smol-smoltalk`, unseen OOD)

| Arm | FW `CE_self_s24` | FW `gain_raw` (segs 2–4) | FW `eval_carry` [95% CI] | FW `seg1` | FW `swap` [95% CI] | Bar 7 Chat NLL (`zero = 1.00180`) |
|---|---:|---:|---:|---:|---:|---:|
| **`A_dual_carried_s0`** | **`2.813321`** | **`+0.12763`** `[+0.12385, +0.13134]` | **`+0.02006`** `[+0.01899, +0.02117]` | `+0.09821` | **`+0.00959`** `[+0.00871, +0.01051]` | **`0.87961` (`-0.12219`)** |
| **`C2_dual_reset_s0`** | `2.829695` *(native `2.829674`)* | `+0.11125` *(native `+0.11128`)* | `-0.00002` `[-0.00019, +0.00013]` | `+0.09884` | `+0.00013` `[-0.00001, +0.00027]` | `0.87759` (`-0.12421`) |
| **`C1_dual_stateless_s0`** | `2.829359` | `+0.11159` `[+0.10799, +0.11523]` | `+0.00000` | `+0.09871` | `+0.00000` | `0.87988` (`-0.12192`) |

**Per-segment carry (`CE_reset - CE_self`) on FineWeb-Edu (`A_dual_carried_s0`):**
- `Seg 1: -0.00010` → `Seg 2: +0.01875` → `Seg 3: +0.02213` → `Seg 4: +0.01931`

---

## 3. Phase 1 Hard-Stop Scorecard (Option A vs Pilot 1)

| Bar | Requirement | Pilot 1 `L_persist` | Pilot 1 `C4_dense` | **Option A `A_dual_carried` (Phil)** | **Option A `A_dual_carried` (FineWeb)** | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Bar 1 (Health)** | Active 3 β-thirds, `0` skips | `0` skips, `3` hyper | `0` skips | `0` skips; slow `w_out` norm `0.467` (strongest third!) | Same | **PASS** ✅ |
| **Bar 2a (`eval_carry`)** | `≥ +0.005` (95% CI > 0) | `+0.00353` ❌ | `+0.00656` ✅ | **`+0.01439`** `[+0.01356, +0.01520]` ✅ | **`+0.02006`** `[+0.01899, +0.02117]` ✅ | **PASS (2.9× / 4.0×)** ✅ |
| **Bar 2b (`Δ_carry vs C2`)** | `≥ +0.008` | `+0.00206` ❌ | `+0.00471` ❌ | **`+0.01411`** ✅ | **`+0.01635`** ✅ | **PASS (1.8× / 2.0×)** ✅ |
| **Bar 3 (`vs C1`)** | `≥ +0.010` | `-0.02367` ❌ | `-0.02102` ❌ | **`+0.01010`** ✅ | **`+0.01604`** ✅ | **PASS ON BOTH** ✅ |
| **Bar 4 (`\|seg1_C2 - seg1_A\|`)** | `≤ 0.003` | `0.00096` ✅ | `0.00178` ✅ | **`0.00081`** ✅ | **`0.00063`** ✅ | **PASS** ✅ |
| **Bar 5 (`swap` penalty)** | `≥ +0.003` (95% CI > 0) | `+0.00123` ❌ | `+0.00385` ✅ | **`+0.00703`** `[+0.00645, +0.00766]` ✅ | **`+0.00959`** `[+0.00871, +0.01051]` ✅ | **PASS (2.3× / 3.2×)** ✅ |
| **Bar 6 (Mechanism Ablations)** | Active mechanism | Laterals ~`0` | N/A | `no_slow +0.0210`, `no_fast +0.1460`, `no_query +0.1044` | `no_slow +0.0215`, `no_fast +0.1066`, `no_query +0.1298` | **PASS** ✅ |
| **Bar 7 (Chat)** | Step-0 `0.0`, Δ `≤ +0.05` | `-0.07405` ✅ | `-0.09194` ✅ | **`-0.12219`** ✅ | Same | **PASS** ✅ |

---

## 4. Mechanism Analysis (Why Option A Delivered a 2×–6× Jump)

1. **Context-Queried Retrieval Unlocked the Slow Leaky Bank:**
   - Zeroing the slow branch (`disable_slow=True`) costs **`+0.02103` nats on Philosophy** (`+0.00823` in seg 1 vs `+0.02103` in segs 2–4) and **`+0.02150` nats on FineWeb-Edu** (`+0.00149` in seg 1 vs `+0.02150` in segs 2–4 — virtually 100% cross-segment memory!).
   - Disabling the query gate (`disable_query=True`, forcing `gate_q = 1.0` across all 640 slow channels) degrades loss by **`+0.10443` (Phil) / `+0.12984` (FineWeb)** on `A_dual_carried` vs only `+0.0096` on `C2_dual_reset`. This proves `2·sigmoid(q_t)` learned selective token-dependent memory retrieval — suppressing irrelevant carried channels and opening only the slow themes relevant to the current token.
   - Readout weights (`w_out_slow` column norm) in the slowest β-third (`β ∈ [0.9956, 0.9994]`, half-life `158–1,066` tokens) grew to **`0.467`** in `A_dual_carried` vs `0.366` in `C2_dual_reset` (+28%), directly confirming the slowest timescales are heavily read out when cross-segment carry is available.
2. **Dual-Path Fast Residual Eliminated the `seg1` Penalty:**
   - `A_dual_carried` matched `C2_dual_reset` on `seg1` within `0.00081` (Phil) and `0.00063` (FineWeb), and matched `C1_dual_stateless` within `0.00050` on FineWeb `seg1` (`+0.09821` vs `+0.09871`).
3. **Mixed-Domain Training Eliminated Single-Domain LoRA Overfitting & Improved Unseen Chat:**
   - Unseen conversational chat NLL (`smol-smoltalk`, Bar 7) dropped from `1.00180` to **`0.87961` (`-0.12219` nats)** — stronger chat improvement than any Philosophy-only run (`-0.074` to `-0.092`).
   - Note: Since both Philosophy and FineWeb-Edu were in the 50/50 train mix (disjoint works/docs, `0.00000%` 64-gram overlap), Bar 7 chat is currently the untouched OOD domain. Adding a quick eval on an untouched long-doc OOD corpus (or Seed 1 confirmation of `A_dual_carried` + `C2_dual_reset`) is recommended before locking Phase 1 complete.
