# LFM3-Omni-2B Organos Phase 1 (Text Limbic Pilot 1) — Results & Verdict

**Date:** 2026-12-04  
**Backbone:** Frozen `LiquidAI/LFM3-Omni-2B` (`bf16`, `2,048` d_model, `22` layers, tap `L10`, inject `L11/L14/L18`, `theme_dim=128`, BOS-pinned)  
**Hardware:** Homelab LXC 110 — AMD Radeon RX 9060 XT (`15.92 GiB` VRAM, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`). **Total Colab CU spent: `0`.**  
**Train Corpus:** `/mnt/organos/runs/lfm3_omni_p0/lfm3_phil_train_2049_16k.npy` (`15,984` train / `16` calib single-work Philosophy streams, native `uint32` LFM3 tokens, `0.00000%` 64-gram overlap with val).  
**Eval Corpora:** Philosophy val (`211` unique works, `4×512` segs), OOD FineWeb-Edu val (`147` docs, `4×512` segs), Bar 7 Chat (`50` clean no-think turns from `smol-smoltalk`, `10,518` assistant tokens; stock NLL `1.00180`).

---

## 1. Verdict: **DIAGNOSTIC PIVOT (Do Not Proceed to Phase 2 Yet)**

- **`L_persist` (sparse spiking persistent Limbic) did NOT clear the Phase 1 GO bars** on in-domain Philosophy (`eval_carry = +0.00353 < +0.005`, `Δ_carry vs C2 = +0.00206 < +0.008`, `swap = +0.00123 < +0.003`, `vs C1 = -0.02367`).
- **Parameter-matched `C4_dense` (`DenseLeakyLimbic`, no spiking threshold, no `(1-β)` lateral attenuation) decisively beat `L_persist` on every carry metric at 25M tokens:**
  - Cleared **Bar 2a (`eval_carry = +0.00656 ≥ +0.005`)** and **Bar 5 (`swap = +0.00385 ≥ +0.003`)** on Philosophy.
  - Reached **`+0.00932` OOD FineWeb `eval_carry`** (`swap = +0.00195`) and **best Bar 7 chat preservation (`-0.09194` nats)**.
- **In-domain vs OOD reversal against `C1_stateless`:** `C1_stateless` won in-domain Philosophy (`+0.16617` vs `+0.14514` / `+0.14250`) by acting as a token-wise domain-style LoRA (`seg1 = +0.15352`), **but ranked dead last OOD on FineWeb-Edu (`+0.05583`)**, losing to `L_persist` by **`-0.01149`** and to `C4_dense` by **`-0.00946`**.
- **Per pre-registered gate discipline:** Skip Seed 1 on `L_persist` as-is and hold Phase 2 until we resolve the two clear architectural findings below.

---

## 2. Pre-Checks & 5M-Token Architecture Shootout

### Pre-Checks (All Passed)
- **HF `Lfm3Model` `bf16` parity (`B=4, T=513`):** `CE_ours = 2.563047` vs `CE_hf = 2.562525` (`|diff| = 5.22e-4 < 1e-3`).
- **GPU Triton vs PyTorch parity (5 configs: Hybrid `persist=False/True`, `reset=0/64`; DenseLeaky `reset=0/64`):** `loss_diff = 0.00e+00`, `rel_grad ≤ 5.85e-7`.
- **Train/val leakage check:** `0 / 2,202,000` 64-gram matches (`0.00000%`), `0` dirty train streams.

### 5M-Token Shootout (Seed 0, `306` steps, `5.01M` tokens)

| Arm | Params | Phil `eval_carry` (segs 2–4) | Phil `swap` | OOD FineWeb `eval_carry` | Bar 7 Chat Δ |
|---|---:|---:|---:|---:|---:|
| **`L_persist`** (`reset_scale=0`, `(1-β)*lat`, read-only spread) | `2,556,931` | **`+0.00328`** `[+0.00286, +0.00378]` | **`+0.00069`** `[+0.00047, +0.00093]` | **`+0.00244`** | `-0.08681` |
| `L_base` (legacy soft-reset) | `2,556,931` | `+0.00026` `[+0.00009, +0.00041]` | `+0.00013` | `+0.00163` | — |
| `C4_dense` (`DenseLeakyLimbic`) | `2,491,395` | `+0.00094` `[+0.00023, +0.00167]` | `+0.00059` `[-0.00008, +0.00128]` | `-0.00085` | — |

The F1/F2 persistence fix raised 5M-token carry by **12.6×** over `L_base`. However, at 5M tokens `C4_dense` was still warming up — by 16.7M–25M tokens it overtook `L_persist` sharply.

---

## 3. 25M-Token Pilot 1 Full Results (Seed 0, `1,526` steps, `25,001,984` tokens)

All 4 arms ran with `batch_docs=8`, `micro_docs=2`, `warmup_steps=100`, `skipped_steps=0`, `max_vram ≤ 8,625 MiB`, and `F10 handover max_diff = 0.00e+00`.

### 3.1 Philosophy Validation (`211` unique works, `4×512` segs; stock `CE_zero_s24 = 3.073763`, `CE_zero_s1 = 2.879524`)

| Arm | Params | `CE_self_s24` | `CE_reset_s24` | `gain_raw` (segs 2–4) | `eval_carry` (segs 2–4) [95% CI] | `seg1` gain | `swap` penalty [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`L_persist_s0`** | `2,556,931` | `2.931266` | `2.934796` | `+0.14250` `[+0.13898, +0.14606]` | `+0.00353` `[+0.00296, +0.00411]` | `+0.12587` | `+0.00123` `[+0.00093, +0.00156]` |
| **`C2_reset_s0`** | `2,556,931` | `2.936249` | **`2.933330`** *(native)* | `+0.13751` *(native `+0.14043`)* | `-0.00292` `[-0.00343, -0.00243]` | `+0.12683` | `-0.00122` `[-0.00166, -0.00079]` |
| **`C1_stateless_s0`** | `2,490,371` | **`2.907598`** | `2.907598` | **`+0.16617`** `[+0.16056, +0.17196]` | `+0.00000` | **`+0.15352`** | `+0.00000` |
| **`C4_dense_s0`** | `2,491,395` | `2.928620` | `2.935177` | `+0.14514` `[+0.14166, +0.14878]` | **`+0.00656`** `[+0.00594, +0.00718]` | `+0.12506` | **`+0.00385`** `[+0.00341, +0.00434]` |

**Per-segment carry (`CE_reset - CE_self`) on Philosophy:**
- `L_persist_s0`: `Seg2 +0.00254` → `Seg3 +0.00392` → `Seg4 +0.00413`
- `C4_dense_s0`: `Seg2 +0.00571` → `Seg3 +0.00683` → `Seg4 +0.00713`

**Training trajectory (`eval_carry` / `swap` at 8.34M → 16.68M → 25.00M):**
- `L_persist_s0`: `+0.00188 / +0.00076` → `+0.00278 / +0.00098` → `+0.00353 / +0.00123`
- `C4_dense_s0`: `+0.00125 / +0.00105` → `+0.00530 / +0.00310` → `+0.00656 / +0.00385`

### 3.2 OOD FineWeb-Edu Validation (`147` docs, `4×512` segs; stock `CE_zero_s24 = 2.940949`) & Bar 7 Chat

| Arm | OOD `gain_raw` (segs 2–4) | OOD `eval_carry` [95% CI] | OOD `seg1` | OOD `swap` [95% CI] | Bar 7 Chat NLL (`zero = 1.00180`) |
|---|---:|---:|---:|---:|---:|
| **`L_persist_s0`** | **`+0.06732`** `[+0.06405, +0.07068]` | `+0.00595` `[+0.00499, +0.00683]` | `+0.05613` | `+0.00042` `[+0.00003, +0.00078]` | `0.92775` (`-0.07405`) |
| **`C2_reset_s0`** | `+0.06126` *(native `+0.06550`)* | `-0.00424` `[-0.00504, -0.00347]` | `+0.05992` | `-0.00149` `[-0.00194, -0.00106]` | `0.92955` (`-0.07225`) |
| **`C1_stateless_s0`** | `+0.05583` `[+0.05222, +0.05940]` | `+0.00000` | `+0.05166` | `+0.00000` | `0.91774` (`-0.08406`) |
| **`C4_dense_s0`** | `+0.06529` `[+0.06135, +0.06915]` | **`+0.00932`** `[+0.00820, +0.01027]` | `+0.04694` | **`+0.00195`** `[+0.00131, +0.00260]` | **`0.90986` (`-0.09194`)** |

---

## 4. Phase 1 Hard-Stop Scorecard

| Bar | Requirement | `L_persist_s0` | `C4_dense_s0` | Verdict |
|---|---|---|---|---|
| **Bar 1 (Health)** | Clean 3-third firing, low dead/hyper, `0` skips | `0` dead, `3` hyper, `0` skips (`fast 0.047 / mid 0.052 / slow 0.080`) | Dense (`fire=1.0`), `0` skips | **PASS** |
| **Bar 2a (`eval_carry`)** | Phil `eval_carry_s24 ≥ +0.005` (95% CI > 0) | `+0.00353` `[+0.00296, +0.00411]` (**FAIL**) | **`+0.00656`** `[+0.00594, +0.00718]` (**PASS**) | `L` FAIL / `C4` **PASS** |
| **Bar 2b (`Δ_carry`)** | `CE_native(C2) - CE(arm) ≥ +0.008` on Phil segs 2–4 | `+0.00206` (**FAIL**) | `+0.00471` (**FAIL**) | **FAIL** (both) |
| **Bar 3 (`vs C1`)** | `CE(C1) - CE(arm) ≥ +0.010` on Phil segs 2–4 | `-0.02367` Phil / **`+0.01149` OOD** | `-0.02102` Phil / `+0.00946` OOD | **FAIL** in-domain (**PASS** OOD) |
| **Bar 4 (`seg1`)** | `\|seg1_C2 - seg1_L\| ≤ 0.003` | `0.00096` (**PASS**) | `0.00178` (**PASS**) | **PASS** |
| **Bar 5 (`swap`)** | Phil `swap_penalty_s24 ≥ +0.003` (95% CI > 0) | `+0.00123` `[+0.00093, +0.00156]` (**FAIL**) | **`+0.00385`** `[+0.00341, +0.00434]` (**PASS**) | `L` FAIL / `C4` **PASS** |
| **Bar 6 (Ablations)** | `no_fast_lat` & `no_w_lat` lateral contribution | `-0.000019` / `+0.000031` (~`0`, dead) | N/A (no laterals) | **Dead laterals on `L`** |
| **Bar 7 (Chat)** | Step-0 `0.0` diff & trained delta `≤ +0.05` nats | `0.0` diff, `-0.07405` nats (**PASS**) | `0.0` diff, **`-0.09194`** nats (**PASS**) | **PASS** (all arms) |

---

## 5. Root-Cause Diagnosis

1. **Spiking threshold + homeostatic `θ` drift caps slow-state capacity in `L_persist`:**
   - Slow nodes (`β ∈ [0.9928, 0.9991]`) had `θ` climb to `43.18` while squeezing continuous document memory through a `4%` binary spike gate.
   - Removing the spike gate (`C4_dense`) immediately **doubled Philosophy carry** (`+0.00353 → +0.00656`), **tripled swap specificity** (`+0.00123 → +0.00385`), and **pushed OOD carry to `+0.00932`**, with identical parameter count and faster throughput.
2. **Laterals in `L_persist` were effectively inert (`~3e-5` nats):**
   - Multiplying recurrent `lat` by `(1 - β)` attenuated lateral drive by `~100×` on slow nodes (`β ≥ 0.99`), leaving `W_lat` and `fast_lat` unused.
3. **Single-domain Philosophy training inflated `C1_stateless` via domain-style overfitting:**
   - Because all `15,984` training docs are Philosophy, a stateless token-wise MLP (`C1`) memorizes Philosophy vocabulary/syntax (`seg1 = +0.15352`), beating temporally smoothed sidecars in-domain by `+0.021–+0.024` nats — while **losing by `-0.0095` to `-0.0115` nats OOD on FineWeb-Edu**.
   - Conversely, forcing 100% of nodes in `L_persist` and `C4_dense` through temporal decay (`β ≥ 0.37`) handicaps their `seg1` local adaptation (`+0.125` vs `+0.154`).

---

## 6. Recommended Diagnostic Pivot Options (Before Phase 2)

1. **Option A — Adopt Continuous Leaky State (`C4_dense`) + Dual-Path (Stateless Fast + Slow Leaky) + Multi-Domain Mix:**
   - Replace the binary spike bottleneck with a continuous gated leaky bank (or soft-sparse `SiLU`/`GELU` + top-k/L1 if sparsity is still desired), add a small stateless fast residual alongside the slow carry bank (so it matches `C1` on `seg1` while keeping `C4`'s `+0.0066–+0.0093` carry), and train on a mixed corpus (Philosophy + FineWeb-Edu) so `C1` cannot win via single-domain style memorization.
2. **Option B — Fix Sparse Spiking `L_persist` Directly (Only If Biological Spiking Is a Hard Requirement):**
   - Give `L_persist` an analog readout (`u - θ` or graded spikes instead of 1-bit `s ∈ {0, 1}`), decouple lateral drive from `(1 - β)` (so `W_lat` / `fast_lat` actually fire), and test against `C4_dense` in a 10M–25M shootout.
3. **Option C — Test Longer Context / Stronger Carry Horizon (`8×512 = 4096` or `16×512`):**
   - On `4×512` (`2,048` tokens), `C4_dense` carry was still climbing monotonically at Segment 4 (`+0.00571 → +0.00683 → +0.00713`). Testing `C4_dense` (or Option A) on `8×512` (`4,096` tokens) or beyond-window carry will show where the sidecar's advantage over a reset backbone peaks.
