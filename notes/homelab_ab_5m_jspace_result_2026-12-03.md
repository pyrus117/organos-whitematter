# Homelab 5M-Token A/B Result: Isotropic vs. `--jspace-init` (`Ouro-1.4B` + Organos)

**Date:** 2026-12-03  
**Hardware:** Homelab Proxmox LXC 110, AMD Radeon RX 9060 XT (16 GiB VRAM, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`) — **0 Colab CU spent**  
**Source JSON:** `notes/homelab_ab_5m_v3_scorecard_2026-12-03.json`  
**Raw artifacts on LXC 110:** `/mnt/organos/runs/homelab_ab_5m_v3/{arm_a_iso,arm_b_jspace,ab_scorecard.json}`

---

## 1. Decision Summary

1. **Pilot 1 default initialization: KEEP standard isotropic `theme_proj` (do NOT enable unweighted `--jspace-init` by default).**  
   On 211 held-out `philosophy_ethics` documents (1,000× paired document bootstrap), Arm A (`iso`) beat Arm B (`--jspace-init`) by **`+0.00322` nats on `seg2–4`** (`95% CI = [-0.00387, -0.00258]`, `iso` wins `73.9%` of docs) and **`+0.00588` nats on `seg1`** (`95% CI = [-0.00725, -0.00458]`).
2. **Pre-Colab fixes validated end-to-end (massive impact):**  
   The strictly contractive `diag(beta)` BPTT fix (`src/organos/limbic.py`, `src/organos/limbic_triton.py`) eliminated all `NaN`/`inf` grad skips (`0` skips in both 5M runs; final `grad_norm = 1.64 / 1.73` vs `7.62e7` in v1) and increased Arm A's 5M `seg2–4` validation gain vs frozen C0 by **+83.5%** (`+0.01715` → **`+0.03153` nats**).
3. **Key scientific warning for Pilot 1 (25M tokens):**  
   At 5M tokens on `philosophy_ethics`, nearly all of the `+0.0315` nats gain is static domain adaptation (`seg1 = +0.0273`, `seg2–4 = +0.0315`), while true cross-segment carry is still tiny (`Bar 2c eval_carry = +0.00019` on Arm A, `+0.00027` on Arm B with 95% CI `[+0.00001, +0.00053]`; matched `Bar 5 swap - self (seg2) = +0.00013` / `+0.00039`). OOD `fineweb_edu` `seg1 Δ` was `+0.00534` / `+0.00670` (slightly above the `<= +0.005` bar), indicating mild domain specialization without general-text replay.

---

## 2. Controlled Experimental Setup

Both arms shared identical frozen `ByteDance/Ouro-1.4B` (`bfloat16`), `seed=0`, stream order (`5.00M` tokens = `305` steps × `16,384` tok/step, `micro_docs=1 × accum=8`, `grad_ckpt=True`), optimizer (`Muon` + `BatchedMuon3D` + `AdamW`, `lr=3e-3`, `warmup=50`, WSD linear decay), `diag(beta)` BPTT, bit-identical initial Limbic weights (`theta` calibrated identically to `min=1.605 / mean=2.124 / max=3.596`), matched `theme_proj` Frobenius norm (`45.2548 = sqrt(2048)`), matched entry RMS (`0.0625 = 1/sqrt(256)`), and matched calibrated `port_scale` (`2.7960` vs `2.7973`).

- **Arm A (`arm_a_iso`):** Standard isotropic Gaussian `theme_proj (256 → 2048)`.
- **Arm B (`arm_b_jspace`):** `--jspace-init /mnt/organos/runs/phase1_jspace/ouro_J_tap0.npy` (top-256 right singular vectors of `Ouro-1.4B`'s `tap=0→3` Jacobian, capturing **`99.943%`** of Jacobian energy).

---

## 3. Complete Paired Scorecard (211 Held-Out Docs, 1,000× Doc Bootstrap)

| Metric | Arm A (`iso`) | Arm B (`--jspace-init`) | Paired Diff / Notes |
|---|---|---|---|
| **Frozen C0 `seg1` / `seg2–4`** | `2.44884` / `2.63251` | `2.44884` / `2.63251` | `max_diff = 0.00e+00` (exact) |
| **Step 150 (`2.46M` tok) `ΔC0 seg2–4`** | **`+0.02478`** `[+0.02330, +0.02638]` | `+0.02107` `[+0.01977, +0.02266]` | `iso` leads by `+0.00371` |
| **Final (`5.00M` tok) `ΔC0 seg2–4`** | **`+0.03153`** `[+0.02956, +0.03367]` | `+0.02832` `[+0.02657, +0.03038]` | `iso - jspace = -0.00322` `[-0.00387, -0.00258]` (`jspace` wins `26.1%`) |
| **Final (`5.00M` tok) `ΔC0 seg1`** | **`+0.02734`** | `+0.02146` | `iso - jspace = -0.00588` `[-0.00725, -0.00458]` (`jspace` wins `32.2%`) |
| **Per-seg `iso - jspace` `[S1, S2, S3, S4]`** | — | — | `[-0.00588, -0.00254, -0.00346, -0.00364]` |
| **Carry excess `(ΔC0 seg2–4) - (ΔC0 seg1)`** | `+0.00419` | **`+0.00686`** | Arm B is `+64%` more Seg 2–4 skewed |
| **Bar 2c `eval_carry (reset - L, seg2–4)`** | `+0.00019` `[-0.00002, +0.00043]` | **`+0.00027` `[+0.00001, +0.00053]`** | `jspace - iso = +0.00007` `[-0.00027, +0.00040]` (n.s.) |
| **Bar 5 matched `swap - self (seg2)`** | `+0.00013` `[-0.00031, +0.00056]` | **`+0.00039`** `[-0.00007, +0.00087]` | `jspace - iso = +0.00025` `[-0.00033, +0.00088]` (n.s.) |
| **Bar 5 `swap - L (seg2)`** | `-0.00005` `[-0.00052, +0.00039]` | **`+0.00057` `[+0.00011, +0.00104]`** | — |
| **`no_fast_lat` / `no_w_lat` cost (`seg2–4`)** | `+0.00005` / `+0.00005` | **`+0.00009` / `+0.00013`** | Arm B used ~2× more lateral recurrence |
| **OOD `fineweb_edu` `seg1 Δ` / `seg2–4`** | `+0.00534` / `-0.00978` | `+0.00670` / `-0.00866` | Both slightly > `+0.005` `seg1` bar |
| **Step-1 `grad_norm` / Final `grad_norm`** | `0.0143` / `1.642` | **`0.0683` (`4.78×`)** / `1.729` | Zero `nonfinite_grad_skips` in both arms |
| **Final `pass_gates` `[p1, p2, p3]`** | `[0.0434, 0.0197, 0.0160]` | `[0.0242, 0.0085, 0.0089]` | Arm B gates stayed ~2× smaller |
| **Final `inj_rms_ratio_mean`** | `0.0288` | `0.0160` | Arm B injection ~1.8× smaller |
| **Limbic health (`live / fire / clamp / pcos`)** | `1.000 / 0.0393 / 0.000 / 0.0174` | `1.000 / 0.0393 / 0.000 / 0.0173` | Both textbook healthy |
| **Rel weight disp `(in / out / proj / lat)`** | `1.06 / 0.19 / 0.43 / 0.76` | `1.07 / 0.20 / 0.47 / 0.79` | Matched dynamics |
| **F10a exact state handover / F10b bias** | `0.00e+00` / `+6.44e-06` | `0.00e+00` / `+1.95e-04` | Zero state-handover bug |
| **Throughput / Peak VRAM / Wall time** | `986 tok/s` / `7,347 MiB` / `84.5 min` | `985 tok/s` / `7,347 MiB` / `84.5 min` | Home Assistant `VM 102` stayed `running` |

---

## 4. Mechanism: Why `--jspace-init` Had `4.78×` Higher Step-1 Gradient Yet Lower Final CE

1. **Jacobian leverage prediction confirmed:** Initializing `theme_proj` onto the top-256 right singular vectors of `J_tap0` produced a **`4.78×` larger Step-1 gradient norm** (`0.0683` vs `0.0143`) at identical Frobenius norm and calibrated `port_scale`.
2. **Global scalar gate throttling explains the `-0.00322` CE loss:** Because `Ouro-1.4B`'s `tap=0→3` Jacobian spectrum is sharply concentrated (`eff_rank = 31.16`, `74.4%` of energy in the top 16 singular vectors), giving all 256 columns equal Euclidean norm made the top-16 columns ultra-high-leverage while `port_scale` normalized only by isotropic RMS (`2.797`). Under a single shared scalar `pass_gate` per pass, the high-curvature top-16 directions capped `pass_gates` at ~50% of Arm A's amplitude (`[0.024, 0.009, 0.009]` vs `[0.043, 0.020, 0.016]`, `inj = 0.016` vs `0.029`), throttling the other ~240 dimensions needed for broad `seg1` domain adaptation (`-0.00588` on `seg1`, narrowing to `-0.00322` on `seg2–4`).
3. **Carry vs. domain trade-off:** Interestingly, Arm B's smaller injection actually yielded **directionally stronger cross-segment carry & lateral usage** (`Bar 2c = +0.00027` with 95% CI `[+0.00001, +0.00053]` clearing zero; `Bar 5 swap-self = +0.00039` vs `+0.00013`; `no_w_lat = +0.00013` vs `+0.00005`), though the paired A/B difference on carry was within bootstrap noise at 5M tokens. If J-space port initialization is revisited later, it should weight columns inversely by $\sigma_i$ (whitened J-space init) or use per-dimension scaling so the top-16 singular modes cannot bottleneck the shared pass gate.
