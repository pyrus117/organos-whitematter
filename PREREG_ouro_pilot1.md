# Pre-Registration: Ouro-Organos Pilot 1 (Beyond-Window Associative Memory on Frozen `ByteDance/Ouro-1.4B`)

**Date:** 2026-11-27
**Design Audit:** `notes/ouro_organos_design_audit_opus_2026-11-26.md` (Claude Opus)
**Pre-Launch Review:** `notes/ouro_pilot1_colab_review_opus_2026-11-27.md` (Claude Opus — all MUST-FIX F1–F5, F8 & SHOULD-FIX F6, F7, F9–F12 applied)
**Code Commit:** *(locked in final git commit right before Colab launch — see `git log -1`)*
**Target Hardware:** Google Colab A100 (80GB: ~50–62 min/arm uncheckpointed, ~2.8–3.3h total; 40GB: ~70–90 min/arm checkpointed, ~3.8–4.5h total)
**Notebook:** `notebooks/ouro_organos_pilot1_colab.ipynb`

---

## 1. Completed Pre-Flight Gates (All Passed on RX 9060 XT)

| Gate | Setup | Measured Result | Verdict |
|---|---|---|---|
| **GPU Triton Parity** | 2D `(B, G)` kernel, `G=16×64`, `T=2048`, `fe=8`, `B=1` & `B=4` | `B=1` Carry: `loss_diff=0.00e+00`, `rel_grad=4.04e-06`; Reset-512: `9.54e-07`, `3.30e-06`. `B=4` verified before launch. `16×64` = `12.02 ms` vs `8×128` = `82.13 ms` (**6.8× faster**, confirming Opus's VGPR spill prediction). | **PASS** |
| **P0 (Gap & Scales)** | Frozen `Ouro-1.4B`, explicit Pass-3 fp32 CE, `4×512` vs `full 2048` | **`philosophy_ethics_val` (211 docs): `G = +0.39125` nats** (`CI [+0.3746, +0.4070]`, **9.8×** Opus's `≥ 0.04` gate); `fineweb_edu_val` (151 docs): `G = +0.22266` (`CI [+0.2110, +0.2341]`). `rms(h_0..3) = [0.6164, 0.8803, 0.9674, 0.9841]`; `h_0` top-8 centered variance = `8.73%` (`< 25%`, no `channel_norm`). | **PASS** |
| **P1 (3M Smoke)** | Arm `L`, `183` steps (`3.00M` tok), `philosophy_ethics` | **8/8 health bars clean:** `live=100%`, `fire=0.0390`, `clamp=0.0%`, `pcos=0.0175`, `lat=3.46%`, `slow=27.59%`, `inj=0.0277`, `0` skips, `gate=0` bit-exact C0, OOD `seg1 Δ = +0.00256`. At 183 steps, `M = theme_proj @ w_out` remained near random Marchenko–Pastur (`top-1 = 1.06%`, `eval_carry = +0.00032`). *(Note: P1's initial `swap − reset = -0.00029` over Segs 2–4 was confounded because `ev_swap` carried Segs 3–4 while `ev_reset` reset them; fixed to Seg-2 `swap − L` per Opus F1.)* | **PASS** |
| **P2 (5M Oracle Port)** | Dense `2048→1024→256` stateless adapter fed full-2048 `h_0` into 512-window Passes 1–3 (`305` steps) | **`R_O_raw = 25.7%` (`+0.10054` nats ≥ 25% gate)**, **`R_O_pure (seg−full) = 19.3%` (`+0.07549`, CI `[+0.0676, +0.0848]`, still climbing)**, `wrong_doc_swap` cost `+0.28775` vs seg (`+0.36324` vs full), **zero-shot OOD FineWeb-Edu `13.0%` recovery (`+0.02906`, beating frozen C0 `2.4313` vs `2.4394`)**. | **PASS** |

---

## 2. Experimental Hypothesis & Explicit Architectural Relaxation

**Core Hypothesis:** On frozen `ByteDance/Ouro-1.4B` (1.435B physical params, 24 layers × 4 native UT passes, 7.7T pretrain tokens, Apache-2.0), when long documents (`2,048` tokens) are fed to Ouro as four independent `512`-token segments, a continuously carried **Multi-Nucleus Mode A Limbic associative layer** (`16 × 64 = 1,024` nodes, log-space decays `β ∈ [0.71, 0.999]`, `fast_decay = 0.998`, slow + fast lateral spreading) carries document-specific semantic state across segment boundaries that beats **both** a matched-parameter stateless adapter (`C1`) and an identical segment-reset Limbic layer (`C2`).

**Explicit Relaxation of Non-Negotiable #3 (per Opus Audit):** Lateral spreading (`W_lat` and `fast_lat`) is block-diagonal across **`G = 16` independent 64-node nuclei** (`w_lat` shape `(16, 64, 64)`) to avoid VGPR register spills (`6.8×` faster than `8 × 128`). To preserve fast→slow associative recruitment within every nucleus, the full log-spaced half-life spectrum (`2 → 700` tokens) is repeated inside each of the 16 nuclei.

---

## 3. Pilot 1 Protocol (3 Matched Arms × 25,001,984 Tokens = 1,526 Steps)

All 3 arms use the **exact same** frozen `ByteDance/Ouro-1.4B` backbone (`bf16`), exact fp32 Limbic/port matmuls (`TF32 = False` per Opus F6), identical training stream order (`ouro_philosophy_ethics_train_2049.npy`, `16,000` single-doc streams from 0-overlap `philosophy_ethics.bin`, reserving the last 16 streams exclusively for init calibration), identical held-out evaluation (`philosophy_ethics_val_2049.npy`, 211 docs; OOD `fineweb_edu_val_2049.npy`, 151 docs), identical `seed = 0`, identical `16,384` tokens/optimizer step (`micro_docs × grad_accum = 8` docs of `4 × 512`), and identical pre-registered optimizer/LR (no per-arm tuning):

| Arm | Flag | Trainable Params | Description | What It Isolates |
|---|---|---:|---|---|
| **C0** | *(eval only)* | 0 | Frozen stock `Ouro-1.4B` (`4×512`, explicit Pass-3 fp32 CE) | Zero-shot baseline (`seg1=2.44892`, `seg2-4=2.63253`) |
| **`L`** | `--arm carried` | `2,950,147` | `16×64` Mode A Hybrid Limbic carried across all `2,048` tokens | Full Organos Limbic hypothesis |
| **`C2`** | `--arm segment_reset` | `2,950,147` | Exact twin of `L`, resetting `(u, s, trace, fast_lat)` every `512` tokens | **Primary carry control** (exact same recurrence in-window, zero cross-segment carry) |
| **`C1`** | `--arm stateless` | `2,883,587` | Exact same `w_in`, `w_out`, `theme_proj`, `theta`, homeostasis; `u_t = inp_t`, no recurrence/lateral | **Domain-shift & adapter-capacity control** |

### Locked Hyperparameters (All 3 Arms)
- **Tap & Port:** `tap = 0` (Pass 0 `no_grad` per `512`-token segment) → inject at start of Passes 1, 2, 3 via shared `theme_proj (256 → 2048)` kept at clean `std = 1/√256 = 0.0625` + non-trainable `port_scale = 1/init_proj_rms` buffer (Opus F4 / R3.1, giving identical relative Muon steps across all 3 arms!) + residual-relative bounded gates `delta_k = 0.5 · tanh(a_k) · s_k · port_scale · theme_proj(theme_ctx)` with `s_k = [0.6164, 0.8803, 0.9674]`, zero-init `a_k`. Pre-injection `h_k` recorded; explicit final-pass `lm_head(h_3)` fp32 CE only (`early_exit_gate` frozen).
- **Limbic:** `16 × 64 = 1,024` nodes, `Mode A`, `theme_dim = 256`, `target_rate = 0.04`, `limbic_decay_param = "log"`, `β_init ∈ [0.71, 0.999]`, `fast_decay = 0.998`, `fast_every = 8`, `fast_scale = 0.25`, `hebb_lr = 0.05`, `lateral_scale = 0.5`, `reset_scale = 0.5`, `homeo_lr = 0.20`, `center_mom = 0.99`, `channel_norm = False`.
- **Init Verification & Calibration:** `model.eval()` before `gate = 0` bit-exact C0 parity check (Opus F7), followed by 3-iter quantile `theta` + `port_scale` calibration on the 16 held-out calibration streams, clearing all pending accumulators afterwards.
- **Optimization:** `25,001,984` tokens (`1,526` exact steps @ `16,384` tok/step, Opus F8), Muon (2D: `w_in`, `w_out`, `theme_proj`) + BatchedMuon3D (3D: `w_lat`) + AdamW (1D: `decay_log`, `pass_gate_raw`), `lr = 3e-3`, `warmup = 50`, linear decay to `0.0`, `wd = 0.0`, `grad_clip = 1.0`, atomic `ckpt_resume.pt` every `100` steps (Opus F12).

---

## 4. Locked Pre-Registered Pass/Fail Bars (Opus Audit R3.2, 1,000× Doc Bootstrap, Seed 0)

1. **Bar 1 — Health (on `L`):** `live ≥ 95%`, `fire_rate ∈ [0.02, 0.08]`, `theta_clamp < 5%`, `proto_abs_cos ≤ 0.10`, `lateral_share ≥ 1%`, `slow_fire_share (β ≥ 0.995) ≥ 10%`, `0` non-finite skips, `inj_rms_ratio ∈ [0.01, 0.50]`.
2. **Bar 2 — Primary Carry (all 3 must hold):**
   - **(a)** `Δ_carry = mean_doc[CE_C2 − CE_L]` on Segments 2–4 is **`≥ +0.008` nats** (`2.0%` of `G = 0.39125`, `10.6%` of `Δ_O_pure(5M) = 0.07549`).
   - **(b)** The 95% paired doc-bootstrap CI (1,000×, seed 0) has lower bound **`> 0`**.
   - **(c)** **Within-model carry:** `CE_L(eval reset@512) − CE_L` on Segments 2–4 is **`≥ +0.005` nats**, 95% CI lower bound **`> 0`** (proves `L`'s gain depends on its carried state without training-seed noise).
   - *Descriptive only (no gate):* `Δ_carry / G`, `Δ_carry / 0.07549`, per-segment `Δ_carry` (Seg 2 → 3 → 4), and **DiD = `Δ_carry − (CE_C2 − CE_L)_seg1`**.
   - *Tiers:* `0.008–0.020 = PASS`; **`≥ 0.020` (`≈ 26%` of 5M Oracle) = STRONG**.
3. **Bar 3 — Beats Stateless Adapter:** `CE_C1 − CE_L ≥ +0.010` nats on Segments 2–4, 95% paired CI lower bound `> 0`.
4. **Bar 4 — Segment-1 Sanity (one-sided):** `CE_C2(seg1) − CE_L(seg1) ≤ +0.003` nats (report two-sided delta and 95% CI; `L` trains on cold Seg 1 only 25% of the time so `L` trailing `C2` slightly on Seg 1 is expected, whereas `L` winning Seg 1 would flag a confound).
5. **Bar 5 — Document-Specific State Content (Segment 2 ONLY, Opus F1 & F9):** Using donor `(i + ⌊N/2⌋) mod N`, **`CE_swap(seg2) − CE_L(seg2) ≥ +0.003` nats** with 95% paired CI lower bound **`> 0`** (both runs are equally warm after 512 tokens and differ only in carried content). Also verify F10 self-donor sanity (`max|CE_self − CE_L| < 1e-3`) and report `CE_swap(seg2) − CE_reset(seg2)` as the warm-state effect.
6. **Bar 6 — Mechanism Diagnostics (report, do not gate):** `disable_fast_lat` cost, `disable_w_lat` cost, `rel_weight_disp` (`||W − W_0|| / ||W_0||`), and per-segment `Δ_carry`.
7. **Bar 7 — No Damage:** `gate = 0` reproduces C0 bit-for-bit; OOD `fineweb_edu_val` Segment-1 degradation `CE_L_ood_seg1 − CE_C0_ood_seg1 ≤ +0.005` nats.
8. **Go / Seed-Rule / Kill Decision:**
   - **KILL frozen-port Mode A line:** `Δ_carry < +0.005` nats OR Bar 2(b) CI includes 0 OR Bar 5 `CE_swap(seg2) − CE_L(seg2) ≤ 0`.
   - **SEED RULE (`NEED_SEED_1`):** If `0.005 ≤ Δ_carry < 0.012` (and not killed), re-run `L` and `C2` with `seed = 1` before 200M GO; GO requires two-seed mean `≥ +0.008` and both seeds `> 0`.
   - **GO to 200M A100 Scale-Up** (8×512 = 4,096-tok streams + `C4` dense leaky integrator control + 2nd seed): Bars 1, 2(a/b/c), 3, 4, 5, 7 all pass (plus Seed Rule if triggered).

---

## 5. Honest Blind Predictions (Locked Before Launch)
- **C0 (`211` docs, measured):** `seg1 = 2.44892`, `seg2-4 = 2.63253`.
- **C1 (`stateless`, 25M):** `seg2-4 ≈ 2.570–2.595`.
- **C2 (`segment_reset`, 25M):** `seg2-4 ≈ 2.565–2.592`.
- **L (`carried`, 25M):**
  - Opus's blind prior: median `Δ_carry ≈ +0.006`, 80% interval `[+0.001, +0.020]` (a miss slightly more likely than a pass).
  - Our blind prior: `Δ_carry ∈ [+0.004, +0.018]`, point guess **`+0.009`** nats (boosted slightly by the 2.75× faster `theme_proj` relative Muon step from `port_scale`).
