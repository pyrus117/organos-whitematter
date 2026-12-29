# Pre-Registration: Organos Step 6C (Homeostatic Cosine H-Net Router + Step 6 #1 Looped Hybrid L0, 200M-BPE-Equiv Bytes)

**Date:** 2026-11-25
**Status:** Committed **strictly before launching** the Step 6C full training run on LXC 110.
**Design Basis:** Single-variable controlled follow-up to Step 6B Arm 1 (`1.3041` BPB, `2.73×` compression) after retiring chunk-level EMA (`EMA_HURT`, `1.3110` BPB).

---

## 1. Research Question

Step 6B Arm 1 (`step6b_hnet_loop_hybrid_l0_200m`) eliminated Step 3's byte-attention bypass (`Δno_theme = +0.2596` nats/B, 100× bar) and hit `1.3041` BPB (`−0.2829` vs. Step 3), but **breached the `[3.4×, 4.6×]` compression health bar** (`2.73×` final, dipping to `2.27–2.45×` around steps 3,800–6,500). Checkpoint diagnostics proved both Step 6B arms exploited an `F ≠ G` soft-boundary loophole (`mean p (b=1) = 0.788`, `f_frac = 0.36`, `g_prob = 0.29`, paying only `0.00074` nats/B in `0.03 * L_ratio` to buy ~`0.05` BPB of extra chunk-core compute), while batch-mean `ratio_loss` allowed outlier sequences to hit `l_max ≈ 1,400` and trigger recoverable `HIPCachingAllocator` OOM warnings.

**Step 6C** tests our **Homeostatic Cosine H-Net Router** (exact single-arm, zero-extra-parameter ablation against Step 6B Arm 1 at the matched `781.8M`-byte / `200M`-BPE-equiv budget):

1. **Does homeostatic `tau_cos` tracking + per-sequence `L_ratio` + causal `max_chunks` cap hold compression cleanly at `4.0×` across the entire 200M-byte run (especially through the step 3,500–6,500 collapse cliff) with zero OOM warnings and zero ceiling saturation?**
2. **What is the true, un-gamed 200M-equiv BPB, throughput, and chunk quality of conv-only H-Net 1A + Looped Hybrid L0 when locked strictly at `~4.0×` compression?**

---

## 2. Exact Architecture Diff vs. Step 6B Arm 1 (Commit `f0983b6`)

Every model weight, layer width, optimizer group, seed (`0`), and data stream is **bit-identical** to Step 6B Arm 1 (`16,557,638` non-embedding params — **0 extra learnable parameters**). The sole change is replacing the static cosine router in `DynamicChunkRouter` with three coordinated mechanisms:

1. **Homeostatic Shifted-Cosine Sigmoid Router (`hnet_router_homeo_lr = 0.05`, `beta = 4.0`, `ema_decay = 0.10`):**
   - `s = -cos(W_q x_t, W_k x_{t-1}) ∈ [-1, 1]`
   - `p_t = sigmoid(4.0 * (s - tau_cos))`, `b_t = (s >= tau_cos)` (keeps `p = 0.5` continuous at the decision boundary for `smooth_and_dechunk` STE).
   - Once per optimizer step (`post_step_update()`), updates `ema_b_rate ← lerp(ema_b_rate, f_raw, 0.10)` and `tau_cos ← clamp(tau_cos + clamp(0.05 * (ema_b_rate - 0.25), -0.05, 0.05), -0.85, 0.85)` (critically damped $\zeta \approx 0.71$ at slope $g \approx 1$). Feeds back on **hard** `f_frac`, closing the `p ≈ 0.79` loophole.
2. **Per-Sequence `ratio_loss` Anchor (`hnet_ratio_per_seq = true`, `hnet_ratio_weight = 0.03`):**
   - Computes `f_frac` and `g_prob` per sequence (`dim=1`) before averaging over the batch.
   - At `F_i = 1/N`, `∂L_ratio/∂G_i = 0` (**zero gradient interference at equilibrium**, matching DeepSeek-V3 auxiliary-loss-free balancing), while automatically pushing back on outlier sequences (`F_i >> 0.25`) and preventing `cos_sim → -1` ceiling saturation.
3. **Strictly Causal GeneZip-Style Safety Cap (`hnet_max_chunks = 1024`, `arXiv:2602.17739`):**
   - `boundary = boundary_raw & (boundary_raw.cumsum(dim=1) <= 1024)` (100% strictly causal; pre-cap `boundary_raw` still drives `ratio_loss` and `ema_b_rate` so the fuse cannot mask excess boundary pressure).

---

## 3. Hardware Smoke Verification (300 Steps on RX 9060 XT)

Verified before pre-registration on LXC 110 (`/mnt/organos/runs/smoke_step6c_homeo_300`, commit `f0983b6`):

| Metric | Step 6B Arm 1 (300-step smoke) | **Step 6C Homeo (300-step smoke)** |
|---|---:|---:|
| Non-Emb Params | 16,557,638 | **16,557,638** (exact match) |
| Peak VRAM | 7,982 MiB | **7,676 MiB** (−306 MiB) |
| Throughput | ~82k B/s | **79.6k B/s** (`0.824 s/step`) |
| Step 100→299 Comp | `~4.3×` | **`3.93× – 4.37×`** (`l_max = 505–539`, `pad = 3.1–7.6%`) |
| `tau_cos` Trajectory | N/A | `0.000 → +0.121 → +0.034` (damped, zero ringing) |
| `router_capped_share` | N/A | `6.25%` at step 0 → **`0.0%` from step 50 onward** |
| 300-Step `Δno_theme` | `+0.00330` nats/B | **`+0.00610` nats/B** |
| Non-Finite Skips | `0` | **`0`** |

- **Matched Training Budget:** `781,778,944` bytes (`11,929` steps × `batch 32` × `ctx 2048`, `micro = 16`, `eval_every = 1491`, full `8,110,262`-byte val, `seed = 0`). Estimated wall time: **~2.75 hours** (~1h faster than Step 6B Arm 1's 3.71h).

---

## 4. Registered Decision Rules

**Router & Training Health Bars (all required for `HOMEO_PASS`):**
1. **Compression Lock (all 8 eval checkpoints 1→8 AND final):** `compression_ratio ∈ [3.6, 4.4]` at final eval AND `∈ [3.4, 4.6]` across all 8/8 scheduled checkpoints (zero Step-6B-style mid-run collapse!).
2. **No Cosine Ceiling Saturation:** `|router_tau_cos| <= 0.65` at final eval (comfortably away from the `±0.85` clamp).
3. **Cap Guardrail Inactive in Steady State:** `router_capped_share <= 0.01` across checkpoints 2→8 and final.
4. **Memory & Stability:** `0` `HIPCachingAllocator` OOM warnings in `step6c_runner.log`, `peak_vram_mib <= 10,500 MiB`, `nonfinite_grad_skips == 0`.
5. **Limbic Health & No Bypass:** `live_node_share >= 0.80`, `fire_rate ∈ [0.03, 0.20]`, `theme_ablation_delta (Δno_theme) >= +0.0026` nats/B.

**Language Modeling Quality Tiers (at true ~4.0× compression, vs. Step 6B Arm 1 `1.3041` @ `2.73×` & corrected BPE references `1.2487` champ / `1.2728` flat):**
- **`HOMEO_DOMINANT`:** All health bars pass AND `val_bpb <= 1.3041` (matches or beats Step 6B Arm 1 *despite* using 32% fewer chunk-core steps!).
- **`HOMEO_CLEAN_WIN`:** All health bars pass AND `val_bpb <= 1.3250` (fixes compression + cuts wall time ~25% + cuts VRAM ~4 GiB for ≤ `+0.021` BPB cost over `2.73×`-cheated Arm 1).
- **`HOMEO_TRADEOFF`:** All health bars pass AND `1.3250 < val_bpb <= 1.3500` (proves `4.0×` conv-only byte blocks are capacity-bottlenecked vs. `2.73×`, motivating stronger non-bypass byte encoder/decoder before scaling H-Net).
- **`HOMEO_FAIL`:** Any health bar fails (compression breaks `[3.4, 4.6]`, `|tau_cos| > 0.65` saturation, OOM warning, or `val_bpb > 1.3500`).

---

## 5. Blind Predictions (Committed Strictly Before Launch)

- **Compression & Stability (`~85%` confidence of passing all 5 health bars):**
  - Final `compression_ratio`: **`3.95× – 4.08×`** (point guess **`4.01×`**), staying strictly inside `[3.7×, 4.4×]` across all 8 checkpoints.
  - `router_tau_cos`: rises smoothly during steps 3,000–6,000 as CE pressure ramps up, settling around **`+0.15` to `+0.40`** (point guess **`+0.26`** — well clear of the `0.85` clamp).
  - `peak_vram_mib`: **`~7,800 – 8,600 MiB`**, **0 OOM warnings**, wall time **`~2.65 – 2.85 hours`** (`~76–82k B/s`), `router_capped_share = 0.000` after step 50.
- **Validation BPB:**
  - Because Arm 1's Eval 3 natural experiment showed dropping `3.46× → 2.45×` bought roughly `~0.04–0.05` BPB mid-run, locking strictly to `4.0×` will trade some BPB for ~1.45× fewer chunk steps, partially offset by cleaner word-aligned chunks and zero pad noise (`pad_share ~ 8%` vs. `20–40%`).
  - Predicted final `val_bpb`: **`1.312 – 1.338` BPB** (point guess **`1.322` BPB** → **`HOMEO_CLEAN_WIN`**, with ~`20%` chance of `HOMEO_DOMINANT ≤ 1.3041` and ~`15%` chance of `HOMEO_TRADEOFF > 1.3250`).
  - Predicted `Δno_theme`: **`+0.15` to `+0.35` nats/B** (bypass stays completely dead).
