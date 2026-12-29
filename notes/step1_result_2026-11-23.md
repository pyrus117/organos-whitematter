# Step 1 Result — Organos Mode A Limbic Learning Rules (2026-11-23)

**Summary Verdict:** All three arms missed the registered `LIMBIC_WIN` / `LIMBIC_PASS` bars in `PREREG_step1.md` — **`hebbian_oja` and `lif_surrogate` hit `SATURATION_CONFOUND`** and **`hybrid` ended `LIMBIC_FAIL`** (missed the loss bar by 0.016 nats, though it was the only arm to stay sparse under 25%).

However, the post-run checkpoint diagnostics uncovered **three concrete, fixable mechanical root causes** — plus a huge positive finding: **the GPU Cortex actively depended on the limbic stream in all three arms** (`theme_ablation_delta = +0.88` to `+1.91` nats; zero bypass!).

---

## 1. Scoreboard vs. Step 0 Baseline (`step0_flat_muon_20m`)

Machine: Homelab `LXC 110`, AMD Radeon RX 9060 XT (`bf16`, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `Muon lr=8e-3`, `seed=0`, 20M training tokens, 1,048,576 validation tokens).

| Arm | Params | `val_loss` | `val_bpb` | Δ vs Flat | `Δno_theme` | `live%` | `fire_rate` | `active/tok` (min–max) | `lateral%` | `tok/s` | VRAM (MiB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| `step0_flat_muon_20m` | 13.76M | 3.9627 | 1.4719 | — | — | — | — | — | — | 74,077 | 2,908 | Baseline |
| `step1_hebbian_muon_20m` | 14.09M | **3.9462** | **1.4658** | **−0.0165** | +0.8813 | 100% | 98.4% | 251.8 (`0–256`) | 0.0% | 32,656 | 5,427 | `SATURATION_CONFOUND` |
| `step1_hybrid_muon_20m` | 14.25M | 3.9888 | 1.4816 | +0.0261 | +1.0936 | 100% | **21.3%** | 54.6 (`5–127`) | **1.6%** | 11,217 | 9,748 | `LIMBIC_FAIL` |
| `step1_lif_muon_20m` | 14.25M | 4.0076 | 1.4886 | +0.0449 | +1.9096 | 100% | 74.1% | 189.8 (`3–245`) | 0.6% | 18,357 | 5,688 | `SATURATION_CONFOUND` |

---

## 2. Blind Predictions vs. Reality (`PREREG_step1.md`)

- **Hit:** `hebbian_oja` was fastest (~32.7k tok/s) and fell right inside the predicted loss range (`3.93–3.99`, actual `3.9462`).
- **Missed:**
  - Predicted bypass risk (`Δno_theme ≈ 0.00–0.08`); reality was massive Cortex reliance (`+0.88` to `+1.91` nats).
  - Predicted `hybrid` and `lif_surrogate` would beat `flat` (`3.89–3.98`); both trailed slightly (`3.9888` and `4.0076`).
  - Predicted `hebbian_oja` would have the highest lateral spread (`3–15%`); it saturated to 98.4% firing and collapsed (`0.0%` lateral).

---

## 3. Root-Cause Diagnostics (Measured from Checkpoints)

| Arm | `theta` [min, mean, max] | Nodes pinned at `5.0` cap | Mean `w_in` row norm | Prototype pairwise cosine (`proto_cos`) | Max `w_lat` |
|---|---|---:|---:|---:|---:|
| `step1_hebbian_muon_20m` | `[5.00, 5.00, 5.00]` | **100.0%** | 1.00 | **0.996 (collapsed!)** | 0.0039 |
| `step1_lif_muon_20m` | `[0.75, 4.98, 5.00]` | **99.6%** | 2.49 | **0.025 (orthogonal)** | 0.7719 |
| `step1_hybrid_muon_20m` | `[0.69, 4.77, 5.00]` | **82.8%** | 2.24 | **0.005 (orthogonal)** | 0.7855 |

1. **Hardcoded `theta.clamp_(0.05, 5.0)` broke sparsity in all three arms:** Under Muon, `w_in` norms grew (`1.0 → 2.2–2.5`) and leaky potentials exceeded `5.0`. Homeostasis tried to raise `theta` to maintain 4% sparsity but slammed into the artificial `5.0` ceiling.
2. **Hebbian prototypes collapsed (`proto_cos = 0.996`) due to missing lateral inhibition:** Pure excitatory updates pulled all 256 prototypes toward the global mean embedding, making every node fire identically (98.7%). Yet `step1_hebbian` still beat flat (`3.9462` vs `3.9627`) because it never injected noisy 512-step BPTT gradients back into the Cortex's embedding table!
3. **Selective nodes in `step1_hybrid` already formed interpretable patterns — and exposed decay timescale:** On the 17% of `step1_hybrid` nodes that stayed below the `5.0` cap, `inspect_themes.py` already found coherent detectors (`#136`: URLs `http://www.`, `#70`: ALL-CAPS liturgical headers `OPENING PRAYER`, and top lateral chain `#15 → #235`: `APPLICATION (` → `CLASS EXERCISE (`). However, the prompt probe (`"In ancient Rome, ..."` vs no Rome) showed identical active themes 18 tokens later because fixed `β = 0.85` decays 95% over 18 tokens (`0.85^18 = 0.054`).

---

## 4. Concrete Fixes for Step 1b (To Pre-Register Before Launch)

1. **Fix threshold saturation:** Remove the `5.0` ceiling (multiplicative homeostasis `theta *= exp(homeo_lr * err)`, clamp `[0.05, 50.0]`) and keep `w_in` rows unit-normalized.
2. **Fix Hebbian collapse:** Subtract a running mean from `x` entering `hebbian_oja` and apply **competitive Winner-Take-All updates** (only the top-responding node(s) per token shift toward `x_t`) so the 256 prototypes partition semantic space instead of collapsing to the mean.
3. **Protect Cortex embeddings & add multi-timescale decay:** Detach `x` entering the limbic layer (or scale limbic LR down) so noisy 512-step recurrent gradients don't hurt `embed.weight`, and spread initial node decays across `β ∈ [0.60, 0.97]` (half-lives from ~1.5 tokens up to ~23 tokens so context words like `"Rome"` stay alive across whole sentences).
