# Step 1b Result — Organos Mode A (Fixed Sparsity, WTA Competition & Multi-Timescale) (2026-11-23)

**Headline Verdict:** **`step1b_hebbian_wta_20m` achieved our first registered `LIMBIC_PASS`** — beating the plain flat GPT baseline (`3.9582` vs `3.9627` nats) while hitting every sparsity, diversity, liveness, and causal-usage bar with **zero backpropagation into the theme graph**.

`step1b_hybrid_v2_20m` and `step1b_lif_v2_20m` passed all mechanical health bars (4% sparse firing, 100% live, near-zero prototype cosine, strong causal reliance) but ended `LIMBIC_FAIL` on validation loss (`3.9860` and `4.0061` vs `3.9627`).

---

## 1. Official Scoreboard vs. `PREREG_step1b.md`

Baseline (`step0_flat_muon_20m`): **3.9627 nats (1.4719 BPB)** · 74.1k tok/s · 2,908 MiB VRAM.
Commit run on LXC 110: `4df81ae` (strictly pre-registered before sync/launch).

| Arm | `val_loss` (Δ vs Flat) | `val_bpb` | `Δno_theme` (bar ≥ +0.005) | `live%` (≥ 75%) | `fire_rate` (1.5–15%) | `active/tok` (min–max) | `proto_cos` (≤ 0.25) | `lateral%` | `tok/s` | VRAM (MiB) | **Verdict** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| `step0_flat_muon_20m` | 3.9627 | 1.4719 | — | — | — | — | — | — | 74.1k | 2,908 | Baseline |
| **`step1b_hebbian_wta_20m`** | **3.9582 (−0.0045)** | **1.4703** | **+0.0158** | **100%** | **4.12%** | **10.5 (`0–170`)** | **0.0295** | **4.4%** | **32.3k** | **5,427** | **`LIMBIC_PASS` (Winner)** |
| `step1b_hybrid_v2_20m` | 3.9860 (+0.0233) | 1.4806 | +0.0700 | 100% | 3.45% | 8.8 (`0–53`) | 0.0009 | 1.5% | 11.2k | 9,741 | `LIMBIC_FAIL` |
| `step1b_lif_v2_20m` | 4.0061 (+0.0434) | 1.4881 | +0.0532 | 100% | 4.02% | 10.3 (`0–45`) | 0.0123 | 1.6% | 18.5k | 5,680 | `LIMBIC_FAIL` |

---

## 2. Blind Predictions vs. Reality (`PREREG_step1b.md`)

- **Hits:**
  - `step1b_hebbian_wta` landed dead-on inside every single predicted range: `val_loss` (`3.93–3.98` predicted → `3.9582`), `fire_rate` (`3–8%` → `4.12%`), `proto_cos` (`<0.10` → `0.0295`), `lateral_share` (`2–15%` → `4.38%`), and at least one `LIMBIC_PASS` (predicted 85%).
  - **Prompt probe prediction hit:** Adding `"In ancient Rome, "` 18 tokens earlier visibly changed active themes at the final token (`step1b_hybrid_v2` went from 14 → 15 active themes and swapped theme `#158` for `#128`; `step1b_hebbian_wta` shifted strengths on `#146` and `#96`).
- **Misses:**
  - Predicted `hybrid_v2` would win on loss (`3.94` guess); instead `hebbian_wta` beat both BPTT arms (`3.9582` vs `3.9860` / `4.0061`).
  - Predicted `Δno_theme` of `+0.10` to `+1.00`; with true 4% sparsity, actual ablation deltas were cleaner and smaller (`+0.016` to `+0.070`, still well above the `+0.005` bar).

---

## 3. Qualitative Findings From `inspect_themes.py`

- **All three mechanical fixes worked cleanly:** Thresholds adapted naturally past the old `5.0` cap (up to `8.27` in `hebbian_wta`), firing locked onto ~`3.5–4.1%` (0 themes on quiet words, up to 45–170 on dense words), and Hebbian clone collapse dropped from `0.996 → 0.0295`.
- **Sub-word fragment bottleneck visible in `step1b_hebbian_wta`:** Because the unsupervised Hebbian graph currently reads raw BPE sub-word tokens directly from the embedding table, many selective nodes latched onto common words (`#23`: `the`, `#51`: `of`) or word-piece suffixes (`#7`: `-ia` in `India`/`Asia`, `#1`: `-ical` in `neurological`/`Historical`, `#116`: `-ates` in `mandates`/`updates`). Meanwhile, `step1b_hybrid_v2` (with task gradients) already formed genuine semantic topic nodes like `#46` (*chronic disease / diabetes / long-term healthcare*).
- **Direct motivation for Step 2 & Step 3:** `step1b_hebbian_wta` advances under our pre-registered rule to test:
  - **Step 2 (Mode B):** Waking specialist micro-nets when thresholds fire (richer computation per active theme).
  - **Step 3 (H-Net Dynamic Chunking, `arXiv:2507.07955`):** Replacing BPE sub-word fragments with learned whole-word/morpheme chunks so local Hebbian themes operate over meaningful semantic units instead of `-ia`/`-ical`/`-ates`.
