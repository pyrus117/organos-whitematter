# Step 2 Result — Organos Mode B Threshold-Woken Specialist Micro-Nets (2026-11-23)

**Headline Verdict:**
- **`step2_modeb_hebbian_20m`:** **`MODEB_FAIL`** (`3.9851` vs Mode A `3.9582`, +0.0269 behind Mode A; +0.0224 behind flat `3.9627`).
- **`step2_modeb_hybrid_20m`:** **`MODEB_PARITY`** (`3.9853` vs Mode A `3.9860`, −0.0007; +0.0226 behind flat `3.9627`).

Both arms passed **every single mechanical health bar** cleanly (100% of 64 specialist micro-nets alive, ~5.0–5.2 active micro-nets per word with true variable sparsity, near-zero prototype cosine `0.002–0.008`, and much stronger Cortex reliance `+0.102` and `+0.185` nats).

---

## 1. Official Scoreboard vs. `PREREG_step2.md`

Commit run on LXC 110: `34725a9` (strictly pre-registered before sync/launch; 20M tokens, `seed=0`, 1M val tokens).

| Arm | Total Params | `val_loss` | vs Mode A | vs Flat (`3.9627`) | `Δno_theme` | `live%` | `fire_rate` | `active/tok` (min–max) | `proto_cos` | `lateral%` | `tok/s` | VRAM (MiB) | **Verdict** |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| Flat GPT (`step0_flat_muon`) | 13.76M | 3.9627 | — | — | — | — | — | — | — | — | 74.1k | 2,908 | Baseline |
| Mode A Hebbian (`step1b`) | 14.09M | **3.9582** | — | **−0.0045** | +0.0158 | 100% | 4.12% | 10.5 (`0–170`) | 0.0295 | 4.4% | 32.3k | 5,427 | `LIMBIC_PASS` |
| Mode A Hybrid (`step1b`) | 14.25M | 3.9860 | — | +0.0233 | +0.0700 | 100% | 3.45% | 8.8 (`0–53`) | 0.0009 | 1.5% | 11.2k | 9,741 | `LIMBIC_FAIL` |
| **`step2_modeb_hebbian_20m`** | 16.15M | 3.9851 | +0.0269 | +0.0224 | **+0.1024** | **100%** | **8.10%** | **5.2 (`0–42`)** | **0.0075** | **4.6%** | **30.2k** | **5,962** | **`MODEB_FAIL`** |
| **`step2_modeb_hybrid_20m`** | 16.18M | 3.9853 | −0.0007 | +0.0226 | **+0.1850** | **100%** | **7.75%** | **5.0 (`0–20`)** | **0.0016** | **1.9%** | **10.4k** | **6,019** | **`MODEB_PARITY`** |

---

## 2. Blind Predictions vs. Reality (`PREREG_step2.md`)

- **Hits:**
  - All mechanical targets landed dead-on: firing rates (`8.1%` and `7.8%`, predicted `5–11%`), prototype diversity (`0.0075` and `0.0016`, predicted `<0.10`), lateral share (`4.6%` and `1.9%`), stronger Cortex reliance (`+0.102` and `+0.185`, predicted `+0.03–0.40`), and `Hybrid`'s VRAM dropped from `9.7 GiB → 5.9 GiB` (predicted `5.5–6.5 GiB`).
- **Misses:**
  - Predicted Mode B would improve accuracy over Mode A (`3.935` Hebbian, `3.955` Hybrid). Instead, both Mode B arms converged to virtually the exact same loss (`3.9851` and `3.9853`) — matching Mode A Hybrid (`3.9860`) and trailing Mode A Hebbian (`3.9582`).

---

## 3. What Step 2 Teaches Us

1. **Sparse specialist micro-nets starve at 20M tokens:** At 8% firing, each 33k-param specialist micro-net only sees ~1.6M tokens (and trains via `AdamW 2e-3` rather than `Muon 8e-3`). The main brain leaned much harder on the micro-nets (`Δno_theme` jumped 6.5× in Hebbian and 2.6× in Hybrid), but at 20M tokens they hadn't seen enough data to beat simpler Mode A static vectors. Mode B remains a viable **scale-up** option (100M+ tokens), while **Mode A stays our lean champion at 20M scale**.
2. **BPE word-piece bottleneck confirmed again:** `inspect_themes.py` showed `Mode B Hebbian` themes still mostly clustering around single frequent words (`#7: of`, `#1: is`, `#25: in`, `#10: commas`). Meanwhile, on the `"In ancient Rome, ..."` probe, `Mode B Hybrid` clearly reacted to `"Rome"` 18 tokens earlier (boosting Theme `#42` from `0.794 → 0.869` and Theme `#29` from `0.326 → 0.497`).
3. **Next logical test — Step 3 (H-Net Dynamic Chunking, `arXiv:2507.07955`):** Replacing BPE tokens with learned whole-word/morpheme chunks before the limbic layer directly attacks the root cause of single-word/suffix theme latching across **Flat**, **Hebbian**, and **Hybrid**.
