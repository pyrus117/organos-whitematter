# Step 5a Result — Unchaining Mode B (BatchedMuon3D @ 0.25×, Causal L2 Centering, & Triton Limbic) — 2026-11-24

**Headline Verdicts (Strict `PREREG_step5.md` §3 & §5 Scoring vs. `step4_flat_200m = 3.4103` nats / `1.2668` BPB):**
- **`step5a_modeb_hybrid_muon_l0_200m` (#1 Winner):** **`3.3884` nats (`1.2586` BPB, −0.0219 vs. flat)** → **`SCALE_WIN`** + **`MUON_BOTTLENECK_CONFIRMED`** (all 4 health bars cleared cleanly, `0` non-finite grad skips, `56.2k tok/s` / `1.02h` wall time — **5.4× faster** than Step 4 Mode B Hybrid's `5.52h`!). Beat Step 4 AdamW Mode B Hybrid (`3.4097`) by `−0.0213`, beat our previous overall #1 (`step4_modea_hebbian_200m = 3.4025`) by `−0.0141`, and swung **`−0.0357` nats** vs. unpatched Step 5 `l0` (`3.4241`).
- **`step5a_modeb_hybrid_muon_l2_200m` (#2):** **`3.3965` nats (`1.2616` BPB, −0.0138 vs. flat)** → **`SCALE_PASS`** (all 4 health bars cleared cleanly, missed `SCALE_WIN <= 3.3953` by `0.0012` nats; `50.5k tok/s` / `1.14h`). **`MIDCORTEX_CONFIRMED` NOT MET** (`l2` trailed `l0` by `+0.0081` nats).
- **`step5a_modeb_hebbian_muon_l2_200m`:** **`3.4097` nats (`1.2665` BPB, −0.0006 vs. flat)** → **`SCALE_FAIL`** (missed Health Bar #4 `Δno_theme >= +0.010` by `0.0004` at `+0.0096`, `51.7k tok/s` / `1.11h`). Confirms Claude's audit finding that unsupervised Hebbian WTA suffers a double moving-target mismatch when backprop micro-nets reshape Layer 2 underneath it.

All 3 Step 5a arms (commit `8734526`) passed the live RX 9060 XT fp32 Triton parity gate (`loss_diff ≤ 9.5e-7`, `max_rel_grad_err ≤ 1.8e-5`) and completed 12,207 steps (200.0M tokens each, ~3.3h total) with **zero NaNs and zero non-finite gradient skips**.

---

## 1. Official 200M Scoreboard (Step 4 vs. Unpatched Step 5 vs. Patched Step 5a)

| Arm | Non-Emb Params | `val_loss` | `val_bpb` | Δ vs. Flat | `Δno_theme` | `live%` | `ema` rate range | `proto_cos` (`abs`) | `w_lat_max` | `tok/s` | Wall | **Verdict** |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---|
| `step4_flat_200m` | 13.76M | 3.4103 | 1.2668 | — | — | — | — | — | — | 74.0k | 0.78h | Baseline |
| `step4_modea_hebbian_200m` | 14.09M | 3.4025 | 1.2639 | −0.0078 | +0.0081 | 100% | 3.8% | +0.020 | 0.021 | 31.7k | 1.85h | Old #1 |
| `step4_modeb_hybrid_200m` *(AdamW)* | 16.18M | 3.4097 | 1.2665 | −0.0006 | +0.3876 | 100% | 7.3% | +0.009 | 2.897 | 10.5k | 5.52h | `SCALE_PASS` |
| `step5_modeb_hybrid_muon_l0_200m` *(unpatched `1.0×`)* | 16.18M | 3.4241 | 1.2719 | +0.0138 | +0.2067 | 100% | 4.8% | — | 2.988 | 57.1k | 1.01h | `SCALE_FAIL` |
| **`step5a_modeb_hybrid_muon_l0_200m`** | 16.18M | **3.3884** | **1.2586** | **−0.0219** | **+1.2092** | **100%** | **7.1–9.0%** | **−0.0053** (`0.0744`) | **4.191** | **56.2k** | **1.02h** | **`SCALE_WIN`** + **`MUON_BOTTLENECK_CONFIRMED`** |
| **`step5a_modeb_hybrid_muon_l2_200m`** | 16.09M | **3.3965** | **1.2616** | **−0.0138** | +0.1472 | **100%** | **6.9–9.9%** | **+0.0089** (`0.0786`) | **2.162** | **50.5k** | **1.14h** | **`SCALE_PASS`** |
| `step5a_modeb_hebbian_muon_l2_200m` | 16.06M | 3.4097 | 1.2665 | −0.0006 | +0.0096 | 100% | 7.2–10.4% | +0.1327 (`0.1927`) | 0.310 | 51.7k | 1.11h | `SCALE_FAIL`† |

---

## 2. Full Validation Scaling Curves (25M → 200M Tokens)

| Tokens | Plain GPT (`flat`) | Step 5a `hybrid_l0` (Δ vs Flat) | Step 5a `hybrid_l2` (Δ vs Flat) | Step 5a `hebbian_l2` (Δ vs Flat) |
|---:|---:|---:|---:|---:|
| **25.0M** | 4.0586 | **4.0467 (−0.0119)** | 4.0549 (−0.0037) | 4.0592 (+0.0006) |
| **50.0M** | 3.8945 | **3.8768 (−0.0178)** | 3.8863 (−0.0082) | 3.8880 (−0.0065) |
| **75.0M** | 3.8000 | **3.7820 (−0.0180)** | 3.7861 (−0.0138) | 3.7974 (−0.0026) |
| **100.0M** | 3.7082 | **3.6910 (−0.0172)** | 3.6971 (−0.0112) | 3.7059 (−0.0023) |
| **125.0M** | 3.6150 | **3.5951 (−0.0200)** | 3.6061 (−0.0089) | 3.6139 (−0.0011) |
| **150.0M** | 3.5241 | **3.5029 (−0.0213)** | 3.5119 (−0.0122) | 3.5235 (−0.0006) |
| **175.0M** | 3.4490 | **3.4289 (−0.0201)** | 3.4391 (−0.0099) | 3.4503 (+0.0013) |
| **200.0M** | 3.4103 | **3.3884 (−0.0219)** | **3.3965 (−0.0138)** | 3.4097 (−0.0006) |

---

## 3. Honest Audit of Pre-Registered Predictions (`PREREG_step5.md` §5)

All three Step 5a arms landed cleanly inside the blind pre-registered intervals committed in `8734526`:
- `step5a_modeb_hybrid_muon_l0_200m`: predicted `3.382–3.402` (guess `3.392`) → actual **`3.3884`** (beat guess by `0.0036`).
- `step5a_modeb_hybrid_muon_l2_200m`: predicted `3.372–3.398` (guess `3.385`) → actual **`3.3965`** (inside interval, missed `l0` by `+0.0081`).
- `step5a_modeb_hebbian_muon_l2_200m`: predicted `3.388–3.412` (guess `3.398`) → actual **`3.4097`** (inside interval).

---

## 4. Deep Diagnosis — What Step 5a Proved & What Still Needs Separating

1. **Why the Pre-Launch Audit Paid Off by `−0.0357` Nats:**
   - Scaling `BatchedMuon3D` by `√(fire_rate) ≈ 0.25×` (`2e-3`), calming `theme_gate` AdamW LR (`0.25×`), adding causal running-mean centering (`limbic_center = 0.99`), fixing the `fast_every = 8` chunk overwrite bug, and pairing Cortex initialization turned a `SCALE_FAIL` (`3.4241`) into a widening **`−0.0219` `SCALE_WIN` (`3.3884`)**.
   - At Layer 2 specifically, causal centering rescued the Hybrid router from severe mid-Cortex Muon anisotropy (`norm = 0.675`, which starved `32/64` nodes down to `fire_rate = 0.0188`), restoring `100%` live balance (`ema = 6.9–9.9%`, `theta = [0.88, 2.63, 4.47]`).
2. **Why Layer 0 (`3.3884`) Beat Layer 2 (`3.3965`) — Yet Layer 2 Themes Looked More Conceptual:**
   - Layer 0 conditions **all 6 Cortex blocks** (`0–5`), allowing early attention in blocks 0–1 to use live themes (`Δno_theme = +1.209` vs. `+0.147` at Layer 2), and routes over stationary embeddings.
   - Layer 2 gave up conditioning on blocks 0–1 (only 4 blocks left), yet learned visibly richer semantic lateral chains (e.g., `Theme #57 "cardiovascular disease" → Theme #55 "medication side effects, vitamin B12 deficiency, chronic alcoholism"` at `+1.686`, and on `"In ancient Rome, ..."` it woke a new theme `#47` and halved `' slave'` probability `26.1% → 13.0%`).
   - **Step 6 implication:** In an Inkling-2-Mini-style Split-Cortex Looped Core (`2 Prelude → 2 Looped Core × 3 → 2 Coda`), a Layer-2 limbic layer conditions **8 effective layers** instead of 4, which could combine Layer 2's conceptual representations with deep conditioning.
3. **Attribution Control Result (`step5a_ctrl_randhash_muon_l0_200m`, `PREREG_step5.md` §6, commit `7f0ee13`):**
   - **Control result:** **`3.3934` nats** (`1.2605` BPB, `−0.0169` vs. flat `3.4103`, `58.3k tok/s`, `59.4m`, `fire_rate = 0.0808`, `lateral_share = 0.0`, `Δno_theme = +1.0004`, `0` skips).
   - **Registered Verdict: `MIXED_ATTRIBUTION` (`ctrl − hybrid_l0 = +0.0050` nats at 200M).**
   - **Full checkpoint-by-checkpoint gap (`hybrid_l0` vs. frozen random-hash control):** `hybrid_l0` beat the frozen random router at **all 8/8 checkpoints** (`25M: −0.0070`, `50M: −0.0095`, `75M: −0.0087`, `100M: −0.0129`, `125M: −0.0079`, `150M: −0.0067`, `175M: −0.0047`, `200M: −0.0050`).
   - **Exact decomposition of `l0`'s `−0.0219` lead over Plain GPT:** `−0.0169` (~77%) comes from sparse Layer-0 micro-net FFN capacity (memorizing token-level transforms via `BatchedMuon3D @ 0.25×`), while **`−0.0050` (~23%)** comes specifically from Organos's learned leaky multi-timescale + lateral theme routing. Also note that the dumb random router still produced `Δno_theme = +1.0004`, definitively confirming `Δno_theme` measures Cortex reliance/co-adaptation rather than routing intelligence.
   - **Architectural takeaway:** Because `l0`'s micro-nets only see the isolated token embedding `embed(x_t)`, a stateless random hash can already imitate ~77% of the gain as a sparse token lookup FFN. Widening the routing advantage requires feeding micro-nets **multi-token context** (e.g., causal leaky EMA input or contextualized Prelude hidden states feeding a deeper **Step 6 Split-Cortex Looped Core** where Layer 2 conditions 8 effective layers instead of 4).
