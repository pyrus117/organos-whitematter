# Organos-WM v1–R4 Experimental Campaign Report (2026-12-07 / 2026-12-08)

**Hardware:** Single RTX 4090 (24 GiB, Vast.ai contract `64622544`, JAX `0.10.2`, cuDNN FlashAttention-2, bf16 + fp32 accum, Muon + BatchedMuon3D + AdamW HEADLOW).  
**Data:** Verified 32K BPE multi-domain stream (`shard_0000.bin`: 180M prefix for Rounds 1–3B; full 500M unique tokens for Round 4), 5 held-out validation domains (`FineWeb`, `Philosophy`, `Code`, `Math`, `Books`), zero skipped steps across all 22 trained runs.  
**Model scale:** `D=512`, `H=8`, `H_kv=4`, `~85.5M` total params (`~51.8M` non-embedding): Embedding + Bigram Reflex → 6-layer Trunk (`2 Local Prelude + 2 Global Mid + 2 Looped Core × 3 passes = 10 eff layers`) → Post-Loop Limbic → 2 Wide Cortex layers (`16×512` top-4 + shared MoE, outside cyclic loop) → Untied Softcapped LM Head.

---

## 1. Round 4 Grand Scale-Up — Exact `262.1M` Unique Tokens (`8,000` Fixed Steps, Full `500M` Shard)

Source: `notes/wm_v1_results/round4_262m/shootout_summary.json`

| Arm (`8,000` Fixed Steps = `262.1M` tok) | KV Cache | Speed | `131.1M` Mid | **Final `262.1M`** | FineWeb | Philosophy | Code | Math | Books | `eval_carry` (Phil / Books) | `swap_pen` (Phil / Books) | 2p / 6p AR PPL Gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r3b_apex_cyclic_lif`** *(Cyclic + LIF, 12% cut)* | **41.7%** | `64.8k` | **`3.5400`** (`-0.0394`) | **`3.3228`** (`-0.0015`) | **`3.6275`** (`-0.0254`) | **`4.0641`** (`-0.0406`) | `2.9692` | `2.7488` | `3.2044` | **`+0.0204 / +0.0241`** | **`+0.0580 / +0.0287`** | **`0.318% / 0.100%`** |
| **`r3_control`** *(Std KV, 0% cut)* | 100% | `85.2k` | `3.5794` | `3.3243` | `3.6529` | `4.1047` | **`2.9458`** | **`2.7395`** | **`3.1784`** | — | — | — |
| **`r3_ff_critical_lif`** *(1x FF + LIF, 12% cut)* | **41.7%** | `77.7k` | `3.5568` (`-0.0227`) | `3.3341` (`+0.0098`) | `3.6534` | `4.0828` (`-0.0219`) | `2.9635` | `2.7585` | `3.2122` | `+0.0234 / +0.0274` | `+0.0442 / +0.0266` | — |

**Key Scale-Up Verdicts:**
- **`r3b_apex_cyclic_lif` beat 100%-KV `r3_control` at both `131M` (`-0.0394` nats) and `262.1M` (`3.3228` vs `3.3243`) unique tokens**, winning FineWeb by `-0.0254` and Philosophy by `-0.0406`, while using **58.3% less KV cache** and paying the `12%` synthetic KV-eviction tax.
- **Fast 2-pass (`g=4`, `1+1`) Cyclic WhiteMatter converged 10× tighter at scale:** AR parity PPL gap dropped from `3.68%` at `78.6M` tokens to **`0.318%`** at `262.1M` tokens (`0.100%` at 6 passes).
- **Document-specific streaming memory grew dramatically with scale:** `swap_penalty` surviving a complete `4×256` KV-cache wipe reached **`+0.0580` nats on Philosophy** and **`+0.0287` nats on Books**.

---

## 2. Reproducible Self-Organized Criticality Across All 5 `gated_lif` Runs

Every independent `gated_lif` run (FF-WM and Cyclic-WM; `0%` and `12%` KV cut; `78.6M` and `262.1M` tokens) self-organized onto the exact same critical manifold (vs `σ_mr = 0.30–0.33` on all linear Limbic arms):

| Run | Tokens | Trunk | `σ_cond` | `σ_mr` | `1/f^α` (`z_slow`) | Avalanche `τ` | Learned `κ` | Learned `θ` (`μ ± σ`) | `lat_scale` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `r3_ff_critical_lif` | `78.6M` | FF-WM | `1.0016` | `0.9339` | `0.9038` | `1.653` | `4.65` | `0.507 ± 0.060` | `0.0111` |
| `r3b_apex_cyclic_lif` | `78.6M` | Cyclic-WM | `1.0023` | `0.9374` | `0.9028` | `1.626` | `4.82` | `0.498 ± 0.048` | `0.0131` |
| `r3b_apex_cyclic_lif_clean` | `78.6M` | Cyclic-WM | `1.0018` | `0.9335` | `0.9247` | `1.609` | `4.79` | `0.504 ± 0.055` | `0.0135` |
| `r3_ff_critical_lif` (R4) | `262.1M` | FF-WM | **`1.0013`** | **`0.9405`** | `0.8965` | `1.618` | `6.60` | `0.394 ± 0.118` | `0.0241` |
| `r3b_apex_cyclic_lif` (R4) | `262.1M` | Cyclic-WM | **`1.0016`** | **`0.9408`** | `0.8924` | **`1.601`** | **`7.30`** | `0.395 ± 0.105` | `0.0206` |

---

## 3. Round 3A + 3B Strict Equal-Token Shootout (`2,400` Fixed Steps = `78.6M` Exact Tokens)

Sources: `notes/wm_v1_results/round3a/`, `notes/wm_v1_results/round3b/`

| Arm | KV Cache | Speed | `45M` Mid | **Final `78.6M`** | vs Control | `eval_carry` (Phil / Books) | `swap_pen` (Phil / Books) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r3_cyclic_deeplimbic` *(Linear)* | **41.7%** | `65.3k` | `4.0291` | **`3.7526`** | **`-0.0400`** | `+0.0125 / +0.0155` | `+0.0306 / +0.0147` |
| `r3b_apex_cyclic_lif` *(12% cut)* | **41.7%** | `64.7k` | `4.0493` | **`3.7591`** | **`-0.0335`** | **`+0.0318 / +0.0242`** | **`+0.0408 / +0.0240`** |
| `r3b_apex_cyclic_lif_clean` *(0% cut)* | **41.7%** | `64.7k` | `4.0452` | **`3.7637`** | **`-0.0289`** | `+0.0036 / +0.0016` | `+0.0194 / +0.0110` |
| `r3_ff_critical_lif` *(1x FF + LIF)* | **41.7%** | `77.5k` | `4.0687` | **`3.7846`** | **`-0.0080`** | `+0.0246 / +0.0193` | `+0.0315 / +0.0170` |
| `r3_control` *(Std KV, 0% cut)* | 100% | `85.5k` | `4.1109` | `3.7926` | `0.0000` | — | — |
| `r3_ff_deeplimbic` *(1x FF Linear)* | **41.7%** | `78.5k` | `4.1133` | `3.8237` | `+0.0311` | `+0.0249 / +0.0215` | `+0.0322 / +0.0129` |
| `r3_std_deeplimbic` *(Std Linear)* | 100% | `83.8k` | `4.1405` | `3.8245` | `+0.0319` | `+0.0178 / +0.0167` | `+0.0408 / +0.0149` |

---

## 4. Architectural Ablations & Engineering Rules Established (Rounds 1–2B)

1. **Limbic Placement:** Post-loop tap (`limbic_tap="post_loop"`) beat prelude tap across every metric (`3.8349` vs `3.8561` in R2A, faster, 10× stronger carry, +37–66% stronger Wide Cortex domain specialization `TVD`).
2. **KV Compression Sweet Spot:** `k=5` shared WhiteMatter KV channels (`58.3%` KV reduction) matched/beat 100%-KV `r3_std_deeplimbic` (`3.8237` vs `3.8245`); pushing to `k=3` (`75%` reduction) cost `+0.0535` nats (`3.9096`).
3. **Wide Cortex Geometry (R2B):** Sparse `16×512` Wide MoE (`4.0834` at 45M) beat Uniform `3x` SwiGLU (`4.1136`, `-0.0302`) and crushed Dense `6x` Wide SwiGLU (`4.1538`, `-0.0704`). Dense Wide is eliminated.
4. **MoE Load Balancing:** `moe_bias_lr = 1e-3` left MoE collapsed for 1,200+ steps; constant `0.02` caused `+0.018` cooldown jitter; DeepSeek-V3 schedule (`0.005` frozen to `0.0` at 80% of steps) cured collapse cleanly with zero cooldown penalty.
5. **No `rms_norm(u_seq)` in Limbic:** Normalizing `u_seq` amplified `t=0` noise 22× and cost `+0.042` nats (`3.8561` vs `3.8138`).
6. **Saved Artifacts:** All 4 rounds of JSONs, logs, and the `262.1M`-token Apex Champion checkpoint (`ckpt_r3b_apex_cyclic_lif.pkl`, `327 MB`) are archived locally under `notes/wm_v1_results/`.
