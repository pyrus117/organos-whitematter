# Phase 1 Local J-Space Diagnostics — Results (2026-12-02)

**Hardware:** Homelab RX 9060 XT (LXC 110, ROCm 7.2.4, PyTorch `2.14.1+rocm7.2`), **0 Colab CU spent**.
**Scripts:** `scripts/phase1_jspace_probes.py`, `scripts/phase1b_finish_transfer.py`
**Raw JSON:** `notes/phase1_jspace_summary_2026-12-02.json`

## 1. Probe 1A — Theme J-Lens & Looped Cortex (`Organos-16.5M`, `Gate 2 110M Hybrid` vs `Flat`)

| Model / Domain | Sanity CE (128t) | `J_theme` Shape | Eff. Rank | Causal Steering Spearman | Top-50 Lateral J-Cos (vs Bg) |
|---|---:|---|---:|---:|---:|
| `step9_16m` (FineWeb) | `3.1311` | `384 × 128` | `87.25 / 128` (68%) | **`0.934`** (0.80–0.98) | `+0.273` (`+0.201`) |
| `g2_110m_hybrid` (FineWeb) | `3.2533` | `768 × 192` | **`139.88 / 192`** (73%) | **`0.958`** (0.90–0.98) | **`+0.268`** (`+0.076`, **3.5×**) |
| `g2_110m_hybrid` (Philosophy) | `3.5060` | `768 × 192` | **`129.36 / 192`** (67%) | **`0.955`** (0.92–0.98) | **`+0.268`** (`+0.063`, **4.3×**) |

- **Key qualitative finding:** Trigger-token inspection previously masked what persistent leaky Limbic nodes do (top trigger tokens are glue words like `of`, `the`, `,`). Pulling `head.weight` back through the Cortex via `J_theme` reveals crisp semantic topics in `Organos-110M`:
  - `N104` (`fire=37.4%` on Phil): promotes `Kant`, `metaphysical`, `truths`, `Nietzsche`; suppresses `CDC`, `Bureau`, `interview`.
  - `N63` (`fire=22.9%` on Phil): promotes `Hegel`, `transcend`, `spiritual`, `Marx`, `existential`; suppresses `FDA`, `gallon`, `spam`.
  - `N66` (`fire=25.9%` on Phil): promotes `judgment`, `judgments`, `moral`, `permissible`, `juris`; suppresses `zoom`, `maths`, `STEM`.
  - `N52` / `N86` / `N54` (FineWeb): personal warmth (`kids`, `love`, `joy`), K-12 education (`story`, `teacher`, `classroom`), archaeology/history (`excav`, `railway`, `burial`, `ships`).
  - `#1` lateral edge **`N77 → N109`** (`w_lat = 2.016`, J-space cosine `+0.543` FW / **`+0.623`** Phil): `legal / Constitutional / judicial` → `plaintiff / defendant / pursuant / Contract`.
- **Loop-pass J-space alignment vs `Qwen3-4B` (2,455 shared words, shuffled null p95 `0.0009`):**
  - `Organos-110M` hybrid: `0.5284 (prelude) → 0.5265 (pass 1) → 0.5675 (pass 2) → 0.5752 (pass 3)`
  - `loop_flat-110M` (21% more Gate-2 tokens): `0.5225 → 0.5302 → 0.5686 → 0.5841`
  - **Takeaway:** Looped passes drive global Platonic J-space convergence in *both* architectures; Limbic adds an orthogonal, high-rank, semantically interpretable domain-priming side-channel.

## 2. Probe 1B — `Ouro-1.4B` Pass-Boundary Spectra & `Qwen3-4B → Ouro-1.4B` Thought-Swaps

### 2A. `Ouro-1.4B` Pass-Boundary Jacobian Spectra (`proj_k = 512`, `66.29%` of shared `U` variance)
| Pass Boundary | Effective Rank | Top-16 Energy | Top-32 Energy | Top-64 Energy | Top-256 Energy | Rank for 95% |
|---|---:|---:|---:|---:|---:|---:|
| **`tap = 0 → 3` (Pilot 1 port!)** | **`31.16`** | `74.43%` | `91.88%` | **`98.72%`** | **`99.94%`** | **`40`** |
| `tap = 1 → 3` | `39.45` | `67.90%` | `87.11%` | `97.55%` | `99.92%` | `49` |
| `tap = 2 → 3` | `73.22` | `53.72%` | `72.87%` | `88.13%` | `98.85%` | `117` |

- **Major actionable insight for `Ouro-Organos Pilot 1`:** 98.72% of `Ouro-1.4B`'s `tap=0→3` output-facing Jacobian energy lies in just **64 directions** (`99.94%` in 256). Random isotropic `theme_proj (256 → 2048)` init dumps ~98% of initial projection energy into the near-nullspace of `J_{0→3}`. Initializing `theme_proj` onto the top-256 right singular vectors of `J_{0→3}` puts 99.94% of bandwidth directly into Ouro's causal output space from step 0.

### 2B. `Qwen3-4B` (L29/36, parity `0.00e+00`) → `Ouro-1.4B` Cross-Model Alignment & Causal Transfer
- **Observational CKA (3,468 shared words, shuffled null p95 `0.0008`; static unembedding `0.7287`):**
  - Monotonic loop climb: `tap=0: 0.4952` (`K_S 0.3985`) → `tap=1: 0.5455` (`0.4337`) → `tap=2: 0.6069` (`0.4864`).
- **Held-out causal steering (3,348 fit words, 40 unseen stem-disjoint test words, 499 non-target side-effect words):**

| Port | Method | Held-Out Vec Cos | $\Delta_{\text{rel}}$ (nats) | Pos Rate | Side-Effect Spearman vs Own |
|---|---|---:|---:|---:|---:|
| **`tap = 0`** | `Ouro` own vector | `1.0000` | `+7.04` | `100%` | `1.0000` (within-model `0.592`) |
| `tap = 0` | Pure Procrustes (`R`) | `0.4332` | **`+7.27`** | **`100%`** | `0.6412` |
| `tap = 0` | **Whiten–Rotate–Recolor** | **`0.8606`** | **`+5.96`** | **`100%`** | **`0.7802`** (**95.6%** of ridge) |
| `tap = 0` | Ridge (`λ=10`) | `0.8865` | `+6.02` | `100%` | `0.8163` |
| `tap = 0` | Shuffled control | `0.0041` | `+0.09` | `52.5%` | `+0.0157` |
| **`tap = 2`** | `Ouro` own vector | `1.0000` | `+7.15` | `100%` | `1.0000` (within-model `0.674`) |
| `tap = 2` | Pure Procrustes (`R`) | `0.5433` | **`+7.65`** | **`100%`** | `0.6503` |
| `tap = 2` | **Whiten–Rotate–Recolor** | **`0.8490`** | **`+6.06`** | **`100%`** | **`0.8389`** (**97.6%** of ridge) |
| `tap = 2` | Ridge (`λ=10`) | `0.8786` | `+6.18` | `100%` | `0.8594` |
| `tap = 2` | Shuffled control | `0.0014` | `+0.13` | `60.0%` | `-0.0147` |

- **Behavioral / philosophy trait-swap sanity check (word-only J-space map, 2-sentence held-out continuation margin):**
  - `philosophical_vs_casual` (`tap=2`): Procrustes **`+4.23`**, WRR **`+3.92`** vs Shuffled `+0.48` nats (`cos_wrr_vs_own = +0.083` vs `+0.023` shuf).
  - `deductive_logic_vs_opinion` (`tap=2`): WRR **`+2.55`**, Procrustes **`+1.73`** vs Shuffled `+0.66` nats (`cos_wrr_vs_own = +0.051` vs `+0.025` shuf).
  - *Caveat:* Raw cosine on activation traits through a dual J-space map is small (`0.05–0.08`); for full behavioral thought-swaps, fit the rotation on word activations $h_\ell(w)$ (Appendix N) rather than dual J-lens vectors, and evaluate on multi-prompt generations.
