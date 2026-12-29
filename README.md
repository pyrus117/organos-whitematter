# Organos and WhiteMatter: An Audited Empirical Study of Shared-KV Transformers and Persistent Limbic State

**Nate Farrow** (Independent Researcher, New Zealand)  
[![ORCID](https://img.shields.io/badge/ORCID-0009--0002--2139--9148-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0002-2139-9148)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25768043.svg)](https://doi.org/10.5281/zenodo.25768043)
[![Paper](https://img.shields.io/badge/Web%20Paper-GitHub%20Pages-0f766e)](https://pyrus117.github.io/organos-whitematter/paper/)
[![PDF](https://img.shields.io/badge/PDF-Technical%20Report-b91c1c)](paper/Organos_WhiteMatter_Technical_Report_2026.pdf)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-Code%3A%20MIT%20%7C%20Paper%3A%20CC--BY--4.0-334155)](LICENSE)

- **Technical Report (PDF):** [paper/Organos_WhiteMatter_Technical_Report_2026.pdf](paper/Organos_WhiteMatter_Technical_Report_2026.pdf)
- **Live Web Paper (GitHub Pages):** [https://pyrus117.github.io/organos-whitematter/paper/](https://pyrus117.github.io/organos-whitematter/paper/)
- **Source Manuscript (Markdown):** [paper/FINDINGS_DRAFT.md](paper/FINDINGS_DRAFT.md)
- **Permanent Zenodo Archive:** [https://doi.org/10.5281/zenodo.25768043](https://doi.org/10.5281/zenodo.25768043)
- **Preceding Study (`connectome-lm`):** [https://doi.org/10.5281/zenodo.24296168](https://doi.org/10.5281/zenodo.24296168)

---

## Summary of Findings

This repository contains the complete code, pre-registrations, primary result JSONs, negative results, mechanistic checkpoint probes, and machine-verified claim ledger (`626` claims across `13` auto-generated tables) for the **Organos** and **Organos-WM** empirical programme (16.48M to 342.5M training scale plus 50M–1B real GPU KV-cache inference benchmarks).

- **What won:** One-pass feed-forward **WhiteMatter** (`ff_wm`, adapting W. Zhang & Ren, 2026; 7 of 16 shared KV channels, **no Limbic**) cuts real BF16 GPU KV cache memory by **-56.25%** (**-57.13%** with a `W=256` ring-buffer local prelude), unlocks **2.0x to 3.0x** more concurrent 16K-context streams before OOM on a 3,790 MiB RTX 3050, raises peak aggregate decode throughput by **+6.0% to +20.7%** (while honestly reporting -15.9% to -21.1% single-stream `B=1` PyTorch latency overhead that narrows to +3.0% to +3.3% at matched large batches), supports strong 16K retrieval (33/33 held-out documents improved by +0.2409 nats; 100.0% / 99.2% / 94.2% passkey token accuracy on a 50M × 20B checkpoint), and trains only **-5.3%** slower than a full-KV control while matching or beating it on Seed 0 (`-0.0264` nats; single seed, sibling 50M paired-seed SD = `0.0167` nats).
- **What did not earn its keep in pretraining:** The scalar **Limbic** side-network is retired from pretraining—gradient descent bypassed its gated-LIF spiking gate (`theta_mean = 0.085`, 94.7%–95.3% firing rate, 0.00003-nat loss spread across a 57x sharpness sweep), scalar carry recovered only **2.61%** (Philosophy), **2.26%** (Books), and **0.10%** (Code) of `4x512` hard KV-wipe damage (turning slightly negative at `4x2048`), and linear Limbic caused permanent MoE dead-expert starvation (`moe_min = 0.000`) while losing 5/5 domains to Limbic-free WhiteMatter (`-0.0340` nats). Only the frozen-backbone `LFM3-Omni-2B` non-spiking sidecar result (2 seeds, positive 95% bootstrap CIs across Philosophy, FineWeb-Edu, and held-out ArXiv) stands as verified carry.
- **What was retracted:** Earlier internal claims of "self-organized criticality" are retracted after an independent leaky-noise null test ([paper/evidence/criticality_null.py](paper/evidence/criticality_null.py)) reproduced identical conditional branching ratios (`1.0000–1.0006`), multistep regression ratios (`0.9220–0.9707`), and avalanche exponents (`1.409–1.662`) on uncoupled units that cannot be critical.

---

## Machine-Verified Reproducibility

Every numeric claim in the paper is extracted directly from bundled primary result files under `paper/evidence/sources/` and `notes/wm_v1_results/` and checked against the manuscript by `paper/evidence/evidence.py`. To verify all `626` claims and regenerate all `13` tables from scratch on a clean clone:

```bash
python3 paper/evidence/evidence.py --check-draft paper/FINDINGS_DRAFT.md
```

To re-run the independent-noise criticality null test (Finding 7, Table 7):

```bash
python3 paper/evidence/criticality_null.py
```

To rebuild both the HTML report and the publication PDF (requires headless Chromium):

```bash
python3 paper/build_pdf.py
```

---

## Repository Layout

```text
paper/
  FINDINGS_DRAFT.md                              # Complete APA 7th manuscript (48 references)
  Organos_WhiteMatter_Technical_Report_2026.pdf  # Publication PDF (16 pages, vector SVG figures)
  Organos_WhiteMatter_Technical_Report_2026.html # Standalone HTML report (also paper/index.html)
  build_pdf.py                                   # Claim-gated HTML + PDF build pipeline
  zenodo_metadata.json                           # Zenodo record metadata (DOI 10.5281/zenodo.25768043)
  evidence/
    evidence.py                                  # Extracts 626 claims, builds 13 tables, audits draft
    findings_verified.json                       # Machine-verified claim ledger
    tables.md                                    # Auto-generated Markdown tables (Tables 1-13)
    criticality_null.py                          # Independent leaky-noise null test (Finding 7)
    criticality_null_output.json                 # Null-test measurements
    sources/                                     # Bundled primary JSONs, logs, and external notes
src/
  organos/                                       # 16.48M Organos, H-Net, LFM3-Omni-2B sidecar
  organos_wm/                                    # Pure-JAX Organos-WM (TPU v6e-1 & RTX 4090)
  organos_wm_torch/                              # PyTorch Organos-WM (ROCm/CUDA, BD3-LM, long-context)
scripts/                                         # Benchmarks (bench_kv_inference.py), probes (probe_wm50m.py), runners
tests/                                           # Unit and parity tests
notes/                                           # Campaign reports, 85M round JSONs, and experiment plans
PREREG_*.md                                      # Pre-registrations across Steps 1-9 and WhiteMatter v1
```

---

## Citation

**APA 7th edition:**

> Farrow, N. (2026). *Organos and WhiteMatter: An audited empirical study of shared-KV Transformers and persistent Limbic state*. Zenodo. https://doi.org/10.5281/zenodo.25768043

**BibTeX:**

```bibtex
@misc{farrow2026organos_whitematter,
  author       = {Farrow, Nate},
  title        = {Organos and WhiteMatter: An Audited Empirical Study of Shared-KV Transformers and Persistent Limbic State},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25768043},
  url          = {https://doi.org/10.5281/zenodo.25768043}
}
```

---

## License

- **Source code** (`src/`, `scripts/`, `tests/`, `paper/build_pdf.py`, `paper/evidence/*.py`): licensed under the **MIT License** (see [LICENSE](LICENSE)).
- **Technical report, manuscript, tables, and figures** (`paper/FINDINGS_DRAFT.md`, `paper/Organos_WhiteMatter_Technical_Report_2026.{pdf,html}`): licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)**.
