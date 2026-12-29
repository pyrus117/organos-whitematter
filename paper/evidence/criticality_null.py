#!/usr/bin/env python3
"""Null test for the Limbic criticality probe (exploratory, written 2026-12-17).

Question: do the probe statistics that the result notes call "self-organized criticality"
(branching ratio near 1.00, avalanche exponent near 1.6) separate a critical system from a
system with no critical dynamics?

Method: feed the project's own probe functions (`_avalanche_and_branching`, `_psd_slope` in
src/organos_wm_torch/train.py) a surrogate that cannot be critical by construction:
N independent leaky integrators, driven by white noise, with no interaction between units.
The leak constants use the model's own range (beta in [0.80, 0.9993], log-spaced). A unit
counts as "firing" when it is above a threshold set so that about 82% of units fire, which
matches the fire rate the model reports (0.80 to 0.88).

Run from the repo root:  python3 paper/evidence/criticality_null.py
Writes paper/evidence/criticality_null_output.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

try:
    from organos_wm_torch.train import _avalanche_and_branching, _psd_slope
except Exception as exc:  # the probe functions are the thing under test; no silent fallback
    sys.exit(f"cannot import the project's probe functions from src/organos_wm_torch/train.py: {exc!r}")

BATCH, SEQ_LEN, N_UNITS = 8, 2048, 512
BETA_MIN, BETA_MAX = 0.80, 0.9993
FIRE_FRACTION = 0.82
SEEDS = (0, 1, 2, 3, 4)
SHARED_INPUT_LEVELS = (0.0, 0.5)  # 0.0 = fully independent units; 0.5 = weak common input


def leaky_surrogate(shared_input: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (state traces, count of 'firing' units per step) for independent leaky units."""
    rng = np.random.default_rng(seed)
    beta = 1.0 - np.exp(np.linspace(np.log(1.0 - BETA_MIN), np.log(1.0 - BETA_MAX), N_UNITS))
    traces = np.zeros((BATCH, SEQ_LEN, N_UNITS))
    state = np.zeros((BATCH, N_UNITS))
    for t in range(SEQ_LEN):
        drive = rng.standard_normal((BATCH, N_UNITS)) + shared_input * rng.standard_normal((BATCH, 1))
        state = beta * state + (1.0 - beta) * drive
        traces[:, t] = state
    traces = traces / traces.std(axis=(0, 1), keepdims=True)
    threshold = np.quantile(traces, 1.0 - FIRE_FRACTION)
    return traces, (traces > threshold).sum(axis=-1)


def main() -> None:
    rows = []
    for shared in SHARED_INPUT_LEVELS:
        for seed in SEEDS:
            traces, activity = leaky_surrogate(shared, seed)
            stats = _avalanche_and_branching(activity)
            rows.append(
                {
                    "surrogate": "independent_leaky_units",
                    "shared_input": shared,
                    "seed": seed,
                    "fire_fraction": round(float(activity.mean() / N_UNITS), 4),
                    "branching_sigma_cond": stats["branching_sigma_cond"],
                    "branching_sigma_mr": stats["branching_sigma_mr"],
                    "powerlaw_tau": stats.get("powerlaw_tau"),
                    "n_avalanches": stats["n_avalanches"],
                    "psd_alpha": round(_psd_slope(traces), 4),
                }
            )
    rng = np.random.default_rng(0)
    memoryless = _avalanche_and_branching(rng.binomial(N_UNITS, FIRE_FRACTION, size=(BATCH, SEQ_LEN)))
    rows.append(
        {
            "surrogate": "memoryless_binomial",
            "shared_input": 0.0,
            "seed": 0,
            "fire_fraction": FIRE_FRACTION,
            "branching_sigma_cond": memoryless["branching_sigma_cond"],
            "branching_sigma_mr": memoryless["branching_sigma_mr"],
            "powerlaw_tau": memoryless.get("powerlaw_tau"),
            "n_avalanches": memoryless["n_avalanches"],
            "psd_alpha": None,
        }
    )

    leaky = [r for r in rows if r["surrogate"] == "independent_leaky_units"]

    def span(key: str) -> list[float]:
        vals = [r[key] for r in leaky]
        return [min(vals), max(vals)]

    summary = {
        "n_leaky_surrogate_runs": len(leaky),
        "leaky_sigma_cond_range": span("branching_sigma_cond"),
        "leaky_sigma_mr_range": span("branching_sigma_mr"),
        "leaky_tau_range": span("powerlaw_tau"),
        "leaky_psd_alpha_range": span("psd_alpha"),
        "memoryless_sigma_cond": memoryless["branching_sigma_cond"],
        "memoryless_sigma_mr": memoryless["branching_sigma_mr"],
        "memoryless_tau": memoryless.get("powerlaw_tau"),
    }
    out_path = Path(__file__).with_name("criticality_null_output.json")
    out_path.write_text(json.dumps({"config": {
        "batch": BATCH, "seq_len": SEQ_LEN, "n_units": N_UNITS, "beta_range": [BETA_MIN, BETA_MAX],
        "fire_fraction": FIRE_FRACTION, "seeds": list(SEEDS), "shared_input_levels": list(SHARED_INPUT_LEVELS),
    }, "summary": summary, "rows": rows}, indent=1) + "\n")
    for row in rows:
        print(row)
    print("SUMMARY", json.dumps(summary))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
