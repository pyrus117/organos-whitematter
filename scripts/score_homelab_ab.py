#!/usr/bin/env python3
"""Compute paired doc-bootstrap A/B scorecard for isotropic vs --jspace-init Ouro-Organos runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def bootstrap_ci(deltas: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    mean = float(deltas.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm-a", required=True, help="Baseline isotropic run directory")
    ap.add_argument("--arm-b", required=True, help="J-space init run directory")
    ap.add_argument("--out", required=True, help="Output JSON scorecard path")
    args = ap.parse_args()

    da = Path(args.arm_a)
    db = Path(args.arm_b)
    ra = json.loads((da / "results.json").read_text())
    rb = json.loads((db / "results.json").read_text())
    la = load_jsonl(da / "train.jsonl")
    lb = load_jsonl(db / "train.jsonl")

    va = np.load(da / "val_doc_seg_ce.npy")
    vb = np.load(db / "val_doc_seg_ce.npy")
    c0a = np.load(da / "c0_doc_seg_ce.npy")
    c0b = np.load(db / "c0_doc_seg_ce.npy")
    assert va.shape == vb.shape, f"Shape mismatch: {va.shape} vs {vb.shape}"
    c0_max_diff = float(np.abs(c0a - c0b).max())

    # Positive delta = Arm B (jspace) has LOWER CE (better) than Arm A (iso)
    a_s24 = va[:, 1:].mean(axis=1)
    b_s24 = vb[:, 1:].mean(axis=1)
    a_s1 = va[:, 0]
    b_s1 = vb[:, 0]
    c0_s24 = c0a[:, 1:].mean(axis=1)

    d_s24_m, d_s24_lo, d_s24_hi = bootstrap_ci(a_s24 - b_s24)
    d_s1_m, d_s1_lo, d_s1_hi = bootstrap_ci(a_s1 - b_s1)
    a_vs_c0_m, a_vs_c0_lo, a_vs_c0_hi = bootstrap_ci(c0_s24 - a_s24)
    b_vs_c0_m, b_vs_c0_lo, b_vs_c0_hi = bootstrap_ci(c0_s24 - b_s24)

    per_seg_delta = []
    for s in range(va.shape[1]):
        m, lo, hi = bootstrap_ci(va[:, s] - vb[:, s])
        per_seg_delta.append({"seg": s + 1, "iso_minus_jspace": m, "ci95": [lo, hi]})

    # Paired comparison of Bar 2c (eval carry) and Bar 5 (Seg-2 swap) if present
    carry_ab: dict[str, Any] = {}
    if (da / "val_reset_doc_seg_ce.npy").exists() and (db / "val_reset_doc_seg_ce.npy").exists():
        ra_rst = np.load(da / "val_reset_doc_seg_ce.npy")[:, 1:].mean(axis=1)
        rb_rst = np.load(db / "val_reset_doc_seg_ce.npy")[:, 1:].mean(axis=1)
        carry_a = ra_rst - a_s24
        carry_b = rb_rst - b_s24
        cm, clo, chi = bootstrap_ci(carry_b - carry_a)
        carry_ab["jspace_minus_iso_carry_seg2_4"] = {"mean": cm, "ci95": [clo, chi]}

    if (da / "val_swap_doc_seg_ce.npy").exists() and (db / "val_swap_doc_seg_ce.npy").exists():
        base_a = np.load(da / "val_self_doc_seg_ce.npy")[:, 1] if (da / "val_self_doc_seg_ce.npy").exists() else va[:, 1]
        base_b = np.load(db / "val_self_doc_seg_ce.npy")[:, 1] if (db / "val_self_doc_seg_ce.npy").exists() else vb[:, 1]
        sa = np.load(da / "val_swap_doc_seg_ce.npy")[:, 1] - base_a
        sb = np.load(db / "val_swap_doc_seg_ce.npy")[:, 1] - base_b
        sm, slo, shi = bootstrap_ci(sb - sa)
        carry_ab["jspace_minus_iso_swap_seg2"] = {"mean": sm, "ci95": [slo, shi]}

    def arm_digest(r: dict[str, Any], logs: list[dict[str, Any]]) -> dict[str, Any]:
        val_hist = r.get("val_history", [])
        last_vh = val_hist[-1] if val_hist else {}
        return {
            "tokens_seen": r.get("tokens_seen"),
            "wall_s": r.get("wall_s"),
            "tokens_per_sec": r.get("tokens_per_sec"),
            "peak_vram_mib": r.get("peak_vram_mib"),
            "nonfinite_grad_skips": r.get("nonfinite_grad_skips"),
            "jspace_init": r.get("jspace_init", {}),
            "calibration": r.get("calibration", {}),
            "final_ce_seg1": r["final_val"]["ce_seg1"],
            "final_ce_seg2_4": r["final_val"]["ce_seg2_4"],
            "final_per_seg": r["final_val"]["ce_per_seg"],
            "gain_vs_c0_seg2_4": r["final_val"].get("gain_vs_c0_seg2_4"),
            "gain_vs_c0_seg2_4_ci95": r["final_val"].get("gain_vs_c0_seg2_4_ci95"),
            "final_gates": r["final_val"].get("pass_gates"),
            "final_fire_rate": r["final_val"].get("fire_rate"),
            "final_live_node_share": r["final_val"].get("live_node_share"),
            "final_lat_share": r["final_val"].get("lateral_share"),
            "final_slow_share": r["final_val"].get("slow_fire_share"),
            "final_inj_ratio": r["final_val"].get("inj_rms_ratio_mean"),
            "rel_weight_disp": last_vh.get("rel_weight_disp", {}),
            "val_history_seg2_4": [
                {"step": v["step"], "tokens": v["tokens"], "ce_seg2_4": v["ce_seg2_4"], "gain_vs_c0": v["gain_vs_c0_seg2_4"]}
                for v in val_hist
            ],
            "ablations": r.get("ablations", {}),
            "ood": r.get("ood", {}),
            "step1_log": logs[0] if logs else {},
            "last_log": logs[-1] if logs else {},
        }

    scorecard = {
        "n_val_docs": int(va.shape[0]),
        "c0_parity_max_diff": c0_max_diff,
        "paired_bootstrap_iso_minus_jspace": {
            "seg2_4": {"mean": d_s24_m, "ci95": [d_s24_lo, d_s24_hi], "win_frac": float((a_s24 > b_s24).mean())},
            "seg1": {"mean": d_s1_m, "ci95": [d_s1_lo, d_s1_hi], "win_frac": float((a_s1 > b_s1).mean())},
            "per_seg": per_seg_delta,
        },
        "gain_vs_c0_seg2_4": {
            "arm_a_iso": {"mean": a_vs_c0_m, "ci95": [a_vs_c0_lo, a_vs_c0_hi]},
            "arm_b_jspace": {"mean": b_vs_c0_m, "ci95": [b_vs_c0_lo, b_vs_c0_hi]},
        },
        "paired_ablation_diffs": carry_ab,
        "arm_a_iso": arm_digest(ra, la),
        "arm_b_jspace": arm_digest(rb, lb),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scorecard, indent=2))
    print("=== HOMELAB 5M A/B SCORECARD (positive iso-jspace => jspace wins) ===", flush=True)
    print(f"n_val_docs={va.shape[0]} | C0 parity max_diff={c0_max_diff:.2e}", flush=True)
    print(f"Arm A (iso)    gain vs C0 seg2-4: {a_vs_c0_m:+.5f} CI=[{a_vs_c0_lo:+.5f}, {a_vs_c0_hi:+.5f}]", flush=True)
    print(f"Arm B (jspace) gain vs C0 seg2-4: {b_vs_c0_m:+.5f} CI=[{b_vs_c0_lo:+.5f}, {b_vs_c0_hi:+.5f}]", flush=True)
    print(
        f"Paired (iso - jspace) seg2-4:     {d_s24_m:+.5f} CI=[{d_s24_lo:+.5f}, {d_s24_hi:+.5f}] "
        f"(jspace wins {100.0*(a_s24>b_s24).mean():.1f}% of docs)",
        flush=True,
    )
    print(
        f"Paired (iso - jspace) seg1:       {d_s1_m:+.5f} CI=[{d_s1_lo:+.5f}, {d_s1_hi:+.5f}]",
        flush=True,
    )
    if carry_ab:
        print(f"Paired ablation diffs: {json.dumps(carry_ab)}", flush=True)
    print(f"Saved scorecard -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
