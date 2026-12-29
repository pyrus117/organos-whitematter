#!/usr/bin/env python3
"""Print a clean markdown comparison table across finished (or partial) Organos runs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(val, fmt_str: str) -> str:
    if val is None:
        return "—"
    return format(val, fmt_str)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare Organos run results.")
    p.add_argument("runs_dir", help="Directory containing run subdirectories (each with results.json or speed.json)")
    args = p.parse_args()

    root = Path(args.runs_dir)
    rows = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        res_file = sub / "results.json"
        if not res_file.exists():
            res_file = sub / "speed.json"
        if not res_file.exists():
            continue
        data = json.loads(res_file.read_text())
        rows.append((sub.name, data))

    if not rows:
        print(f"No results.json or speed.json found under {root}")
        return

    header = "| run | arch | params | tokens | val_loss | bpb | tok/s | VRAM (MiB) | live% | active/tok | lateral% | Δno_theme |"
    sep = "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print(header)
    print(sep)
    for name, d in rows:
        params_m = d.get("non_embedding_params", 0) / 1e6
        tok_m = d.get("tokens_seen", 0) / 1e6
        live = None if d.get("live_node_share") is None else d["live_node_share"] * 100.0
        lat = None if d.get("lateral_share") is None else d["lateral_share"] * 100.0
        print(
            f"| {name} | {d.get('arch', '?')} | {params_m:.2f}M | {tok_m:.1f}M "
            f"| {_fmt(d.get('final_val_loss'), '.4f')} | {_fmt(d.get('final_val_bpb'), '.4f')} "
            f"| {_fmt(d.get('tokens_per_sec'), '.0f')} | {_fmt(d.get('peak_vram_mib'), '.0f')} "
            f"| {_fmt(live, '.1f')} | {_fmt(d.get('active_per_token'), '.1f')} "
            f"| {_fmt(lat, '.1f')} | {_fmt(d.get('theme_ablation_delta'), '+.4f')} |"
        )


if __name__ == "__main__":
    main()
