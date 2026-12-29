#!/usr/bin/env python3
"""Colab TPU v5e-1 bootstrap & launcher for the Organos-WM v1 4-arm equal-wall-clock shootout.

Runs IN-PROCESS (no child python subprocess) so TPU `/dev/vfio/0` single-process ownership stays clean.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Organos-WM v1 shootout on Colab TPU v5e-1")
    ap.add_argument("--code-tar", type=Path, default=Path("/content/organos_wm.tar.gz"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/wm_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/wm_runs/v1_shootout"))
    ap.add_argument("--arms", nargs="+", default=["control", "arm_a", "arm_b", "arm_c"])
    ap.add_argument("--wall-clock-minutes", type=float, default=15.0)
    ap.add_argument("--equal-token-mark", type=int, default=120_000_000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=0.004)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Enable persistent JAX compilation cache on local SSD so restarts/re-runs don't recompile
    cache_dir = Path("/content/jax_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)

    src_root = Path("/content/src")
    src_root.mkdir(parents=True, exist_ok=True)
    if args.code_tar.exists():
        with tarfile.open(args.code_tar, "r:gz") as tf:
            tf.extractall(src_root)
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

    import jax
    print(f"JAX {jax.__version__} | backend={jax.default_backend()} | devices={jax.devices()}", flush=True)
    disk = shutil.disk_usage("/content")
    print(f"Disk free: {disk.free / (1024**3):.1f} GiB | data_dir={args.data_dir}", flush=True)
    assert (args.data_dir / "shard_0000.bin").exists(), f"Missing {args.data_dir / 'shard_0000.bin'}"

    from organos_wm.config import WMTrainConfig
    from organos_wm.train_tpu import run_arm

    tcfg = WMTrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        peak_lr=args.peak_lr,
        wall_clock_minutes=args.wall_clock_minutes,
        equal_token_mark=args.equal_token_mark,
        eval_batches_per_domain=args.eval_batches,
        log_every=args.log_every,
        max_steps=args.max_steps,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    t0 = time.perf_counter()
    for arm in args.arms:
        summary[arm] = run_arm(arm, args.data_dir, args.out_dir, tcfg)

    sum_path = args.out_dir / "shootout_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL {len(args.arms)} ARMS DONE IN {(time.perf_counter()-t0)/60.0:.1f} min -> {sum_path} ===", flush=True)
    for arm, r in summary.items():
        fv = r["final_val"]["mean_5dom"]
        eq = r["equal_token_eval"]["mean_5dom"] if r["equal_token_eval"] else float("nan")
        ev_phil = (r.get("eviction_carry") or {}).get("philosophy", {}).get("eval_carry", float("nan"))
        sw_phil = (r.get("eviction_carry") or {}).get("philosophy", {}).get("swap_penalty", float("nan"))
        print(
            f"  {arm:8s} | final_5dom={fv:.4f} ({r['final_tokens']/1e6:5.1f}M tok @ {r['tok_per_sec']/1e3:5.1f}k tok/s) "
            f"| eq_tok={eq:.4f} | phil_carry={ev_phil:+.4f} swap={sw_phil:+.4f} | skips={r['skips']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
