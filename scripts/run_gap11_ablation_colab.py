#!/usr/bin/env python3
"""Colab TPU v6e-1 in-process runner for GAP-11: 50M 3-Arm WhiteMatter & Clean Linear Limbic Ablation.

Runs IN-PROCESS (no child python subprocess) so TPU `/dev/vfio/0` single-process ownership stays clean.
Zero edits to `src/organos_wm/` required — uses `run_staged_pretrain_tpu(..., cfg_overrides=...)` directly
with a clean 2-stage WSD schedule (80% stable plateau + 20% linear cooldown at seq_len=2048).

Arms (all matched to ~49.0M params within +/-0.28%, kv_evict_train_frac=0.0):
  1. ctrl_std_50m          : control_wm_50m (16/16 full KV, no Limbic)
  2. wm_linear_limbic_50m  : organos_wm_50m + limbic_mode="linear" (7/16 WM KV, LIF gate removed)
  3. wm_no_limbic_50m      : organos_wm_50m + use_limbic=False (7/16 WM KV, no Limbic)

Default seed: 1836311903 (F(46), chosen by Nate). Pass `--seeds 1836311903,1836311904,1836311905`
for the full 3-seed paired closure (~10.5 hrs total on TPU v6e-1). Completed runs are auto-skipped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tarfile
import time
from typing import Any

import numpy as np

DEFAULT_OUT_DIR = Path("/content/drive/MyDrive/organos/wm_runs/gap11_50m_ablation")
DEFAULT_SMOKE_OUT_DIR = Path("/content/wm_runs/gap11_smoke")
DEFAULT_BASE_SEED = 1_836_311_903

ARM_SPECS: list[tuple[str, str, dict[str, Any]]] = [
    ("ctrl_std_50m", "control_wm_50m", {}),
    ("wm_linear_limbic_50m", "organos_wm_50m", {"limbic_mode": "linear", "kv_evict_train_frac": 0.0}),
    ("wm_no_limbic_50m", "organos_wm_50m", {"use_limbic": False, "kv_evict_train_frac": 0.0}),
]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GAP-11 50M 3-arm ablation on Colab TPU v6e-1")
    ap.add_argument("--code-tar", type=Path, default=Path("/content/organos_wm.tar.gz"))
    ap.add_argument("--src-root", type=Path, default=Path("/content/src"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/data_32k_20b"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--seeds",
        type=str,
        default=str(DEFAULT_BASE_SEED),
        help="Comma-separated paired seeds (e.g. '1836311903' or '1836311903,1836311904,1836311905')",
    )
    ap.add_argument(
        "--arms",
        type=str,
        default="ctrl_std_50m,wm_linear_limbic_50m,wm_no_limbic_50m",
        help="Comma-separated subset of arms to run",
    )
    ap.add_argument("--smoke", action="store_true", help="Quick 10+5 step smoke check on local disk")
    ap.add_argument("--tokens-per-arm", type=int, default=500_000_000, help="Total tokens per arm (default 500M)")
    ap.add_argument("--decay-frac", type=float, default=0.20, help="Final WSD linear cooldown fraction (default 0.20)")
    ap.add_argument("--tokens-per-step", type=int, default=131_072)
    ap.add_argument("--micro-2k", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=0.004)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    return ap


def _paired_stats(diffs: list[float]) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(len(arr))
    mean = float(np.mean(arr)) if n > 0 else 0.0
    out: dict[str, Any] = {
        "n_seeds": n,
        "per_seed_diffs": [round(float(x), 5) for x in arr],
        "mean_diff": round(mean, 5),
        "n_neg": int(np.sum(arr < 0.0)),
        "n_pos": int(np.sum(arr > 0.0)),
    }
    if n >= 2:
        sd = float(np.std(arr, ddof=1))
        se = sd / math.sqrt(n)
        # Critical t for 95% two-sided CI (df=1: 12.706, df=2: 4.303, df=3: 3.182, df>=4: ~2.776/2.571)
        t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 2.262)
        out["sd"] = round(sd, 5)
        out["se"] = round(se, 5)
        out["ci95_t"] = [round(mean - t_crit * se, 5), round(mean + t_crit * se, 5)]
    return out


def _extract_mean_5dom(summary: dict[str, Any]) -> float | None:
    fe = summary.get("final_eval") or {}
    if "mean_5dom" in fe:
        return float(fe["mean_5dom"])
    doms = [fe[d] for d in ("fineweb", "philosophy", "code", "math", "books") if d in fe]
    return float(np.mean(doms)) if len(doms) == 5 else None


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    cache_dir = Path("/content/jax_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)

    args.src_root.mkdir(parents=True, exist_ok=True)
    if args.code_tar.exists():
        with tarfile.open(args.code_tar, "r:gz") as tf:
            tf.extractall(args.src_root, filter="data")
    import_root = args.src_root
    if not (import_root / "organos_wm").is_dir() and (import_root / "src" / "organos_wm").is_dir():
        import_root = import_root / "src"
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

    import jax
    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    print(f"JAX {jax.__version__} | backend={jax.default_backend()} | devices={jax.devices()}", flush=True)

    out_root = Path(args.out_dir) if args.out_dir is not None else (DEFAULT_SMOKE_OUT_DIR if args.smoke else DEFAULT_OUT_DIR)
    out_root.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage("/content")
    print(f"Disk free: {disk.free / (1024**3):.1f} GiB | data_dir={args.data_dir} | out_root={out_root}", flush=True)

    # Guard: verify val_*.bin exist so final 5-domain eval never silently skips!
    missing_vals = [
        f"val_{d}.bin"
        for d in ("fineweb", "philosophy", "code", "math", "books")
        if not (args.data_dir / f"val_{d}.bin").exists()
    ]
    if missing_vals:
        raise FileNotFoundError(
            f"Missing validation files in {args.data_dir}: {missing_vals}. "
            "Stage val_*.bin into --data-dir before launching GAP-11 so all 3 arms are scored identically!"
        )

    from organos_wm.staged_train_tpu import PretrainStage, run_staged_pretrain_tpu

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    wanted_arms = {a.strip() for a in args.arms.split(",") if a.strip()}
    arm_specs = [spec for spec in ARM_SPECS if spec[0] in wanted_arms]
    if not arm_specs:
        raise ValueError(f"No valid arms selected from {args.arms!r}")

    tps = int(args.tokens_per_step)
    bs_2k = tps // 2048
    if args.smoke:
        stages = [
            PretrainStage("stage1_2k_stable", 2048, 10 * tps, bs_2k, args.micro_2k, 50_000.0, 0.0),
            PretrainStage("stage2_2k_decay", 2048, 5 * tps, bs_2k, args.micro_2k, 50_000.0, 0.0),
        ]
        warmup = 3
        log_every = 5
        ckpt_every = 10
        eval_batches = 2
        max_shards = args.max_shards if args.max_shards is not None else 1
    else:
        decay_tok = int(round(float(args.tokens_per_arm) * float(args.decay_frac)))
        stable_tok = int(args.tokens_per_arm) - decay_tok
        stages = [
            PretrainStage("stage1_2k_stable", 2048, stable_tok, bs_2k, args.micro_2k, 50_000.0, 0.0),
            PretrainStage("stage2_2k_decay", 2048, decay_tok, bs_2k, args.micro_2k, 50_000.0, 0.0),
        ]
        warmup = args.warmup_steps
        log_every = args.log_every
        ckpt_every = args.ckpt_every
        eval_batches = args.eval_batches
        max_shards = args.max_shards

    # Share one EOT doc index cache across all seeds/arms so shards are scanned only once!
    shared_cache = out_root / "_index_cache"
    shared_cache.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    runs: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        seed_key = f"seed_{seed}"
        runs[seed_key] = {}
        for label, base_arm, ov in arm_specs:
            run_dir = out_root / f"{label}_s{seed}"
            summary_path = run_dir / "summary.json"
            if (not args.no_resume) and summary_path.exists():
                prev = json.loads(summary_path.read_text(encoding="utf-8"))
                if prev.get("completed") or prev.get("final_eval"):
                    print(f"\n[SKIP DONE] {label} (seed={seed}) -> {summary_path}", flush=True)
                    runs[seed_key][label] = prev
                    continue

            print(f"\n{'=' * 72}\n[RUN] {label} (base={base_arm}, seed={seed}, overrides={ov})\n{'=' * 72}", flush=True)
            res = run_staged_pretrain_tpu(
                arm=base_arm,
                data_dir=args.data_dir,
                out_dir=run_dir,
                stages=stages,
                peak_lr=args.peak_lr,
                warmup_steps=warmup,
                seed=seed,
                log_every=log_every,
                ckpt_every=ckpt_every,
                eval_batches_per_domain=eval_batches,
                max_shards=max_shards,
                index_cache_dir=shared_cache,
                resume=not args.no_resume,
                cfg_overrides=ov,
                run_final_eval=True,
            )
            runs[seed_key][label] = res

    # Aggregate paired comparisons across seeds
    paired: dict[str, list[float]] = {
        "wm_linear_minus_ctrl": [],
        "wm_nolimbic_minus_ctrl": [],
        "wm_linear_minus_nolimbic": [],
    }
    per_seed_table: list[dict[str, Any]] = []
    for seed in seeds:
        sk = f"seed_{seed}"
        row: dict[str, Any] = {"seed": seed}
        vals: dict[str, float | None] = {}
        for label, _, _ in arm_specs:
            s = runs[sk].get(label, {})
            m = _extract_mean_5dom(s)
            vals[label] = m
            row[label] = {
                "mean_5dom": round(m, 5) if m is not None else None,
                "final_eval": s.get("final_eval"),
                "skips": s.get("skipped_steps"),
                "tok_per_sec": s.get("mean_tok_per_sec") or s.get("tok_per_sec"),
            }
        c = vals.get("ctrl_std_50m")
        wl = vals.get("wm_linear_limbic_50m")
        wn = vals.get("wm_no_limbic_50m")
        if c is not None and wl is not None:
            paired["wm_linear_minus_ctrl"].append(wl - c)
        if c is not None and wn is not None:
            paired["wm_nolimbic_minus_ctrl"].append(wn - c)
        if wl is not None and wn is not None:
            paired["wm_linear_minus_nolimbic"].append(wl - wn)
        per_seed_table.append(row)

    report = {
        "experiment": "GAP-11_50m_wm_limbic_ablation",
        "smoke": bool(args.smoke),
        "seeds": seeds,
        "tokens_per_arm": sum(st.tokens for st in stages),
        "total_wall_sec": round(time.time() - t_all, 1),
        "arms": [{"label": l, "base_arm": b, "overrides": ov} for l, b, ov in arm_specs],
        "per_seed": per_seed_table,
        "paired_comparisons": {k: _paired_stats(v) for k, v in paired.items() if v},
    }
    summary_out = out_root / "gap11_summary.json"
    summary_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {summary_out} in {report['total_wall_sec']}s:\n{json.dumps(report['paired_comparisons'], indent=2)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
