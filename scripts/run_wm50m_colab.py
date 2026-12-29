#!/usr/bin/env python3
"""Colab TPU v6e-1 in-process bootstrap & launcher for Organos-WM 50M staged pretraining.

Runs IN-PROCESS (no child python subprocess) so TPU `/dev/vfio/0` single-process ownership stays clean.
Supports both a quick 2K->8K->16K smoke verification (`--smoke`) and the full 20B staged run.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tarfile


DEFAULT_RUN_OUT_DIR = Path("/content/drive/MyDrive/organos/wm_runs/wm50m_20b")
DEFAULT_SMOKE_OUT_DIR = Path("/content/wm_runs/wm50m_smoke")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run Organos-WM 50M staged pretraining on Colab TPU v6e-1")
    ap.add_argument("--code-tar", type=Path, default=Path("/content/organos_wm.tar.gz"))
    ap.add_argument("--src-root", type=Path, default=Path("/content/src"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/data_32k_20b"))
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to /content/wm_runs/wm50m_smoke with --smoke, else Drive wm50m_20b)",
    )
    ap.add_argument("--arm", type=str, default="organos_wm_50m")
    ap.add_argument("--smoke", action="store_true", help="Quick 2K->8K->16K smoke check (20+5+5 steps @ 131K tok/step)")
    ap.add_argument("--tokens-per-step", type=int, default=131_072)
    ap.add_argument("--micro-2k", type=int, default=32)
    ap.add_argument("--micro-8k", type=int, default=8)
    ap.add_argument("--micro-16k", type=int, default=4)
    ap.add_argument("--stage1-tokens", type=int, default=18_500_000_000)
    ap.add_argument("--stage2-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--stage3-tokens", type=int, default=500_000_000)
    ap.add_argument("--peak-lr", type=float, default=0.004)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--stop-after-step", type=int, default=None)
    return ap


def resolve_out_dir(args: argparse.Namespace) -> Path:
    if args.out_dir is not None:
        return Path(args.out_dir)
    return DEFAULT_SMOKE_OUT_DIR if args.smoke else DEFAULT_RUN_OUT_DIR


def main(argv: list[str] | None = None) -> None:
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
    disk = shutil.disk_usage("/content")
    out_dir = resolve_out_dir(args)
    print(f"Disk free: {disk.free / (1024**3):.1f} GiB | data_dir={args.data_dir} | out_dir={out_dir}", flush=True)

    from organos_wm.staged_train_tpu import default_wm50m_stages, run_staged_pretrain_tpu

    if args.smoke:
        tps = args.tokens_per_step
        stages = default_wm50m_stages(
            tokens_per_step=tps,
            micro_2k=args.micro_2k,
            micro_8k=args.micro_8k,
            micro_16k=args.micro_16k,
            stage1_tokens=20 * tps,
            stage2_tokens=5 * tps,
            stage3_tokens=5 * tps,
        )
        warmup = min(args.warmup_steps, 5)
        log_every = min(args.log_every, 5)
        ckpt_every = min(args.ckpt_every, 10)
        eval_batches = min(args.eval_batches, 2)
        max_shards = args.max_shards if args.max_shards is not None else 1
    else:
        stages = default_wm50m_stages(
            tokens_per_step=args.tokens_per_step,
            micro_2k=args.micro_2k,
            micro_8k=args.micro_8k,
            micro_16k=args.micro_16k,
            stage1_tokens=args.stage1_tokens,
            stage2_tokens=args.stage2_tokens,
            stage3_tokens=args.stage3_tokens,
        )
        warmup = args.warmup_steps
        log_every = args.log_every
        ckpt_every = args.ckpt_every
        eval_batches = args.eval_batches
        max_shards = args.max_shards

    run_staged_pretrain_tpu(
        arm=args.arm,
        data_dir=args.data_dir,
        out_dir=out_dir,
        stages=stages,
        peak_lr=args.peak_lr,
        warmup_steps=warmup,
        seed=args.seed,
        log_every=log_every,
        ckpt_every=ckpt_every,
        eval_batches_per_domain=eval_batches,
        max_shards=max_shards,
        resume=not args.no_resume,
        run_final_eval=not args.no_final_eval,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
