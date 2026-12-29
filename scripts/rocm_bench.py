#!/usr/bin/env python3
"""Step 0 GPU benchmark for RX 9060 XT (ROCm) or CUDA: measures bf16 speed, VRAM, and NaN stability.

Runs two clean child processes so ROCm attention environment flags take effect before HIP init:
  1. Default SDPA backend (bf16)
  2. TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 (Flash / Mem-Efficient attention on RDNA 4)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from organos.config import load_config
from organos.model import build_model
from organos.optim import build_optimizers
from organos.train import autocast_ctx


def bench_once(config_path: str, steps: int, warmup: int, optimizer_override: str | None, micro_override: int | None) -> dict:
    cfg = load_config(config_path)
    tcfg = cfg.train
    from dataclasses import replace

    overrides = {}
    if optimizer_override is not None:
        overrides["optimizer"] = optimizer_override
    if micro_override is not None:
        overrides["micro"] = micro_override
    if overrides:
        tcfg = replace(tcfg, **overrides)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg.model, seed=0).to(device)
    opts = build_optimizers(model, tcfg)
    accum = tcfg.batch // tcfg.micro
    tokens_per_step = tcfg.batch * cfg.model.ctx
    g = torch.Generator(device=device).manual_seed(0)

    times: list[float] = []
    last_loss = float("nan")
    for s in range(warmup + steps):
        t0 = time.perf_counter()
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            x = torch.randint(0, cfg.model.vocab, (tcfg.micro, cfg.model.ctx), generator=g, device=device)
            y = torch.randint(0, cfg.model.vocab, (tcfg.micro, cfg.model.ctx), generator=g, device=device)
            with autocast_ctx(device, tcfg.precision):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss {loss.item()} at bench step {s}")
            (loss / accum).backward()
            step_loss += float(loss.item()) / accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        for opt in opts:
            opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        last_loss = step_loss
        if s >= warmup:
            times.append(dt)

    med = float(np.median(times))
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "aotriton_experimental": os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0"),
        "optimizer": tcfg.optimizer,
        "precision": tcfg.precision,
        "non_embedding_params": model.non_embedding_params(),
        "tokens_per_step": tokens_per_step,
        "median_step_s": round(med, 5),
        "tokens_per_sec": round(tokens_per_step / med, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0,
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
        "last_loss": round(last_loss, 4),
        "nan_free": True,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark Step 0 Cortex on ROCm/CUDA.")
    p.add_argument("--config", default="configs/step0_flat.json")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default=None)
    p.add_argument("--micro", type=int, default=None)
    p.add_argument("--single", action="store_true", help="Run only in current env (internal)")
    args = p.parse_args()

    if args.single:
        print(json.dumps(bench_once(args.config, args.steps, args.warmup, args.optimizer, args.micro)))
        return

    results = []
    for flag in ("0", "1"):
        env = dict(os.environ)
        env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = flag
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            args.config,
            "--steps",
            str(args.steps),
            "--warmup",
            str(args.warmup),
            "--single",
        ]
        if args.optimizer:
            cmd += ["--optimizer", args.optimizer]
        if args.micro:
            cmd += ["--micro", str(args.micro)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            results.append({"aotriton_experimental": flag, "error": proc.stderr.strip()[-500:]})
        else:
            lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            results.append(json.loads(lines[-1]))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
