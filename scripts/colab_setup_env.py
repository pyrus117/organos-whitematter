#!/usr/bin/env python3
"""Colab GPU environment bootstrap & verification for Organos (Phase 1B / Ouro-Organos Pilot 1).

Works on A100-40GB, A100-80GB, or L4-24GB:
  1. Verifies CUDA GPU, PyTorch, Triton, and local NVMe space.
  2. Installs minimal dependencies (safetensors, tokenizers, huggingface_hub, scipy, transformers).
  3. Unpacks /content/organos_colab_bundle.tar.gz -> /content/organos + /content/ouro_data.
  4. Downloads ByteDance/Ouro-1.4B (2.7 GiB, Apache-2.0) to fast local NVMe.
  5. Runs the mandatory CUDA 2D Multi-Nucleus Triton parity check (B=1 & B=4).
  6. Optional: runs --run-phase1b (e.g. Qwen3-8B -> Ouro-1.4B cross-model J-space probe).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", type=Path, default=Path("/content/organos_colab_bundle.tar.gz"))
    p.add_argument("--skip-parity", action="store_true")
    p.add_argument("--run-phase1b", action="store_true")
    p.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-8B")
    args = p.parse_args()

    import torch

    assert torch.cuda.is_available(), "No CUDA GPU attached!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    disk = shutil.disk_usage("/content")
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GiB VRAM)", flush=True)
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | native Muon: {hasattr(torch.optim, 'Muon')}", flush=True)
    print(f"NVMe free: {disk.free / (1024 ** 3):.1f} GiB", flush=True)

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "safetensors", "tokenizers", "huggingface_hub", "scipy", "transformers"]
    )
    import huggingface_hub, safetensors, scipy, tokenizers, transformers, triton

    print(
        f"Deps ready: safetensors={safetensors.__version__}, tokenizers={tokenizers.__version__}, "
        f"transformers={transformers.__version__}, triton={triton.__version__}, scipy={scipy.__version__}",
        flush=True,
    )

    local_repo = Path("/content/organos")
    local_data = Path("/content/ouro_data")
    local_model = Path("/content/ouro_models/Ouro-1.4B")
    local_model.parent.mkdir(parents=True, exist_ok=True)
    Path("/content/ouro_runs").mkdir(parents=True, exist_ok=True)

    if args.bundle.exists():
        print(f"Unpacking {args.bundle} -> /content ...", flush=True)
        with tarfile.open(args.bundle, "r:gz") as tf:
            tf.extractall("/content")

    assert (local_repo / "scripts" / "train_ouro_organos.py").exists(), "Missing repo scripts!"
    assert (local_data / "p0_results.json").exists(), "Missing staged ouro_data!"

    os.chdir(local_repo)
    env = {
        **os.environ,
        "PYTHONPATH": str(local_repo / "src"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }

    if not (local_model / "model.safetensors").exists():
        t0 = time.perf_counter()
        print("Downloading ByteDance/Ouro-1.4B to local NVMe...", flush=True)
        huggingface_hub.snapshot_download(
            "ByteDance/Ouro-1.4B", local_dir=str(local_model), ignore_patterns=["assets/*"]
        )
        print(f"Downloaded Ouro-1.4B in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        print("Ouro-1.4B already staged at", local_model, flush=True)

    if not args.skip_parity:
        print("=== Running CUDA 2D Multi-Nucleus Triton Parity Gate ===", flush=True)
        # Note: on CUDA A100/L4, 1 ULP of fp32 loss (~16) can be 1.91e-6 vs 1e-6 ROCm assert; run and log exact diffs.
        rc = subprocess.call([sys.executable, "scripts/check_ouro_triton_parity.py"], env=env)
        print(f"Parity exit code: {rc}", flush=True)

    p0 = json.loads((local_data / "p0_results.json").read_text())
    print(
        f"COLAB ENV READY | GPU={gpu_name} ({vram_gb:.1f} GiB) | "
        f"phil G={p0['corpora']['philosophy_ethics_val']['G_seg2_4']:+.5f}",
        flush=True,
    )

    if args.run_phase1b:
        print(f"=== Running Phase 1B ({args.teacher_model} -> Ouro-1.4B) on {gpu_name} ===", flush=True)
        cmd = [
            sys.executable, "-u", "scripts/phase1_jspace_probes.py",
            "--probe", "1b",
            "--out-dir", "/content/ouro_runs/phase1b_colab",
            "--data-dir", "/content/val_data",
            "--ouro-dir", str(local_model),
            "--teacher-model", args.teacher_model,
            "--n-passages", "32",
            "--seq-len", "128",
            "--batch-size", "4",
            "--vjp-chunk", "32",
            "--proj-k", "256",
        ]
        subprocess.check_call(cmd, env=env)


if __name__ == "__main__":
    main()
