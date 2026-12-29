"""Evaluate the final wm50m BF16 checkpoint on the 5 validation domains, on CPU (or any JAX backend).

Why this exists: the TPU run skipped its final 5-domain validation because `val_*.bin` was not staged on the VM.
This script reads the same final checkpoint and the same validation windows, with the same loss function.

Usage (JAX and NumPy only):
  PYTHONPATH=src python scripts/wm50m_eval_cpu.py --ckpt final.pkl --data-dir DIR_WITH_val_bins \
      --seq-len 16384 --batch-size 1 --batches 16 --out result.json

`--seq-len` below 16384 gives a valid but different measurement from the planned T=16384 eval, so the
result file records the T it used. Window starts are contiguous and deterministic (same as the trainer).
Known difference from the trainer's own eval: the weights here are the BF16-rounded final weights, not the
live float32 weights.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from organos_wm.config import WMConfig
from organos_wm.model import compute_loss_and_diags
from organos_wm.train_tpu import DOMAINS, load_val_windows


def _from_bf16_u16(tree):
    def conv(a):
        a = np.asarray(a)
        if a.dtype == np.uint16:
            return jnp.asarray(a).view(jnp.bfloat16).astype(jnp.float32)
        return jnp.asarray(a)

    return jax.tree_util.tree_map(conv, tree)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--batches", type=int, default=16, help="batches per domain (trainer default 16)")
    ap.add_argument("--domains", type=str, default=",".join(DOMAINS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    with open(args.ckpt, "rb") as f:
        ck = pickle.load(f)
    if ck.get("params_dtype") != "bf16_u16":
        print(f"unexpected params_dtype {ck.get('params_dtype')!r}", file=sys.stderr)
        return 2
    cfg = replace(WMConfig(**ck["cfg"]), seq_len=args.seq_len, compute_dtype="float32")
    params = _from_bf16_u16(ck["params"])
    aux = _from_bf16_u16(ck["aux_state"])
    print(f"loaded step={ck['step']} backend={jax.default_backend()} T={args.seq_len} bs={args.batch_size}", flush=True)

    loss_fn = jax.jit(lambda p, a, x, y: compute_loss_and_diags(p, a, x, y, cfg)[0])
    out: dict[str, object] = {}
    means = []
    for dom in args.domains.split(","):
        path = args.data_dir / f"val_{dom}.bin"
        if not path.exists():
            print(f"missing {path}", file=sys.stderr)
            return 3
        batches = load_val_windows(path, args.batch_size, args.seq_len, args.batches)
        losses = []
        t0 = time.time()
        for i, (x, y) in enumerate(batches):
            loss = float(loss_fn(params, aux, jnp.asarray(x), jnp.asarray(y)))
            if not np.isfinite(loss):
                print(f"non-finite loss in {dom} batch {i}", file=sys.stderr)
                return 4
            losses.append(loss)
            print(f"  {dom} batch {i + 1}/{len(batches)} loss={loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
        out[dom] = float(np.mean(losses))
        means.append(out[dom])
        print(f"{dom}: {out[dom]:.4f}", flush=True)
    out["mean_5dom"] = float(np.mean(means))
    result = {
        "step": int(ck["step"]),
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "batches_per_domain": args.batches,
        "windows_per_domain": [len(load_val_windows(args.data_dir / f"val_{d}.bin", args.batch_size, args.seq_len, args.batches)) * args.batch_size for d in args.domains.split(",")],
        "weights": "final bf16-rounded, evaluated in float32",
        "val": out,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["val"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
