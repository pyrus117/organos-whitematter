#!/usr/bin/env python3
"""CLI entrypoint for training an Organos experiment."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

from organos.config import load_config
from organos.train import run_training


def main() -> None:
    p = argparse.ArgumentParser(description="Train an Organos model.")
    p.add_argument("--config", required=True, help="Path to JSON experiment config")
    p.add_argument("--out", required=True, help="Output directory for logs, ckpt.pt, results.json")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default=None, help="Override train.data_dir")
    p.add_argument("--tokens", type=int, default=None, help="Override train.tokens")
    p.add_argument("--eval-tokens", type=int, default=None, help="Override train.eval_tokens")
    p.add_argument("--max-steps", type=int, default=None, help="Stop early after N steps")
    p.add_argument("--lr", type=float, default=None, help="Override train.lr")
    p.add_argument("--weight-decay", type=float, default=None, help="Override train.weight_decay")
    p.add_argument("--micro-lr-mult", type=float, default=None, help="Override train.micro_lr_mult")
    p.add_argument("--micro", type=int, default=None, help="Override train.micro")
    p.add_argument("--optimizer", choices=("adamw", "muon"), default=None)
    p.add_argument("--lr-schedule", choices=("cosine", "wsd"), default=None)
    p.add_argument("--sample-mode", choices=("random", "epoch"), default=None)
    p.add_argument("--init-from", default=None, help="Load model weights/buffers from ckpt.pt (e.g. WSD cooldown branch)")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default=None)
    p.add_argument("--device", default=None, help="cuda / cpu")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile")
    args = p.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg.train
    overrides = {}
    if args.data_dir is not None:
        overrides["data_dir"] = args.data_dir
    if args.tokens is not None:
        overrides["tokens"] = args.tokens
    if args.eval_tokens is not None:
        overrides["eval_tokens"] = args.eval_tokens
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.weight_decay is not None:
        overrides["weight_decay"] = args.weight_decay
    if args.micro_lr_mult is not None:
        overrides["micro_lr_mult"] = args.micro_lr_mult
    if args.micro is not None:
        overrides["micro"] = args.micro
    if args.optimizer is not None:
        overrides["optimizer"] = args.optimizer
    if args.lr_schedule is not None:
        overrides["lr_schedule"] = args.lr_schedule
    if args.sample_mode is not None:
        overrides["sample_mode"] = args.sample_mode
    if args.init_from is not None:
        overrides["init_from"] = args.init_from
    if args.precision is not None:
        overrides["precision"] = args.precision
    if args.compile:
        overrides["compile_model"] = True
    if overrides:
        cfg = replace(cfg, train=replace(tcfg, **overrides))

    summary = run_training(cfg, out_dir=args.out, seed=args.seed, device_str=args.device, max_steps=args.max_steps)
    print(json.dumps({k: v for k, v in summary.items() if k != "val_history"}, indent=2))


if __name__ == "__main__":
    main()
