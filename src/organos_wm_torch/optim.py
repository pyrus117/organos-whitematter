"""PyTorch ROCm/CUDA Optimizer Suite for Organos-WM (Muon2D + BatchedMuon3D + AdamW HEADLOW + Linear-to-Zero).

Reuses the proven RX 9060 XT BatchedMuon3D & Muon2D implementations from `organos.optim`
with exact leaf routing matching `organos_wm/optim.py`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from organos.optim import BatchedMuon3D, Muon2D
from organos_wm_torch.config import WMTorchTrainConfig


def lr_schedule_linear(
    step: int,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.0,
) -> float:
    w = float(max(1, warmup_steps))
    tot = float(max(warmup_steps + 1, total_steps))
    if step < warmup_steps:
        return peak_lr * ((step + 1.0) / w)
    prog = min(1.0, max(0.0, (step - w) / max(1.0, tot - w)))
    min_lr = peak_lr * min_lr_ratio
    return peak_lr + (min_lr - peak_lr) * prog


def lr_schedule_wsd(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule: linear warmup, constant peak, linear decay over final `decay_steps`."""
    w = max(0, int(warmup_steps))
    tot = max(w + 1, int(total_steps))
    dec = max(1, min(int(decay_steps), tot - w))
    decay_start = tot - dec
    if w > 0 and step < w:
        return peak_lr * (float(step + 1) / float(w))
    if step < decay_start:
        return peak_lr
    prog = min(1.0, max(0.0, float(step - decay_start) / float(dec)))
    min_lr = peak_lr * min_lr_ratio
    return peak_lr + (min_lr - peak_lr) * prog


def classify_param(name: str, p: torch.Tensor, tcfg: WMTorchTrainConfig) -> tuple[str, float, float]:
    """Return `(opt_kind, lr_mult, weight_decay)` matching `organos_wm/optim.py`."""
    wd = float(tcfg.weight_decay)
    am = float(tcfg.adam_mult)
    hm = float(tcfg.head_lr_mult)
    lm = float(tcfg.limbic_lr_mult)

    top = name.split(".")[0]
    leaf = name.split(".")[-1]

    if top in (
        "embed",
        "bigram_table",
        "dummy_emb",
        "mask_emb",
        "diff_t_w1",
        "diff_t_b1",
        "diff_t_w2",
        "diff_t_to_theme",
        "intero_w1",
        "intero_b1",
        "intero_to_limbic",
        "intero_to_theme",
        "intero_to_loop",
        "pass_emb",
        "loop_gain",
        "loop_gate_bias",
        "final_norm",
    ):
        return ("adamw", am, 0.0)
    if top == "head":
        return ("adamw", hm, 0.0)
    if top in ("bigram_proj", "loop_gate"):
        return ("muon2d", 1.0, wd)
    if top == "bigram_gate":
        return ("adamw", am, 0.0)

    if top == "wm_pool":
        if leaf in ("k_proj", "v_proj", "c_proj") and p.ndim == 3:
            return ("batched_muon3d", 1.0, wd)
        return ("adamw", am, 0.0)

    if top == "limbic":
        if leaf in ("w_fast_in", "w_out_fast", "w_slow_in", "w_out_slow", "q_down", "w_dec_down", "w_lat_down") and p.ndim == 2:
            return ("muon2d", lm, wd)
        return ("adamw", am * lm, 0.0)

    if leaf in ("qk_gain_logit", "theme_gate", "moe_gate_w", "moe_limbic_gate_w"):
        return ("adamw", am, 0.0)
    if p.ndim == 3:
        return ("batched_muon3d", 1.0, wd)
    if p.ndim == 2:
        return ("muon2d", 1.0, wd)
    return ("adamw", am, 0.0)


def build_optimizers(model: nn.Module, tcfg: WMTorchTrainConfig) -> list[torch.optim.Optimizer]:
    """Build `[Muon2D, BatchedMuon3D, AdamW]` with `lr_mult` tagged on every param group."""
    buckets: dict[tuple[str, float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = classify_param(name, p, tcfg)
        buckets.setdefault(key, []).append(p)

    muon2d_groups = []
    muon3d_groups = []
    adamw_groups = []
    for (kind, mult, wd), params in buckets.items():
        grp = {"params": params, "lr": tcfg.peak_lr * mult, "lr_mult": mult, "weight_decay": wd}
        if kind == "muon2d":
            muon2d_groups.append(grp)
        elif kind == "batched_muon3d":
            muon3d_groups.append(grp)
        else:
            adamw_groups.append(grp)

    opts: list[torch.optim.Optimizer] = []
    if muon2d_groups:
        opts.append(
            Muon2D(
                muon2d_groups,
                lr=tcfg.peak_lr,
                weight_decay=tcfg.weight_decay,
                momentum=tcfg.muon_momentum,
                ns_steps=tcfg.muon_ns_steps,
                adjust_lr_fn="match_rms_adamw",
            )
        )
    if muon3d_groups:
        opts.append(
            BatchedMuon3D(
                muon3d_groups,
                lr=tcfg.peak_lr,
                weight_decay=tcfg.weight_decay,
                momentum=tcfg.muon_momentum,
                ns_steps=tcfg.muon_ns_steps,
                adjust_lr_fn="match_rms_adamw",
            )
        )
    if adamw_groups:
        opts.append(
            torch.optim.AdamW(
                adamw_groups,
                lr=tcfg.peak_lr * tcfg.adam_mult,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.0,
            )
        )
    return opts


def set_optimizers_lr(opts: list[torch.optim.Optimizer], base_lr: float) -> None:
    for opt in opts:
        for grp in opt.param_groups:
            grp["lr"] = base_lr * float(grp.get("lr_mult", 1.0))
