"""Optimizer setup for Organos: AdamW, PyTorch 2.14 Muon, and BatchedMuon3D for Mode B micro-nets."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from organos.config import TrainConfig


_NO_DECAY_PREFIXES = ("embed.", "head.", "loop_gain")
_MUON_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _batched_zeropower_via_newtonschulz(
    grad: torch.Tensor,
    ns_coefficients: tuple[float, float, float] = _MUON_NS_COEFFS,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization on a 3D bank (M, R, C)."""
    a, b, c = ns_coefficients
    x = grad.to(dtype=torch.bfloat16, copy=True)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp(min=eps))
    for _ in range(ns_steps):
        gram = torch.bmm(x, x.transpose(-2, -1))
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, gram_update, x, beta=a, alpha=1.0)
    if transposed:
        x = x.transpose(-2, -1).contiguous()
    return x


class BatchedMuon3D(torch.optim.Optimizer):
    """Exact per-expert Muon for 3D specialist weight banks (M, R, C) in a single batched bmm.

    Matches PyTorch 2.14's `torch.optim.Muon(..., adjust_lr_fn="match_rms_adamw")` on every active
    expert slice while skipping dormant experts (exact zero gradient -> untouched weights & momentum).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _MUON_NS_COEFFS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coeffs = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adj = group["adjust_lr_fn"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim != 3:
                    raise ValueError(f"BatchedMuon3D expects 3D weight bank (M, R, C), got {tuple(grad.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]

                # Only update experts that actually woke up in this step
                active = grad.abs().amax(dim=(-2, -1)) > 0.0
                if not active.any():
                    continue
                mask = active.view(-1, 1, 1)

                buf.copy_(torch.where(mask, buf.lerp(grad, 1.0 - mom), buf))
                update = grad.lerp(buf, mom) if nesterov else buf
                ortho = _batched_zeropower_via_newtonschulz(update, ns_coeffs, ns_steps, eps).to(p.dtype)

                r, c = p.shape[1], p.shape[2]
                if adj == "match_rms_adamw":
                    adjusted_lr = lr * 0.2 * math.sqrt(max(r, c))
                elif adj == "original":
                    adjusted_lr = lr * math.sqrt(max(1.0, r / c))
                else:
                    adjusted_lr = lr

                if wd != 0.0:
                    decay = torch.where(mask, 1.0 - lr * wd, 1.0).to(p.dtype)
                    p.mul_(decay)
                p.add_(torch.where(mask, ortho, torch.zeros_like(ortho)), alpha=-adjusted_lr)

        return loss


class Muon2D(torch.optim.Optimizer):
    """Pure-PyTorch 2D Muon fallback matching PyTorch 2.9+/2.14 torch.optim.Muon(adjust_lr_fn='match_rms_adamw').

    Used automatically when running on older Colab/CUDA PyTorch builds that lack native `torch.optim.Muon`.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = _MUON_NS_COEFFS,
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
    ) -> None:
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            mom = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coeffs = group["ns_coefficients"]
            eps = float(group["eps"])
            ns_steps = int(group["ns_steps"])
            adj = group["adjust_lr_fn"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.ndim != 2:
                    raise ValueError(f"Muon2D expects 2D weight matrix, got {tuple(grad.shape)}")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1.0 - mom)
                update = grad.lerp(buf, mom) if nesterov else buf
                ortho = _batched_zeropower_via_newtonschulz(
                    update.unsqueeze(0), ns_coeffs, ns_steps, eps
                ).squeeze(0).to(p.dtype)
                r, c = p.shape[0], p.shape[1]
                if adj == "match_rms_adamw":
                    adjusted_lr = lr * 0.2 * math.sqrt(max(r, c))
                elif adj == "original":
                    adjusted_lr = lr * math.sqrt(max(1.0, r / c))
                else:
                    adjusted_lr = lr
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho, alpha=-adjusted_lr)
        return loss


def build_optimizers(model: nn.Module, tcfg: TrainConfig) -> list[torch.optim.Optimizer]:
    """Create optimizer(s) with base lr_mult recorded on every param group for LR scheduling."""
    l_mult = float(tcfg.limbic_lr_mult)
    m_mult = l_mult if tcfg.micro_lr_mult is None else float(tcfg.micro_lr_mult)

    if tcfg.optimizer == "adamw":
        groups = []
        buckets: dict[tuple[bool, float], list[nn.Parameter]] = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_decay = p.dim() >= 2 and not name.startswith(_NO_DECAY_PREFIXES)
            if name.startswith("limbic.micro_bank."):
                mult = m_mult
            elif name.startswith("limbic.") or name.endswith(".theme_gate"):
                mult = l_mult
            else:
                mult = 1.0
            buckets.setdefault((is_decay, mult), []).append(p)
        for (is_decay, mult), params in buckets.items():
            groups.append(
                {
                    "params": params,
                    "lr": tcfg.lr * mult,
                    "weight_decay": tcfg.weight_decay if is_decay else 0.0,
                    "lr_mult": mult,
                }
            )
        return [torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8)]

    if tcfg.optimizer == "muon":
        muon_cls = torch.optim.Muon if hasattr(torch.optim, "Muon") else Muon2D
        mat_cortex, mat_limbic = [], []
        limbic_3d: list[nn.Parameter] = []
        micro_3d: list[nn.Parameter] = []
        rest_cortex, rest_limbic, rest_micro = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_micro = name.startswith("limbic.micro_bank.") or name.startswith("micro_bank.")
            is_limbic = (
                (name.startswith("limbic.") and not is_micro)
                or name.endswith(".theme_gate")
                or name in ("theme_gate", "pass_gate_raw", "w_lat", "w_in.weight", "w_out.weight", "decay_log", "decay_logit")
            )
            if is_micro and p.dim() == 3 and tcfg.micro_muon:
                micro_3d.append(p)
            elif is_limbic and p.dim() == 3:
                # Multi-nucleus block-diagonal w_lat of shape (G, M, M)
                limbic_3d.append(p)
            elif p.dim() == 2 and not name.startswith(_NO_DECAY_PREFIXES):
                (mat_limbic if is_limbic else mat_cortex).append(p)
            elif is_micro:
                rest_micro.append(p)
            elif is_limbic:
                rest_limbic.append(p)
            else:
                rest_cortex.append(p)

        opts: list[torch.optim.Optimizer] = []
        muon_groups = []
        if mat_cortex:
            muon_groups.append({"params": mat_cortex, "lr": tcfg.lr, "weight_decay": tcfg.weight_decay, "lr_mult": 1.0})
        if mat_limbic:
            muon_groups.append(
                {"params": mat_limbic, "lr": tcfg.lr * l_mult, "weight_decay": tcfg.weight_decay, "lr_mult": l_mult}
            )
        if muon_groups:
            muon = muon_cls(muon_groups, lr=tcfg.lr, weight_decay=tcfg.weight_decay, adjust_lr_fn="match_rms_adamw")
            for g, spec in zip(muon.param_groups, muon_groups):
                g["lr_mult"] = spec["lr_mult"]
            opts.append(muon)

        batched3d_groups = []
        if limbic_3d:
            batched3d_groups.append(
                {"params": limbic_3d, "lr": tcfg.lr * l_mult, "weight_decay": tcfg.weight_decay, "lr_mult": l_mult}
            )
        if micro_3d:
            batched3d_groups.append(
                {"params": micro_3d, "lr": tcfg.lr * m_mult, "weight_decay": tcfg.weight_decay, "lr_mult": m_mult}
            )
        if batched3d_groups:
            b3d_opt = BatchedMuon3D(
                batched3d_groups,
                lr=tcfg.lr * l_mult,
                weight_decay=tcfg.weight_decay,
                adjust_lr_fn="match_rms_adamw",
            )
            for g, spec in zip(b3d_opt.param_groups, batched3d_groups):
                g["lr_mult"] = spec["lr_mult"]
            opts.append(b3d_opt)

        adam_groups = []
        if rest_cortex:
            adam_groups.append(
                {
                    "params": rest_cortex,
                    "lr": tcfg.lr * tcfg.adam_mult,
                    "weight_decay": 0.0,
                    "lr_mult": tcfg.adam_mult,
                }
            )
        if rest_limbic:
            mult = tcfg.adam_mult * l_mult
            adam_groups.append({"params": rest_limbic, "lr": tcfg.lr * mult, "weight_decay": 0.0, "lr_mult": mult})
        if rest_micro:
            mult = tcfg.adam_mult * m_mult
            adam_groups.append({"params": rest_micro, "lr": tcfg.lr * mult, "weight_decay": 0.0, "lr_mult": mult})
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, betas=(0.9, 0.95), eps=1e-8))
        return opts

    raise ValueError(f"unknown optimizer {tcfg.optimizer!r}; expected 'adamw' or 'muon'")
