"""Organos Limbic Layer (Mode A): leaky decay, threshold firing, and lateral theme spreading.

Three learning candidates sharing one clean interface:
  1. SurrogateLIFLimbic   ("lif_surrogate"): end-to-end surrogate-gradient recurrent LIF
  2. HebbianOjaLimbic     ("hebbian_oja"):   pure local Hebbian/Oja plasticity (zero backprop into graph)
  3. HybridAssociativeLimbic ("hybrid"):     learned slow weights + fast within-sequence associative spreading

All three preserve Nate's non-negotiables:
  - Strict causality (position t sees only <= t)
  - Per-token leaky decay (weak repeated noise fades out)
  - Hard threshold firing (0..M variable active themes per token; no forced top-k)
  - Zero-diagonal lateral theme-to-theme threshold connections (spreading activation)
  - Gentle homeostatic threshold tracking so theme nodes neither die nor fire constantly
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from organos.config import ModelConfig
from organos.limbic_triton import (
    HAS_TRITON,
    dense_leaky_recurrence_triton,
    hebbian_recurrence_triton,
    hybrid_recurrence_triton,
    triton_limbic_available,
)


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


class _FastSigmoidSpike(torch.autograd.Function):
    """Hard Heaviside threshold forward (0 or 1), smooth fast-sigmoid surrogate backward."""

    @staticmethod
    def forward(ctx, diff: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(diff)
        ctx.alpha = alpha
        return (diff > 0.0).to(diff.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (diff,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + alpha * diff.abs()
        surrogate = alpha / (2.0 * denom * denom)
        return grad_output * surrogate, None


def surrogate_spike(diff: torch.Tensor, alpha: float = 4.0) -> torch.Tensor:
    return _FastSigmoidSpike.apply(diff, alpha)


class _JumpReLU(torch.autograd.Function):
    """Hard-thresholded bounded graded firing: 0 if u <= theta else 0.1 + 0.9 * tanh(u - theta).

    Forward is strictly zero below threshold (true sparse threshold activation) and smoothly graded
    in (0.1, 1.0] above it so long 512-step recurrent lateral loops can never explode.
    Backward passes gradient through active units AND adds a smooth surrogate slope near threshold.
    """

    @staticmethod
    def forward(ctx, diff: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.save_for_backward(diff)
        ctx.alpha = alpha
        active = diff > 0.0
        return torch.where(active, 0.1 + 0.9 * torch.tanh(diff.clamp_min(0.0)), torch.zeros_like(diff))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (diff,) = ctx.saved_tensors
        alpha = ctx.alpha
        active = (diff > 0.0).to(diff.dtype)
        th = torch.tanh(diff.clamp_min(0.0))
        active_grad = active * (0.9 * (1.0 - th * th))
        denom = 1.0 + alpha * diff.abs()
        gate_surrogate = 0.1 * alpha / (2.0 * denom * denom)
        return grad_output * (active_grad + gate_surrogate), None


def jump_relu(diff: torch.Tensor, alpha: float = 4.0) -> torch.Tensor:
    return _JumpReLU.apply(diff, alpha)


class MicroNetBank(nn.Module):
    """Mode B: sparse event-driven bank of specialist micro-nets woken only when thresholds fire.

    Each theme node m owns a tiny 2-layer FFN (d_model -> micro_hidden -> theme_dim).
    Zero compute is spent on dormant micro-nets, and zero tokens are dropped (no fixed top-k).
    """

    def __init__(self, n_nodes: int, d_model: int, micro_hidden: int, theme_dim: int, target_rate: float):
        super().__init__()
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.micro_hidden = micro_hidden
        self.theme_dim = theme_dim
        self.w1 = nn.Parameter(torch.empty(n_nodes, d_model, micro_hidden))
        self.w2 = nn.Parameter(torch.empty(n_nodes, micro_hidden, theme_dim))
        with torch.no_grad():
            # Draw w2 before w1 so arms differing only in micro_d_in (e.g. token vs token_and_ema) share identical w2
            expected_active = max(1.0, n_nodes * target_rate)
            nn.init.normal_(self.w2, mean=0.0, std=1.0 / math.sqrt(micro_hidden * expected_active))
            nn.init.normal_(self.w1, mean=0.0, std=1.0 / math.sqrt(d_model))

    def forward(self, h: torch.Tensor, s_seq: torch.Tensor) -> torch.Tensor:
        out_dtype = h.dtype
        b, t, d = h.shape
        n = b * t
        # Run tiny per-expert squared-leaky-ReLU GEMMs in fp32: weights already live in fp32 (eliminates
        # 2*M per-step casts), preserves squared-activation precision, and avoids ROCm gfx1200 bf16
        # skinny-GEMM (hidden=32, d_in=768) GCVM_L2_PROTECTION_FAULT page faults.
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_flat = h.float().reshape(n, d)
            s_flat = s_seq.float().reshape(n, self.n_nodes)
            out = torch.zeros(n, self.theme_dim, device=h.device, dtype=torch.float32)

            # Single gather + sort across all M micro-nets (1 sync instead of M syncs on GPU)
            pos_idx, node_idx = (s_flat > 0.0).nonzero(as_tuple=True)
            if pos_idx.numel() == 0:
                return out.to(out_dtype).view(b, t, self.theme_dim)
            order = node_idx.argsort(stable=True)
            pos_sorted = pos_idx[order]
            counts = torch.bincount(node_idx, minlength=self.n_nodes).tolist()

            offset = 0
            for m, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                idx = pos_sorted[offset : offset + cnt]
                offset += cnt
                hm = h_flat.index_select(0, idx)
                w1_m = self.w1[m].float()
                w2_m = self.w2[m].float()
                hid = F.leaky_relu(hm @ w1_m, negative_slope=0.5).square()
                ym = hid @ w2_m
                wm = s_flat[idx, m : m + 1]
                out.index_add_(0, idx, ym * wm)

        return out.to(out_dtype).view(b, t, self.theme_dim)


def _build_causal_ema_matrix(ctx: int, decay: float, exclusive: bool) -> torch.Tensor:
    """Build strictly causal lower-triangular bias-corrected EMA matrix of shape (ctx, ctx)."""
    if not (0.0 < decay < 1.0):
        raise ValueError(f"limbic_micro_ema_decay must be in (0, 1), got {decay}")
    pos = torch.arange(ctx, dtype=torch.float32)
    diff = pos[:, None] - pos[None, :] - (1.0 if exclusive else 0.0)
    mask = diff >= 0.0
    w = torch.where(mask, torch.pow(decay, diff.clamp_min(0.0)), torch.zeros_like(diff))
    denom = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return w / denom


_LOG_ONE_MINUS_MIN = math.log(1.0 - 0.9995)  # beta <= 0.9995 (half-life ~1,386 tokens)
_LOG_ONE_MINUS_MAX = math.log(1.0 - 0.05)    # beta >= 0.05


def _init_decays(cfg: ModelConfig) -> torch.Tensor:
    """Create per-node leaky decays spanning [decay_min, decay_max] with log-spaced half-lives.

    When limbic_nuclei > 1, the full fast-to-slow decay spectrum is repeated inside every nucleus
    so fast stimulus nodes can laterally wake slow persistent theme nodes within each nucleus.
    """
    n_nuclei = int(cfg.limbic_nuclei)
    if n_nuclei < 1 or cfg.limbic_nodes % n_nuclei != 0:
        raise ValueError(
            f"limbic_nodes ({cfg.limbic_nodes}) must be divisible by limbic_nuclei ({n_nuclei}) >= 1"
        )
    m_per = cfg.limbic_nodes // n_nuclei
    d_min, d_max = float(cfg.limbic_decay_min), float(cfg.limbic_decay_max)
    if d_min == d_max:
        val = float(cfg.limbic_decay) if d_min == 0.85 else d_min
        if not (0.0 < val < 1.0):
            raise ValueError(f"invalid decay {val}")
        return torch.full((cfg.limbic_nodes,), val, dtype=torch.float32).clamp(0.05, 0.9995)
    if not (0.0 < d_min < d_max < 1.0):
        raise ValueError(f"invalid decay range [{d_min}, {d_max}]")
    # Log-space (1 - beta) so fast, medium, and slow timescales are evenly represented
    one_minus = torch.logspace(math.log10(1.0 - d_min), math.log10(1.0 - d_max), m_per)
    per_nuc = (1.0 - one_minus).clamp(0.05, 0.9995)
    return per_nuc.repeat(n_nuclei) if n_nuclei > 1 else per_nuc


def _validate_decay_param(decay_param: str, betas: torch.Tensor) -> None:
    if decay_param not in ("sigmoid", "log"):
        raise ValueError(f"limbic_decay_param must be 'sigmoid' or 'log', got {decay_param!r}")
    if decay_param == "sigmoid" and float(betas.max().item()) > 0.9845:
        raise ValueError(
            f"limbic_decay_param='sigmoid' caps beta below 0.985 (requested max={float(betas.max().item()):.5f}); "
            "set limbic_decay_param='log' for slow decays up to 0.9995"
        )


class BaseLimbic(nn.Module):
    """Common buffers, Mode A/B readout, and diagnostics shared by all limbic learning candidates."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.limbic_nodes <= 1:
            raise ValueError(f"limbic_nodes must be > 1, got {cfg.limbic_nodes}")
        if cfg.limbic_nuclei < 1 or cfg.limbic_nodes % cfg.limbic_nuclei != 0:
            raise ValueError(
                f"limbic_nodes ({cfg.limbic_nodes}) must be divisible by limbic_nuclei ({cfg.limbic_nuclei}) >= 1"
            )
        if cfg.theme_dim <= 0:
            raise ValueError(f"theme_dim must be > 0 for limbic models, got {cfg.theme_dim}")
        if cfg.limbic_mode not in ("mode_a", "mode_b"):
            raise ValueError(f"limbic_mode must be 'mode_a' or 'mode_b', got {cfg.limbic_mode!r}")
        if cfg.limbic_micro_input not in ("token", "ema", "token_and_ema"):
            raise ValueError(
                f"limbic_micro_input must be 'token', 'ema', or 'token_and_ema', got {cfg.limbic_micro_input!r}"
            )
        self.d_model = cfg.d_model
        self.n_nodes = cfg.limbic_nodes
        self.n_nuclei = int(cfg.limbic_nuclei)
        self.nodes_per_nucleus = self.n_nodes // self.n_nuclei
        if self.nodes_per_nucleus <= 1:
            raise ValueError(f"nodes_per_nucleus must be > 1, got {self.nodes_per_nucleus}")
        self.theme_dim = cfg.theme_dim
        self.limbic_mode = cfg.limbic_mode
        self.micro_input = cfg.limbic_micro_input
        self.micro_ema_decay = float(cfg.limbic_micro_ema_decay)
        self.target_rate = cfg.limbic_target_rate
        self.homeo_lr = cfg.limbic_homeo_lr
        self.lateral_scale = cfg.limbic_lateral_scale
        self.reset_scale = cfg.limbic_reset_scale
        self.detach_router = bool(cfg.limbic_detach_router)

        self.register_buffer("theta", torch.full((self.n_nodes,), float(cfg.limbic_threshold)))
        self.register_buffer("ema_rate", torch.full((self.n_nodes,), float(cfg.limbic_target_rate)))
        self.register_buffer("diag_mask", 1.0 - torch.eye(self.nodes_per_nucleus))

        # Mode A: static theme readout matrix; Mode B: threshold-woken specialist micro-net bank
        if self.limbic_mode == "mode_a":
            self.w_out: nn.Linear | None = nn.Linear(self.n_nodes, self.theme_dim, bias=False)
            self.micro_bank: MicroNetBank | None = None
            with torch.no_grad():
                expected_active = max(1.0, self.n_nodes * self.target_rate)
                nn.init.normal_(self.w_out.weight, mean=0.0, std=1.0 / math.sqrt(expected_active))
        else:
            self.w_out = None
            micro_d_in = self.d_model * 2 if self.micro_input == "token_and_ema" else self.d_model
            # Isolate MicroNetBank RNG draws so downstream w_in / w_lat init is identical across micro_input arms
            with torch.random.fork_rng(devices=[]):
                self.micro_bank = MicroNetBank(
                    self.n_nodes, micro_d_in, cfg.limbic_micro_hidden, self.theme_dim, self.target_rate
                )
            if self.micro_input != "token":
                ema_w = _build_causal_ema_matrix(
                    cfg.ctx, self.micro_ema_decay, exclusive=(self.micro_input == "token_and_ema")
                )
                self.register_buffer("_micro_ema_w", ema_w, persistent=False)

        # Pending batch accumulators flushed in post_step_update() so micro-batching is invariant
        self._pending_fire_sum: torch.Tensor | None = None
        self._pending_tokens: int = 0
        # Ephemeral per-forward readout context so 2-arg _readout(h, act) hooks stay 100% compatible
        self._ctx_in_mean: torch.Tensor | None = None
        self._ctx_valid_mask: torch.Tensor | None = None

    def _prepare_micro_input(
        self,
        h_norm: torch.Tensor,
        in_mean: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.micro_input == "token":
            return h_norm
        t = h_norm.shape[1]
        with torch.amp.autocast(device_type=h_norm.device.type, enabled=False):
            ema_w = getattr(self, "_micro_ema_w", None)
            if ema_w is None or ema_w.shape[0] < t:
                ema_w = _build_causal_ema_matrix(
                    t, self.micro_ema_decay, exclusive=(self.micro_input == "token_and_ema")
                ).to(device=h_norm.device)
            else:
                ema_w = ema_w[:t, :t]
            h_src = h_norm.float()
            if in_mean is not None:
                h_src = h_src - in_mean.to(device=h_src.device, dtype=torch.float32)
            vm_f = None
            if valid_mask is not None:
                vm_f = valid_mask.to(device=h_src.device, dtype=torch.float32).unsqueeze(-1)
                h_src = h_src * vm_f
            ema = torch.matmul(ema_w.to(device=h_norm.device, dtype=torch.float32), h_src)
            ema_norm = _rms_norm(ema)
            if vm_f is not None:
                ema_norm = ema_norm * vm_f
        ema_out = ema_norm.to(h_norm.dtype)
        if self.micro_input == "ema":
            return ema_out
        return torch.cat((h_norm, ema_out), dim=-1)

    def _readout(
        self,
        h_norm: torch.Tensor,
        act_seq: torch.Tensor,
        in_mean: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.limbic_mode == "mode_a":
            assert self.w_out is not None
            return self.w_out(act_seq.to(self.w_out.weight.dtype))
        assert self.micro_bank is not None
        mean_ctx = self._ctx_in_mean if in_mean is None else in_mean
        mask_ctx = self._ctx_valid_mask if valid_mask is None else valid_mask
        return self.micro_bank(self._prepare_micro_input(h_norm, in_mean=mean_ctx, valid_mask=mask_ctx), act_seq)

    def _call_readout(
        self,
        h_norm: torch.Tensor,
        act_seq: torch.Tensor,
        in_mean: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._ctx_in_mean = in_mean
        self._ctx_valid_mask = valid_mask
        try:
            return self._readout(h_norm, act_seq)
        finally:
            self._ctx_in_mean = None
            self._ctx_valid_mask = None

    def _record_firing(self, fired_mask: torch.Tensor, valid_mask: torch.Tensor | None = None) -> None:
        if not self.training:
            return
        with torch.no_grad():
            ff = fired_mask.detach().float()
            if valid_mask is not None:
                vm = valid_mask.to(device=ff.device, dtype=torch.bool)
                ff = ff * vm.unsqueeze(-1).float()
                n_tok = int(vm.sum().item())
            else:
                n_tok = int(ff.shape[0] * ff.shape[1])
            node_sum = ff.sum(dim=(0, 1))
            if self._pending_fire_sum is None:
                self._pending_fire_sum = node_sum
            else:
                self._pending_fire_sum = self._pending_fire_sum + node_sum
            self._pending_tokens += n_tok

    @torch.no_grad()
    def _update_homeostasis(self) -> None:
        if self._pending_fire_sum is None or self._pending_tokens == 0:
            return
        batch_rate = self._pending_fire_sum / float(self._pending_tokens)
        self.ema_rate.lerp_(batch_rate, 0.1)
        if self.homeo_lr > 0.0:
            # Multiplicative threshold homeostasis adapts smoothly across any potential scale (no 5.0 cap)
            err = self.ema_rate - self.target_rate
            scale = torch.exp((self.homeo_lr * err).clamp(-0.25, 0.25))
            self.theta.mul_(scale).clamp_(0.05, 50.0)
        self._pending_fire_sum = None
        self._pending_tokens = 0

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Apply homeostatic threshold update (and local plasticity in subclasses) once per step."""
        self._update_homeostasis()

    @staticmethod
    def _build_aux(
        fired_final: torch.Tensor,
        fired_direct: torch.Tensor,
        theta: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        with torch.no_grad():
            ff = fired_final.detach().float()
            fd = fired_direct.detach().float()
            if valid_mask is not None:
                vm = valid_mask.to(device=ff.device, dtype=torch.bool)
                vm_f = vm.unsqueeze(-1).float()
                ff = ff * vm_f
                fd = fd * vm_f
                active_per_tok = ff.sum(dim=-1)[vm]
                denom_elems = max(1, int(vm.sum().item()) * ff.shape[-1])
                fire_rate = float(ff.sum().item() / denom_elems)
            else:
                active_per_tok = ff.sum(dim=-1)  # (B, T)
                fire_rate = float(ff.mean().item())
            recruited = ((ff > 0.5) & (fd <= 0.5)).float().sum()
            total_fired = ff.sum().clamp_min(1.0)
            node_counts = ff.sum(dim=(0, 1))  # (M,)
            has_valid = active_per_tok.numel() > 0
            th_f = theta.detach().float()
            clamped = ((th_f <= 0.051) | (th_f >= 49.9)).float().mean().item()
            out: dict[str, Any] = {
                "fire_rate": fire_rate,
                "active_per_token": float(active_per_tok.mean().item()) if has_valid else 0.0,
                "active_min": float(active_per_tok.min().item()) if has_valid else 0.0,
                "active_max": float(active_per_tok.max().item()) if has_valid else 0.0,
                "live_node_share": float((node_counts > 0).float().mean().item()),
                "lateral_share": float((recruited / total_fired).item()),
                "mean_threshold": float(th_f.mean().item()),
                "theta_clamp_share": float(clamped),
                "node_counts": node_counts,
            }
            if beta is not None:
                slow_mask = (beta.detach().float() >= 0.995)
                if slow_mask.any():
                    slow_fired = node_counts[slow_mask].sum()
                    out["slow_fire_share"] = float((slow_fired / total_fired).item())
                else:
                    out["slow_fire_share"] = 0.0
            return out


class SurrogateLIFLimbic(BaseLimbic):
    """Candidate 1: End-to-end Surrogate-Gradient Recurrent LIF with lateral spreading."""

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if self.n_nuclei != 1:
            raise ValueError("SurrogateLIFLimbic currently supports limbic_nuclei == 1 only")
        self.alpha = cfg.limbic_surrogate_alpha
        self.decay_param = str(cfg.limbic_decay_param)
        self.w_in = nn.Linear(self.d_model, self.n_nodes, bias=False)
        self.w_lat = nn.Parameter(torch.empty(self.n_nodes, self.n_nodes))
        betas = _init_decays(cfg)
        _validate_decay_param(self.decay_param, betas)
        if self.decay_param == "log":
            ell = torch.log((1.0 - betas).clamp(1.0 - 0.9995, 1.0 - 0.05))
            self.decay_log: nn.Parameter | None = nn.Parameter(ell)
            self.decay_logit: nn.Parameter | None = None
        else:
            p_init = ((betas - 0.30) / 0.685).clamp(1e-3, 1.0 - 1e-3)
            self.decay_logit = nn.Parameter(torch.log(p_init / (1.0 - p_init)))
            self.decay_log = None
        self._init_limbic(cfg)

    def current_beta(self) -> torch.Tensor:
        if self.decay_param == "log":
            assert self.decay_log is not None
            ell = self.decay_log.float().clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
            return 1.0 - torch.exp(ell)
        assert self.decay_logit is not None
        return 0.30 + 0.685 * torch.sigmoid(self.decay_logit).float()

    def _init_limbic(self, cfg: ModelConfig) -> None:
        with torch.no_grad():
            nn.init.normal_(self.w_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))
            nn.init.normal_(self.w_lat, mean=0.0, std=0.25 / math.sqrt(self.n_nodes))
            self.w_lat.mul_(self.diag_mask)

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._update_homeostasis()
        # Keep w_in rows unit-norm and w_lat diagonal strictly zero under Muon
        self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))
        self.w_lat.mul_(self.diag_mask)
        if self.decay_log is not None:
            self.decay_log.clamp_(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        b, t, _ = x.shape
        vm = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        h = _rms_norm(x)
        if vm is not None:
            h = h * vm.unsqueeze(-1).to(dtype=h.dtype)
        h_router = h.detach() if self.detach_router else h
        inp = self.w_in(h_router).float()  # (B, T, M) computed in one batched GEMM

        beta = self.current_beta()  # (M,)
        # Steady-state AR(1) variance normalization so fast and slow nodes share one threshold scale
        inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5))
        inp = inp * inp_gain
        w_lat = (self.w_lat.float() * self.diag_mask) * (self.lateral_scale / math.sqrt(self.n_nodes))
        theta = self.theta.float()

        u = torch.zeros(b, self.n_nodes, device=x.device, dtype=torch.float32)
        s = torch.zeros(b, self.n_nodes, device=x.device, dtype=torch.float32)

        spikes_out: list[torch.Tensor] = []
        direct_out: list[torch.Tensor] = []

        for step in range(t):
            # Leaky decay + current token input + recurrent lateral from previous step - soft reset
            u = beta * u + inp[:, step] + (s @ w_lat) - (self.reset_scale * theta * s)
            s0 = surrogate_spike(u - theta, self.alpha)
            # 1-hop within-step threshold-gated lateral spreading (only fired themes stimulate neighbors)
            u_spread = u + (s0 @ w_lat)
            s1 = surrogate_spike(u_spread - theta, self.alpha)
            # Differentiable logical OR of direct + laterally recruited spikes
            s = s0 + (1.0 - s0) * s1
            u = u_spread
            spikes_out.append(s)
            direct_out.append(s0)

        s_seq = torch.stack(spikes_out, dim=1)  # (B, T, M)
        d_seq = torch.stack(direct_out, dim=1)
        if vm is not None:
            vm_a = vm.unsqueeze(-1).to(dtype=s_seq.dtype)
            s_seq = s_seq * vm_a
            d_seq = d_seq * vm_a
        self._record_firing(s_seq, valid_mask=vm)

        theme_ctx = self._call_readout(h, s_seq, valid_mask=vm)
        aux = self._build_aux(s_seq, d_seq, theta, valid_mask=vm) if compute_aux else {}
        return theme_ctx, aux


class HebbianOjaLimbic(BaseLimbic):
    """Candidate 2: Pure Local Competitive Hebbian / Oja Associative Graph (zero backprop into graph).

    Input prototypes W_in and lateral theme-to-theme weights W_lat are non-differentiable buffers
    updated solely from local co-firing statistics in post_step_update(). Running-mean input
    centering + Winner-Take-All (WTA) competition + gentle anti-Hebbian repulsion prevent prototype
    collapse while preserving variable threshold firing into the GPU Cortex.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if self.n_nuclei != 1:
            raise ValueError("HebbianOjaLimbic currently supports limbic_nuclei == 1 only")
        self.hebb_lr = float(cfg.limbic_hebb_lr)
        self.trace_decay = float(cfg.limbic_fast_decay)
        self.wta_k = int(cfg.limbic_wta_k)
        self.repel = float(cfg.limbic_repel)
        self.center_mom = float(cfg.limbic_center)

        self.register_buffer("beta", _init_decays(cfg))
        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))

        # Unit-norm theme prototypes (M, d_model) and non-negative lateral graph (M, M)
        w_in = F.normalize(torch.randn(self.n_nodes, self.d_model), dim=-1)
        w_lat = torch.zeros(self.n_nodes, self.n_nodes)
        self.register_buffer("w_in", w_in)
        self.register_buffer("w_lat", w_lat)

        # Pending local plasticity accumulators (flushed once per optimizer step)
        self._pend_proto_num: torch.Tensor | None = None
        self._pend_proto_den: torch.Tensor | None = None
        self._pend_lat_co: torch.Tensor | None = None
        self._pend_in_sum: torch.Tensor | None = None
        self._pend_lat_steps: int = 0

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        b, t, _ = x.shape
        vm = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        with torch.no_grad():
            xf = x.detach().float()
            # Strictly causal branchless centering (zero GPU->CPU sync; respects in_mean_ready buffer)
            if self.center_mom > 0.0:
                xf_centered = torch.where(self.in_mean_ready > 0, xf - self.in_mean.float(), xf)
            else:
                xf_centered = xf
            h = F.normalize(xf_centered, dim=-1)  # (B, T, d_model), unit vectors
            if vm is not None:
                h = h * vm.unsqueeze(-1).float()
            beta = self.beta.float()
            inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-4))
            # Unit-std initial cosine stimulation scaled by steady-state AR(1) factor
            inp = torch.matmul(h, self.w_in.float().T) * (math.sqrt(self.d_model) * inp_gain)
            w_lat = self.w_lat.float() * self.diag_mask
            theta = self.theta.float()

            if triton_limbic_available(x.device, self.n_nodes):
                act_seq, dir_seq, lat_co = hebbian_recurrence_triton(
                    inp,
                    w_lat,
                    beta,
                    theta,
                    lateral_scale=self.lateral_scale,
                    reset_scale=self.reset_scale,
                    trace_decay=self.trace_decay,
                    track_co=self.training,
                )
            else:
                u = torch.zeros(b, self.n_nodes, device=x.device, dtype=torch.float32)
                s = torch.zeros(b, self.n_nodes, device=x.device, dtype=torch.float32)
                trace = torch.zeros(b, self.n_nodes, device=x.device, dtype=torch.float32)

                act_list: list[torch.Tensor] = []
                direct_list: list[torch.Tensor] = []
                lat_co = torch.zeros(self.n_nodes, self.n_nodes, device=x.device, dtype=torch.float32)

                for step in range(t):
                    u = beta * u + inp[:, step] + self.lateral_scale * (s @ w_lat) - self.reset_scale * theta * s
                    # Strictly 0 below threshold; smoothly bounded in (0, 1) above threshold to prevent seizures
                    s0 = torch.tanh(F.relu(u - theta))
                    u_spread = u + self.lateral_scale * (s0 @ w_lat)
                    s = torch.tanh(F.relu(u_spread - theta))
                    u = u_spread

                    if self.training:
                        # Temporal co-firing: recently active themes (trace) -> newly fired themes (s)
                        fired_step = (s > 0.0).float()
                        if vm is not None:
                            fired_step = fired_step * vm[:, step : step + 1].float()
                        lat_co.addmm_(trace.T, fired_step)
                        trace.mul_(self.trace_decay).add_(fired_step)

                    act_list.append(s)
                    direct_list.append((s0 > 0.0).float())

                act_seq = torch.stack(act_list, dim=1)    # (B, T, M), strictly 0 below threshold
                dir_seq = torch.stack(direct_list, dim=1)
            if vm is not None:
                vm_a = vm.unsqueeze(-1).to(dtype=act_seq.dtype)
                act_seq = act_seq * vm_a
                dir_seq = dir_seq * vm_a
            fired_seq = (act_seq > 0.0).float()

            if self.training:
                # Competitive WTA prototype learning: only top-wta_k firing node(s) per token learn x_t
                flat_a = act_seq.reshape(-1, self.n_nodes)     # (N, M) in [0, 1]
                if 0 < self.wta_k < self.n_nodes:
                    top_v, top_i = flat_a.topk(self.wta_k, dim=-1)
                    learn_w = torch.zeros_like(flat_a).scatter_(-1, top_i, top_v)
                else:
                    learn_w = flat_a
                flat_h = h.reshape(-1, self.d_model)           # (N, d) unit vectors
                proto_num = learn_w.T @ flat_h                 # (M, d)
                proto_den = learn_w.sum(dim=0)                 # (M,)
                xf_masked = xf * vm.unsqueeze(-1).float() if vm is not None else xf
                in_sum = xf_masked.reshape(-1, self.d_model).sum(dim=0)
                if self._pend_proto_num is None:
                    self._pend_proto_num = proto_num
                    self._pend_proto_den = proto_den
                    self._pend_lat_co = lat_co
                    self._pend_in_sum = in_sum
                else:
                    self._pend_proto_num = self._pend_proto_num + proto_num
                    assert self._pend_proto_den is not None and self._pend_lat_co is not None
                    assert self._pend_in_sum is not None
                    self._pend_proto_den = self._pend_proto_den + proto_den
                    self._pend_lat_co = self._pend_lat_co + lat_co
                    self._pend_in_sum = self._pend_in_sum + in_sum
                self._pend_lat_steps += int(vm.sum().item()) if vm is not None else b * t

        self._record_firing(fired_seq, valid_mask=vm)
        h_out = _rms_norm(x)
        if vm is not None:
            h_out = h_out * vm.unsqueeze(-1).to(dtype=h_out.dtype)
        ema_mean = (
            self.in_mean * self.in_mean_ready.to(dtype=self.in_mean.dtype) if self.center_mom > 0.0 else None
        )
        theme_ctx = self._call_readout(h_out, act_seq, in_mean=ema_mean, valid_mask=vm)
        aux = self._build_aux(fired_seq, dir_seq, theta, valid_mask=vm) if compute_aux else {}
        return theme_ctx, aux

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._update_homeostasis()
        if self._pend_proto_num is None or self._pend_lat_steps == 0:
            return
        assert self._pend_proto_den is not None and self._pend_lat_co is not None
        assert self._pend_in_sum is not None
        norm_n = float(self._pend_lat_steps)

        # Update strictly causal input mean from completed batch (branchless on GPU)
        if self.center_mom > 0.0:
            batch_mean = self._pend_in_sum / norm_n
            updated_mean = torch.where(
                self.in_mean_ready > 0,
                self.in_mean.lerp(batch_mean, 1.0 - self.center_mom),
                batch_mean,
            )
            self.in_mean.copy_(updated_mean)
            self.in_mean_ready.fill_(1)

        # Bounded competitive WTA update on the unit hypersphere (only winners shift toward x_t)
        fired_nodes = self._pend_proto_den > 1e-6
        if self.hebb_lr > 0.0 and fired_nodes.any():
            mean_x = self._pend_proto_num[fired_nodes] / self._pend_proto_den[fired_nodes, None]
            # Scale step rate gently by share of wins so rare specialists still adapt cleanly
            win_share = (self._pend_proto_den[fired_nodes] / max(1.0, norm_n / self.n_nodes)).clamp_max(1.0)
            step_rate = (self.hebb_lr * win_share)[:, None]
            updated = (1.0 - step_rate) * self.w_in[fired_nodes] + step_rate * mean_x
            self.w_in[fired_nodes] = F.normalize(updated, dim=-1)

        # Gentle anti-Hebbian lateral inhibition between overly similar prototypes (cos > 0.25)
        if self.repel > 0.0:
            gram = (self.w_in @ self.w_in.T) * self.diag_mask
            excess = F.relu(gram - 0.25)
            self.w_in.copy_(F.normalize(self.w_in - self.repel * (excess @ self.w_in), dim=-1))

        # Non-negative lateral Hebbian rule with L1 column homeostasis (sum_i W_lat[i, j] <= 1.0)
        if self.hebb_lr > 0.0:
            co = (self._pend_lat_co / norm_n) * self.diag_mask
            w_new = (self.w_lat * (1.0 - 0.5 * self.hebb_lr) + self.hebb_lr * co).clamp_min(0.0)
            w_new.mul_(self.diag_mask)
            col_l1 = w_new.sum(dim=0, keepdim=True).clamp_min(1.0)
            self.w_lat.copy_(w_new / col_l1)

        self._pend_proto_num = None
        self._pend_proto_den = None
        self._pend_lat_co = None
        self._pend_in_sum = None
        self._pend_lat_steps = 0


class HybridAssociativeLimbic(BaseLimbic):
    """Candidate 3: Slow learned limbic graph + fast within-sequence Hebbian lateral spreading.

    Combines end-to-end differentiable JumpReLU threshold nodes (slow semantic associations W_lat)
    with a fast leaky per-sequence associative trace (fast_lat) that dynamically wires themes
    co-occurring in the current passage (e.g., "Rome" + "slave" -> reinforces "liberty").

    Supports:
      - Log-space decay parameterization (`limbic_decay_param="log"`, beta up to 0.9995) or legacy `"sigmoid"`.
      - Multi-Nucleus block-diagonal scaling (`limbic_nuclei > 1`, e.g. 16 x 64 = 1,024 nodes) via 2D Triton grid.
      - Stateless matched-param control (`limbic_stateless=True`, Control C1).
      - Segment-boundary state resets (`limbic_reset_every=512`, Control C2).
      - Carry-in/carry-out state API and init-time quantile threshold calibration (`calibrate_theta`).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.alpha = cfg.limbic_surrogate_alpha
        self.decay_param = str(cfg.limbic_decay_param)
        self.stateless = bool(cfg.limbic_stateless)
        self.reset_every = int(cfg.limbic_reset_every)
        self.channel_norm = bool(cfg.limbic_channel_norm)
        self.persist_mode = bool(cfg.limbic_persist_mode)
        if self.reset_every < 0:
            raise ValueError(f"limbic_reset_every must be >= 0, got {self.reset_every}")
        self.fast_decay = float(cfg.limbic_fast_decay)
        self.fast_scale = float(cfg.limbic_fast_scale)
        self.fast_lr = float(cfg.limbic_hebb_lr)
        self.fast_every = max(1, int(cfg.limbic_fast_every))
        if self.reset_every > 0 and self.reset_every % self.fast_every != 0:
            raise ValueError(
                f"limbic_reset_every ({self.reset_every}) must be a multiple of limbic_fast_every ({self.fast_every})"
            )
        self.center_mom = float(cfg.limbic_center)

        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_var", torch.ones(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))
        self._pend_in_sum: torch.Tensor | None = None
        self._pend_in_sq_sum: torch.Tensor | None = None
        self._pend_in_count: int = 0

        self.w_in = nn.Linear(self.d_model, self.n_nodes, bias=False)
        if self.n_nuclei > 1:
            self.w_lat = nn.Parameter(torch.empty(self.n_nuclei, self.nodes_per_nucleus, self.nodes_per_nucleus))
        else:
            self.w_lat = nn.Parameter(torch.empty(self.n_nodes, self.n_nodes))

        betas = _init_decays(cfg)
        _validate_decay_param(self.decay_param, betas)
        if self.decay_param == "log":
            ell = torch.log((1.0 - betas).clamp(1.0 - 0.9995, 1.0 - 0.05))
            self.decay_log: nn.Parameter | None = nn.Parameter(ell)
            self.decay_logit: nn.Parameter | None = None
        else:
            p_init = ((betas - 0.30) / 0.685).clamp(1e-3, 1.0 - 1e-3)
            self.decay_logit = nn.Parameter(torch.log(p_init / (1.0 - p_init)))
            self.decay_log = None

        with torch.no_grad():
            nn.init.normal_(self.w_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))
            nn.init.normal_(self.w_lat, mean=0.0, std=0.25 / math.sqrt(self.nodes_per_nucleus))
            self.w_lat.mul_(self.diag_mask)

        if self.stateless:
            self.w_lat.requires_grad_(False)
            if self.decay_log is not None:
                self.decay_log.requires_grad_(False)
            if self.decay_logit is not None:
                self.decay_logit.requires_grad_(False)

    def current_beta(self) -> torch.Tensor:
        if self.decay_param == "log":
            assert self.decay_log is not None
            ell = self.decay_log.float().clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
            return 1.0 - torch.exp(ell)
        assert self.decay_logit is not None
        return 0.30 + 0.685 * torch.sigmoid(self.decay_logit).float()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Allow legacy Step 1-4 / early Step 5 Hybrid checkpoints without causal centering buffers to load cleanly
        if f"{prefix}in_mean" not in state_dict:
            state_dict[f"{prefix}in_mean"] = torch.zeros_like(self.in_mean)
        if f"{prefix}in_var" not in state_dict:
            state_dict[f"{prefix}in_var"] = torch.ones_like(self.in_var)
        if f"{prefix}in_mean_ready" not in state_dict:
            state_dict[f"{prefix}in_mean_ready"] = torch.zeros_like(self.in_mean_ready)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def post_step_update(self) -> None:
        self._update_homeostasis()
        if self.center_mom > 0.0 and self._pend_in_sum is not None and self._pend_in_count > 0:
            batch_mean = self._pend_in_sum / float(self._pend_in_count)
            updated_mean = torch.where(
                self.in_mean_ready > 0,
                self.in_mean.lerp(batch_mean, 1.0 - self.center_mom),
                batch_mean,
            )
            if self.channel_norm and self._pend_in_sq_sum is not None:
                batch_var = (self._pend_in_sq_sum / float(self._pend_in_count) - batch_mean.square()).clamp_min(1e-4)
                updated_var = torch.where(
                    self.in_mean_ready > 0,
                    self.in_var.lerp(batch_var, 1.0 - self.center_mom),
                    batch_var,
                )
                self.in_var.copy_(updated_var)
            self.in_mean.copy_(updated_mean)
            self.in_mean_ready.fill_(1)
            self._pend_in_sum = None
            self._pend_in_sq_sum = None
            self._pend_in_count = 0
        self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))
        self.w_lat.mul_(self.diag_mask)
        if self.decay_log is not None:
            self.decay_log.clamp_(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)

    def _prepare_router_input(
        self,
        x: torch.Tensor,
        vm: torch.Tensor | None,
        update_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        h = _rms_norm(x)
        if vm is not None:
            h = h * vm.unsqueeze(-1).to(dtype=h.dtype)
        if update_stats and self.center_mom > 0.0:
            with torch.no_grad():
                hf = h.detach().float()
                if vm is not None:
                    hf = hf * vm.unsqueeze(-1).float()
                    n_valid = int(vm.sum().item())
                else:
                    n_valid = b * t
                flat_hf = hf.reshape(-1, self.d_model)
                h_sum = flat_hf.sum(dim=0)
                self._pend_in_sum = h_sum if self._pend_in_sum is None else self._pend_in_sum + h_sum
                if self.channel_norm:
                    h_sq = flat_hf.square().sum(dim=0)
                    self._pend_in_sq_sum = h_sq if self._pend_in_sq_sum is None else self._pend_in_sq_sum + h_sq
                self._pend_in_count += n_valid
        h_router = h.detach() if self.detach_router else h
        if self.center_mom > 0.0:
            diff = h_router.float() - self.in_mean.float()
            if self.channel_norm:
                diff = diff * torch.rsqrt(self.in_var.float().clamp_min(1e-4))
            h_centered = _rms_norm(diff).to(h_router.dtype)
            h_router = torch.where(self.in_mean_ready > 0, h_centered, h_router)
        if vm is not None:
            h_router = h_router * vm.unsqueeze(-1).to(dtype=h_router.dtype)
        return h, h_router

    def _run_pytorch_recurrence(
        self,
        inp_bg: torch.Tensor,
        w_lat_slow: torch.Tensor,
        beta_g: torch.Tensor,
        theta_g: torch.Tensor,
        *,
        reset_every: int,
        state: dict[str, torch.Tensor] | None,
        return_state: bool,
        disable_fast_lat: bool,
        disable_w_lat: bool,
        record_u1: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None, torch.Tensor | None]:
        """Exact vectorized PyTorch recurrence for (B, G, T, M), bit-compatible with 2D Triton kernel."""
        bsz, n_nuc, t_len, m_per = inp_bg.shape
        bg = bsz * n_nuc
        dev = inp_bg.device
        diag = self.diag_mask

        inp_flat = inp_bg.reshape(bg, t_len, m_per)
        # Tile per-nucleus params across batch dimension -> (B*G, ...)
        w_slow_bg = (
            torch.zeros((bg, m_per, m_per), device=dev, dtype=torch.float32)
            if disable_w_lat
            else w_lat_slow.unsqueeze(0).expand(bsz, n_nuc, m_per, m_per).reshape(bg, m_per, m_per)
        )
        beta_bg = beta_g.unsqueeze(0).expand(bsz, n_nuc, m_per).reshape(bg, m_per)
        theta_bg = theta_g.unsqueeze(0).expand(bsz, n_nuc, m_per).reshape(bg, m_per)

        if state is not None:
            u = state["u"].to(device=dev, dtype=torch.float32).reshape(bg, m_per).clone()
            s = state["s"].to(device=dev, dtype=torch.float32).reshape(bg, m_per).clone()
            trace = state["trace"].to(device=dev, dtype=torch.float32).reshape(bg, m_per).clone()
            fast_lat = state["fast_lat"].to(device=dev, dtype=torch.float32).reshape(bg, m_per, m_per).clone()
            chunk_fb = state["chunk_fb"].to(device=dev, dtype=torch.float32).reshape(bg, m_per).clone()
            chunk_tr = state["chunk_tr"].to(device=dev, dtype=torch.float32).reshape(bg, m_per).clone()
        else:
            u = torch.zeros(bg, m_per, device=dev, dtype=torch.float32)
            s = torch.zeros(bg, m_per, device=dev, dtype=torch.float32)
            trace = torch.zeros(bg, m_per, device=dev, dtype=torch.float32)
            fast_lat = torch.zeros(bg, m_per, m_per, device=dev, dtype=torch.float32)
            chunk_fb = torch.zeros(bg, m_per, device=dev, dtype=torch.float32)
            chunk_tr = torch.zeros(bg, m_per, device=dev, dtype=torch.float32)

        fast_every = self.fast_every
        fast_decay_chunk = self.fast_decay**fast_every
        fast_scale = 0.0 if disable_fast_lat else self.fast_scale

        act_list: list[torch.Tensor] = []
        dir_list: list[torch.Tensor] = []
        u1_list: list[torch.Tensor] = []

        for step in range(t_len):
            if reset_every > 0 and step > 0 and (step % reset_every) == 0:
                u = torch.zeros_like(u)
                s = torch.zeros_like(s)
                trace = torch.zeros_like(trace)
                fast_lat = torch.zeros_like(fast_lat)
                chunk_fb = torch.zeros_like(chunk_fb)
                chunk_tr = torch.zeros_like(chunk_tr)

            w_eff = w_slow_bg + fast_lat * fast_scale if fast_scale != 0.0 else w_slow_bg
            # Detach recurrent spikes (s, s0) in lateral/reset inputs during BPTT (forward is bit-identical):
            # guarantees step-to-step backward Jacobian == diag(beta) <= 0.999 < 1.0 (never explodes at T=2048),
            # while preserving exact gradients to w_lat_slow (from s_{t-1} and s0), decay_log (2048-step BPTT), and w_in.
            lat = torch.bmm(s.detach().unsqueeze(1), w_eff).squeeze(1)
            if self.persist_mode:
                u0 = beta_bg * u + inp_flat[:, step] + (1.0 - beta_bg) * lat
            else:
                u0 = beta_bg * u + inp_flat[:, step] + lat - (self.reset_scale * theta_bg * s.detach())

            s0 = jump_relu(u0 - theta_bg, self.alpha)
            spread_cur = torch.bmm(s0.detach().unsqueeze(1), w_eff).squeeze(1)
            u_spread = u0 + spread_cur
            s = jump_relu(u_spread - theta_bg, self.alpha)
            u = u0 if self.persist_mode else u_spread

            with torch.no_grad():
                fired_bin = (s.detach() > 0.0).float()
                if not disable_fast_lat:
                    chunk_fb = self.fast_decay * chunk_fb + fired_bin
                    chunk_tr = chunk_tr + trace
                    if (step + 1) % fast_every == 0:
                        tr_avg = chunk_tr * (1.0 / fast_every)
                        outer = torch.bmm(tr_avg.unsqueeze(2), chunk_fb.unsqueeze(1)) * diag
                        fast_raw = (fast_decay_chunk * fast_lat + self.fast_lr * outer).clamp_min(0.0)
                        col_l1 = fast_raw.sum(dim=1, keepdim=True).clamp_min(1.0)
                        fast_lat = fast_raw / col_l1
                        chunk_fb = torch.zeros_like(chunk_fb)
                        chunk_tr = torch.zeros_like(chunk_tr)
                    trace = (self.fast_decay * trace + fired_bin).clamp_max(1.0)

            act_list.append(s)
            dir_list.append((s0 > 0.0).float())
            if record_u1:
                u1_list.append(u_spread.detach())

        act_bg = torch.stack(act_list, dim=1).reshape(bsz, n_nuc, t_len, m_per)
        dir_bg = torch.stack(dir_list, dim=1).reshape(bsz, n_nuc, t_len, m_per)
        u1_bg = torch.stack(u1_list, dim=1).reshape(bsz, n_nuc, t_len, m_per) if record_u1 else None
        out_state = (
            {
                "u": u.detach().reshape(bsz, n_nuc, m_per),
                "s": s.detach().reshape(bsz, n_nuc, m_per),
                "trace": trace.detach().reshape(bsz, n_nuc, m_per),
                "fast_lat": fast_lat.detach().reshape(bsz, n_nuc, m_per, m_per),
                "chunk_fb": chunk_fb.detach().reshape(bsz, n_nuc, m_per),
                "chunk_tr": chunk_tr.detach().reshape(bsz, n_nuc, m_per),
            }
            if return_state
            else None
        )
        return act_bg, dir_bg, out_state, u1_bg

    @torch.no_grad()
    def calibrate_theta(self, h_batches: list[torch.Tensor], n_iters: int = 3) -> dict[str, float]:
        """Calibrate causal input centering + per-node theta quantiles on calibration streams before step 0."""
        was_training = self.training
        self.eval()
        try:
            # 1) Initialize causal input centering (and variance if channel_norm) from calibration batches
            if self.center_mom > 0.0 and h_batches:
                h_all = torch.cat([_rms_norm(hb).float().reshape(-1, self.d_model) for hb in h_batches], dim=0)
                mean = h_all.mean(dim=0)
                self.in_mean.copy_(mean.to(self.in_mean.dtype))
                if self.channel_norm:
                    var = (h_all.var(dim=0, unbiased=False)).clamp_min(1e-4)
                    self.in_var.copy_(var.to(self.in_var.dtype))
                self.in_mean_ready.fill_(1)

            beta = self.current_beta()
            q = 1.0 - self.target_rate
            last_fire = 0.0
            for _ in range(max(1, n_iters)):
                u_chunks: list[torch.Tensor] = []
                fire_sum = 0.0
                fire_den = 0
                for hb in h_batches:
                    b, t, _ = hb.shape
                    _, h_router = self._prepare_router_input(hb, vm=None, update_stats=False)
                    inp = self.w_in(h_router.to(self.w_in.weight.dtype)).float()
                    if self.stateless:
                        u_chunks.append(inp.reshape(-1, self.n_nodes))
                        fired = (inp > self.theta.float()).float()
                        fire_sum += float(fired.sum().item())
                        fire_den += int(fired.numel())
                    else:
                        inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5))
                        inp = inp * inp_gain
                        inp_bg = inp.view(b, t, self.n_nuclei, self.nodes_per_nucleus).transpose(1, 2)
                        w_lat_g = self.w_lat.float() * self.diag_mask
                        if self.n_nuclei == 1:
                            w_lat_g = w_lat_g.unsqueeze(0)
                        w_lat_slow = w_lat_g * (self.lateral_scale / math.sqrt(self.nodes_per_nucleus))
                        beta_g = beta.view(self.n_nuclei, self.nodes_per_nucleus)
                        theta_g = self.theta.float().view(self.n_nuclei, self.nodes_per_nucleus)
                        act_bg, _, _, u1_bg = self._run_pytorch_recurrence(
                            inp_bg,
                            w_lat_slow,
                            beta_g,
                            theta_g,
                            reset_every=self.reset_every,
                            state=None,
                            return_state=False,
                            disable_fast_lat=False,
                            disable_w_lat=False,
                            record_u1=True,
                        )
                        assert u1_bg is not None
                        u_flat = u1_bg.transpose(1, 2).reshape(-1, self.n_nodes)
                        u_chunks.append(u_flat)
                        fire_sum += float((act_bg > 0.0).float().sum().item())
                        fire_den += int(act_bg.numel())
                u_cat = torch.cat(u_chunks, dim=0)
                k_idx = min(u_cat.shape[0] - 1, max(0, int(round(q * (u_cat.shape[0] - 1)))))
                new_theta = u_cat.sort(dim=0).values[k_idx].clamp(0.05, 50.0)
                self.theta.copy_(new_theta.to(self.theta.dtype))
                last_fire = fire_sum / max(1, fire_den)
            self.ema_rate.fill_(self.target_rate)
            return {
                "theta_min": float(self.theta.min().item()),
                "theta_mean": float(self.theta.mean().item()),
                "theta_max": float(self.theta.max().item()),
                "last_fire_rate": last_fire,
            }
        finally:
            self.train(was_training)

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = True,
        *,
        state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
        disable_fast_lat: bool = False,
        disable_w_lat: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        b, t, _ = x.shape
        vm = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        h, h_router = self._prepare_router_input(x, vm=vm, update_stats=self.training)
        inp = self.w_in(h_router.to(self.w_in.weight.dtype)).float()
        theta = self.theta.float()
        out_state: dict[str, torch.Tensor] | None = None

        if self.stateless:
            beta = None
            act_seq = jump_relu(inp - theta, self.alpha)
            dir_seq = (act_seq > 0.0).float()
        else:
            beta = self.current_beta()
            inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5))
            inp = inp * inp_gain
            w_lat_slow = (self.w_lat.float() * self.diag_mask) * (self.lateral_scale / math.sqrt(self.nodes_per_nucleus))

            use_triton = (
                triton_limbic_available(x.device, self.nodes_per_nucleus)
                and state is None
                and not return_state
                and not disable_fast_lat
                and not disable_w_lat
            )
            if use_triton:
                if self.n_nuclei == 1:
                    act_seq, dir_seq = hybrid_recurrence_triton(
                        inp,
                        w_lat_slow,
                        beta,
                        theta,
                        reset_scale=self.reset_scale,
                        fast_decay=self.fast_decay,
                        fast_scale=self.fast_scale,
                        fast_lr=self.fast_lr,
                        alpha=self.alpha,
                        fast_every=self.fast_every,
                        reset_every=self.reset_every,
                        persist_mode=self.persist_mode,
                    )
                else:
                    inp_bg = inp.view(b, t, self.n_nuclei, self.nodes_per_nucleus).transpose(1, 2)
                    beta_g = beta.view(self.n_nuclei, self.nodes_per_nucleus)
                    theta_g = theta.view(self.n_nuclei, self.nodes_per_nucleus)
                    act_bg, dir_bg = hybrid_recurrence_triton(
                        inp_bg,
                        w_lat_slow,
                        beta_g,
                        theta_g,
                        reset_scale=self.reset_scale,
                        fast_decay=self.fast_decay,
                        fast_scale=self.fast_scale,
                        fast_lr=self.fast_lr,
                        alpha=self.alpha,
                        fast_every=self.fast_every,
                        reset_every=self.reset_every,
                        persist_mode=self.persist_mode,
                    )
                    act_seq = act_bg.transpose(1, 2).reshape(b, t, self.n_nodes)
                    dir_seq = dir_bg.transpose(1, 2).reshape(b, t, self.n_nodes)
            else:
                inp_bg = inp.view(b, t, self.n_nuclei, self.nodes_per_nucleus).transpose(1, 2)
                w_lat_g = w_lat_slow.unsqueeze(0) if self.n_nuclei == 1 else w_lat_slow
                beta_g = beta.view(self.n_nuclei, self.nodes_per_nucleus)
                theta_g = theta.view(self.n_nuclei, self.nodes_per_nucleus)
                act_bg, dir_bg, out_state, _ = self._run_pytorch_recurrence(
                    inp_bg,
                    w_lat_g,
                    beta_g,
                    theta_g,
                    reset_every=self.reset_every,
                    state=state,
                    return_state=return_state,
                    disable_fast_lat=disable_fast_lat,
                    disable_w_lat=disable_w_lat,
                )
                act_seq = act_bg.transpose(1, 2).reshape(b, t, self.n_nodes)
                dir_seq = dir_bg.transpose(1, 2).reshape(b, t, self.n_nodes)

        if vm is not None:
            vm_a = vm.unsqueeze(-1).to(dtype=act_seq.dtype)
            act_seq = act_seq * vm_a
            dir_seq = dir_seq * vm_a
        fired_seq = (act_seq > 0.0).float()
        self._record_firing(fired_seq, valid_mask=vm)

        ema_mean = (
            self.in_mean * self.in_mean_ready.to(dtype=self.in_mean.dtype) if self.center_mom > 0.0 else None
        )
        theme_ctx = self._call_readout(h, act_seq, in_mean=ema_mean, valid_mask=vm)
        aux = self._build_aux(fired_seq, dir_seq, theta, valid_mask=vm, beta=beta) if compute_aux else {}
        if return_state and out_state is not None:
            aux["state"] = out_state
        return theme_ctx, aux


class DenseLeakyLimbic(BaseLimbic):
    """Control C4: Dense Leaky-State Baseline (exact diag(beta) BPTT, zero threshold/reset/lateral).

    Isolates the value of sparse JumpReLU thresholding, homeostasis, and lateral spreading by
    matching HybridAssociativeLimbic's input centering, multi-timescale log-space decay [0.60, 0.999],
    W_in (d_model -> M), and W_out (M -> theme_dim) with a pure dense linear leaky recurrence:
        u_t = beta * u_{t-1} + sqrt(1 - beta^2) * W_in(h_router_t)
        theme_t = W_out(u_t)
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.decay_param = str(cfg.limbic_decay_param)
        self.reset_every = int(cfg.limbic_reset_every)
        self.channel_norm = bool(cfg.limbic_channel_norm)
        self.center_mom = float(cfg.limbic_center)
        if self.reset_every < 0:
            raise ValueError(f"limbic_reset_every must be >= 0, got {self.reset_every}")

        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_var", torch.ones(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))
        self._pend_in_sum: torch.Tensor | None = None
        self._pend_in_sq_sum: torch.Tensor | None = None
        self._pend_in_count: int = 0

        self.w_in = nn.Linear(self.d_model, self.n_nodes, bias=False)
        betas = _init_decays(cfg)
        _validate_decay_param(self.decay_param, betas)
        if self.decay_param == "log":
            ell = torch.log((1.0 - betas).clamp(1.0 - 0.9995, 1.0 - 0.05))
            self.decay_log: nn.Parameter | None = nn.Parameter(ell)
            self.decay_logit: nn.Parameter | None = None
        else:
            p_init = ((betas - 0.30) / 0.685).clamp(1e-3, 1.0 - 1e-3)
            self.decay_logit = nn.Parameter(torch.log(p_init / (1.0 - p_init)))
            self.decay_log = None

        with torch.no_grad():
            nn.init.normal_(self.w_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))

    def current_beta(self) -> torch.Tensor:
        if self.decay_param == "log":
            assert self.decay_log is not None
            ell = self.decay_log.float().clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
            return 1.0 - torch.exp(ell)
        assert self.decay_logit is not None
        return 0.30 + 0.685 * torch.sigmoid(self.decay_logit).float()

    def _prepare_router_input(
        self,
        x: torch.Tensor,
        vm: torch.Tensor | None,
        update_stats: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        h = _rms_norm(x)
        if vm is not None:
            h = h * vm.unsqueeze(-1).to(dtype=h.dtype)
        if update_stats and self.center_mom > 0.0:
            with torch.no_grad():
                hf = h.detach().float()
                if vm is not None:
                    hf = hf * vm.unsqueeze(-1).float()
                    n_valid = int(vm.sum().item())
                else:
                    n_valid = b * t
                flat_hf = hf.reshape(-1, self.d_model)
                h_sum = flat_hf.sum(dim=0)
                self._pend_in_sum = h_sum if self._pend_in_sum is None else self._pend_in_sum + h_sum
                if self.channel_norm:
                    h_sq = flat_hf.square().sum(dim=0)
                    self._pend_in_sq_sum = h_sq if self._pend_in_sq_sum is None else self._pend_in_sq_sum + h_sq
                self._pend_in_count += n_valid
        h_router = h.detach() if self.detach_router else h
        if self.center_mom > 0.0:
            diff = h_router.float() - self.in_mean.float()
            if self.channel_norm:
                diff = diff * torch.rsqrt(self.in_var.float().clamp_min(1e-4))
            h_centered = _rms_norm(diff).to(h_router.dtype)
            h_router = torch.where(self.in_mean_ready > 0, h_centered, h_router)
        if vm is not None:
            h_router = h_router * vm.unsqueeze(-1).to(dtype=h_router.dtype)
        return h, h_router

    @torch.no_grad()
    def post_step_update(self) -> None:
        if self.center_mom > 0.0 and self._pend_in_sum is not None and self._pend_in_count > 0:
            batch_mean = self._pend_in_sum / float(self._pend_in_count)
            updated_mean = torch.where(
                self.in_mean_ready > 0,
                self.in_mean.lerp(batch_mean, 1.0 - self.center_mom),
                batch_mean,
            )
            if self.channel_norm and self._pend_in_sq_sum is not None:
                batch_var = (self._pend_in_sq_sum / float(self._pend_in_count) - batch_mean.square()).clamp_min(1e-4)
                updated_var = torch.where(
                    self.in_mean_ready > 0,
                    self.in_var.lerp(batch_var, 1.0 - self.center_mom),
                    batch_var,
                )
                self.in_var.copy_(updated_var)
            self.in_mean.copy_(updated_mean)
            self.in_mean_ready.fill_(1)
            self._pend_in_sum = None
            self._pend_in_sq_sum = None
            self._pend_in_count = 0
        self.w_in.weight.copy_(F.normalize(self.w_in.weight, dim=-1))
        if self.decay_log is not None:
            self.decay_log.clamp_(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)

    @torch.no_grad()
    def calibrate_theta(self, h_batches: list[torch.Tensor], n_iters: int = 3) -> dict[str, float]:
        """Initialize causal centering buffers to match HybridAssociativeLimbic (no threshold to calibrate)."""
        if self.center_mom > 0.0 and h_batches:
            h_all = torch.cat([_rms_norm(hb).float().reshape(-1, self.d_model) for hb in h_batches], dim=0)
            self.in_mean.copy_(h_all.mean(dim=0).to(self.in_mean.dtype))
            if self.channel_norm:
                var = (h_all.var(dim=0, unbiased=False)).clamp_min(1e-4)
                self.in_var.copy_(var.to(self.in_var.dtype))
            self.in_mean_ready.fill_(1)
        return {"dense_leaky": 1.0, "theta_mean": 0.0, "last_fire_rate": 1.0}

    def _run_pytorch_recurrence(
        self,
        inp: torch.Tensor,
        beta: torch.Tensor,
        *,
        reset_every: int,
        reset_mask: torch.Tensor | None,
        state: dict[str, torch.Tensor] | None,
        return_state: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        bsz, t_len, n_nodes = inp.shape
        dev = inp.device
        if state is not None:
            u = state["u"].to(device=dev, dtype=torch.float32).clone()
        else:
            u = torch.zeros((bsz, n_nodes), device=dev, dtype=torch.float32)

        rm = reset_mask.to(device=dev, dtype=torch.bool) if reset_mask is not None else None
        if rm is not None and rm.shape != (bsz, t_len):
            raise ValueError(f"reset_mask shape {tuple(rm.shape)} != ({bsz}, {t_len})")

        u_list: list[torch.Tensor] = []
        for step in range(t_len):
            if rm is not None:
                u = torch.where(rm[:, step : step + 1], torch.zeros_like(u), u)
            elif reset_every > 0 and step > 0 and (step % reset_every) == 0:
                u = torch.zeros_like(u)
            u = beta * u + inp[:, step]
            u_list.append(u)
        u_seq = torch.stack(u_list, dim=1)
        out_state = {"u": u.detach()} if return_state else None
        return u_seq, out_state

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = True,
        *,
        state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
        reset_mask: torch.Tensor | None = None,
        disable_fast_lat: bool = False,
        disable_w_lat: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        vm = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        h, h_router = self._prepare_router_input(x, vm=vm, update_stats=self.training)
        beta = self.current_beta()
        inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5))
        inp = self.w_in(h_router.to(self.w_in.weight.dtype)).float() * inp_gain

        use_triton = HAS_TRITON and x.device.type == "cuda" and state is None and not return_state
        out_state: dict[str, torch.Tensor] | None = None
        if use_triton:
            u_seq = dense_leaky_recurrence_triton(inp, beta, reset_every=self.reset_every, reset_mask=reset_mask)
        else:
            u_seq, out_state = self._run_pytorch_recurrence(
                inp,
                beta,
                reset_every=self.reset_every,
                reset_mask=reset_mask,
                state=state,
                return_state=return_state,
            )

        if vm is not None:
            u_seq = u_seq * vm.unsqueeze(-1).to(dtype=u_seq.dtype)

        ema_mean = (
            self.in_mean * self.in_mean_ready.to(dtype=self.in_mean.dtype) if self.center_mom > 0.0 else None
        )
        theme_ctx = self._call_readout(h, u_seq, in_mean=ema_mean, valid_mask=vm)
        aux: dict[str, Any] = {}
        if compute_aux:
            with torch.no_grad():
                u_rms = float(u_seq.detach().float().square().mean().sqrt().item())
                aux = {
                    "fire_rate": 1.0,
                    "active_mean": float(self.n_nodes),
                    "active_max": float(self.n_nodes),
                    "spread_share": 0.0,
                    "dead_nodes": 0,
                    "hyper_nodes": 0,
                    "theta_mean": 0.0,
                    "u_rms": u_rms,
                    "beta_min": float(beta.min().item()),
                    "beta_mean": float(beta.mean().item()),
                    "beta_max": float(beta.max().item()),
                }
        if return_state and out_state is not None:
            aux["state"] = out_state
        return theme_ctx, aux


class DualPathLeakyLimbic(nn.Module):
    """Option A: Dual-Path Continuous Multi-Timescale Leaky Memory + Context-Queried Readout.

    Splits the sidecar into two complementary pathways at matched ~2.5M parameter budget:
      1. Fast stateless nonlinear pathway (`n_fast`, beta=0):
           z_fast = SiLU(W_fast_in h_router + b_fast) -> W_out_fast
         Provides sharp token-level local adaptation without temporal blurring.
      2. Slow continuous multi-timescale leaky pathway (`n_slow = n_nodes - n_fast`):
           inp_slow = (W_slow_in h_router) * sqrt(1 - beta^2)
           u_t      = beta * u_{t-1} + inp_slow_t   (exact Triton fused kernel + F10 handover)
           gate_q   = 2 * sigmoid(W_q2 SiLU(W_q1 h_router))   (zero-init -> 1.0 at step 0)
           z_slow   = (u_t * slow_scale) * gate_q -> W_out_slow
         Preserves full analog slow-state capacity (no binary spike choke) while letting each
         current token dynamically query carried document memory (`u_t = 0 => z_slow = 0` strictly).

    Supports matched controls cleanly:
      - `limbic_reset_every=512` (C2_dual_reset)
      - `limbic_stateless=True`  (C1_dual_stateless: beta=0, u_slow = inp_slow)
      - `limbic_query_rank=0`    (disable context-query gate)
      - Eval-time ablations: `disable_fast`, `disable_slow`, `disable_query`.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.limbic_nodes <= 0:
            raise ValueError(f"limbic_nodes must be > 0, got {cfg.limbic_nodes}")
        if cfg.theme_dim <= 0:
            raise ValueError(f"theme_dim must be > 0, got {cfg.theme_dim}")

        self.d_model = int(cfg.d_model)
        self.n_nodes = int(cfg.limbic_nodes)
        self.n_fast = int(cfg.limbic_fast_nodes)
        if not (0 <= self.n_fast <= self.n_nodes):
            raise ValueError(f"limbic_fast_nodes ({self.n_fast}) must be in [0, limbic_nodes ({self.n_nodes})]")
        self.n_slow = self.n_nodes - self.n_fast
        self.theme_dim = int(cfg.theme_dim)
        self.query_rank = int(cfg.limbic_query_rank)
        if self.query_rank < 0:
            raise ValueError(f"limbic_query_rank must be >= 0, got {self.query_rank}")
        self.decay_param = str(cfg.limbic_decay_param)
        self.stateless = bool(cfg.limbic_stateless)
        self.reset_every = int(cfg.limbic_reset_every)
        if self.reset_every < 0:
            raise ValueError(f"limbic_reset_every must be >= 0, got {self.reset_every}")
        self.channel_norm = bool(cfg.limbic_channel_norm)
        self.center_mom = float(cfg.limbic_center)
        self.detach_router = bool(cfg.limbic_detach_router)

        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_var", torch.ones(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))
        # Optional per-modality causal centering (4 modalities: 0=text, 1=vision, 2=audio_in, 3=audio_out)
        # Triggered by Phase 2 P0-MM (audio_out cos=0.229 / L2=42.05 vs text at L10; vision cos=0.732 / L2=20.79).
        self.register_buffer("in_mean_mod", torch.zeros(4, self.d_model))
        self.register_buffer("in_mean_mod_ready", torch.zeros(4, dtype=torch.long))
        self.register_buffer("slow_scale", torch.tensor(1.0, dtype=torch.float32))
        self._pend_in_sum: torch.Tensor | None = None
        self._pend_in_sq_sum: torch.Tensor | None = None
        self._pend_in_count: int = 0
        self._pend_mod_sum: torch.Tensor | None = None
        self._pend_mod_count: torch.Tensor | None = None

        branch_div = 2 if (self.n_fast > 0 and self.n_slow > 0) else 1

        # Branch 1: Fast stateless nonlinear pathway
        if self.n_fast > 0:
            self.w_fast_in: nn.Linear | None = nn.Linear(self.d_model, self.n_fast, bias=True)
            self.w_out_fast: nn.Linear | None = nn.Linear(self.n_fast, self.theme_dim, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.w_fast_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
                self.w_fast_in.weight.copy_(F.normalize(self.w_fast_in.weight, dim=-1))
                nn.init.zeros_(self.w_fast_in.bias)
                nn.init.normal_(self.w_out_fast.weight, mean=0.0, std=1.0 / math.sqrt(branch_div * self.n_fast))
        else:
            self.w_fast_in = None
            self.w_out_fast = None

        # Branch 2: Slow continuous leaky pathway + optional context-query gate
        if self.n_slow > 0:
            self.w_slow_in: nn.Linear | None = nn.Linear(self.d_model, self.n_slow, bias=False)
            self.w_out_slow: nn.Linear | None = nn.Linear(self.n_slow, self.theme_dim, bias=False)
            betas = self._init_slow_decays(cfg, self.n_slow)
            _validate_decay_param(self.decay_param, betas)
            if self.decay_param == "log":
                ell = torch.log((1.0 - betas).clamp(1.0 - 0.9995, 1.0 - 0.05))
                self.decay_log: nn.Parameter | None = nn.Parameter(ell)
                self.decay_logit: nn.Parameter | None = None
            else:
                p_init = ((betas - 0.30) / 0.685).clamp(1e-3, 1.0 - 1e-3)
                self.decay_logit = nn.Parameter(torch.log(p_init / (1.0 - p_init)))
                self.decay_log = None

            if self.query_rank > 0:
                self.q_down: nn.Linear | None = nn.Linear(self.d_model, self.query_rank, bias=False)
                self.q_up: nn.Linear | None = nn.Linear(self.query_rank, self.n_slow, bias=True)
            else:
                self.q_down = None
                self.q_up = None

            with torch.no_grad():
                nn.init.normal_(self.w_slow_in.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
                self.w_slow_in.weight.copy_(F.normalize(self.w_slow_in.weight, dim=-1))
                nn.init.normal_(self.w_out_slow.weight, mean=0.0, std=1.0 / math.sqrt(branch_div * self.n_slow))
                if self.q_down is not None and self.q_up is not None:
                    nn.init.normal_(self.q_down.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
                    nn.init.zeros_(self.q_up.weight)
                    nn.init.zeros_(self.q_up.bias)

            if self.stateless:
                if self.decay_log is not None:
                    self.decay_log.requires_grad_(False)
                if self.decay_logit is not None:
                    self.decay_logit.requires_grad_(False)
        else:
            self.w_slow_in = None
            self.w_out_slow = None
            self.decay_log = None
            self.decay_logit = None
            self.q_down = None
            self.q_up = None

    @staticmethod
    def _init_slow_decays(cfg: ModelConfig, n_slow: int) -> torch.Tensor:
        d_min, d_max = float(cfg.limbic_decay_min), float(cfg.limbic_decay_max)
        if d_min == d_max:
            val = float(cfg.limbic_decay) if d_min == 0.85 else d_min
            if not (0.0 < val < 1.0):
                raise ValueError(f"invalid decay {val}")
            return torch.full((n_slow,), val, dtype=torch.float32).clamp(0.05, 0.9995)
        if not (0.0 < d_min < d_max < 1.0):
            raise ValueError(f"invalid decay range [{d_min}, {d_max}]")
        one_minus = torch.logspace(math.log10(1.0 - d_min), math.log10(1.0 - d_max), n_slow)
        return (1.0 - one_minus).clamp(0.05, 0.9995)

    def current_beta(self) -> torch.Tensor:
        if self.n_slow == 0:
            return torch.empty(0, device=self.in_mean.device, dtype=torch.float32)
        if self.stateless:
            return torch.zeros(self.n_slow, device=self.in_mean.device, dtype=torch.float32)
        if self.decay_param == "log":
            assert self.decay_log is not None
            ell = self.decay_log.float().clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
            return 1.0 - torch.exp(ell)
        assert self.decay_logit is not None
        return 0.30 + 0.685 * torch.sigmoid(self.decay_logit).float()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        # Seamless backward compatibility with Phase 1 DualPathLeakyLimbic checkpoints (pre-in_mean_mod)
        if f"{prefix}in_mean_mod" not in state_dict:
            base_m = state_dict.get(f"{prefix}in_mean", torch.zeros(self.d_model))
            state_dict[f"{prefix}in_mean_mod"] = base_m.unsqueeze(0).repeat(4, 1).clone()
        if f"{prefix}in_mean_mod_ready" not in state_dict:
            ready = state_dict.get(f"{prefix}in_mean_ready", torch.tensor(0, dtype=torch.long))
            mr = torch.zeros(4, dtype=torch.long, device=ready.device)
            mr[0] = ready
            state_dict[f"{prefix}in_mean_mod_ready"] = mr
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _prepare_router_input(
        self,
        x: torch.Tensor,
        vm: torch.Tensor | None,
        update_stats: bool,
        modality_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        h = _rms_norm(x)
        if vm is not None:
            h = h * vm.unsqueeze(-1).to(dtype=h.dtype)
        mids = modality_ids.to(device=x.device, dtype=torch.long) if modality_ids is not None else None
        if update_stats and self.center_mom > 0.0:
            with torch.no_grad():
                hf = h.detach().float()
                if vm is not None:
                    hf = hf * vm.unsqueeze(-1).float()
                    n_valid = int(vm.sum().item())
                else:
                    n_valid = b * t
                flat_hf = hf.reshape(-1, self.d_model)
                h_sum = flat_hf.sum(dim=0)
                self._pend_in_sum = h_sum if self._pend_in_sum is None else self._pend_in_sum + h_sum
                if self.channel_norm:
                    h_sq = flat_hf.square().sum(dim=0)
                    self._pend_in_sq_sum = h_sq if self._pend_in_sq_sum is None else self._pend_in_sq_sum + h_sq
                self._pend_in_count += n_valid
                if mids is not None:
                    flat_m = mids.reshape(-1).clamp(0, 3)
                    flat_v = vm.reshape(-1) if vm is not None else torch.ones(flat_m.shape[0], device=x.device, dtype=torch.bool)
                    m_sum = torch.zeros((4, self.d_model), device=x.device, dtype=torch.float32)
                    m_cnt = torch.zeros(4, device=x.device, dtype=torch.long)
                    for k in range(4):
                        sel = (flat_m == k) & flat_v
                        ck = int(sel.sum().item())
                        if ck > 0:
                            m_sum[k] = flat_hf[sel].sum(dim=0)
                            m_cnt[k] = ck
                    self._pend_mod_sum = m_sum if self._pend_mod_sum is None else self._pend_mod_sum + m_sum
                    self._pend_mod_count = m_cnt if self._pend_mod_count is None else self._pend_mod_count + m_cnt
        h_router = h.detach() if self.detach_router else h
        if self.center_mom > 0.0:
            if mids is not None:
                m_idx = mids.clamp(0, 3)
                mod_ready = self.in_mean_mod_ready[m_idx] > 0  # (B, T)
                # Fall back to global in_mean if a modality hasn't been calibrated yet
                chosen_mean = torch.where(
                    mod_ready.unsqueeze(-1),
                    self.in_mean_mod[m_idx].float(),
                    self.in_mean.float(),
                )
                any_ready = mod_ready | (self.in_mean_ready > 0)
                diff = h_router.float() - chosen_mean
                if self.channel_norm:
                    diff = diff * torch.rsqrt(self.in_var.float().clamp_min(1e-4))
                h_centered = _rms_norm(diff).to(h_router.dtype)
                h_router = torch.where(any_ready.unsqueeze(-1), h_centered, h_router)
            else:
                diff = h_router.float() - self.in_mean.float()
                if self.channel_norm:
                    diff = diff * torch.rsqrt(self.in_var.float().clamp_min(1e-4))
                h_centered = _rms_norm(diff).to(h_router.dtype)
                h_router = torch.where(self.in_mean_ready > 0, h_centered, h_router)
        if vm is not None:
            h_router = h_router * vm.unsqueeze(-1).to(dtype=h_router.dtype)
        return h, h_router

    @torch.no_grad()
    def post_step_update(self) -> None:
        if self.center_mom > 0.0 and self._pend_in_sum is not None and self._pend_in_count > 0:
            batch_mean = self._pend_in_sum / float(self._pend_in_count)
            updated_mean = torch.where(
                self.in_mean_ready > 0,
                self.in_mean.lerp(batch_mean, 1.0 - self.center_mom),
                batch_mean,
            )
            if self.channel_norm and self._pend_in_sq_sum is not None:
                batch_var = (self._pend_in_sq_sum / float(self._pend_in_count) - batch_mean.square()).clamp_min(1e-4)
                updated_var = torch.where(
                    self.in_mean_ready > 0,
                    self.in_var.lerp(batch_var, 1.0 - self.center_mom),
                    batch_var,
                )
                self.in_var.copy_(updated_var)
            self.in_mean.copy_(updated_mean)
            self.in_mean_ready.fill_(1)
            self._pend_in_sum = None
            self._pend_in_sq_sum = None
            self._pend_in_count = 0
        if self.center_mom > 0.0 and self._pend_mod_sum is not None and self._pend_mod_count is not None:
            for k in range(4):
                ck = int(self._pend_mod_count[k].item())
                if ck > 0:
                    bm = self._pend_mod_sum[k] / float(ck)
                    if int(self.in_mean_mod_ready[k].item()) > 0:
                        self.in_mean_mod[k].copy_(self.in_mean_mod[k].lerp(bm, 1.0 - self.center_mom))
                    else:
                        self.in_mean_mod[k].copy_(bm)
                        self.in_mean_mod_ready[k] = 1
            self._pend_mod_sum = None
            self._pend_mod_count = None
        if self.w_slow_in is not None:
            self.w_slow_in.weight.copy_(F.normalize(self.w_slow_in.weight, dim=-1))
        if self.decay_log is not None and not self.stateless:
            self.decay_log.clamp_(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)

    def _run_pytorch_recurrence(
        self,
        inp: torch.Tensor,
        beta: torch.Tensor,
        *,
        reset_every: int,
        reset_mask: torch.Tensor | None,
        state: dict[str, torch.Tensor] | None,
        return_state: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        bsz, t_len, n_slow = inp.shape
        dev = inp.device
        if state is not None:
            u = state["u"].to(device=dev, dtype=torch.float32).clone()
        else:
            u = torch.zeros((bsz, n_slow), device=dev, dtype=torch.float32)

        rm = reset_mask.to(device=dev, dtype=torch.bool) if reset_mask is not None else None
        if rm is not None and rm.shape != (bsz, t_len):
            raise ValueError(f"reset_mask shape {tuple(rm.shape)} != ({bsz}, {t_len})")

        u_list: list[torch.Tensor] = []
        for step in range(t_len):
            if rm is not None:
                u = torch.where(rm[:, step : step + 1], torch.zeros_like(u), u)
            elif reset_every > 0 and step > 0 and (step % reset_every) == 0:
                u = torch.zeros_like(u)
            u = beta * u + inp[:, step]
            u_list.append(u)
        u_seq = torch.stack(u_list, dim=1)
        out_state = {"u": u.detach()} if return_state else None
        return u_seq, out_state

    @torch.no_grad()
    def calibrate_theta(self, h_batches: list[torch.Tensor], n_iters: int = 3) -> dict[str, float]:
        """Initialize causal centering buffers and calibrate `slow_scale` for 1:1 fast/slow RMS balance."""
        if self.center_mom > 0.0 and h_batches:
            h_all = torch.cat([_rms_norm(hb).float().reshape(-1, self.d_model) for hb in h_batches], dim=0)
            self.in_mean.copy_(h_all.mean(dim=0).to(self.in_mean.dtype))
            if self.channel_norm:
                var = (h_all.var(dim=0, unbiased=False)).clamp_min(1e-4)
                self.in_var.copy_(var.to(self.in_var.dtype))
            self.in_mean_ready.fill_(1)

        fast_sq = 0.0
        fast_n = 0
        slow_sq = 0.0
        slow_n = 0
        beta = self.current_beta()
        inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5)) if (self.n_slow > 0 and not self.stateless) else None

        for hb in h_batches:
            _, h_router = self._prepare_router_input(hb, vm=None, update_stats=False)
            if self.w_fast_in is not None:
                zf = F.silu(self.w_fast_in(h_router.to(self.w_fast_in.weight.dtype))).float()
                fast_sq += float(zf.square().sum().item())
                fast_n += int(zf.numel())
            if self.w_slow_in is not None:
                inp_s = self.w_slow_in(h_router.to(self.w_slow_in.weight.dtype)).float()
                if self.stateless:
                    u_seq = inp_s
                else:
                    assert inp_gain is not None
                    inp_s = inp_s * inp_gain
                    if HAS_TRITON and hb.device.type == "cuda":
                        u_seq = dense_leaky_recurrence_triton(inp_s, beta, reset_every=self.reset_every)
                    else:
                        u_seq, _ = self._run_pytorch_recurrence(
                            inp_s, beta, reset_every=self.reset_every, reset_mask=None, state=None, return_state=False
                        )
                slow_sq += float(u_seq.square().sum().item())
                slow_n += int(u_seq.numel())

        fast_rms = math.sqrt(max(fast_sq / max(1, fast_n), 1e-12)) if fast_n > 0 else 1.0
        slow_rms_raw = math.sqrt(max(slow_sq / max(1, slow_n), 1e-12)) if slow_n > 0 else 1.0
        if slow_n > 0:
            self.slow_scale.fill_(fast_rms / max(slow_rms_raw, 1e-6))

        return {
            "dual_leaky": 1.0,
            "n_fast": float(self.n_fast),
            "n_slow": float(self.n_slow),
            "query_rank": float(self.query_rank),
            "init_fast_rms": fast_rms,
            "init_slow_rms_raw": slow_rms_raw,
            "slow_scale": float(self.slow_scale.item()),
            "theta_mean": 0.0,
            "last_fire_rate": 1.0,
        }

    @torch.no_grad()
    def calibrate_modality_means(
        self,
        h_batches: list[torch.Tensor],
        mod_batches: list[torch.Tensor],
        valid_batches: list[torch.Tensor] | None = None,
    ) -> dict[str, int]:
        """Calibrate per-modality `in_mean_mod[k]` (0=text, 1=vision, 2=audio_in, 3=audio_out) before Phase 2."""
        counts: dict[str, int] = {}
        sums = torch.zeros((4, self.d_model), dtype=torch.float64)
        cnts = torch.zeros(4, dtype=torch.long)
        for i, (hb, mb) in enumerate(zip(h_batches, mod_batches)):
            hf = _rms_norm(hb).float().reshape(-1, self.d_model).cpu()
            mf = mb.reshape(-1).long().clamp(0, 3).cpu()
            vf = (
                valid_batches[i].reshape(-1).bool().cpu()
                if valid_batches is not None
                else torch.ones(mf.shape[0], dtype=torch.bool)
            )
            for k in range(4):
                sel = (mf == k) & vf
                ck = int(sel.sum().item())
                if ck > 0:
                    sums[k] += hf[sel].double().sum(dim=0)
                    cnts[k] += ck
        for k in range(4):
            ck = int(cnts[k].item())
            counts[f"mod_{k}_tokens"] = ck
            if ck > 0:
                self.in_mean_mod[k].copy_((sums[k] / float(ck)).to(device=self.in_mean_mod.device, dtype=self.in_mean_mod.dtype))
                self.in_mean_mod_ready[k] = 1
        return counts

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        compute_aux: bool = True,
        *,
        state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
        reset_mask: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
        disable_fast_lat: bool = False,
        disable_w_lat: bool = False,
        disable_fast: bool = False,
        disable_slow: bool = False,
        disable_query: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        b, t, _ = x.shape
        vm = valid_mask.to(device=x.device, dtype=torch.bool) if valid_mask is not None else None
        _, h_router = self._prepare_router_input(x, vm=vm, update_stats=self.training, modality_ids=modality_ids)

        theme_fast: torch.Tensor | None = None
        if self.w_fast_in is not None and self.w_out_fast is not None and not disable_fast:
            z_fast = F.silu(self.w_fast_in(h_router.to(self.w_fast_in.weight.dtype)))
            if vm is not None:
                z_fast = z_fast * vm.unsqueeze(-1).to(dtype=z_fast.dtype)
            theme_fast = self.w_out_fast(z_fast.to(self.w_out_fast.weight.dtype))

        theme_slow: torch.Tensor | None = None
        out_state: dict[str, torch.Tensor] | None = None
        u_seq: torch.Tensor | None = None
        gate_q: torch.Tensor | None = None
        beta = self.current_beta()

        if self.w_slow_in is not None and self.w_out_slow is not None:
            inp_s = self.w_slow_in(h_router.to(self.w_slow_in.weight.dtype)).float()
            if self.stateless:
                u_seq = inp_s
                if return_state:
                    out_state = {"u": u_seq[:, -1].detach()}
            else:
                inp_gain = torch.sqrt((1.0 - beta * beta).clamp_min(1e-5))
                inp_s = inp_s * inp_gain
                use_triton = HAS_TRITON and x.device.type == "cuda" and state is None and not return_state
                if use_triton:
                    u_seq = dense_leaky_recurrence_triton(
                        inp_s, beta, reset_every=self.reset_every, reset_mask=reset_mask
                    )
                else:
                    u_seq, out_state = self._run_pytorch_recurrence(
                        inp_s,
                        beta,
                        reset_every=self.reset_every,
                        reset_mask=reset_mask,
                        state=state,
                        return_state=return_state,
                    )
            if vm is not None:
                u_seq = u_seq * vm.unsqueeze(-1).to(dtype=u_seq.dtype)

            if not disable_slow:
                z_slow = u_seq * self.slow_scale.float()
                if self.q_down is not None and self.q_up is not None and not disable_query:
                    q_h = F.silu(self.q_down(h_router.to(self.q_down.weight.dtype)))
                    gate_q = 2.0 * torch.sigmoid(self.q_up(q_h).float())
                    z_slow = z_slow * gate_q
                theme_slow = self.w_out_slow(z_slow.to(self.w_out_slow.weight.dtype))

        if theme_fast is not None and theme_slow is not None:
            theme_ctx = theme_fast + theme_slow
        elif theme_fast is not None:
            theme_ctx = theme_fast
        elif theme_slow is not None:
            theme_ctx = theme_slow
        else:
            theme_ctx = torch.zeros((b, t, self.theme_dim), device=x.device, dtype=x.dtype)

        aux: dict[str, Any] = {}
        if compute_aux:
            with torch.no_grad():
                f_rms = float(theme_fast.detach().float().square().mean().sqrt().item()) if theme_fast is not None else 0.0
                s_rms = float(theme_slow.detach().float().square().mean().sqrt().item()) if theme_slow is not None else 0.0
                u_rms = float(u_seq.detach().float().square().mean().sqrt().item()) if u_seq is not None else 0.0
                gq_mean = float(gate_q.detach().float().mean().item()) if gate_q is not None else 1.0
                gq_std = float(gate_q.detach().float().std().item()) if gate_q is not None else 0.0
                aux = {
                    "fire_rate": 1.0,
                    "mean_threshold": 0.0,
                    "theta_mean": 0.0,
                    "dead_nodes": 0,
                    "hyper_nodes": 0,
                    "fast_theme_rms": f_rms,
                    "slow_theme_rms": s_rms,
                    "slow_share": s_rms / max(1e-8, f_rms + s_rms),
                    "u_rms": u_rms,
                    "slow_scale": float(self.slow_scale.item()),
                    "gate_q_mean": gq_mean,
                    "gate_q_std": gq_std,
                    "beta_min": float(beta.min().item()) if beta.numel() > 0 else 0.0,
                    "beta_mean": float(beta.mean().item()) if beta.numel() > 0 else 0.0,
                    "beta_max": float(beta.max().item()) if beta.numel() > 0 else 0.0,
                }
        if return_state and out_state is not None:
            aux["state"] = out_state
        return theme_ctx, aux


LIMBIC_ARCHS = {
    "lif_surrogate": SurrogateLIFLimbic,
    "hebbian_oja": HebbianOjaLimbic,
    "hybrid": HybridAssociativeLimbic,
    "dense_leaky": DenseLeakyLimbic,
    "dual_leaky": DualPathLeakyLimbic,
}


def build_limbic(cfg: ModelConfig) -> BaseLimbic | None:
    if cfg.arch == "flat":
        return None
    if cfg.arch not in LIMBIC_ARCHS:
        raise ValueError(f"unknown limbic arch {cfg.arch!r}; expected 'flat' or one of {tuple(LIMBIC_ARCHS)}")
    return LIMBIC_ARCHS[cfg.arch](cfg)
