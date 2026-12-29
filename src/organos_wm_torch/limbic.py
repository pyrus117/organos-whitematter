"""PyTorch Critical Gated-LIF & Linear DualPathLeakyLimbic with exact O(log T) parallel prefix scan.

Matches `organos_wm/limbic.py` mathematically while staying 100% pure PyTorch (ROCm/CUDA/CPU native,
zero custom kernel bugs, exact EOS resets, bit-exact split-segment streaming carry!).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from organos_wm_torch.config import WMTorchConfig

_LOG_ONE_MINUS_MIN = math.log(1.0 - 0.9999)  # supports up to ~10,000-token half-life at T=2048-8192
_LOG_ONE_MINUS_MAX = math.log(1.0 - 0.05)


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


def limbic_state_dim(cfg: WMTorchConfig) -> int:
    return 2 * cfg.limbic_n_slow if cfg.limbic_mode == "gated_lif" else cfg.limbic_n_slow


def current_beta(decay_log: torch.Tensor) -> torch.Tensor:
    ell = decay_log.float().clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
    return 1.0 - torch.exp(ell)


def effective_lif_kappa(raw_kappa: torch.Tensor, bound: str = "clamp") -> torch.Tensor:
    """Effective LIF sharpness in [1, 12] from the raw parameter; shared by runtime and diagnostics."""
    raw = raw_kappa.float()
    if bound == "clamp":
        return raw.clamp(1.0, 12.0)
    if bound == "smooth":
        return 1.0 + 11.0 * torch.sigmoid(raw)
    raise ValueError(f"unknown limbic_kappa_bound {bound!r}; expected 'clamp' or 'smooth'")


def parallel_leaky_scan(
    inp: torch.Tensor,
    beta: torch.Tensor,
    reset_mask: torch.Tensor | None = None,
    u_init: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact O(log T) Hillis-Steele parallel prefix scan for `u_t = a_t * u_{t-1} + inp_t`.

    Args:
        inp: `(B, T, N)` fp32 input drive.
        beta: `(N,)` or `(B, T, N)` fp32 decay in (0, 1).
        reset_mask: optional `(B, T)` bool; True resets state BEFORE step t (`u_t = inp_t`).
        u_init: optional `(B, N)` fp32 carried state from previous segment.
    """
    b, t, n = inp.shape
    if beta.ndim == 1:
        a = beta.float().view(1, 1, n).expand(b, t, n).clone()
        beta_0 = beta.float().view(1, n)
    else:
        a = beta.float().clone()
        beta_0 = a[:, 0, :]

    if reset_mask is not None:
        a = torch.where(reset_mask.unsqueeze(-1), torch.zeros_like(a), a)

    rhs = inp.float()
    if u_init is not None:
        u0 = u_init.float()
        if reset_mask is not None:
            u0 = torch.where(reset_mask[:, 0:1], torch.zeros_like(u0), u0)
        rhs = rhs.clone()
        rhs[:, 0, :] = rhs[:, 0, :] + beta_0 * u0

    # Hillis-Steele doubling: only ceil(log2(T)) = 11 steps for T=2048!
    cur_a = a
    cur_b = rhs
    stride = 1
    while stride < t:
        a_hi = cur_a[:, stride:, :]
        a_lo = cur_a[:, :-stride, :]
        b_hi = cur_b[:, stride:, :]
        b_lo = cur_b[:, :-stride, :]
        next_a_hi = a_hi * a_lo
        next_b_hi = a_hi * b_lo + b_hi
        cur_a = torch.cat([cur_a[:, :stride, :], next_a_hi], dim=1)
        cur_b = torch.cat([cur_b[:, :stride, :], next_b_hi], dim=1)
        stride <<= 1

    return cur_b, cur_b[:, -1, :]


class CriticalGatedLIFLimbic(nn.Module):
    """DualPathLeakyLimbic supporting both `linear` and `gated_lif` (self-organized criticality) modes."""

    def __init__(self, cfg: WMTorchConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        nf = cfg.limbic_n_fast
        ns = cfg.limbic_n_slow
        td = cfg.limbic_theme_dim
        qr = cfg.limbic_query_rank
        self.is_lif = cfg.limbic_mode == "gated_lif"

        # Fast stateless branch
        self.w_fast_in = nn.Parameter(torch.randn(d, nf) * (1.0 / math.sqrt(d)))
        self.w_out_fast = nn.Parameter(torch.randn(nf, td) * (0.5 / math.sqrt(nf)))

        # Slow multi-timescale leaky branch
        w_slow = torch.randn(d, ns)
        w_slow = w_slow / w_slow.norm(dim=0, keepdim=True).clamp(min=1e-6)
        self.w_slow_in = nn.Parameter(w_slow)
        self.w_out_slow = nn.Parameter(torch.randn(ns, td) * (0.5 / math.sqrt(ns)))

        lo = math.log(1.0 - cfg.limbic_beta_max)
        hi = math.log(1.0 - cfg.limbic_beta_min)
        self.decay_log = nn.Parameter(torch.linspace(hi, lo, ns, dtype=torch.float32))

        self.q_down = nn.Parameter(torch.randn(d, qr) * (1.0 / math.sqrt(d)))
        self.q_up = nn.Parameter(torch.zeros(qr, ns))  # zero-init -> gate_q = 1.0 at init
        self.slow_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

        if self.is_lif:
            rl = cfg.limbic_lat_rank
            self.w_dec_down = nn.Parameter(torch.randn(d, rl) * (1.0 / math.sqrt(d)))
            self.w_dec_up = nn.Parameter(torch.zeros(rl, ns))
            self.lif_theta = nn.Parameter(torch.full((ns,), -0.3, dtype=torch.float32))
            kappa_init = math.log((3.5 - 1.0) / (12.0 - 3.5)) if cfg.limbic_kappa_bound == "smooth" else 3.5
            self.lif_kappa = nn.Parameter(torch.tensor(kappa_init, dtype=torch.float32))
            self.w_lat_down = nn.Parameter(torch.randn(ns, rl) * (1.0 / math.sqrt(ns)))
            self.w_lat_up = nn.Parameter(torch.randn(rl, ns) * (0.15 / math.sqrt(rl)))
            lo2 = math.log(1.0 - 0.98)
            hi2 = math.log(1.0 - 0.50)
            self.decay_log2 = nn.Parameter(torch.linspace(hi2, lo2, ns, dtype=torch.float32))
            self.lat_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    @torch.no_grad()
    def post_step_project_(self) -> None:
        """Keep slow input prototypes unit-normalized after optimizer step."""
        norm = self.w_slow_in.data.float().norm(dim=0, keepdim=True).clamp(min=1e-6)
        self.w_slow_in.data.copy_((self.w_slow_in.data.float() / norm).to(self.w_slow_in.dtype))

    def theme_from_carried_state(self, u_init: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Project a carried slow Limbic state `u_init: (B, state_dim)` into a `(B, theme_dim)` prior theme."""
        ns = self.cfg.limbic_n_slow
        if self.is_lif:
            u1 = u_init[:, :ns].float()
            u2 = u_init[:, ns:].float()
            theta = F.softplus(self.lif_theta.float()).view(1, ns)
            kappa = effective_lif_kappa(self.lif_kappa, self.cfg.limbic_kappa_bound)
            p_fire = torch.sigmoid(kappa * (u1.abs() - theta))
            u_eff = p_fire * u1 + self.lat_scale.float() * u2
        else:
            u_eff = u_init.float()
        z_slow = u_eff * self.slow_scale.float()
        return torch.matmul(z_slow.to(dtype), self.w_out_slow.to(dtype)).to(dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        u_init: torch.Tensor | None = None,
        disable_slow: bool = False,
        return_traces: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        dtype = x.dtype
        h = rms_norm(x).to(dtype)
        ns = self.cfg.limbic_n_slow

        # Fast stateless branch
        z_fast = F.silu(torch.matmul(h, self.w_fast_in.to(dtype)).float()).to(dtype)
        theme_fast = torch.matmul(z_fast, self.w_out_fast.to(dtype)).float()

        # Slow branch
        base_beta = current_beta(self.decay_log)
        p_fire: torch.Tensor | None = None
        kappa: torch.Tensor | None = None
        if self.is_lif:
            u1_in = u_init[:, :ns] if u_init is not None else None
            u2_in = u_init[:, ns:] if u_init is not None else None

            dec_h = F.silu(torch.matmul(h, self.w_dec_down.to(dtype)).float()).to(dtype)
            delta_ell = 1.5 * torch.tanh(torch.matmul(dec_h, self.w_dec_up.to(dtype)).float())
            ell_t = (self.decay_log.float().view(1, 1, ns) + delta_ell).clamp(
                _LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX
            )
            beta_t = 1.0 - torch.exp(ell_t)
            inp_gain = torch.sqrt((1.0 - beta_t * beta_t).clamp(min=1e-5))
            inp_s = torch.matmul(h, self.w_slow_in.to(dtype)).float() * inp_gain
            u1_seq, u1_last = parallel_leaky_scan(inp_s, beta_t, reset_mask=reset_mask, u_init=u1_in)

            # Soft-threshold LIF spiking
            theta = F.softplus(self.lif_theta.float()).view(1, 1, ns)
            kappa = effective_lif_kappa(self.lif_kappa, self.cfg.limbic_kappa_bound)
            p_fire = torch.sigmoid(kappa * (u1_seq.abs() - theta))
            spike1 = p_fire * u1_seq

            # Low-rank lateral synaptic coupling -> 2nd-stage cascade scan
            lat_h = torch.matmul(spike1.to(dtype), self.w_lat_down.to(dtype)).float().to(dtype)
            lat_drive = torch.matmul(lat_h, self.w_lat_up.to(dtype)).float()
            beta2 = current_beta(self.decay_log2)
            lat_gain = torch.sqrt((1.0 - beta2 * beta2).clamp(min=1e-5))
            u2_seq, u2_last = parallel_leaky_scan(
                lat_drive * lat_gain.view(1, 1, ns), beta2, reset_mask=reset_mask, u_init=u2_in
            )
            u_seq = spike1 + self.lat_scale.float() * u2_seq
            u_last = torch.cat([u1_last, u2_last], dim=-1)
            fire_rate = p_fire.mean()
        else:
            inp_gain = torch.sqrt((1.0 - base_beta * base_beta).clamp(min=1e-5))
            inp_s = torch.matmul(h, self.w_slow_in.to(dtype)).float() * inp_gain.view(1, 1, ns)
            u_seq, u_last = parallel_leaky_scan(inp_s, base_beta, reset_mask=reset_mask, u_init=u_init)
            fire_rate = torch.tensor(1.0, device=x.device, dtype=torch.float32)

        if disable_slow:
            theme_slow = torch.zeros_like(theme_fast)
            z_slow_fp32 = torch.zeros_like(u_seq)
            gate_q_mean = torch.tensor(0.0, device=x.device, dtype=torch.float32)
        else:
            q_h = F.silu(torch.matmul(h, self.q_down.to(dtype)).float()).to(dtype)
            q_logits = torch.matmul(q_h, self.q_up.to(dtype)).float()
            gate_q = 2.0 * torch.sigmoid(q_logits)
            z_slow_fp32 = u_seq * self.slow_scale.float() * gate_q
            theme_slow = torch.matmul(z_slow_fp32.to(dtype), self.w_out_slow.to(dtype)).float()
            gate_q_mean = gate_q.mean()

        theme_ctx = (theme_fast + theme_slow).to(dtype)
        aux: dict[str, Any] = {
            "limbic_fast_rms": torch.sqrt(theme_fast.pow(2).mean() + 1e-12).detach(),
            "limbic_slow_rms": torch.sqrt(theme_slow.pow(2).mean() + 1e-12).detach(),
            "limbic_u_rms": torch.sqrt(u_seq.pow(2).mean() + 1e-12).detach(),
            "limbic_gate_q_mean": gate_q_mean.detach(),
            "limbic_fire_rate": fire_rate.detach(),
        }
        if kappa is not None:
            aux["limbic_kappa"] = kappa.detach()
        if return_traces:
            aux["_trace_u_seq"] = u_seq.detach()
            aux["_trace_z_slow"] = z_slow_fp32.detach()
            if p_fire is not None:
                aux["_trace_p_fire"] = p_fire.detach()
        return theme_ctx, u_last.detach(), aux
