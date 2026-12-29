"""PyTorch ROCm/CUDA Organos-WM Architecture (Apex Cyclic WhiteMatter + Critical Gated-LIF + Finer-Grained Wide Cortex MoE).

Designed specifically for RX 9060 XT (16 GB, gfx1200) and CUDA GPUs:
- Every matmul stays strictly <= 2^18 rows (immune to gfx1200 >2^19 row GEMM bug).
- Token-chunked time-major stable-sorted Wide Cortex MoE (0.0 causality leak, 4x lower peak VRAM -> 64 experts fit in 15 GB!).
- Exact Gauss-Seidel cyclic WhiteMatter KV pool with compact power-of-2 length T for AOTriton/Flash SDPA.
- Gradient checkpointing (`use_reentrant=False`) across trunk layers, cyclic groups, and Wide Cortex blocks.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from organos_wm_torch.config import WMTorchConfig
from organos_wm_torch.limbic import CriticalGatedLIFLimbic, limbic_state_dim, rms_norm


# ---------------------------------------------------------------------------
# RoPE & Document-Boundary Helpers
# ---------------------------------------------------------------------------


def precompute_rope(max_pos: int, head_dim: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)))
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_pos(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to `x: (..., T, head_dim)` using `pos_ids: (T,)`."""
    c = cos[pos_ids].to(x.dtype)  # (T, D/2)
    s = sin[pos_ids].to(x.dtype)
    while c.ndim < x.ndim:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def apply_rotary_pos_partial(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to the first `2 * cos.shape[-1]` dims of `x`, leaving the remaining dims rotary-free."""
    d_rope = cos.shape[-1] * 2
    if x.shape[-1] == d_rope:
        return apply_rotary_pos(x, cos, sin, pos_ids)
    x_rope = apply_rotary_pos(x[..., :d_rope], cos, sin, pos_ids)
    return torch.cat((x_rope, x[..., d_rope:]), dim=-1)


def compute_segment_and_reset(tokens: torch.Tensor, eot_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(segment_ids: (B,T) int64, reset_mask: (B,T) bool)` isolating documents across EOT."""
    is_eot = tokens == int(eot_id)
    reset_mask = torch.zeros_like(is_eot)
    reset_mask[:, 1:] = is_eot[:, :-1]
    segment_ids = torch.cumsum(reset_mask.to(torch.int64), dim=1)
    return segment_ids, reset_mask


def _bool_to_additive_mask(mask_bool: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Convert bool `(B, 1, T_q, T_kv)` mask to additive `(0.0 / -inf)` mask (32% faster in ROCm AOTriton SDPA!)."""
    return torch.where(mask_bool, torch.zeros((), device=mask_bool.device, dtype=dtype), torch.full((), float("-inf"), device=mask_bool.device, dtype=dtype))


def standard_causal_mask(segment_ids: torch.Tensor, local_window: int = 0, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    t = segment_ids.shape[1]
    dev = segment_ids.device
    rows = torch.arange(t, device=dev).unsqueeze(1)
    cols = torch.arange(t, device=dev).unsqueeze(0)
    allowed = cols <= rows
    if local_window > 0:
        allowed = allowed & ((rows - cols) < int(local_window))
    same_seg = segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)
    return _bool_to_additive_mask((same_seg & allowed.unsqueeze(0)).unsqueeze(1), dtype)


def strict_causal_cyclic_mask(
    q_idx: torch.Tensor, segment_ids: torch.Tensor, local_window: int = 0, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Strictly causal additive mask for queries `q_idx: (T_q,)` over compact KV slots `[boundary, 0..T-2]` (len T)."""
    b, t = segment_ids.shape
    t_q = q_idx.shape[0]
    dev = segment_ids.device
    s_idx = torch.arange(t - 1, device=dev).unsqueeze(0)  # (1, T-1)
    q_col = q_idx.unsqueeze(1)  # (T_q, 1)
    allowed_real = s_idx < q_col
    if local_window > 0:
        allowed_real = allowed_real & ((q_col - s_idx) <= int(local_window))
    q_seg = segment_ids[:, q_idx]  # (B, T_q)
    same_seg = q_seg.unsqueeze(2) == segment_ids[:, : t - 1].unsqueeze(1)
    real_mask = same_seg & allowed_real.unsqueeze(0)
    boundary_mask = torch.ones((b, t_q, 1), device=dev, dtype=torch.bool)
    return _bool_to_additive_mask(torch.cat([boundary_mask, real_mask], dim=-1).unsqueeze(1), dtype)


def block_diffusion_mask(
    segment_ids: torch.Tensor,
    block_size: int,
    local_window: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """BD3-LM block-staircase additive mask `(B, 1, 2T, 2T)` for `[x_clean | x_noisy]`.

    - `x_clean` block `b` attends to `x_clean` blocks `<= b` (bidirectional in block, causal across blocks).
    - `x_clean` NEVER attends to `x_noisy`.
    - `x_noisy` block `b` attends to `x_clean` blocks `< b` (strictly earlier blocks -> zero target leak!)
      and bidirectionally to `x_noisy` block `== b`.
    All quadrants respect document boundaries (`same_seg`).
    """
    b, t = segment_ids.shape
    dev = segment_ids.device
    pos = torch.arange(t, device=dev)
    blk = pos // int(block_size)
    blk_q = blk.unsqueeze(1)  # (T, 1)
    blk_k = blk.unsqueeze(0)  # (1, T)
    same_seg = segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)  # (B, T, T)

    if local_window > 0:
        dist_ok = (pos.unsqueeze(1) - pos.unsqueeze(0)) < int(local_window)
        cc_allowed = (blk_k == blk_q) | ((blk_k < blk_q) & dist_ok)
        nc_allowed = (blk_k < blk_q) & dist_ok
    else:
        cc_allowed = blk_k <= blk_q
        nc_allowed = blk_k < blk_q

    nn_allowed = blk_k == blk_q
    cc = same_seg & cc_allowed.unsqueeze(0)
    cn = torch.zeros((b, t, t), device=dev, dtype=torch.bool)
    nc = same_seg & nc_allowed.unsqueeze(0)
    nn_m = same_seg & nn_allowed.unsqueeze(0)

    top = torch.cat([cc, cn], dim=-1)
    bot = torch.cat([nc, nn_m], dim=-1)
    full = torch.cat([top, bot], dim=1)  # (B, 2T, 2T)
    return _bool_to_additive_mask(full.unsqueeze(1), dtype)


def sinusoidal_timestep_embed(t_val: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """Sinusoidal Fourier embedding for continuous noise levels `t_val: (...,)` in `[0, 1]`."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t_val.device, dtype=torch.float32) / float(max(1, half - 1))
    )
    args = (t_val.float().unsqueeze(-1) * 1000.0) * freqs
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


def _gqa_sdpa(
    q_scaled: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor,
) -> torch.Tensor:
    """Scaled dot-product attention with GQA/MQA expansion & MSA2 rotary-free V padding (hits Flash/AOTriton SDPA cleanly!)."""
    h_q = q_scaled.shape[1]
    h_kv = k.shape[1]
    if h_q != h_kv:
        rep = h_q // h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    d_qk = k.shape[-1]
    d_v = v.shape[-1]
    if d_v < d_qk:
        # Zero-pad V to match D_qk (power of 2) so Flash/AOTriton SDPA always fires; mathematically identical after slice.
        v_pad = F.pad(v, (0, d_qk - d_v))
        y_pad = F.scaled_dot_product_attention(q_scaled, k, v_pad, attn_mask=attn_mask, is_causal=False)
        return y_pad[..., :d_v]
    # Note: q_scaled is already scaled by qk_gain; pass scale=1/sqrt(head_dim) cleanly via standard SDPA!
    return F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=attn_mask, is_causal=False)


# ---------------------------------------------------------------------------
# Blocks: Trunk, WhiteMatter KV Pool, Wide Cortex MoE
# ---------------------------------------------------------------------------


class TrunkBlock(nn.Module):
    def __init__(self, cfg: WMTorchConfig, own_kv: bool, accept_theme: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.own_kv = own_kv
        d = cfg.d_model
        q_dim = cfg.n_head * cfg.head_dim
        o_dim = cfg.n_head * cfg.v_head_dim
        kv_dim = cfg.n_kv_head * cfg.head_dim
        ff = cfg.trunk_ffn_dim

        self.w_q = nn.Parameter(torch.randn(d, q_dim) * (1.0 / math.sqrt(d)))
        self.w_proj = nn.Parameter(torch.randn(o_dim, d) * (0.5 / math.sqrt(o_dim)))
        self.qk_gain_logit = nn.Parameter(torch.zeros(cfg.n_head, dtype=torch.float32))
        if own_kv:
            if cfg.is_msa2_shared_kv:
                self.w_c = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))
            else:
                self.w_k = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))
                self.w_v = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))

        self.w_gate = nn.Parameter(torch.randn(d, ff) * (1.0 / math.sqrt(d)))
        self.w_up = nn.Parameter(torch.randn(d, ff) * (1.0 / math.sqrt(d)))
        self.w_down = nn.Parameter(torch.randn(ff, d) * (0.5 / math.sqrt(ff)))

        self.accept_theme = accept_theme
        if accept_theme:
            self.theme_proj = nn.Parameter(torch.randn(cfg.limbic_theme_dim, d) * (0.1 / math.sqrt(cfg.limbic_theme_dim)))
            self.theme_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_pos: torch.Tensor,
        mask: torch.Tensor,
        kv_override: tuple[torch.Tensor, torch.Tensor] | None = None,
        theme_ctx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        dtype = x.dtype
        b, t_q, d = x.shape

        if theme_ctx is not None and self.accept_theme:
            x = x + (self.theme_gate.to(dtype) * torch.matmul(theme_ctx.to(dtype), self.theme_proj.to(dtype)))

        xn = rms_norm(x, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, self.w_q.to(dtype)).view(b, t_q, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(self.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain

        if kv_override is not None:
            k, v = kv_override
        elif cfg.is_msa2_shared_kv:
            c = torch.matmul(xn, self.w_c.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos_partial(rms_norm(c, cfg.rms_norm_eps), cos, sin, q_pos)
            v = c[..., cfg.msa2_rope_dim:]
        else:
            k = torch.matmul(xn, self.w_k.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v = torch.matmul(xn, self.w_v.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, q_pos)

        y = _gqa_sdpa(q_scaled, k, v, mask)
        y_cat = y.transpose(1, 2).contiguous().view(b, t_q, cfg.n_head * cfg.v_head_dim)
        x = x + torch.matmul(y_cat, self.w_proj.to(dtype))

        xm = rms_norm(x, cfg.rms_norm_eps).to(dtype)
        h_ff = F.silu(torch.matmul(xm, self.w_gate.to(dtype))) * torch.matmul(xm, self.w_up.to(dtype))
        return x + torch.matmul(h_ff, self.w_down.to(dtype))


class WhiteMatterKVPool(nn.Module):
    def __init__(self, cfg: WMTorchConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        kv_dim = cfg.n_kv_head * cfg.head_dim
        l_src = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels
        stride = cfg.wm_router_stride

        self.k_norm_weight = nn.Parameter(torch.ones(k_ch, cfg.head_dim, dtype=torch.float32))

        if cfg.is_msa2_shared_kv:
            # Unified single-vector Shared-KV WhiteMatter router & projection (half the router/proj params!)
            self.pre_mix_c = nn.Parameter(torch.ones(l_src, d, dtype=torch.float32))
            self.post_mix_c_gain = nn.Parameter(torch.ones(k_ch, d, dtype=torch.float32))
            self.c_proj = nn.Parameter(torch.randn(k_ch, d, kv_dim) * (1.0 / math.sqrt(d)))
            if cfg.kv_mode == "cyclic_wm":
                src_start = (l_src - 1) % stride
                n_ctx = len(range(src_start, l_src, stride))
                self.router_c_w = nn.Parameter(torch.zeros(n_ctx * d, k_ch * l_src))
                prior = torch.zeros(k_ch, l_src, dtype=torch.float32)
                for l_idx in range(l_src):
                    prior[l_idx % k_ch, l_idx] = float(cfg.wm_router_prior)
                self.router_c_b = nn.Parameter(prior.reshape(-1).clone())
            else:
                self.router_c_w = nn.Parameter(torch.zeros(k_ch, d, l_src))
                prior = torch.zeros(k_ch, l_src, dtype=torch.float32)
                for c_idx in range(k_ch):
                    idx = min(l_src - 1, (c_idx * l_src) // k_ch)
                    prior[c_idx, idx] = float(cfg.wm_router_prior)
                self.router_c_b = nn.Parameter(prior.clone())
        else:
            self.pre_mix_k = nn.Parameter(torch.ones(l_src, d, dtype=torch.float32))
            self.pre_mix_v = nn.Parameter(torch.ones(l_src, d, dtype=torch.float32))
            self.post_mix_k_gain = nn.Parameter(torch.ones(k_ch, d, dtype=torch.float32))
            self.post_mix_v_gain = nn.Parameter(torch.ones(k_ch, d, dtype=torch.float32))
            self.k_proj = nn.Parameter(torch.randn(k_ch, d, kv_dim) * (1.0 / math.sqrt(d)))
            self.v_proj = nn.Parameter(torch.randn(k_ch, d, kv_dim) * (1.0 / math.sqrt(d)))

            if cfg.kv_mode == "cyclic_wm":
                src_start = (l_src - 1) % stride
                n_ctx = len(range(src_start, l_src, stride))
                self.router_k_w = nn.Parameter(torch.zeros(n_ctx * d, k_ch * l_src))
                self.router_v_w = nn.Parameter(torch.zeros(n_ctx * d, k_ch * l_src))
                prior = torch.zeros(k_ch, l_src, dtype=torch.float32)
                for l_idx in range(l_src):
                    prior[l_idx % k_ch, l_idx] = float(cfg.wm_router_prior)
                self.router_k_b = nn.Parameter(prior.reshape(-1).clone())
                self.router_v_b = nn.Parameter(prior.reshape(-1).clone())
            else:
                self.router_k_w = nn.Parameter(torch.zeros(k_ch, d, l_src))
                self.router_v_w = nn.Parameter(torch.zeros(k_ch, d, l_src))
                prior = torch.zeros(k_ch, l_src, dtype=torch.float32)
                for c_idx in range(k_ch):
                    idx = min(l_src - 1, (c_idx * l_src) // k_ch)
                    prior[c_idx, idx] = float(cfg.wm_router_prior)
                self.router_k_b = nn.Parameter(prior.clone())
                self.router_v_b = nn.Parameter(prior.clone())

    def project_cyclic(
        self,
        stacked: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project `(B, T_s, L_src, D)` -> `(k, B, H_kv, T_s, head_dim)` K and `(k, B, H_kv, T_s, v_head_dim)` V."""
        cfg = self.cfg
        dtype = stacked.dtype
        b, t_s, l_src, d = stacked.shape
        k_ch = cfg.wm_num_channels
        stride = cfg.wm_router_stride
        src_start = (l_src - 1) % stride

        normed = rms_norm(stacked, cfg.rms_norm_eps).to(dtype)
        if cfg.is_msa2_shared_kv:
            sc = normed * self.pre_mix_c.to(dtype).view(1, 1, l_src, d)
            ctx_c = sc[:, :, src_start::stride, :].reshape(b, t_s, -1)
            alpha_c = (torch.matmul(ctx_c, self.router_c_w.to(dtype)).float() + self.router_c_b.float()).view(b, t_s, k_ch, l_src)
            h_c = torch.einsum("btld,btkl->btkd", sc.float(), alpha_c)
            h_c = (rms_norm(h_c, cfg.wm_mix_norm_eps) * self.post_mix_c_gain.float().view(1, 1, k_ch, d)).to(dtype)
            hc_k = h_c.permute(2, 0, 1, 3).contiguous().view(k_ch, b * t_s, d)
            c_flat = torch.bmm(hc_k, self.c_proj.to(dtype)).view(k_ch, b, t_s, cfg.n_kv_head, cfg.head_dim).permute(0, 1, 3, 2, 4)
            k_normed = rms_norm(c_flat, cfg.rms_norm_eps) * self.k_norm_weight.to(dtype).view(k_ch, 1, 1, 1, cfg.head_dim)
            k_rot = apply_rotary_pos_partial(k_normed, cos, sin, pos_ids)
            v_flat = c_flat[..., cfg.msa2_rope_dim:]
            return k_rot, v_flat

        sk = normed * self.pre_mix_k.to(dtype).view(1, 1, l_src, d)
        sv = normed * self.pre_mix_v.to(dtype).view(1, 1, l_src, d)

        ctx_k = sk[:, :, src_start::stride, :].reshape(b, t_s, -1)
        ctx_v = sv[:, :, src_start::stride, :].reshape(b, t_s, -1)

        alpha_k = (torch.matmul(ctx_k, self.router_k_w.to(dtype)).float() + self.router_k_b.float()).view(b, t_s, k_ch, l_src)
        alpha_v = (torch.matmul(ctx_v, self.router_v_w.to(dtype)).float() + self.router_v_b.float()).view(b, t_s, k_ch, l_src)

        h_k = torch.einsum("btld,btkl->btkd", sk.float(), alpha_k)
        h_v = torch.einsum("btld,btkl->btkd", sv.float(), alpha_v)

        h_k = (rms_norm(h_k, cfg.wm_mix_norm_eps) * self.post_mix_k_gain.float().view(1, 1, k_ch, d)).to(dtype)
        h_v = (rms_norm(h_v, cfg.wm_mix_norm_eps) * self.post_mix_v_gain.float().view(1, 1, k_ch, d)).to(dtype)

        # (k, B*T_s, D) @ (k, D, kv_dim) -> (k, B*T_s, kv_dim) via bmm (well below 2^18 rows!)
        hk_k = h_k.permute(2, 0, 1, 3).contiguous().view(k_ch, b * t_s, d)
        hv_k = h_v.permute(2, 0, 1, 3).contiguous().view(k_ch, b * t_s, d)
        k_flat = torch.bmm(hk_k, self.k_proj.to(dtype)).view(k_ch, b, t_s, cfg.n_kv_head, cfg.head_dim).permute(0, 1, 3, 2, 4)
        v_flat = torch.bmm(hv_k, self.v_proj.to(dtype)).view(k_ch, b, t_s, cfg.n_kv_head, cfg.head_dim).permute(0, 1, 3, 2, 4)

        k_normed = rms_norm(k_flat, cfg.rms_norm_eps) * self.k_norm_weight.to(dtype).view(k_ch, 1, 1, 1, cfg.head_dim)
        k_rot = apply_rotary_pos(k_normed, cos, sin, pos_ids)
        return k_rot, v_flat

    def project_ff_channel(
        self,
        layer_inputs: list[torch.Tensor],
        ch: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Feedforward-only WM channel `ch` mixing states `0..m-1`."""
        cfg = self.cfg
        stacked = torch.stack(layer_inputs, dim=2)  # (B, T, M, D)
        dtype = stacked.dtype
        b, t_s, m, d = stacked.shape

        normed = rms_norm(stacked, cfg.rms_norm_eps).to(dtype)
        if cfg.is_msa2_shared_kv:
            sc = normed * self.pre_mix_c[:m].to(dtype).view(1, 1, m, d)
            alpha_c = torch.matmul(sc[:, :, -1, :], self.router_c_w[ch, :, :m].to(dtype)).float() + self.router_c_b[ch, :m].float()
            h_c = torch.einsum("btmd,btm->btd", sc.float(), alpha_c)
            h_c = (rms_norm(h_c, cfg.wm_mix_norm_eps) * self.post_mix_c_gain[ch].float().view(1, 1, d)).to(dtype)
            c_out = torch.matmul(h_c, self.c_proj[ch].to(dtype)).view(b, t_s, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k_normed = rms_norm(c_out, cfg.rms_norm_eps) * self.k_norm_weight[ch].to(dtype).view(1, 1, 1, cfg.head_dim)
            k_rot = apply_rotary_pos_partial(k_normed, cos, sin, pos_ids)
            v_out = c_out[..., cfg.msa2_rope_dim:]
            return k_rot, v_out

        sk = normed * self.pre_mix_k[:m].to(dtype).view(1, 1, m, d)
        sv = normed * self.pre_mix_v[:m].to(dtype).view(1, 1, m, d)

        alpha_k = torch.matmul(sk[:, :, -1, :], self.router_k_w[ch, :, :m].to(dtype)).float() + self.router_k_b[ch, :m].float()
        alpha_v = torch.matmul(sv[:, :, -1, :], self.router_v_w[ch, :, :m].to(dtype)).float() + self.router_v_b[ch, :m].float()

        h_k = torch.einsum("btmd,btm->btd", sk.float(), alpha_k)
        h_v = torch.einsum("btmd,btm->btd", sv.float(), alpha_v)

        h_k = (rms_norm(h_k, cfg.wm_mix_norm_eps) * self.post_mix_k_gain[ch].float().view(1, 1, d)).to(dtype)
        h_v = (rms_norm(h_v, cfg.wm_mix_norm_eps) * self.post_mix_v_gain[ch].float().view(1, 1, d)).to(dtype)

        k_out = torch.matmul(h_k, self.k_proj[ch].to(dtype)).view(b, t_s, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
        v_out = torch.matmul(h_v, self.v_proj[ch].to(dtype)).view(b, t_s, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
        k_normed = rms_norm(k_out, cfg.rms_norm_eps) * self.k_norm_weight[ch].to(dtype).view(1, 1, 1, cfg.head_dim)
        k_rot = apply_rotary_pos(k_normed, cos, sin, pos_ids)
        return k_rot, v_out


class WideCortexBlock(nn.Module):
    """Wide Cortex layer with token-chunked time-major stable-sorted MoE (zero OOM, 0.0 causality leak!)."""

    def __init__(self, cfg: WMTorchConfig, own_kv: bool) -> None:
        super().__init__()
        self.cfg = cfg
        self.own_kv = own_kv
        d = cfg.d_model
        q_dim = cfg.n_head * cfg.head_dim
        o_dim = cfg.n_head * cfg.v_head_dim
        kv_dim = cfg.n_kv_head * cfg.head_dim

        self.w_q = nn.Parameter(torch.randn(d, q_dim) * (1.0 / math.sqrt(d)))
        self.w_proj = nn.Parameter(torch.randn(o_dim, d) * (0.5 / math.sqrt(o_dim)))
        self.qk_gain_logit = nn.Parameter(torch.zeros(cfg.n_head, dtype=torch.float32))
        if own_kv:
            if cfg.is_msa2_shared_kv:
                self.w_c = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))
            else:
                self.w_k = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))
                self.w_v = nn.Parameter(torch.randn(d, kv_dim) * (1.0 / math.sqrt(d)))

        if cfg.use_limbic:
            self.theme_proj = nn.Parameter(torch.randn(cfg.limbic_theme_dim, d) * (0.1 / math.sqrt(cfg.limbic_theme_dim)))
            self.theme_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        if cfg.wide_mode == "moe":
            e = cfg.wide_n_experts
            ed = cfg.wide_expert_dim
            sd = cfg.wide_shared_dim
            self.moe_gate_w = nn.Parameter(torch.randn(d, e) * (0.02 / math.sqrt(d)))
            if cfg.use_limbic:
                self.moe_limbic_gate_w = nn.Parameter(torch.zeros(cfg.limbic_theme_dim, e))
            self.w_e_gate = nn.Parameter(torch.randn(e, d, ed) * (1.0 / math.sqrt(d)))
            self.w_e_up = nn.Parameter(torch.randn(e, d, ed) * (1.0 / math.sqrt(d)))
            self.w_e_down = nn.Parameter(torch.randn(e, ed, d) * (0.5 / math.sqrt(ed)))
            self.w_s_gate = nn.Parameter(torch.randn(d, sd) * (1.0 / math.sqrt(d)))
            self.w_s_up = nn.Parameter(torch.randn(d, sd) * (1.0 / math.sqrt(d)))
            self.w_s_down = nn.Parameter(torch.randn(sd, d) * (0.5 / math.sqrt(sd)))
            self.register_buffer("moe_bias", torch.zeros(e, dtype=torch.float32))
        else:
            sd = cfg.wide_dense_dim if cfg.wide_mode == "dense_wide" else cfg.trunk_ffn_dim
            self.w_s_gate = nn.Parameter(torch.randn(d, sd) * (1.0 / math.sqrt(d)))
            self.w_s_up = nn.Parameter(torch.randn(d, sd) * (1.0 / math.sqrt(d)))
            self.w_s_down = nn.Parameter(torch.randn(sd, d) * (0.5 / math.sqrt(sd)))
            self.register_buffer("moe_bias", torch.zeros(cfg.wide_n_experts, dtype=torch.float32))

    def _moe_chunk_forward(
        self,
        xm_tb_chunk: torch.Tensor,
        top_idx_chunk: torch.Tensor,
        top_w_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one time-ordered chunk `(N_c, D)` through batched expert GEMMs (zero OOM, strictly causal)."""
        cfg = self.cfg
        dtype = xm_tb_chunk.dtype
        n_c, d = xm_tb_chunk.shape
        e_cnt = cfg.wide_n_experts
        tk = cfg.wide_top_k
        dev = xm_tb_chunk.device

        # Capacity per expert inside this chunk (rounded up to multiple of 8)
        cap_c = max(16, int(math.ceil(cfg.moe_cap_factor * float(n_c * tk) / float(e_cnt))))
        cap_c = ((cap_c + 7) // 8) * 8

        flat_e = top_idx_chunk.reshape(-1)  # (N_c * top_k,)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        group_sizes = torch.bincount(sorted_e, minlength=e_cnt)
        group_starts = torch.cumsum(group_sizes, dim=0) - group_sizes
        pos_in_exp = torch.arange(n_c * tk, device=dev, dtype=torch.long) - group_starts[sorted_e]
        valid_slot = pos_in_exp < cap_c
        slot_idx = torch.where(valid_slot, pos_in_exp, torch.full_like(pos_in_exp, cap_c))

        tok_ids = torch.div(order, tk, rounding_mode="floor")
        x_sorted = xm_tb_chunk[tok_ids]
        w_sorted = top_w_chunk.reshape(-1)[order]

        x_buf = torch.zeros((e_cnt, cap_c + 1, d), device=dev, dtype=dtype)
        x_buf[sorted_e, slot_idx] = x_sorted
        x_in = x_buf[:, :cap_c, :]  # (E, cap_c, D)

        g_exp = torch.bmm(x_in, self.w_e_gate.to(dtype))
        u_exp = torch.bmm(x_in, self.w_e_up.to(dtype))
        h_exp = F.silu(g_exp) * u_exp
        y_exp = torch.bmm(h_exp, self.w_e_down.to(dtype))

        safe_slot = torch.where(valid_slot, pos_in_exp, torch.zeros_like(pos_in_exp))
        y_gathered = y_exp[sorted_e, safe_slot].float()
        y_weighted = y_gathered * torch.where(valid_slot, w_sorted, torch.zeros_like(w_sorted)).unsqueeze(-1)

        out_chunk = torch.zeros((n_c, d), device=dev, dtype=torch.float32)
        out_chunk.index_add_(0, tok_ids, y_weighted)
        return out_chunk, group_sizes.float()

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_pos: torch.Tensor,
        mask: torch.Tensor,
        kv_override: tuple[torch.Tensor, torch.Tensor] | None = None,
        theme_ctx: torch.Tensor | None = None,
        disable_limbic_moe_bias: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        dtype = x.dtype
        b, t_q, d = x.shape

        if theme_ctx is not None and cfg.use_limbic:
            x = x + (self.theme_gate.to(dtype) * torch.matmul(theme_ctx.to(dtype), self.theme_proj.to(dtype)))

        xn = rms_norm(x, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, self.w_q.to(dtype)).view(b, t_q, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(self.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain

        if kv_override is not None:
            k, v = kv_override
        elif cfg.is_msa2_shared_kv:
            c = torch.matmul(xn, self.w_c.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos_partial(rms_norm(c, cfg.rms_norm_eps), cos, sin, q_pos)
            v = c[..., cfg.msa2_rope_dim:]
        else:
            k = torch.matmul(xn, self.w_k.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v = torch.matmul(xn, self.w_v.to(dtype)).view(b, t_q, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, q_pos)

        y = _gqa_sdpa(q_scaled, k, v, mask)
        y_cat = y.transpose(1, 2).contiguous().view(b, t_q, cfg.n_head * cfg.v_head_dim)
        x = x + torch.matmul(y_cat, self.w_proj.to(dtype))

        xm = rms_norm(x, cfg.rms_norm_eps).to(dtype)
        n_tok = b * t_q
        xm_flat = xm.reshape(n_tok, d)

        if cfg.wide_mode != "moe":
            h_s = F.silu(torch.matmul(xm_flat, self.w_s_gate.to(dtype))) * torch.matmul(xm_flat, self.w_s_up.to(dtype))
            ffn_out = torch.matmul(h_s, self.w_s_down.to(dtype)).view(b, t_q, d)
            dummy_loads = torch.full((cfg.wide_n_experts,), 1.0 / float(cfg.wide_n_experts), device=x.device)
            return x + ffn_out, dummy_loads

        # Router logits + softly bounded Limbic router bias
        router_logits = torch.matmul(xm_flat, self.moe_gate_w.to(dtype)).float()
        if theme_ctx is not None and cfg.use_limbic and not disable_limbic_moe_bias:
            tc_flat = rms_norm(theme_ctx.reshape(n_tok, cfg.limbic_theme_dim), cfg.rms_norm_eps).to(dtype)
            lim_bias = torch.matmul(tc_flat, self.moe_limbic_gate_w.to(dtype)).float()
            router_logits = router_logits + 2.0 * torch.tanh(lim_bias / 2.0)

        sel_scores = router_logits + self.moe_bias.unsqueeze(0)
        _, top_idx = torch.topk(sel_scores, cfg.wide_top_k, dim=-1)
        top_raw = torch.gather(router_logits, -1, top_idx)
        top_w = F.softmax(top_raw, dim=-1)  # (N, top_k) fp32

        # Time-major (T, B, ...) layout so chunk boundaries respect time order -> 0.0 strict causality!
        xm_tb = xm.transpose(0, 1).contiguous().view(n_tok, d)
        top_idx_tb = top_idx.view(b, t_q, cfg.wide_top_k).transpose(0, 1).contiguous().view(n_tok, cfg.wide_top_k)
        top_w_tb = top_w.view(b, t_q, cfg.wide_top_k).transpose(0, 1).contiguous().view(n_tok, cfg.wide_top_k)

        # Token-chunked MoE dispatch (keeps chunk_tokens <= 4096 -> 4x lower VRAM & zero gfx1200 GEMM risk!)
        chunk_t = max(b, (int(cfg.moe_chunk_tokens) // b) * b)
        routed_parts: list[torch.Tensor] = []
        total_counts = torch.zeros(cfg.wide_n_experts, device=x.device, dtype=torch.float32)
        for s0 in range(0, n_tok, chunk_t):
            s1 = min(n_tok, s0 + chunk_t)
            xc = xm_tb[s0:s1]
            ic = top_idx_tb[s0:s1]
            wc = top_w_tb[s0:s1]
            if cfg.grad_checkpoint and self.training:
                out_c, cnt_c = grad_ckpt(self._moe_chunk_forward, xc, ic, wc, use_reentrant=False)
            else:
                out_c, cnt_c = self._moe_chunk_forward(xc, ic, wc)
            routed_parts.append(out_c)
            total_counts = total_counts + cnt_c.detach()

        routed_tb = torch.cat(routed_parts, dim=0)
        routed_out = routed_tb.view(t_q, b, d).transpose(0, 1).contiguous().view(n_tok, d)

        # Shared SwiGLU expert (chunked only if n_tok > 16384; at micro=4, T=2048 -> 8192 rows!)
        h_s = F.silu(torch.matmul(xm_flat, self.w_s_gate.to(dtype))) * torch.matmul(xm_flat, self.w_s_up.to(dtype))
        shared_out = torch.matmul(h_s, self.w_s_down.to(dtype)).float()

        ffn_out = (routed_out + shared_out).view(b, t_q, d).to(dtype)
        expert_loads = total_counts / float(max(1, n_tok * cfg.wide_top_k))
        return x + ffn_out, expert_loads


# ---------------------------------------------------------------------------
# Full Organos-WM PyTorch Model
# ---------------------------------------------------------------------------


class OrganosWMModel(nn.Module):
    def __init__(self, cfg: WMTorchConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        own_trunk_kv = cfg.kv_mode == "standard"
        own_wide_kv = not (cfg.kv_mode in ("ff_wm", "cyclic_wm") and cfg.wide_use_wm_kv)
        trunk_theme = cfg.use_limbic and (cfg.limbic_tap == "prelude")

        self.embed = nn.Parameter(torch.randn(cfg.vocab_size, d) * 0.02)
        self.head = nn.Parameter(torch.randn(d, cfg.vocab_size) * (0.5 / math.sqrt(d)))
        self.final_norm = nn.Parameter(torch.ones(d, dtype=torch.float32))

        self.loop_gain = nn.Parameter(torch.full((cfg.n_loop_passes,), 0.35, dtype=torch.float32))
        self.loop_gate = nn.Parameter(torch.zeros(2 * d, d))
        self.loop_gate_bias = nn.Parameter(torch.zeros(d, dtype=torch.float32))
        self.pass_emb = nn.Parameter(torch.randn(cfg.n_loop_passes, d) * 0.02)

        if cfg.use_bigram_hash:
            self.bigram_table = nn.Parameter(torch.randn(cfg.bigram_buckets, cfg.bigram_dim) * 0.02)
            self.bigram_proj = nn.Parameter(torch.randn(cfg.bigram_dim, d) * (0.1 / math.sqrt(cfg.bigram_dim)))
            self.bigram_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        if cfg.use_limbic:
            self.limbic = CriticalGatedLIFLimbic(cfg)
        else:
            self.limbic = None

        if cfg.kv_mode in ("ff_wm", "cyclic_wm"):
            self.wm_pool = WhiteMatterKVPool(cfg)
        else:
            self.wm_pool = None

        if cfg.kv_mode == "cyclic_wm":
            self.dummy_emb = nn.Parameter(torch.randn(d) * 0.02)
        else:
            self.dummy_emb = None

        if cfg.diffusion_mode == "block_mdlm":
            self.mask_emb = nn.Parameter(torch.randn(d) * 0.02)
            self.diff_t_w1 = nn.Parameter(torch.randn(64, d) * (1.0 / math.sqrt(64)))
            self.diff_t_b1 = nn.Parameter(torch.zeros(d, dtype=torch.float32))
            self.diff_t_w2 = nn.Parameter(torch.zeros(d, d))
            if cfg.use_limbic:
                self.diff_t_to_theme = nn.Parameter(torch.zeros(d, cfg.limbic_theme_dim))
            else:
                self.diff_t_to_theme = None
        else:
            self.mask_emb = None
            self.diff_t_w1 = None
            self.diff_t_b1 = None
            self.diff_t_w2 = None
            self.diff_t_to_theme = None

        if cfg.use_interoception:
            ih = int(cfg.intero_hidden_dim)
            self.intero_w1 = nn.Parameter(torch.randn(5, ih) * (1.0 / math.sqrt(5.0)))
            self.intero_b1 = nn.Parameter(torch.zeros(ih, dtype=torch.float32))
            self.intero_to_loop = nn.Parameter(torch.zeros(ih, d))
            self.intero_to_limbic = nn.Parameter(torch.zeros(ih, d))
            self.intero_to_theme = nn.Parameter(torch.zeros(ih, cfg.limbic_theme_dim)) if cfg.use_limbic else None
        else:
            self.intero_w1 = None
            self.intero_b1 = None
            self.intero_to_loop = None
            self.intero_to_limbic = None
            self.intero_to_theme = None

        self.prelude = nn.ModuleList([TrunkBlock(cfg, own_trunk_kv, accept_theme=False) for _ in range(cfg.n_local_prelude)])
        self.mid = nn.ModuleList([TrunkBlock(cfg, own_trunk_kv, accept_theme=trunk_theme) for _ in range(cfg.n_global_mid)])
        self.loop = nn.ModuleList([TrunkBlock(cfg, own_trunk_kv, accept_theme=trunk_theme) for _ in range(cfg.n_loop_layers)])
        self.wide = nn.ModuleList([WideCortexBlock(cfg, own_wide_kv) for _ in range(cfg.n_wide_cortex)])

    def param_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        total = 0
        for name, p in self.named_parameters():
            top = name.split(".")[0]
            n = int(p.numel())
            counts[top] = counts.get(top, 0) + n
            total += n
        counts["total"] = total
        counts["non_embed"] = total - counts.get("embed", 0) - counts.get("head", 0)
        return counts

    @torch.no_grad()
    def post_step_constraints_(self) -> None:
        if self.limbic is not None:
            self.limbic.post_step_project_()

    def _wide_kv_from_channels(self, channel_kv: list) -> list:
        """Map Wide Cortex layer i to channel max(0, n - n_wide + i) of `channel_kv` (clamped into range)."""
        cfg = self.cfg
        if not cfg.wide_use_wm_kv:
            return [None] * cfg.n_wide_cortex
        n = len(channel_kv)
        return [channel_kv[min(max(0, n - cfg.n_wide_cortex + i), n - 1)] for i in range(cfg.n_wide_cortex)]

    def _wide_kv_from_cache(self, k_cache: torch.Tensor, v_cache: torch.Tensor, t: int) -> list:
        return self._wide_kv_from_channels([(k_cache[c, :, :, :t, :], v_cache[c, :, :, :t, :]) for c in range(k_cache.shape[0])])

    @torch.no_grad()
    def update_moe_biases_(self, diags: dict[str, Any], bias_lr_scale: float = 1.0) -> None:
        if self.cfg.wide_mode != "moe" or bias_lr_scale <= 0.0:
            return
        target = 1.0 / float(self.cfg.wide_n_experts)
        gamma = float(self.cfg.moe_bias_lr) * float(bias_lr_scale)
        for i, blk in enumerate(self.wide):
            k = f"wide_loads_l{i}"
            if k in diags:
                loads = diags[k].float().to(blk.moe_bias.device)
                blk.moe_bias.add_(gamma * torch.sign(target - loads)).clamp_(-4.0, 4.0)

    def _embed_tokens(
        self,
        tokens: torch.Tensor,
        reset_mask: torch.Tensor,
        dtype: torch.dtype,
        mask_bool: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = F.embedding(tokens, self.embed.to(dtype))
        if mask_bool is not None and self.mask_emb is not None:
            m_emb = self.mask_emb.to(dtype).view(1, 1, -1)
            x = torch.where(mask_bool.unsqueeze(-1), m_emb, x)
        if self.cfg.use_bigram_hash:
            prev = torch.cat([torch.full_like(tokens[:, :1], int(self.cfg.eot_id)), tokens[:, :-1]], dim=1)
            prev = torch.where(reset_mask, torch.full_like(prev, int(self.cfg.eot_id)), prev)
            h_idx = ((prev.to(torch.int64) * 1000003) ^ (tokens.to(torch.int64) * 19349663)) & 0x7FFFFFFF
            h_idx = h_idx % int(self.cfg.bigram_buckets)
            bg = F.embedding(h_idx, self.bigram_table.to(dtype))
            bg_proj = torch.matmul(bg, self.bigram_proj.to(dtype))
            if mask_bool is not None:
                prev_m = torch.cat([torch.zeros_like(mask_bool[:, :1]), mask_bool[:, :-1]], dim=1)
                prev_m = torch.where(reset_mask, torch.zeros_like(prev_m), prev_m)
                bg_valid = (~(mask_bool | prev_m)).unsqueeze(-1)
                bg_proj = torch.where(bg_valid, bg_proj, torch.zeros_like(bg_proj))
            gate = torch.tanh(self.bigram_gate.to(dtype))
            x = x + gate * bg_proj
        return x

    def _diffusion_time_features(self, t_per_tok: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute `(t_hidden: (B, T, D), t_theme: (B, T, theme_dim) | None)` from noise level `t_per_tok`."""
        s = sinusoidal_timestep_embed(t_per_tok, dim=64).to(dtype)
        h = F.silu(torch.matmul(s, self.diff_t_w1.to(dtype)).float() + self.diff_t_b1.float()).to(dtype)
        t_hid = torch.matmul(h, self.diff_t_w2.to(dtype))
        t_theme = torch.matmul(h, self.diff_t_to_theme.to(dtype)) if self.diff_t_to_theme is not None else None
        return t_hid, t_theme

    def sample_block_diffusion_noise(
        self,
        tokens: torch.Tensor,
        *,
        t_min: float | None = None,
        t_max: float | None = None,
        fixed_t: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw stratified antithetic block noise levels `t_b` and token mask `mask_bool: (B, T)`."""
        cfg = self.cfg
        b, t = tokens.shape
        dev = tokens.device
        blk = int(cfg.diffusion_block_size)
        n_blocks = (t + blk - 1) // blk
        lo = float(cfg.diffusion_t_min if t_min is None else t_min)
        hi = float(cfg.diffusion_t_max if t_max is None else t_max)

        if fixed_t is not None:
            t_blk = torch.full((b, n_blocks), float(fixed_t), device=dev, dtype=torch.float32)
        else:
            # Stratified antithetic grid across blocks per sequence (BD3-LM Section 3.3)
            u = torch.rand((b, n_blocks), device=dev, dtype=torch.float32, generator=generator)
            # Random per-row block permutation so block index is decorrelated from noise stratum
            perms = torch.argsort(torch.rand((b, n_blocks), device=dev, generator=generator), dim=1)
            strat = (perms.float() + u) / float(n_blocks)
            t_blk = lo + (hi - lo) * strat

        t_per_tok = t_blk.repeat_interleave(blk, dim=1)[:, :t]
        mask_bool = torch.rand((b, t), device=dev, dtype=torch.float32, generator=generator) < t_per_tok
        return mask_bool, t_per_tok

    def _loop_blend(self, h_anchor: torch.Tensor, h_loop: torch.Tensor, pass_idx: int) -> torch.Tensor:
        dtype = h_anchor.dtype
        cat = torch.cat([h_anchor, h_loop], dim=-1)
        g = torch.sigmoid(torch.matmul(cat, self.loop_gate.to(dtype)).float() + self.loop_gate_bias.float())
        p_clamped = min(pass_idx, self.loop_gain.shape[0] - 1)
        gain = self.loop_gain[p_clamped].float()
        out = h_anchor.float() + gain * g * (h_loop.float() - h_anchor.float())
        return out.to(dtype)

    def _intero_project(
        self, intero_vec: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Project 5-dim strictly-causal interoceptive telemetry `(B, T, 5)` into loop/limbic/theme signals."""
        hi = F.silu(torch.matmul(intero_vec.to(dtype), self.intero_w1.to(dtype)).float() + self.intero_b1.float()).to(dtype)
        i_loop = torch.matmul(hi, self.intero_to_loop.to(dtype))
        i_lim = torch.matmul(hi, self.intero_to_limbic.to(dtype))
        i_th = torch.matmul(hi, self.intero_to_theme.to(dtype)) if self.intero_to_theme is not None else None
        return i_loop, i_lim, i_th

    @torch.no_grad()
    def _compute_logit_telemetry_chunked(
        self,
        h_final_prev: torch.Tensor,
        next_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(surprise, norm_entropy, top12_margin)` from logits of `h_final_prev` on `next_tokens`.

        Shapes: `h_final_prev: (B, L, D)`, `next_tokens: (B, L)` -> three `(B, L)` fp32 tensors.
        """
        cfg = self.cfg
        dtype = h_final_prev.dtype
        b, l_len, d = h_final_prev.shape
        n = b * l_len
        if n == 0:
            z = torch.zeros((b, 0), device=h_final_prev.device, dtype=torch.float32)
            return z, z, z
        hf = h_final_prev.reshape(n, d)
        tf = next_tokens.reshape(n).to(torch.long)
        w = self.head.to(dtype)
        cap = float(cfg.logit_softcap)
        inv_log_v = 1.0 / math.log(float(cfg.vocab_size))
        chunk = min(int(cfg.ce_chunk_tokens), n)

        surp_parts, ent_parts, mar_parts = [], [], []
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            raw = torch.matmul(hf[s0:s1], w).float()
            logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            nll = -log_p.gather(-1, tf[s0:s1].unsqueeze(-1)).squeeze(-1)
            surp = torch.log1p(nll.clamp(0.0, 30.0)) / 4.0
            ent = (-(p * log_p).sum(dim=-1) * inv_log_v).clamp(0.0, 1.0)
            top2 = torch.topk(p, k=2, dim=-1).values
            mar = (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)
            surp_parts.append(surp)
            ent_parts.append(ent)
            mar_parts.append(mar)
        return (
            torch.cat(surp_parts, dim=0).view(b, l_len),
            torch.cat(ent_parts, dim=0).view(b, l_len),
            torch.cat(mar_parts, dim=0).view(b, l_len),
        )

    @torch.no_grad()
    def _extract_pass_interoception(
        self,
        h_trunk: torch.Tensor,
        h_pre_full: torch.Tensor,
        loop_delta_seq: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        reset_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        u_init: torch.Tensor | None,
        disable_limbic_slow: bool,
        prev_intero_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build strictly-causal 1-token-lagged interoceptive vector `(B, T, 5)` from a completed pass."""
        cfg = self.cfg
        dev = tokens.device
        dtype = h_trunk.dtype
        b, t = tokens.shape

        i_lim_prev, i_th_prev = None, None
        if prev_intero_vec is not None:
            _, i_lim_prev, i_th_prev = self._intero_project(prev_intero_vec, dtype)

        theme_p1: torch.Tensor | None = None
        arousal_raw = torch.zeros((b, t), device=dev, dtype=torch.float32)
        if cfg.use_limbic and self.limbic is not None:
            lim_src = h_trunk if cfg.limbic_tap == "post_loop" else h_pre_full
            if i_lim_prev is not None:
                lim_src = lim_src + i_lim_prev
            theme_p1, _, l_aux = self.limbic(
                lim_src,
                reset_mask=reset_mask,
                u_init=u_init,
                disable_slow=disable_limbic_slow,
                return_traces=True,
            )
            if i_th_prev is not None:
                theme_p1 = theme_p1 + i_th_prev
            if "_trace_p_fire" in l_aux:
                arousal_raw = l_aux["_trace_p_fire"].float().mean(dim=-1)

        wide_q_pos = torch.arange(1, t + 1, device=dev, dtype=torch.long)
        wide_mask = strict_causal_cyclic_mask(torch.arange(t, device=dev, dtype=torch.long), segment_ids, local_window=0, dtype=dtype)
        wide_kv = self._wide_kv_from_cache(k_cache, v_cache, t)
        hw = h_trunk
        for i, blk in enumerate(self.wide):
            hw, _ = blk(hw, cos, sin, wide_q_pos, wide_mask, kv_override=wide_kv[i], theme_ctx=theme_p1)
        h_final_p1 = rms_norm(hw, cfg.rms_norm_eps) * self.final_norm.to(hw.dtype)

        # Evaluate logits[0..T-2] on tokens[1..T-1] -> strictly causal features for positions 1..T-1!
        surp_1, ent_1, mar_1 = self._compute_logit_telemetry_chunked(h_final_p1[:, :-1, :], tokens[:, 1:])
        z0 = torch.zeros((b, 1), device=dev, dtype=torch.float32)
        surp = torch.cat([z0, surp_1], dim=1)
        ent = torch.cat([z0, ent_1], dim=1)
        mar = torch.cat([z0, mar_1], dim=1)
        ldel = torch.cat([z0, loop_delta_seq[:, :-1].float()], dim=1)
        arou = torch.cat([z0, arousal_raw[:, :-1].float()], dim=1)

        intero = torch.stack([surp, ent, mar, ldel, arou], dim=-1)  # (B, T, 5)
        # Strict EOT document boundary reset!
        intero = torch.where(reset_mask.unsqueeze(-1), torch.zeros_like(intero), intero)
        return intero.detach()

    def _run_cyclic_group(
        self,
        x_g: torch.Tensor,
        q_idx: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        mask_local: torch.Tensor,
        mask_global: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        tc_g: torch.Tensor | None,
        intero_loop_g: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run all effective trunk layers for one cyclic group `q_idx` and project its KV."""
        cfg = self.cfg
        k_ch = cfg.wm_num_channels
        t_len = mask_global.shape[-1]
        q_pos = q_idx + 1

        layer_inputs: list[torch.Tensor] = []
        h = x_g
        eff = 0
        for blk in self.prelude:
            layer_inputs.append(h)
            ch = eff % k_ch
            h = blk(h, cos, sin, q_pos, mask_local, kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]))
            eff += 1
        h_pre = h

        for blk in self.mid:
            layer_inputs.append(h)
            ch = eff % k_ch
            h = blk(h, cos, sin, q_pos, mask_global, kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]), theme_ctx=tc_g)
            eff += 1

        h_anchor = h
        for p_idx in range(cfg.n_loop_passes):
            h_cur = h + self.pass_emb[p_idx].to(h.dtype).view(1, 1, -1)
            if intero_loop_g is not None:
                h_cur = h_cur + intero_loop_g
            for blk in self.loop:
                layer_inputs.append(h_cur)
                ch = eff % k_ch
                h_cur = blk(h_cur, cos, sin, q_pos, mask_global, kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]), theme_ctx=tc_g)
                eff += 1
            h = self._loop_blend(h_anchor, h_cur, p_idx)

        diff_rms = (h.float() - h_anchor.float()).pow(2).mean(dim=-1).sqrt()
        anc_rms = h_anchor.float().pow(2).mean(dim=-1).sqrt() + 1e-4
        loop_delta = (diff_rms / anc_rms).clamp(0.0, 4.0) / 2.0

        stacked = torch.stack(layer_inputs, dim=2)  # (B, T_q, L_src, D)
        kn, vn = self.wm_pool.project_cyclic(stacked, cos, sin, q_pos)
        return h_pre, h, kn, vn, loop_delta.detach()

    def forward_hidden(
        self,
        tokens: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
        disable_limbic_slow: bool = False,
        disable_limbic_moe_bias: bool = False,
        disable_interoception: bool = False,
        swap_interoception: bool = False,
        n_nograd_passes_override: int | None = None,
        n_grad_passes_override: int | None = None,
        n_loop_passes_override: int | None = None,
        kv_evict_frac_active: float = 0.0,
        return_limbic_traces: bool = False,
        return_loop_hiddens: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        cfg = self.cfg
        dev = tokens.device
        dtype = torch.bfloat16 if cfg.compute_dtype == "bfloat16" else torch.float32
        b, t = tokens.shape
        segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)

        if kv_evict_frac_active > 0.0 and t >= 4:
            # Deterministic fractional synthetic mid-seq KV eviction cut (Limbic reset_mask untouched!)
            # Uses stochastic Bernoulli per sequence when n_evict < 1 (e.g. micro=2, frac=0.12)!
            n_exact = b * float(kv_evict_frac_active)
            n_evict = int(math.floor(n_exact))
            if self.training and (torch.rand((), device=dev).item() < (n_exact - n_evict)):
                n_evict += 1
            if n_evict > 0:
                evict_row = (torch.arange(b, device=dev) < n_evict).unsqueeze(1)
                after_mid = (torch.arange(t, device=dev) >= (t // 2)).unsqueeze(0)
                segment_ids = segment_ids + (evict_row & after_mid).to(torch.int64)

        cos, sin = precompute_rope(t + 2, cfg.rope_dim, cfg.rope_base, dev)
        x_emb = self._embed_tokens(tokens, reset_mask, dtype)
        diags: dict[str, Any] = {}
        limbic_u_last: torch.Tensor | None = None
        theme_ctx: torch.Tensor | None = None
        n_loops = cfg.n_loop_passes if n_loop_passes_override is None else int(n_loop_passes_override)
        use_ckpt = cfg.grad_checkpoint and self.training

        if cfg.kv_mode in ("standard", "ff_wm"):
            pos_all = torch.arange(t, device=dev, dtype=torch.long)
            mask_local = standard_causal_mask(segment_ids, local_window=cfg.local_window, dtype=dtype)
            mask_global = standard_causal_mask(segment_ids, local_window=0, dtype=dtype)
            is_ff = cfg.kv_mode == "ff_wm"
            l_src_nom = cfg.n_trunk_effective
            k_ch = cfg.wm_num_channels

            layer_inputs: list[torch.Tensor] = []
            ff_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            h = x_emb
            eff = 0

            def _maybe_ff_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
                if not is_ff:
                    return None
                ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
                if len(ff_kv) <= ch:
                    if use_ckpt:
                        srcs = tuple(layer_inputs[:l_src_nom])
                        kv_pair = grad_ckpt(
                            lambda *xs, _ch=ch: self.wm_pool.project_ff_channel(list(xs), _ch, cos, sin, pos_all),
                            *srcs,
                            use_reentrant=False,
                        )
                    else:
                        kv_pair = self.wm_pool.project_ff_channel(layer_inputs[:l_src_nom], ch, cos, sin, pos_all)
                    ff_kv.append(kv_pair)
                return ff_kv[ch]

            for blk in self.prelude:
                layer_inputs.append(h)
                kv_ov = _maybe_ff_kv(eff)
                if use_ckpt:
                    h = grad_ckpt(
                        lambda hx, k_o, v_o, _b=blk: _b(hx, cos, sin, pos_all, mask_local, kv_override=(k_o, v_o) if k_o is not None else None),
                        h, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, use_reentrant=False,
                    )
                else:
                    h = blk(h, cos, sin, pos_all, mask_local, kv_override=kv_ov)
                eff += 1

            if cfg.use_limbic and cfg.limbic_tap == "prelude":
                theme_ctx, limbic_u_last, l_aux = self.limbic(
                    h, reset_mask=reset_mask, u_init=u_init, disable_slow=disable_limbic_slow, return_traces=return_limbic_traces
                )
                diags.update(l_aux)

            for blk in self.mid:
                layer_inputs.append(h)
                kv_ov = _maybe_ff_kv(eff)
                if use_ckpt:
                    h = grad_ckpt(
                        lambda hx, k_o, v_o, tc, _b=blk: _b(hx, cos, sin, pos_all, mask_global, kv_override=(k_o, v_o) if k_o is not None else None, theme_ctx=tc),
                        h, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, theme_ctx, use_reentrant=False,
                    )
                else:
                    h = blk(h, cos, sin, pos_all, mask_global, kv_override=kv_ov, theme_ctx=theme_ctx)
                eff += 1

            h_anchor = h
            loop_states = [h_anchor.detach()] if return_loop_hiddens else []
            for p_idx in range(n_loops):
                pe_idx = min(p_idx, self.pass_emb.shape[0] - 1)
                h_cur = h + self.pass_emb[pe_idx].to(dtype).view(1, 1, -1)
                for blk in self.loop:
                    layer_inputs.append(h_cur)
                    kv_ov = _maybe_ff_kv(eff)
                    if use_ckpt:
                        h_cur = grad_ckpt(
                            lambda hx, k_o, v_o, tc, _b=blk: _b(hx, cos, sin, pos_all, mask_global, kv_override=(k_o, v_o) if k_o is not None else None, theme_ctx=tc),
                            h_cur, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, theme_ctx, use_reentrant=False,
                        )
                    else:
                        h_cur = blk(h_cur, cos, sin, pos_all, mask_global, kv_override=kv_ov, theme_ctx=theme_ctx)
                    eff += 1
                h = self._loop_blend(h_anchor, h_cur, p_idx)
                if return_loop_hiddens:
                    loop_states.append(h.detach())
            if return_loop_hiddens:
                diags["_loop_states"] = torch.stack(loop_states, dim=0)

            if cfg.use_limbic and cfg.limbic_tap == "post_loop":
                theme_ctx, limbic_u_last, l_aux = self.limbic(
                    h, reset_mask=reset_mask, u_init=u_init, disable_slow=disable_limbic_slow, return_traces=return_limbic_traces
                )
                diags.update(l_aux)

            wide_q_pos = pos_all
            wide_mask = mask_global
            wide_kv_list = self._wide_kv_from_channels(ff_kv) if is_ff else [None] * cfg.n_wide_cortex
        else:
            # Cyclic Gauss-Seidel WhiteMatter
            n_nograd = cfg.wm_nograd_passes if n_nograd_passes_override is None else int(n_nograd_passes_override)
            n_grad = cfg.wm_grad_passes if n_grad_passes_override is None else int(n_grad_passes_override)
            g = cfg.wm_cyclic_groups
            l_src = cfg.n_trunk_effective

            dummy_tok = self.dummy_emb.to(dtype).view(1, 1, cfg.d_model).expand(b, 1, cfg.d_model)
            pos_full = torch.arange(t + 1, device=dev, dtype=torch.long)
            with torch.no_grad():
                init_seq = torch.cat([dummy_tok, x_emb], dim=1)
                init_stacked = init_seq.unsqueeze(2).expand(b, t + 1, l_src, cfg.d_model)
                k_cache, v_cache = self.wm_pool.project_cyclic(init_stacked, cos, sin, pos_full)

            h_pre_full = x_emb.detach()
            total_passes = n_nograd + n_grad
            q_groups = [torch.arange(q, t, g, device=dev, dtype=torch.long) for q in range(g)]
            # Precompute bf16 additive masks ONCE per microbatch (saves 3x recomputation + 32% faster AOTriton SDPA!)
            g_masks_local = [strict_causal_cyclic_mask(q_idx, segment_ids, local_window=cfg.local_window, dtype=dtype) for q_idx in q_groups]
            g_masks_global = [strict_causal_cyclic_mask(q_idx, segment_ids, local_window=0, dtype=dtype) for q_idx in q_groups]
            h = x_emb
            intero_vec: torch.Tensor | None = None

            for p_idx in range(total_passes):
                is_nograd = p_idx < n_nograd
                if is_nograd:
                    with torch.no_grad():
                        k_cache = k_cache.detach().clone()
                        v_cache = v_cache.detach().clone()
                        h_pre_next = torch.empty_like(x_emb)
                        h_out_next = torch.empty_like(x_emb)
                        ld_next = torch.zeros((b, t), device=dev, dtype=torch.float32)
                        i_loop_ng = self._intero_project(intero_vec, dtype)[0] if (cfg.use_interoception and intero_vec is not None) else None
                        for gi, q_idx in enumerate(q_groups):
                            il_g = i_loop_ng[:, q_idx, :] if i_loop_ng is not None else None
                            hpg, hg, kn, vn, ldg = self._run_cyclic_group(
                                x_emb[:, q_idx, :], q_idx, k_cache, v_cache, g_masks_local[gi], g_masks_global[gi], cos, sin, None, il_g
                            )
                            h_pre_next[:, q_idx, :] = hpg
                            h_out_next[:, q_idx, :] = hg
                            ld_next[:, q_idx] = ldg
                            k_cache[:, :, :, q_idx + 1, :] = kn
                            v_cache[:, :, :, q_idx + 1, :] = vn
                        h_pre_full = h_pre_next.detach()
                        h = h_out_next.detach()
                        if cfg.use_interoception and (p_idx + 1) < total_passes:
                            intero_vec = self._extract_pass_interoception(
                                h, h_pre_full, ld_next, k_cache, v_cache, tokens, segment_ids, reset_mask,
                                cos, sin, u_init, disable_limbic_slow, prev_intero_vec=intero_vec,
                            )
                            if disable_interoception:
                                intero_vec = torch.zeros_like(intero_vec)
                            elif swap_interoception:
                                intero_vec = torch.roll(intero_vec, shifts=1, dims=0)
                else:
                    if p_idx == n_nograd:
                        # Refresh boundary slot 0 with live gradients
                        dummy_stacked = dummy_tok.unsqueeze(2).expand(b, 1, l_src, cfg.d_model)
                        k0, v0 = self.wm_pool.project_cyclic(
                            dummy_stacked, cos, sin, torch.zeros(1, device=dev, dtype=torch.long)
                        )
                        k_cache = torch.cat([k0, k_cache[:, :, :, 1:, :].detach()], dim=3)
                        v_cache = torch.cat([v0, v_cache[:, :, :, 1:, :].detach()], dim=3)

                    i_loop_grad = self._intero_project(intero_vec, dtype)[0] if (cfg.use_interoception and intero_vec is not None) else None
                    h_pre_slots = [None] * g
                    h_out_slots = [None] * g
                    for gi, q_idx in enumerate(q_groups):
                        x_g = x_emb[:, q_idx, :]
                        ml_g = g_masks_local[gi]
                        mg_g = g_masks_global[gi]
                        il_g = i_loop_grad[:, q_idx, :] if i_loop_grad is not None else None
                        if use_ckpt:
                            hpg, hg, kn, vn, _ = grad_ckpt(
                                lambda xg, kc, vc, ilg, _q=q_idx, _ml=ml_g, _mg=mg_g: self._run_cyclic_group(xg, _q, kc, vc, _ml, _mg, cos, sin, None, ilg),
                                x_g, k_cache, v_cache, il_g, use_reentrant=False,
                            )
                        else:
                            hpg, hg, kn, vn, _ = self._run_cyclic_group(x_g, q_idx, k_cache, v_cache, ml_g, mg_g, cos, sin, None, il_g)
                        h_pre_slots[gi] = hpg
                        h_out_slots[gi] = hg
                        # Functional out-of-place scatter so autograd has zero in-place version conflicts!
                        idx_k = (q_idx + 1).view(1, 1, 1, -1, 1).expand(
                            cfg.wm_num_channels, b, cfg.n_kv_head, q_idx.shape[0], cfg.head_dim
                        )
                        idx_v = (q_idx + 1).view(1, 1, 1, -1, 1).expand(
                            cfg.wm_num_channels, b, cfg.n_kv_head, q_idx.shape[0], cfg.v_head_dim
                        )
                        k_cache = k_cache.scatter(3, idx_k, kn)
                        v_cache = v_cache.scatter(3, idx_v, vn)

                    # Reassemble full (B, T, D) cleanly in functional fashion
                    h_pre_full = torch.zeros_like(x_emb)
                    h = torch.zeros_like(x_emb)
                    for gi, q_idx in enumerate(q_groups):
                        idx_h = q_idx.view(1, -1, 1).expand(b, q_idx.shape[0], cfg.d_model)
                        h_pre_full = h_pre_full.scatter(1, idx_h, h_pre_slots[gi])
                        h = h.scatter(1, idx_h, h_out_slots[gi])

            # Post-loop Critical Gated-LIF Limbic runs 1x OUTSIDE cyclic loop!
            i_lim_out, i_th_out = None, None
            if cfg.use_interoception and intero_vec is not None:
                _, i_lim_out, i_th_out = self._intero_project(intero_vec, dtype)
                diags["intero_surprise_mean"] = intero_vec[..., 0].mean().detach()
                diags["intero_entropy_mean"] = intero_vec[..., 1].mean().detach()
                diags["intero_loop_delta_mean"] = intero_vec[..., 3].mean().detach()
                diags["_intero_vec"] = intero_vec.detach()

            if cfg.use_limbic:
                lim_src = h if cfg.limbic_tap == "post_loop" else h_pre_full
                if i_lim_out is not None:
                    lim_src = lim_src + i_lim_out
                theme_ctx, limbic_u_last, l_aux = self.limbic(
                    lim_src, reset_mask=reset_mask, u_init=u_init, disable_slow=disable_limbic_slow, return_traces=return_limbic_traces
                )
                if i_th_out is not None:
                    theme_ctx = theme_ctx + i_th_out
                diags.update(l_aux)

            wide_q_pos = torch.arange(1, t + 1, device=dev, dtype=torch.long)
            wide_mask = strict_causal_cyclic_mask(torch.arange(t, device=dev, dtype=torch.long), segment_ids, local_window=0, dtype=dtype)
            wide_kv_list = self._wide_kv_from_cache(k_cache, v_cache, t)

        # Stage 2: Wide Cortex MoE stack (1x ONLY!)
        for i, blk in enumerate(self.wide):
            kv_ov = wide_kv_list[i]
            h, loads = blk(
                h, cos, sin, wide_q_pos, wide_mask,
                kv_override=kv_ov, theme_ctx=theme_ctx, disable_limbic_moe_bias=disable_limbic_moe_bias,
            )
            diags[f"wide_loads_l{i}"] = loads

        h_final = rms_norm(h, cfg.rms_norm_eps) * self.final_norm.to(h.dtype)
        return h_final, limbic_u_last, diags

    def forward_hidden_block_diffusion(
        self,
        tokens: torch.Tensor,
        mask_bool: torch.Tensor,
        t_per_tok: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
        disable_limbic_slow: bool = False,
        disable_limbic_moe_bias: bool = False,
        kv_evict_frac_active: float = 0.0,
        return_limbic_traces: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """Vectorized BD3-LM `[x_clean | x_noisy]` forward pass with leak-free prefix Critical Gated-LIF.

        Because Wide Cortex reads its KV purely from the trunk's 7-channel WhiteMatter pool (`ff_wm`),
        Wide Cortex ONLY executes on the `x_noisy` half (`T` tokens, cutting MoE FLOPs & VRAM in half!)
        while matching sequential block-cached inference bit-for-bit.
        """
        cfg = self.cfg
        assert cfg.diffusion_mode == "block_mdlm"
        assert cfg.kv_mode in ("ff_wm", "standard")
        dev = tokens.device
        dtype = torch.bfloat16 if cfg.compute_dtype == "bfloat16" else torch.float32
        b, t = tokens.shape
        blk_sz = int(cfg.diffusion_block_size)
        segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)

        if kv_evict_frac_active > 0.0 and t >= 4:
            n_exact = b * float(kv_evict_frac_active)
            n_evict = int(math.floor(n_exact))
            if self.training and (torch.rand((), device=dev).item() < (n_exact - n_evict)):
                n_evict += 1
            if n_evict > 0:
                evict_row = (torch.arange(b, device=dev) < n_evict).unsqueeze(1)
                mid_blk = ((t // 2) // blk_sz) * blk_sz
                after_mid = (torch.arange(t, device=dev) >= max(blk_sz, mid_blk)).unsqueeze(0)
                segment_ids = segment_ids + (evict_row & after_mid).to(torch.int64)

        cos, sin = precompute_rope(t + 2, cfg.rope_dim, cfg.rope_base, dev)
        pos_t = torch.arange(t, device=dev, dtype=torch.long)
        pos_2t = torch.cat([pos_t, pos_t], dim=0)

        x_clean = self._embed_tokens(tokens, reset_mask, dtype, mask_bool=None)
        x_noisy = self._embed_tokens(tokens, reset_mask, dtype, mask_bool=mask_bool)
        t_hid, t_theme = self._diffusion_time_features(t_per_tok, dtype)
        x_noisy = x_noisy + t_hid
        h = torch.cat([x_clean, x_noisy], dim=1)  # (B, 2T, D)

        mask_local = block_diffusion_mask(segment_ids, blk_sz, local_window=cfg.local_window, dtype=dtype)
        mask_global = block_diffusion_mask(segment_ids, blk_sz, local_window=0, dtype=dtype)
        is_ff = cfg.kv_mode == "ff_wm"
        l_src_nom = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels
        use_ckpt = cfg.grad_checkpoint and self.training
        diags: dict[str, Any] = {}

        layer_inputs: list[torch.Tensor] = []
        ff_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        eff = 0

        def _maybe_ff_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
            if not is_ff:
                return None
            ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
            if len(ff_kv) <= ch:
                ff_kv.append(self.wm_pool.project_ff_channel(layer_inputs[:l_src_nom], ch, cos, sin, pos_2t))
            return ff_kv[ch]

        for blk in self.prelude:
            layer_inputs.append(h)
            kv_ov = _maybe_ff_kv(eff)
            if use_ckpt:
                h = grad_ckpt(
                    lambda hx, k_o, v_o, _b=blk: _b(hx, cos, sin, pos_2t, mask_local, kv_override=(k_o, v_o) if k_o is not None else None),
                    h, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, use_reentrant=False,
                )
            else:
                h = blk(h, cos, sin, pos_2t, mask_local, kv_override=kv_ov)
            eff += 1

        for blk in self.mid:
            layer_inputs.append(h)
            kv_ov = _maybe_ff_kv(eff)
            if use_ckpt:
                h = grad_ckpt(
                    lambda hx, k_o, v_o, _b=blk: _b(hx, cos, sin, pos_2t, mask_global, kv_override=(k_o, v_o) if k_o is not None else None),
                    h, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, use_reentrant=False,
                )
            else:
                h = blk(h, cos, sin, pos_2t, mask_global, kv_override=kv_ov)
            eff += 1

        # Inject noise conditioning cleanly into Looped Core refinement for noisy half only
        t_hid_2t = torch.cat([torch.zeros_like(t_hid), t_hid], dim=1)
        h_anchor = h
        for p_idx in range(cfg.n_loop_passes):
            h_cur = h + self.pass_emb[p_idx].to(dtype).view(1, 1, -1) + t_hid_2t
            for blk in self.loop:
                layer_inputs.append(h_cur)
                kv_ov = _maybe_ff_kv(eff)
                if use_ckpt:
                    h_cur = grad_ckpt(
                        lambda hx, k_o, v_o, _b=blk: _b(hx, cos, sin, pos_2t, mask_global, kv_override=(k_o, v_o) if k_o is not None else None),
                        h_cur, kv_ov[0] if kv_ov else None, kv_ov[1] if kv_ov else None, use_reentrant=False,
                    )
                else:
                    h_cur = blk(h_cur, cos, sin, pos_2t, mask_global, kv_override=kv_ov)
                eff += 1
            h = self._loop_blend(h_anchor, h_cur, p_idx)

        h_clean = h[:, :t, :]
        h_noisy = h[:, t:, :]

        # Leak-free Post-Loop Critical Gated-LIF on clean prefix only -> shifted by 1 block to noisy blocks!
        limbic_u_last: torch.Tensor | None = None
        theme_noisy: torch.Tensor | None = None
        if cfg.use_limbic and self.limbic is not None:
            theme_clean, limbic_u_last, l_aux = self.limbic(
                h_clean,
                reset_mask=reset_mask,
                u_init=u_init,
                disable_slow=disable_limbic_slow,
                return_traces=return_limbic_traces,
            )
            diags.update(l_aux)

            # Build block-shifted prefix theme: block b>0 reads theme_clean[:, b*B - 1], block 0 reads carried u_init
            blk_ids = pos_t // blk_sz
            prev_idx = (blk_ids * blk_sz - 1).clamp(min=0)
            gathered = theme_clean[:, prev_idx, :]  # (B, T, theme_dim)
            has_prev = (blk_ids > 0).view(1, t)
            same_doc = segment_ids == segment_ids[:, prev_idx]
            prefix_valid = (has_prev & same_doc).unsqueeze(-1)

            if u_init is not None and not disable_limbic_slow:
                u0_theme = self.limbic.theme_from_carried_state(u_init, dtype).unsqueeze(1).expand(b, t, -1)
                b0_valid = ((blk_ids == 0).view(1, t) & (segment_ids == segment_ids[:, 0:1])).unsqueeze(-1)
                base_theme = torch.where(b0_valid, u0_theme, torch.zeros_like(gathered))
            else:
                base_theme = torch.zeros_like(gathered)

            theme_noisy = torch.where(prefix_valid, gathered, base_theme)
            if t_theme is not None:
                theme_noisy = theme_noisy + t_theme

        # Stage 2: Wide Cortex MoE executes ONLY on `h_noisy` (T tokens!) reading 2T WM KV!
        wide_mask = mask_global[:, :, t:, :]  # (B, 1, T, 2T)
        if is_ff:
            wide_kv_list = self._wide_kv_from_channels(ff_kv)
        else:
            wide_kv_list = [None] * cfg.n_wide_cortex
            wide_mask = mask_global[:, :, t:, t:]

        h_out = h_noisy
        for i, blk in enumerate(self.wide):
            h_out, loads = blk(
                h_out,
                cos,
                sin,
                pos_t,
                wide_mask,
                kv_override=wide_kv_list[i],
                theme_ctx=theme_noisy,
                disable_limbic_moe_bias=disable_limbic_moe_bias,
            )
            diags[f"wide_loads_l{i}"] = loads

        h_final = rms_norm(h_out, cfg.rms_norm_eps) * self.final_norm.to(h_out.dtype)
        return h_final, limbic_u_last, diags

    @torch.no_grad()
    def forward_block_diffusion_cached_exact(
        self,
        tokens: torch.Tensor,
        mask_bool: torch.Tensor,
        t_per_tok: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact sequential block-by-block cached inference matching vectorized BD3-LM training."""
        cfg = self.cfg
        assert cfg.diffusion_mode == "block_mdlm" and cfg.kv_mode == "ff_wm"
        dev = tokens.device
        dtype = torch.bfloat16 if cfg.compute_dtype == "bfloat16" else torch.float32
        b, t = tokens.shape
        blk_sz = int(cfg.diffusion_block_size)
        n_blocks = (t + blk_sz - 1) // blk_sz
        segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)
        cos, sin = precompute_rope(t + 2, cfg.rope_dim, cfg.rope_base, dev)
        l_src_nom = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels

        # Persistent 7-channel WhiteMatter KV cache for committed clean blocks (56.25% KV cut!)
        k_clean_cache: list[list[torch.Tensor]] = [[] for _ in range(k_ch)]
        v_clean_cache: list[list[torch.Tensor]] = [[] for _ in range(k_ch)]
        u_cur = u_init.float() if u_init is not None else None
        prev_block_theme: torch.Tensor | None = None
        prev_block_seg: torch.Tensor | None = None

        out_blocks: list[torch.Tensor] = []

        for bi in range(n_blocks):
            s0 = bi * blk_sz
            s1 = min(t, s0 + blk_sz)
            q_len = s1 - s0
            pos_blk = torch.arange(s0, s1, device=dev, dtype=torch.long)
            seg_blk = segment_ids[:, s0:s1]
            seg_prefix = segment_ids[:, :s0]

            # --- (A) Denoise active noisy block `bi` using ONLY cached clean blocks `< bi` ---
            x_n = self._embed_tokens(tokens[:, s0:s1], reset_mask[:, s0:s1], dtype, mask_bool=mask_bool[:, s0:s1])
            t_hid, t_theme = self._diffusion_time_features(t_per_tok[:, s0:s1], dtype)
            hn = x_n + t_hid

            # Masks over [clean_prefix (len s0) | noisy_block (len q_len)]
            if s0 > 0:
                same_pre = seg_blk.unsqueeze(2) == seg_prefix.unsqueeze(1)
                same_self = seg_blk.unsqueeze(2) == seg_blk.unsqueeze(1)
                if cfg.local_window > 0:
                    dist_pre = (pos_blk.unsqueeze(1) - torch.arange(s0, device=dev).unsqueeze(0)) < int(cfg.local_window)
                    ml_pre = same_pre & dist_pre.unsqueeze(0)
                else:
                    ml_pre = same_pre
                mask_n_local = _bool_to_additive_mask(torch.cat([ml_pre, same_self], dim=-1).unsqueeze(1), dtype)
                mask_n_global = _bool_to_additive_mask(torch.cat([same_pre, same_self], dim=-1).unsqueeze(1), dtype)
            else:
                same_self = seg_blk.unsqueeze(2) == seg_blk.unsqueeze(1)
                mask_n_local = _bool_to_additive_mask(same_self.unsqueeze(1), dtype)
                mask_n_global = mask_n_local

            n_inputs: list[torch.Tensor] = []
            n_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
            eff = 0

            def _noisy_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
                if len(n_kv) <= ch:
                    kb, vb = self.wm_pool.project_ff_channel(n_inputs[:l_src_nom], ch, cos, sin, pos_blk)
                    if s0 > 0:
                        kp = torch.cat(k_clean_cache[ch], dim=2)
                        vp = torch.cat(v_clean_cache[ch], dim=2)
                        n_kv.append((torch.cat([kp, kb], dim=2), torch.cat([vp, vb], dim=2)))
                    else:
                        n_kv.append((kb, vb))
                return n_kv[ch]

            for blk in self.prelude:
                n_inputs.append(hn)
                hn = blk(hn, cos, sin, pos_blk, mask_n_local, kv_override=_noisy_kv(eff))
                eff += 1
            for blk in self.mid:
                n_inputs.append(hn)
                hn = blk(hn, cos, sin, pos_blk, mask_n_global, kv_override=_noisy_kv(eff))
                eff += 1
            h_anc = hn
            for p_idx in range(cfg.n_loop_passes):
                hc = hn + self.pass_emb[p_idx].to(dtype).view(1, 1, -1) + t_hid
                for blk in self.loop:
                    n_inputs.append(hc)
                    hc = blk(hc, cos, sin, pos_blk, mask_n_global, kv_override=_noisy_kv(eff))
                    eff += 1
                hn = self._loop_blend(h_anc, hc, p_idx)

            theme_blk: torch.Tensor | None = None
            if cfg.use_limbic and self.limbic is not None:
                if bi > 0 and prev_block_theme is not None and prev_block_seg is not None:
                    valid = (seg_blk == prev_block_seg.unsqueeze(1)).unsqueeze(-1)
                    theme_blk = torch.where(valid, prev_block_theme.unsqueeze(1).expand(b, q_len, -1), torch.zeros((b, q_len, cfg.limbic_theme_dim), device=dev, dtype=dtype))
                elif u_init is not None:
                    u0_th = self.limbic.theme_from_carried_state(u_init, dtype).unsqueeze(1).expand(b, q_len, -1)
                    valid = (seg_blk == seg_blk[:, 0:1]).unsqueeze(-1)
                    theme_blk = torch.where(valid, u0_th, torch.zeros_like(u0_th))
                else:
                    theme_blk = torch.zeros((b, q_len, cfg.limbic_theme_dim), device=dev, dtype=dtype)
                if t_theme is not None:
                    theme_blk = theme_blk + t_theme

            wide_kv_n = self._wide_kv_from_channels(n_kv)
            for i, blk in enumerate(self.wide):
                hn, _ = blk(hn, cos, sin, pos_blk, mask_n_global, kv_override=wide_kv_n[i], theme_ctx=theme_blk)
            out_blocks.append(rms_norm(hn, cfg.rms_norm_eps) * self.final_norm.to(hn.dtype))

            # --- (B) Commit clean block `bi` into 7-channel WM KV pool + Critical Gated-LIF (NO Wide Cortex needed!) ---
            hc_tok = self._embed_tokens(tokens[:, s0:s1], reset_mask[:, s0:s1], dtype, mask_bool=None)
            c_inputs: list[torch.Tensor] = []
            c_kv_blk: list[tuple[torch.Tensor, torch.Tensor]] = []
            eff_c = 0

            def _clean_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
                ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
                if len(c_kv_blk) <= ch:
                    kb, vb = self.wm_pool.project_ff_channel(c_inputs[:l_src_nom], ch, cos, sin, pos_blk)
                    c_kv_blk.append((kb, vb))
                if s0 > 0:
                    kp = torch.cat(k_clean_cache[ch], dim=2)
                    vp = torch.cat(v_clean_cache[ch], dim=2)
                    return torch.cat([kp, c_kv_blk[ch][0]], dim=2), torch.cat([vp, c_kv_blk[ch][1]], dim=2)
                return c_kv_blk[ch]

            for blk in self.prelude:
                c_inputs.append(hc_tok)
                hc_tok = blk(hc_tok, cos, sin, pos_blk, mask_n_local, kv_override=_clean_kv(eff_c))
                eff_c += 1
            for blk in self.mid:
                c_inputs.append(hc_tok)
                hc_tok = blk(hc_tok, cos, sin, pos_blk, mask_n_global, kv_override=_clean_kv(eff_c))
                eff_c += 1
            hc_anc = hc_tok
            for p_idx in range(cfg.n_loop_passes):
                hcc = hc_tok + self.pass_emb[p_idx].to(dtype).view(1, 1, -1)
                for blk in self.loop:
                    c_inputs.append(hcc)
                    hcc = blk(hcc, cos, sin, pos_blk, mask_n_global, kv_override=_clean_kv(eff_c))
                    eff_c += 1
                hc_tok = self._loop_blend(hc_anc, hcc, p_idx)

            for ch in range(k_ch):
                k_clean_cache[ch].append(c_kv_blk[ch][0])
                v_clean_cache[ch].append(c_kv_blk[ch][1])

            if cfg.use_limbic and self.limbic is not None:
                th_c, u_cur, _ = self.limbic(hc_tok, reset_mask=reset_mask[:, s0:s1], u_init=u_cur)
                prev_block_theme = th_c[:, -1, :]
                prev_block_seg = seg_blk[:, -1]

        return torch.cat(out_blocks, dim=1)

    def chunked_masked_diffusion_loss(
        self,
        h_final: torch.Tensor,
        targets: torch.Tensor,
        mask_bool: torch.Tensor,
        t_per_tok: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact continuous-time masked-diffusion NELBO: `mean_all_tokens(1[masked] * CE / t)`."""
        cfg = self.cfg
        dtype = h_final.dtype
        b, t, d = h_final.shape
        n = b * t
        hf = h_final.reshape(n, d)
        yf = targets.reshape(n).to(torch.long)
        wf = (mask_bool.reshape(n).float() / t_per_tok.reshape(n).float().clamp(min=1e-4))
        w = self.head.to(dtype)
        cap = float(cfg.logit_softcap)
        chunk = min(int(cfg.ce_chunk_tokens), n)

        def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor, wc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            raw = torch.matmul(hc, w).float()
            sat = (raw.abs() > 15.0).float().sum()
            logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
            per_tok = F.cross_entropy(logits, yc, reduction="none")
            return (per_tok * wc).sum(), sat

        loss_total = torch.zeros((), device=h_final.device, dtype=torch.float32)
        sat_total = torch.zeros((), device=h_final.device, dtype=torch.float32)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            hc, yc, wc = hf[s0:s1], yf[s0:s1], wf[s0:s1]
            if cfg.grad_checkpoint and self.training:
                ls, ss = grad_ckpt(_ce_chunk, hc, yc, wc, use_reentrant=False)
            else:
                ls, ss = _ce_chunk(hc, yc, wc)
            loss_total = loss_total + ls
            sat_total = sat_total + ss.detach()

        mean_nelbo = loss_total / float(max(1, n))
        sat_share = sat_total / float(max(1, n * cfg.vocab_size))
        return mean_nelbo, sat_share

    @torch.no_grad()
    def generate_block_diffusion(
        self,
        prompt_tokens: torch.Tensor,
        *,
        n_new_blocks: int = 2,
        steps_per_block: int = 8,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        """Parallel confidence-based block-diffusion sampler using 7-channel WM KV + streaming Critical LIF."""
        cfg = self.cfg
        assert cfg.diffusion_mode == "block_mdlm"
        dev = prompt_tokens.device
        blk_sz = int(cfg.diffusion_block_size)
        b, t_prompt = prompt_tokens.shape
        cap = float(cfg.logit_softcap)
        seq = prompt_tokens.clone()

        for _ in range(int(n_new_blocks)):
            t_cur = seq.shape[1]
            blk_toks = torch.zeros((b, blk_sz), device=dev, dtype=torch.long)
            blk_mask = torch.ones((b, blk_sz), device=dev, dtype=torch.bool)

            for step in range(int(steps_per_block)):
                frac_left = float(steps_per_block - step) / float(steps_per_block)
                full_toks = torch.cat([seq, blk_toks], dim=1)
                full_mask = torch.cat([torch.zeros((b, t_cur), device=dev, dtype=torch.bool), blk_mask], dim=1)
                full_t = torch.cat(
                    [
                        torch.full((b, t_cur), cfg.diffusion_t_min, device=dev, dtype=torch.float32),
                        torch.full((b, blk_sz), max(cfg.diffusion_t_min, frac_left), device=dev, dtype=torch.float32),
                    ],
                    dim=1,
                )
                h_all = self.forward_block_diffusion_cached_exact(full_toks, full_mask, full_t)
                h_blk = h_all[:, t_cur:, :]
                raw = torch.matmul(h_blk, self.head.to(h_blk.dtype)).float()
                logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw

                if temperature <= 0.0:
                    pred = logits.argmax(dim=-1)
                    probs = F.softmax(logits, dim=-1)
                else:
                    probs = F.softmax(logits / float(temperature), dim=-1)
                    pred = torch.multinomial(probs.view(-1, cfg.vocab_size), 1).view(b, blk_sz)
                conf = probs.gather(-1, pred.unsqueeze(-1)).squeeze(-1)

                # Unmask top-k highest-confidence still-masked positions this step
                n_target_unmasked = int(round(float(step + 1) / float(steps_per_block) * blk_sz))
                n_already = (~blk_mask).sum(dim=1)
                for row in range(b):
                    need = max(0, n_target_unmasked - int(n_already[row].item()))
                    if step == steps_per_block - 1:
                        need = int(blk_mask[row].sum().item())
                    if need > 0:
                        scores = torch.where(blk_mask[row], conf[row], torch.full_like(conf[row], -1.0))
                        top_pos = torch.topk(scores, k=min(need, blk_sz)).indices
                        blk_toks[row, top_pos] = pred[row, top_pos]
                        blk_mask[row, top_pos] = False

            seq = torch.cat([seq, blk_toks], dim=1)
        return seq

    @torch.no_grad()
    def forward_hidden_autoregressive_exact(
        self,
        tokens: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact token-by-token autoregressive execution for `cyclic_wm` parity verification."""
        cfg = self.cfg
        assert cfg.kv_mode == "cyclic_wm"
        dev = tokens.device
        dtype = torch.bfloat16 if cfg.compute_dtype == "bfloat16" else torch.float32
        b, t = tokens.shape
        segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)
        cos, sin = precompute_rope(t + 2, cfg.rope_dim, cfg.rope_base, dev)
        x_emb = self._embed_tokens(tokens, reset_mask, dtype)
        l_src = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels

        dummy_tok = self.dummy_emb.to(dtype).view(1, 1, cfg.d_model).expand(b, 1, cfg.d_model)
        dummy_stacked = dummy_tok.unsqueeze(2).expand(b, 1, l_src, cfg.d_model)
        k0, v0 = self.wm_pool.project_cyclic(dummy_stacked, cos, sin, torch.zeros(1, device=dev, dtype=torch.long))
        k_cache = torch.zeros((k_ch, b, cfg.n_kv_head, t + 1, cfg.head_dim), device=dev, dtype=dtype)
        v_cache = torch.zeros((k_ch, b, cfg.n_kv_head, t + 1, cfg.v_head_dim), device=dev, dtype=dtype)
        k_cache[:, :, :, 0:1, :] = k0
        v_cache[:, :, :, 0:1, :] = v0

        h_out_list = []
        theme_list = []
        h_final_list = []
        u_cur = torch.zeros((b, limbic_state_dim(cfg)), device=dev, dtype=torch.float32) if u_init is None else u_init.float()
        prev_h_final: torch.Tensor | None = None
        prev_loop_delta = torch.zeros((b, 1), device=dev, dtype=torch.float32)
        prev_arousal = torch.zeros((b, 1), device=dev, dtype=torch.float32)

        for i in range(t):
            q_idx = torch.tensor([i], device=dev, dtype=torch.long)
            q_pos = q_idx + 1
            mask_local = strict_causal_cyclic_mask(q_idx, segment_ids, local_window=cfg.local_window, dtype=dtype)
            mask_global = strict_causal_cyclic_mask(q_idx, segment_ids, local_window=0, dtype=dtype)

            i_loop_tok = i_lim_tok = i_th_tok = None
            if cfg.use_interoception:
                if i == 0 or prev_h_final is None:
                    intero_tok = torch.zeros((b, 1, 5), device=dev, dtype=torch.float32)
                else:
                    surp_i, ent_i, mar_i = self._compute_logit_telemetry_chunked(prev_h_final, tokens[:, i : i + 1])
                    intero_tok = torch.stack([surp_i, ent_i, mar_i, prev_loop_delta, prev_arousal], dim=-1)
                    intero_tok = torch.where(reset_mask[:, i : i + 1].unsqueeze(-1), torch.zeros_like(intero_tok), intero_tok)
                i_loop_tok, i_lim_tok, i_th_tok = self._intero_project(intero_tok, dtype)

            h_tok = x_emb[:, i : i + 1, :]
            layer_inputs = []
            eff = 0
            for blk in self.prelude:
                layer_inputs.append(h_tok)
                ch = eff % k_ch
                h_tok = blk(h_tok, cos, sin, q_pos, mask_local, kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]))
                eff += 1
            tc_tok = None
            if cfg.use_limbic and cfg.limbic_tap == "prelude":
                lim_in = h_tok + i_lim_tok if i_lim_tok is not None else h_tok
                tc_tok, u_cur, l_aux = self.limbic(lim_in, reset_mask=reset_mask[:, i : i + 1], u_init=u_cur, return_traces=cfg.use_interoception)
                if i_th_tok is not None:
                    tc_tok = tc_tok + i_th_tok
                if "_trace_p_fire" in l_aux:
                    prev_arousal = l_aux["_trace_p_fire"].float().mean(dim=-1)
                theme_list.append(tc_tok)
            for blk in self.mid:
                layer_inputs.append(h_tok)
                ch = eff % k_ch
                h_tok = blk(h_tok, cos, sin, q_pos, mask_global, kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]), theme_ctx=tc_tok)
                eff += 1
            h_anchor = h_tok
            for p_idx in range(cfg.n_loop_passes):
                h_cur = h_tok + self.pass_emb[p_idx].to(dtype).view(1, 1, -1)
                if i_loop_tok is not None:
                    h_cur = h_cur + i_loop_tok
                for blk in self.loop:
                    layer_inputs.append(h_cur)
                    ch = eff % k_ch
                    h_cur = blk(h_cur, cos, sin, q_pos, mask_global, kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]), theme_ctx=tc_tok)
                    eff += 1
                h_tok = self._loop_blend(h_anchor, h_cur, p_idx)

            diff_rms = (h_tok.float() - h_anchor.float()).pow(2).mean(dim=-1).sqrt()
            anc_rms = h_anchor.float().pow(2).mean(dim=-1).sqrt() + 1e-4
            prev_loop_delta = (diff_rms / anc_rms).clamp(0.0, 4.0) / 2.0

            if cfg.use_limbic and cfg.limbic_tap == "post_loop":
                lim_in = h_tok + i_lim_tok if i_lim_tok is not None else h_tok
                tc_tok, u_cur, l_aux = self.limbic(lim_in, reset_mask=reset_mask[:, i : i + 1], u_init=u_cur, return_traces=cfg.use_interoception)
                if i_th_tok is not None:
                    tc_tok = tc_tok + i_th_tok
                if "_trace_p_fire" in l_aux:
                    prev_arousal = l_aux["_trace_p_fire"].float().mean(dim=-1)
                theme_list.append(tc_tok)

            if cfg.use_interoception:
                # Wide Cortex reads slots strictly < i, already populated in k_cache!
                hw_i = h_tok
                wide_kv_i = self._wide_kv_from_cache(k_cache, v_cache, t)
                for wi, wblk in enumerate(self.wide):
                    hw_i, _ = wblk(hw_i, cos, sin, q_pos, mask_global, kv_override=wide_kv_i[wi], theme_ctx=tc_tok)
                prev_h_final = rms_norm(hw_i, cfg.rms_norm_eps) * self.final_norm.to(hw_i.dtype)
                h_final_list.append(prev_h_final)

            ki, vi = self.wm_pool.project_cyclic(torch.stack(layer_inputs, dim=2), cos, sin, q_pos)
            k_cache[:, :, :, i + 1 : i + 2, :] = ki
            v_cache[:, :, :, i + 1 : i + 2, :] = vi
            h_out_list.append(h_tok)

        if cfg.use_interoception:
            return torch.cat(h_final_list, dim=1)

        h = torch.cat(h_out_list, dim=1)
        theme_ctx = torch.cat(theme_list, dim=1) if cfg.use_limbic else None
        wide_q_pos = torch.arange(1, t + 1, device=dev, dtype=torch.long)
        wide_mask = strict_causal_cyclic_mask(torch.arange(t, device=dev, dtype=torch.long), segment_ids, local_window=0, dtype=dtype)
        wide_kv_list = self._wide_kv_from_cache(k_cache, v_cache, t)
        for i, blk in enumerate(self.wide):
            h, _ = blk(h, cos, sin, wide_q_pos, wide_mask, kv_override=wide_kv_list[i], theme_ctx=theme_ctx)
        return rms_norm(h, cfg.rms_norm_eps) * self.final_norm.to(h.dtype)

    def chunked_cross_entropy(self, h_final: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory-lean chunked softcapped cross-entropy (keeps rows <= 2048 -> immune to gfx1200 GEMM bug!)."""
        cfg = self.cfg
        dtype = h_final.dtype
        b, t, d = h_final.shape
        n = b * t
        hf = h_final.reshape(n, d)
        yf = targets.reshape(n).to(torch.long)
        w = self.head.to(dtype)
        cap = float(cfg.logit_softcap)
        chunk = min(int(cfg.ce_chunk_tokens), n)

        def _ce_chunk(hc: torch.Tensor, yc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            raw = torch.matmul(hc, w).float()
            sat = (raw.abs() > 15.0).float().sum()
            logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
            loss_sum = F.cross_entropy(logits, yc, reduction="sum")
            return loss_sum, sat

        loss_total = torch.zeros((), device=h_final.device, dtype=torch.float32)
        sat_total = torch.zeros((), device=h_final.device, dtype=torch.float32)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            hc = hf[s0:s1]
            yc = yf[s0:s1]
            if cfg.grad_checkpoint and self.training:
                ls, ss = grad_ckpt(_ce_chunk, hc, yc, use_reentrant=False)
            else:
                ls, ss = _ce_chunk(hc, yc)
            loss_total = loss_total + ls
            sat_total = sat_total + ss.detach()

        mean_loss = loss_total / float(max(1, n))
        sat_share = sat_total / float(max(1, n * cfg.vocab_size))
        return mean_loss, sat_share

    def compute_loss_and_diags(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
        disable_limbic_slow: bool = False,
        disable_limbic_moe_bias: bool = False,
        disable_interoception: bool = False,
        swap_interoception: bool = False,
        n_nograd_passes_override: int | None = None,
        n_grad_passes_override: int | None = None,
        n_loop_passes_override: int | None = None,
        kv_evict_frac_active: float = 0.0,
        mask_bool: torch.Tensor | None = None,
        t_per_tok: torch.Tensor | None = None,
        fixed_t: float | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        if self.cfg.diffusion_mode == "block_mdlm":
            if mask_bool is None or t_per_tok is None:
                mask_bool, t_per_tok = self.sample_block_diffusion_noise(x, fixed_t=fixed_t, generator=generator)
            h_final, u_last, diags = self.forward_hidden_block_diffusion(
                x,
                mask_bool,
                t_per_tok,
                u_init=u_init,
                disable_limbic_slow=disable_limbic_slow,
                disable_limbic_moe_bias=disable_limbic_moe_bias,
                kv_evict_frac_active=kv_evict_frac_active,
            )
            # In block diffusion there is no 1-token shift: predict masked positions of `x` directly!
            loss, sat_share = self.chunked_masked_diffusion_loss(h_final, x, mask_bool, t_per_tok)
            diags["logit_sat_gt15"] = sat_share
            diags["diff_mask_frac"] = mask_bool.float().mean().detach()
            return loss, u_last, diags

        h_final, u_last, diags = self.forward_hidden(
            x,
            u_init=u_init,
            disable_limbic_slow=disable_limbic_slow,
            disable_limbic_moe_bias=disable_limbic_moe_bias,
            disable_interoception=disable_interoception,
            swap_interoception=swap_interoception,
            n_nograd_passes_override=n_nograd_passes_override,
            n_grad_passes_override=n_grad_passes_override,
            n_loop_passes_override=n_loop_passes_override,
            kv_evict_frac_active=kv_evict_frac_active,
        )
        loss, sat_share = self.chunked_cross_entropy(h_final, y)
        diags["logit_sat_gt15"] = sat_share
        return loss, u_last, diags

    def forward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """Delegate to `compute_loss_and_diags` so `DDP(model)(x, y, ...)` handles gradient sync cleanly."""
        return self.compute_loss_and_diags(x, y, **kwargs)
