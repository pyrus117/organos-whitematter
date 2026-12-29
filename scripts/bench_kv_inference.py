#!/usr/bin/env python3
"""GAP-09: Exact Incremental KV-Cached Inference Benchmark for Organos-WM (`ff_wm` vs `standard`).

Measures what was previously only a design count:
  1. Verifies exact prefill + token-by-token decode parity against `OrganosWMModel.forward_hidden`
     (both `ff_wm` and `standard`, including across EOT document-boundary resets, in float32).
  2. Benchmarks real GPU KV cache memory, peak allocated VRAM, decode latency (ms/tok),
     aggregate throughput (tok/s), and max batch size before OOM across:
       - 50M  (`organos_wm_50m`  vs `control_wm_50m`)
       - 216M (`ff_250m_16exp`   vs `control_250m_16exp`)
       - 1B   (`organos_wm_1b`   vs `control_wm_1b`)
     and context lengths `T in {2048, 4096, 8192, 16384}` in BF16 on CUDA (or CPU fallback).
  3. Reports BOTH full-length KV allocation (`7/16` vs `16/16`) AND sliding-window-optimized
     Local Prelude ring-buffer allocation (`6 full + 1x256` vs `14 full + 2x256`) so the
     comparison against a well-optimized standard baseline is completely fair.

Usage:
  PYTHONPATH=src .venv/bin/python scripts/bench_kv_inference.py \
      --out paper/evidence/sources/kv_inference_bench.json
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F

from organos_wm_torch.config import WMTorchConfig, get_preset_config
from organos_wm_torch.limbic import current_beta, effective_lif_kappa, rms_norm
from organos_wm_torch.model import (
    OrganosWMModel,
    apply_rotary_pos,
    apply_rotary_pos_partial,
    precompute_rope,
)


@dataclass
class IncrementalKVCache:
    """Pre-allocated KV cache + persistent Limbic & bigram state for exact incremental decode."""

    cfg: WMTorchConfig
    batch_size: int
    max_seq_len: int
    dtype: torch.dtype
    device: torch.device
    ring_local_prelude: bool
    # Per-slot KV tensors: list of (k, v) each (B, n_kv_head, cap_s, head_dim)
    k_slots: list[torch.Tensor]
    v_slots: list[torch.Tensor]
    slot_is_local: list[bool]
    # Persistent non-KV state
    pos: int  # next write position
    prev_token: torch.Tensor  # (B, 1) int64
    doc_start: torch.Tensor  # (B,) int64 (start position of active doc per batch row)
    limbic_u1: torch.Tensor | None  # (B, n_slow) fp32
    limbic_u2: torch.Tensor | None  # (B, n_slow) fp32

    def kv_bytes(self) -> int:
        total = 0
        for k, v in zip(self.k_slots, self.v_slots):
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
        return total

    def limbic_state_bytes(self) -> int:
        total = 0
        if self.limbic_u1 is not None:
            total += self.limbic_u1.numel() * self.limbic_u1.element_size()
        if self.limbic_u2 is not None:
            total += self.limbic_u2.numel() * self.limbic_u2.element_size()
        return total


def alloc_kv_cache(
    cfg: WMTorchConfig,
    batch_size: int,
    max_seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    ring_local_prelude: bool = False,
) -> IncrementalKVCache:
    if cfg.kv_mode not in ("standard", "ff_wm"):
        raise ValueError(f"IncrementalKVCache supports 'standard' and 'ff_wm', got {cfg.kv_mode!r}")

    k_slots: list[torch.Tensor] = []
    v_slots: list[torch.Tensor] = []
    slot_is_local: list[bool] = []

    if cfg.kv_mode == "standard":
        n_slots = cfg.n_total_effective
        for i in range(n_slots):
            is_loc = i < cfg.n_local_prelude
            cap = min(max_seq_len, cfg.local_window) if (ring_local_prelude and is_loc) else max_seq_len
            k_slots.append(torch.empty((batch_size, cfg.n_kv_head, cap, cfg.head_dim), dtype=dtype, device=device))
            v_slots.append(torch.empty((batch_size, cfg.n_kv_head, cap, cfg.v_head_dim), dtype=dtype, device=device))
            slot_is_local.append(is_loc)
    else:
        n_wm = cfg.wm_num_channels
        l_src_nom = cfg.n_trunk_effective
        # Identify channels read ONLY by local prelude layers (and never by global/wide layers)
        wide_chs = {min(max(0, n_wm - cfg.n_wide_cortex + i), n_wm - 1) for i in range(cfg.n_wide_cortex)} if cfg.wide_use_wm_kv else set()
        global_chs = {min((eff * n_wm) // l_src_nom, n_wm - 1) for eff in range(cfg.n_local_prelude, l_src_nom)} | wide_chs
        for ch in range(n_wm):
            is_loc = ch not in global_chs
            cap = min(max_seq_len, cfg.local_window) if (ring_local_prelude and is_loc) else max_seq_len
            k_slots.append(torch.empty((batch_size, cfg.n_kv_head, cap, cfg.head_dim), dtype=dtype, device=device))
            v_slots.append(torch.empty((batch_size, cfg.n_kv_head, cap, cfg.v_head_dim), dtype=dtype, device=device))
            slot_is_local.append(is_loc)
        if not cfg.wide_use_wm_kv:
            for _ in range(cfg.n_wide_cortex):
                k_slots.append(torch.empty((batch_size, cfg.n_kv_head, max_seq_len, cfg.head_dim), dtype=dtype, device=device))
                v_slots.append(torch.empty((batch_size, cfg.n_kv_head, max_seq_len, cfg.v_head_dim), dtype=dtype, device=device))
                slot_is_local.append(False)

    u1 = torch.zeros((batch_size, cfg.limbic_n_slow), dtype=torch.float32, device=device) if cfg.use_limbic else None
    u2 = (
        torch.zeros((batch_size, cfg.limbic_n_slow), dtype=torch.float32, device=device)
        if (cfg.use_limbic and cfg.limbic_mode == "gated_lif")
        else None
    )
    return IncrementalKVCache(
        cfg=cfg,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        dtype=dtype,
        device=device,
        ring_local_prelude=ring_local_prelude,
        k_slots=k_slots,
        v_slots=v_slots,
        slot_is_local=slot_is_local,
        pos=0,
        prev_token=torch.full((batch_size, 1), int(cfg.eot_id), dtype=torch.long, device=device),
        doc_start=torch.zeros((batch_size,), dtype=torch.long, device=device),
        limbic_u1=u1,
        limbic_u2=u2,
    )


def _sdpa_decode_step(
    q_scaled: torch.Tensor,
    k_hist: torch.Tensor,
    v_hist: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Single-step GQA SDPA (avoids repeat_interleave if PyTorch supports enable_gqa)."""
    h_q = q_scaled.shape[1]
    h_kv = k_hist.shape[1]
    if h_q != h_kv:
        return F.scaled_dot_product_attention(
            q_scaled, k_hist, v_hist, attn_mask=attn_mask, is_causal=False, enable_gqa=True
        )
    return F.scaled_dot_product_attention(q_scaled, k_hist, v_hist, attn_mask=attn_mask, is_causal=False)


def _write_slot(cache: IncrementalKVCache, slot_idx: int, pos_start: int, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
    """Write `k_new, v_new: (B, H_kv, L, D)` into `cache` at positions `[pos_start : pos_start + L)`."""
    l_new = k_new.shape[2]
    if cache.ring_local_prelude and cache.slot_is_local[slot_idx]:
        cap = cache.k_slots[slot_idx].shape[2]
        if l_new == 1:
            ring_pos = pos_start % cap
            cache.k_slots[slot_idx][:, :, ring_pos : ring_pos + 1, :].copy_(k_new)
            cache.v_slots[slot_idx][:, :, ring_pos : ring_pos + 1, :].copy_(v_new)
        else:
            # Keep only the tail `min(l_new, cap)` tokens in their ring positions
            keep = min(l_new, cap)
            p0 = pos_start + l_new - keep
            ring_idx = (torch.arange(p0, pos_start + l_new, device=k_new.device) % cap)
            cache.k_slots[slot_idx][:, :, ring_idx, :] = k_new[:, :, -keep:, :]
            cache.v_slots[slot_idx][:, :, ring_idx, :] = v_new[:, :, -keep:, :]
    else:
        cache.k_slots[slot_idx][:, :, pos_start : pos_start + l_new, :].copy_(k_new)
        cache.v_slots[slot_idx][:, :, pos_start : pos_start + l_new, :].copy_(v_new)


def _read_slot_decode(
    cache: IncrementalKVCache,
    slot_idx: int,
    cur_pos: int,
    local_window: int,
    doc_start: torch.Tensor,
    has_doc_reset: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Return `(k_view, v_view, attn_mask_or_None)` for decoding single token at `cur_pos`."""
    total_len = cur_pos + 1
    if cache.ring_local_prelude and cache.slot_is_local[slot_idx]:
        cap = cache.k_slots[slot_idx].shape[2]
        if total_len <= cap:
            k_v = cache.k_slots[slot_idx][:, :, :total_len, :]
            v_v = cache.v_slots[slot_idx][:, :, :total_len, :]
            if not has_doc_reset:
                return k_v, v_v, None
            pos_k = torch.arange(total_len, device=cache.device)
            allowed = pos_k.unsqueeze(0) >= doc_start.unsqueeze(1)
            mask = torch.where(allowed, 0.0, float("-inf")).to(cache.dtype).view(cache.batch_size, 1, 1, total_len)
            return k_v, v_v, mask
        # Ring full: slots hold positions `[cur_pos - cap + 1 .. cur_pos]` modulo `cap`
        k_v = cache.k_slots[slot_idx]
        v_v = cache.v_slots[slot_idx]
        if not has_doc_reset:
            return k_v, v_v, None
        # Compute logical position stored at each ring index
        oldest = total_len - cap
        ring_idx = torch.arange(cap, device=cache.device)
        offset = (ring_idx - (oldest % cap)) % cap
        pos_k = oldest + offset
        allowed = pos_k.unsqueeze(0) >= doc_start.unsqueeze(1)
        mask = torch.where(allowed, 0.0, float("-inf")).to(cache.dtype).view(cache.batch_size, 1, 1, cap)
        return k_v, v_v, mask

    start = max(0, total_len - local_window) if local_window > 0 else 0
    k_v = cache.k_slots[slot_idx][:, :, start:total_len, :]
    v_v = cache.v_slots[slot_idx][:, :, start:total_len, :]
    if not has_doc_reset:
        return k_v, v_v, None
    pos_k = torch.arange(start, total_len, device=cache.device)
    allowed = pos_k.unsqueeze(0) >= doc_start.unsqueeze(1)
    mask = torch.where(allowed, 0.0, float("-inf")).to(cache.dtype).view(cache.batch_size, 1, 1, total_len - start)
    return k_v, v_v, mask


def _limbic_decode_step(
    model: OrganosWMModel,
    h_tok: torch.Tensor,
    reset_t: torch.Tensor,
    cache: IncrementalKVCache,
) -> torch.Tensor:
    """Exact single-token O(1) incremental recurrence for `CriticalGatedLIFLimbic`."""
    lim = model.limbic
    assert lim is not None
    dtype = h_tok.dtype
    h = rms_norm(h_tok).to(dtype)  # (B, 1, D)
    h2 = h.squeeze(1)  # (B, D)

    z_fast = F.silu(torch.matmul(h2, lim.w_fast_in.to(dtype)).float()).to(dtype)
    theme_fast = torch.matmul(z_fast, lim.w_out_fast.to(dtype)).float()

    base_beta = current_beta(lim.decay_log)
    r_col = reset_t.view(-1, 1)  # (B, 1) bool

    if lim.is_lif:
        dec_h = F.silu(torch.matmul(h2, lim.w_dec_down.to(dtype)).float()).to(dtype)
        delta_ell = 1.5 * torch.tanh(torch.matmul(dec_h, lim.w_dec_up.to(dtype)).float())
        ell_t = (lim.decay_log.float().unsqueeze(0) + delta_ell).clamp(
            math.log(1.0 - 0.9999), math.log(1.0 - 0.05)
        )
        beta_t = 1.0 - torch.exp(ell_t)
        inp_gain = torch.sqrt((1.0 - beta_t * beta_t).clamp(min=1e-5))
        inp_s = torch.matmul(h2, lim.w_slow_in.to(dtype)).float() * inp_gain

        u1_prev = torch.where(r_col, torch.zeros_like(cache.limbic_u1), cache.limbic_u1)
        u1 = beta_t * u1_prev + inp_s
        cache.limbic_u1.copy_(u1)

        theta = F.softplus(lim.lif_theta.float()).unsqueeze(0)
        kappa = effective_lif_kappa(lim.lif_kappa, lim.cfg.limbic_kappa_bound)
        p_fire = torch.sigmoid(kappa * (u1.abs() - theta))
        spike1 = p_fire * u1

        lat_h = torch.matmul(spike1.to(dtype), lim.w_lat_down.to(dtype)).float().to(dtype)
        lat_drive = torch.matmul(lat_h, lim.w_lat_up.to(dtype)).float()
        beta2 = current_beta(lim.decay_log2).unsqueeze(0)
        lat_gain = torch.sqrt((1.0 - beta2 * beta2).clamp(min=1e-5))
        u2_prev = torch.where(r_col, torch.zeros_like(cache.limbic_u2), cache.limbic_u2)
        u2 = beta2 * u2_prev + lat_drive * lat_gain
        cache.limbic_u2.copy_(u2)
        u_cur = spike1 + lim.lat_scale.float() * u2
    else:
        inp_gain = torch.sqrt((1.0 - base_beta * base_beta).clamp(min=1e-5)).unsqueeze(0)
        inp_s = torch.matmul(h2, lim.w_slow_in.to(dtype)).float() * inp_gain
        u1_prev = torch.where(r_col, torch.zeros_like(cache.limbic_u1), cache.limbic_u1)
        u_cur = base_beta.unsqueeze(0) * u1_prev + inp_s
        cache.limbic_u1.copy_(u_cur)

    q_h = F.silu(torch.matmul(h2, lim.q_down.to(dtype)).float()).to(dtype)
    q_logits = torch.matmul(q_h, lim.q_up.to(dtype)).float()
    gate_q = 2.0 * torch.sigmoid(q_logits)
    z_slow = u_cur * lim.slow_scale.float() * gate_q
    theme_slow = torch.matmul(z_slow.to(dtype), lim.w_out_slow.to(dtype)).float()
    return (theme_fast + theme_slow).to(dtype).unsqueeze(1)


def _moe_decode_lean(
    blk,
    xm_flat: torch.Tensor,
    theme_ctx: torch.Tensor | None,
) -> torch.Tensor:
    """Exact top-k MoE for small decode batches without padding all E experts to cap>=16."""
    cfg = blk.cfg
    dtype = xm_flat.dtype
    n_tok, d = xm_flat.shape

    router_logits = torch.matmul(xm_flat, blk.moe_gate_w.to(dtype)).float()
    if theme_ctx is not None and cfg.use_limbic:
        tc_flat = rms_norm(theme_ctx.reshape(n_tok, cfg.limbic_theme_dim), cfg.rms_norm_eps).to(dtype)
        lim_bias = torch.matmul(tc_flat, blk.moe_limbic_gate_w.to(dtype)).float()
        router_logits = router_logits + 2.0 * torch.tanh(lim_bias / 2.0)

    sel_scores = router_logits + blk.moe_bias.unsqueeze(0)
    _, top_idx = torch.topk(sel_scores, cfg.wide_top_k, dim=-1)  # (N, K)
    top_raw = torch.gather(router_logits, -1, top_idx)
    top_w = F.softmax(top_raw, dim=-1)  # (N, K) fp32

    # Shared expert
    h_s = F.silu(torch.matmul(xm_flat, blk.w_s_gate.to(dtype))) * torch.matmul(xm_flat, blk.w_s_up.to(dtype))
    shared_out = torch.matmul(h_s, blk.w_s_down.to(dtype)).float()

    # Exact sparse routed experts: group only actually-active experts for decode B <= 64
    routed_out = torch.zeros((n_tok, d), device=xm_flat.device, dtype=torch.float32)
    flat_e = top_idx.reshape(-1)
    flat_w = top_w.reshape(-1)
    flat_tok = torch.arange(n_tok, device=xm_flat.device).repeat_interleave(cfg.wide_top_k)

    # For very small N*K, direct indexed gather-bmm over active (N*K) pairs is minimal-overhead & exact!
    if n_tok * cfg.wide_top_k <= 64:
        x_sel = xm_flat[flat_tok].unsqueeze(1)  # (M, 1, D)
        wg = blk.w_e_gate.to(dtype)[flat_e]  # (M, D, E_d)
        wu = blk.w_e_up.to(dtype)[flat_e]
        wd = blk.w_e_down.to(dtype)[flat_e]
        h_e = F.silu(torch.bmm(x_sel, wg)) * torch.bmm(x_sel, wu)
        y_e = torch.bmm(h_e, wd).squeeze(1).float() * flat_w.unsqueeze(-1)
        routed_out.index_add_(0, flat_tok, y_e)
    else:
        for e_id in torch.unique(flat_e).tolist():
            mask = flat_e == e_id
            t_ids = flat_tok[mask]
            xe = xm_flat[t_ids]
            he = F.silu(torch.matmul(xe, blk.w_e_gate[e_id].to(dtype))) * torch.matmul(xe, blk.w_e_up[e_id].to(dtype))
            ye = torch.matmul(he, blk.w_e_down[e_id].to(dtype)).float() * flat_w[mask].unsqueeze(-1)
            routed_out.index_add_(0, t_ids, ye)

    return (routed_out + shared_out).to(dtype)


@torch.no_grad()
def prefill_with_cache(
    model: OrganosWMModel,
    tokens: torch.Tensor,
    cache: IncrementalKVCache,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Prefill `tokens: (B, T_p)` into `cache` starting at `pos=0`; returns final hidden `(B, T_p, D)`."""
    cfg = model.cfg
    dev = tokens.device
    dtype = cache.dtype
    b, t = tokens.shape
    assert cache.pos == 0 and t <= cache.max_seq_len

    is_eot = tokens == int(cfg.eot_id)
    reset_mask = torch.zeros_like(is_eot)
    reset_mask[:, 1:] = is_eot[:, :-1]
    segment_ids = torch.cumsum(reset_mask.to(torch.int64), dim=1)

    # Track last doc_start per row for subsequent decode steps
    pos_all = torch.arange(t, device=dev, dtype=torch.long)
    reset_pos = torch.where(reset_mask, pos_all.unsqueeze(0), torch.zeros((1, t), device=dev, dtype=torch.long))
    cache.doc_start.copy_(reset_pos.max(dim=1).values)
    cache.prev_token.copy_(tokens[:, -1:])

    has_any_reset = bool(reset_mask.any().item())
    x_emb = model._embed_tokens(tokens, reset_mask, dtype)

    is_ff = cfg.kv_mode == "ff_wm"
    l_src_nom = cfg.n_trunk_effective
    k_ch = cfg.wm_num_channels

    if has_any_reset:
        from organos_wm_torch.model import standard_causal_mask
        mask_local = standard_causal_mask(segment_ids, local_window=cfg.local_window, dtype=dtype)
        mask_global = standard_causal_mask(segment_ids, local_window=0, dtype=dtype)
    else:
        from organos_wm_torch.model import standard_causal_mask
        mask_local = standard_causal_mask(segment_ids, local_window=cfg.local_window, dtype=dtype)
        mask_global = None  # Pure causal: lets SDPA use FlashAttention is_causal=True!

    def _prefill_block(blk, hx, is_local: bool, kv_ov, tc, slot_to_write: int | None):
        if tc is not None and getattr(blk, "accept_theme", False):
            hx = hx + (blk.theme_gate.to(dtype) * torch.matmul(tc.to(dtype), blk.theme_proj.to(dtype)))
        xn = rms_norm(hx, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, blk.w_q.to(dtype)).view(b, t, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, pos_all)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(blk.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain

        if kv_ov is not None:
            k, v = kv_ov
        else:
            k = torch.matmul(xn, blk.w_k.to(dtype)).view(b, t, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v = torch.matmul(xn, blk.w_v.to(dtype)).view(b, t, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, pos_all)
            if slot_to_write is not None:
                _write_slot(cache, slot_to_write, 0, k, v)

        if (not is_local) and mask_global is None:
            y = F.scaled_dot_product_attention(q_scaled, k, v, is_causal=True, enable_gqa=(cfg.n_head != cfg.n_kv_head))
        else:
            m = mask_local if is_local else mask_global
            y = F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=m, is_causal=False, enable_gqa=(cfg.n_head != cfg.n_kv_head))
        y_cat = y.transpose(1, 2).contiguous().view(b, t, cfg.n_head * cfg.v_head_dim)
        hx = hx + torch.matmul(y_cat, blk.w_proj.to(dtype))
        xm = rms_norm(hx, cfg.rms_norm_eps).to(dtype)
        h_ff = F.silu(torch.matmul(xm, blk.w_gate.to(dtype))) * torch.matmul(xm, blk.w_up.to(dtype))
        return hx + torch.matmul(h_ff, blk.w_down.to(dtype))

    layer_inputs: list[torch.Tensor] = []
    ff_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    h = x_emb
    eff = 0

    def _maybe_ff_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not is_ff:
            return None
        ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
        if len(ff_kv) <= ch:
            k_c, v_c = model.wm_pool.project_ff_channel(layer_inputs[:l_src_nom], ch, cos, sin, pos_all)
            _write_slot(cache, ch, 0, k_c, v_c)
            ff_kv.append((k_c, v_c))
        return ff_kv[ch]

    for blk in model.prelude:
        layer_inputs.append(h)
        kv_ov = _maybe_ff_kv(eff)
        h = _prefill_block(blk, h, True, kv_ov, None, None if is_ff else eff)
        eff += 1

    theme_ctx = None
    if cfg.use_limbic and cfg.limbic_tap == "prelude":
        theme_ctx, u_last, _ = model.limbic(h, reset_mask=reset_mask)
        if model.limbic.is_lif:
            ns = cfg.limbic_n_slow
            cache.limbic_u1.copy_(u_last[:, :ns])
            cache.limbic_u2.copy_(u_last[:, ns:])
        else:
            cache.limbic_u1.copy_(u_last)

    for blk in model.mid:
        layer_inputs.append(h)
        kv_ov = _maybe_ff_kv(eff)
        h = _prefill_block(blk, h, False, kv_ov, theme_ctx, None if is_ff else eff)
        eff += 1

    h_anchor = h
    for p_idx in range(cfg.n_loop_passes):
        h_cur = h + model.pass_emb[p_idx].to(dtype).view(1, 1, -1)
        for blk in model.loop:
            layer_inputs.append(h_cur)
            kv_ov = _maybe_ff_kv(eff)
            h_cur = _prefill_block(blk, h_cur, False, kv_ov, theme_ctx, None if is_ff else eff)
            eff += 1
        h = model._loop_blend(h_anchor, h_cur, p_idx)

    if cfg.use_limbic and cfg.limbic_tap == "post_loop":
        theme_ctx, u_last, _ = model.limbic(h, reset_mask=reset_mask)
        if model.limbic.is_lif:
            ns = cfg.limbic_n_slow
            cache.limbic_u1.copy_(u_last[:, :ns])
            cache.limbic_u2.copy_(u_last[:, ns:])
        else:
            cache.limbic_u1.copy_(u_last)

    wide_kv_list = model._wide_kv_from_channels(ff_kv) if is_ff else [None] * cfg.n_wide_cortex
    for i, blk in enumerate(model.wide):
        kv_ov = wide_kv_list[i]
        slot_w = None if (is_ff and cfg.wide_use_wm_kv) else (eff if not is_ff else k_ch + i)
        if theme_ctx is not None and cfg.use_limbic:
            h = h + (blk.theme_gate.to(dtype) * torch.matmul(theme_ctx.to(dtype), blk.theme_proj.to(dtype)))
        xn = rms_norm(h, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, blk.w_q.to(dtype)).view(b, t, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, pos_all)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(blk.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain
        if kv_ov is not None:
            k, v = kv_ov
        else:
            k = torch.matmul(xn, blk.w_k.to(dtype)).view(b, t, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v = torch.matmul(xn, blk.w_v.to(dtype)).view(b, t, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, pos_all)
            if slot_w is not None:
                _write_slot(cache, slot_w, 0, k, v)
        if mask_global is None:
            y = F.scaled_dot_product_attention(q_scaled, k, v, is_causal=True, enable_gqa=(cfg.n_head != cfg.n_kv_head))
        else:
            y = F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=mask_global, is_causal=False, enable_gqa=(cfg.n_head != cfg.n_kv_head))
        y_cat = y.transpose(1, 2).contiguous().view(b, t, cfg.n_head * cfg.v_head_dim)
        h = h + torch.matmul(y_cat, blk.w_proj.to(dtype))
        xm = rms_norm(h, cfg.rms_norm_eps).to(dtype).reshape(b * t, cfg.d_model)
        # Use chunked exact MoE from block
        h_s = F.silu(torch.matmul(xm, blk.w_s_gate.to(dtype))) * torch.matmul(xm, blk.w_s_up.to(dtype))
        shared_out = torch.matmul(h_s, blk.w_s_down.to(dtype)).float()
        router_logits = torch.matmul(xm, blk.moe_gate_w.to(dtype)).float()
        if theme_ctx is not None and cfg.use_limbic:
            tc_flat = rms_norm(theme_ctx.reshape(b * t, cfg.limbic_theme_dim), cfg.rms_norm_eps).to(dtype)
            router_logits = router_logits + 2.0 * torch.tanh(torch.matmul(tc_flat, blk.moe_limbic_gate_w.to(dtype)).float() / 2.0)
        sel_scores = router_logits + blk.moe_bias.unsqueeze(0)
        _, top_idx = torch.topk(sel_scores, cfg.wide_top_k, dim=-1)
        top_w = F.softmax(torch.gather(router_logits, -1, top_idx), dim=-1)
        # Exact routed MoE in chunks
        routed_parts = []
        chunk_t = max(b, (int(cfg.moe_chunk_tokens) // b) * b)
        xm_tb = xm.view(b, t, cfg.d_model).transpose(0, 1).contiguous().view(b * t, cfg.d_model)
        ti_tb = top_idx.view(b, t, cfg.wide_top_k).transpose(0, 1).contiguous().view(b * t, cfg.wide_top_k)
        tw_tb = top_w.view(b, t, cfg.wide_top_k).transpose(0, 1).contiguous().view(b * t, cfg.wide_top_k)
        for s0 in range(0, b * t, chunk_t):
            s1 = min(b * t, s0 + chunk_t)
            oc, _ = blk._moe_chunk_forward(xm_tb[s0:s1], ti_tb[s0:s1], tw_tb[s0:s1])
            routed_parts.append(oc)
        routed_out = torch.cat(routed_parts, dim=0).view(t, b, cfg.d_model).transpose(0, 1).contiguous().view(b * t, cfg.d_model)
        h = h + (routed_out + shared_out).view(b, t, cfg.d_model).to(dtype)
        eff += 1

    cache.pos = t
    return rms_norm(h, cfg.rms_norm_eps) * model.final_norm.to(h.dtype)


@torch.no_grad()
def decode_step_with_cache(
    model: OrganosWMModel,
    token_t: torch.Tensor,
    cache: IncrementalKVCache,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    lean_moe: bool = True,
) -> torch.Tensor:
    """Single-token exact incremental decode for `token_t: (B, 1)`. Returns final hidden `(B, 1, D)`."""
    cfg = model.cfg
    dev = token_t.device
    dtype = cache.dtype
    b = token_t.shape[0]
    cur_pos = cache.pos
    assert cur_pos < cache.max_seq_len

    reset_t = (cache.prev_token == int(cfg.eot_id)) if cur_pos > 0 else torch.zeros((b, 1), dtype=torch.bool, device=dev)
    if cur_pos > 0:
        cache.doc_start = torch.where(reset_t.squeeze(1), torch.full_like(cache.doc_start, cur_pos), cache.doc_start)
    has_doc_reset = bool((cache.doc_start > 0).any().item())

    # Embedding + exact bigram reflex
    x = F.embedding(token_t, model.embed.to(dtype))
    if cfg.use_bigram_hash:
        prev = torch.where(reset_t, torch.full_like(cache.prev_token, int(cfg.eot_id)), cache.prev_token)
        h_idx = ((prev.to(torch.int64) * 1000003) ^ (token_t.to(torch.int64) * 19349663)) & 0x7FFFFFFF
        h_idx = h_idx % int(cfg.bigram_buckets)
        bg = F.embedding(h_idx, model.bigram_table.to(dtype))
        bg_proj = torch.matmul(bg, model.bigram_proj.to(dtype))
        x = x + torch.tanh(model.bigram_gate.to(dtype)) * bg_proj
    cache.prev_token.copy_(token_t)

    q_pos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
    is_ff = cfg.kv_mode == "ff_wm"
    l_src_nom = cfg.n_trunk_effective
    k_ch = cfg.wm_num_channels

    layer_inputs: list[torch.Tensor] = []
    built_ch = -1
    h = x
    eff = 0

    def _ensure_ff_ch(eff_idx: int) -> int:
        nonlocal built_ch
        ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
        if ch > built_ch:
            k_new, v_new = model.wm_pool.project_ff_channel(layer_inputs[:l_src_nom], ch, cos, sin, q_pos)
            _write_slot(cache, ch, cur_pos, k_new, v_new)
            built_ch = ch
        return ch

    def _trunk_step(blk, hx, local_win: int, tc, slot_idx: int, write_own_kv: bool):
        if tc is not None and getattr(blk, "accept_theme", False):
            hx = hx + (blk.theme_gate.to(dtype) * torch.matmul(tc.to(dtype), blk.theme_proj.to(dtype)))
        xn = rms_norm(hx, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, blk.w_q.to(dtype)).view(b, 1, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(blk.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain

        if write_own_kv:
            k_new = torch.matmul(xn, blk.w_k.to(dtype)).view(b, 1, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v_new = torch.matmul(xn, blk.w_v.to(dtype)).view(b, 1, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k_new = apply_rotary_pos(rms_norm(k_new, cfg.rms_norm_eps), cos, sin, q_pos)
            _write_slot(cache, slot_idx, cur_pos, k_new, v_new)

        k_hist, v_hist, mask = _read_slot_decode(cache, slot_idx, cur_pos, local_win, cache.doc_start, has_doc_reset)
        y = _sdpa_decode_step(q_scaled, k_hist, v_hist, mask)
        y_cat = y.transpose(1, 2).contiguous().view(b, 1, cfg.n_head * cfg.v_head_dim)
        hx = hx + torch.matmul(y_cat, blk.w_proj.to(dtype))
        xm = rms_norm(hx, cfg.rms_norm_eps).to(dtype)
        h_ff = F.silu(torch.matmul(xm, blk.w_gate.to(dtype))) * torch.matmul(xm, blk.w_up.to(dtype))
        return hx + torch.matmul(h_ff, blk.w_down.to(dtype))

    for blk in model.prelude:
        layer_inputs.append(h)
        slot = _ensure_ff_ch(eff) if is_ff else eff
        h = _trunk_step(blk, h, cfg.local_window, None, slot, not is_ff)
        eff += 1

    theme_ctx = None
    if cfg.use_limbic and cfg.limbic_tap == "prelude":
        theme_ctx = _limbic_decode_step(model, h, reset_t, cache)

    for blk in model.mid:
        layer_inputs.append(h)
        slot = _ensure_ff_ch(eff) if is_ff else eff
        h = _trunk_step(blk, h, 0, theme_ctx, slot, not is_ff)
        eff += 1

    h_anchor = h
    for p_idx in range(cfg.n_loop_passes):
        h_cur = h + model.pass_emb[p_idx].to(dtype).view(1, 1, -1)
        for blk in model.loop:
            layer_inputs.append(h_cur)
            slot = _ensure_ff_ch(eff) if is_ff else eff
            h_cur = _trunk_step(blk, h_cur, 0, theme_ctx, slot, not is_ff)
            eff += 1
        h = model._loop_blend(h_anchor, h_cur, p_idx)

    if cfg.use_limbic and cfg.limbic_tap == "post_loop":
        theme_ctx = _limbic_decode_step(model, h, reset_t, cache)

    for i, blk in enumerate(model.wide):
        if is_ff and cfg.wide_use_wm_kv:
            slot = min(max(0, k_ch - cfg.n_wide_cortex + i), k_ch - 1)
            write_own = False
        elif not is_ff:
            slot = eff
            write_own = True
        else:
            slot = k_ch + i
            write_own = True

        if theme_ctx is not None and cfg.use_limbic:
            h = h + (blk.theme_gate.to(dtype) * torch.matmul(theme_ctx.to(dtype), blk.theme_proj.to(dtype)))
        xn = rms_norm(h, cfg.rms_norm_eps).to(dtype)
        q = torch.matmul(xn, blk.w_q.to(dtype)).view(b, 1, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos_partial(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)
        qk_gain = (float(cfg.qk_gain_max) * torch.sigmoid(blk.qk_gain_logit.float())).to(dtype).view(1, cfg.n_head, 1, 1)
        q_scaled = q * qk_gain

        if write_own:
            k_new = torch.matmul(xn, blk.w_k.to(dtype)).view(b, 1, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            v_new = torch.matmul(xn, blk.w_v.to(dtype)).view(b, 1, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
            k_new = apply_rotary_pos(rms_norm(k_new, cfg.rms_norm_eps), cos, sin, q_pos)
            _write_slot(cache, slot, cur_pos, k_new, v_new)

        k_hist, v_hist, mask = _read_slot_decode(cache, slot, cur_pos, 0, cache.doc_start, has_doc_reset)
        y = _sdpa_decode_step(q_scaled, k_hist, v_hist, mask)
        y_cat = y.transpose(1, 2).contiguous().view(b, 1, cfg.n_head * cfg.v_head_dim)
        h = h + torch.matmul(y_cat, blk.w_proj.to(dtype))

        xm = rms_norm(h, cfg.rms_norm_eps).to(dtype).reshape(b, cfg.d_model)
        if lean_moe:
            ffn_out = _moe_decode_lean(blk, xm, theme_ctx).view(b, 1, cfg.d_model)
        else:
            router_logits = torch.matmul(xm, blk.moe_gate_w.to(dtype)).float()
            if theme_ctx is not None and cfg.use_limbic:
                tc_flat = rms_norm(theme_ctx.reshape(b, cfg.limbic_theme_dim), cfg.rms_norm_eps).to(dtype)
                router_logits = router_logits + 2.0 * torch.tanh(torch.matmul(tc_flat, blk.moe_limbic_gate_w.to(dtype)).float() / 2.0)
            _, top_idx = torch.topk(router_logits + blk.moe_bias.unsqueeze(0), cfg.wide_top_k, dim=-1)
            top_w = F.softmax(torch.gather(router_logits, -1, top_idx), dim=-1)
            routed_out, _ = blk._moe_chunk_forward(xm, top_idx, top_w)
            h_s = F.silu(torch.matmul(xm, blk.w_s_gate.to(dtype))) * torch.matmul(xm, blk.w_s_up.to(dtype))
            shared_out = torch.matmul(h_s, blk.w_s_down.to(dtype)).float()
            ffn_out = (routed_out + shared_out).view(b, 1, cfg.d_model).to(dtype)
        h = h + ffn_out
        eff += 1

    cache.pos = cur_pos + 1
    return rms_norm(h, cfg.rms_norm_eps) * model.final_norm.to(h.dtype)


@torch.no_grad()
def verify_decode_parity(device: torch.device) -> dict[str, Any]:
    """Mandatory math gate: verify prefill+decode matches full `forward_hidden` to <1e-4 in fp32."""
    results: dict[str, Any] = {}
    for kv_mode, use_limbic, wide_wm in (("ff_wm", True, True), ("standard", False, False)):
        for ring_local in (False, True):
            torch.manual_seed(123)
            cfg = WMTorchConfig(
                vocab_size=256,
                seq_len=64,
                d_model=64,
                n_head=4,
                n_kv_head=2,
                head_dim=16,
                n_local_prelude=2,
                local_window=8,
                n_global_mid=2,
                n_loop_layers=2,
                n_loop_passes=3,
                trunk_ffn_dim=128,
                kv_mode=kv_mode,
                wm_num_channels=5,
                use_limbic=use_limbic,
                limbic_tap="post_loop",
                limbic_mode="gated_lif",
                limbic_kappa_bound="smooth",
                limbic_n_fast=32,
                limbic_n_slow=64,
                limbic_lat_rank=16,
                limbic_theme_dim=32,
                limbic_query_rank=16,
                n_wide_cortex=2,
                wide_mode="moe",
                wide_n_experts=8,
                wide_top_k=2,
                wide_expert_dim=64,
                wide_shared_dim=64,
                wide_use_wm_kv=wide_wm,
                # Untrained random router can route >1.35x mean load to one expert in full-seq reference
                # while single-token decode never drops; disable capacity drop for exact parity check.
                moe_cap_factor=10.0,
                compute_dtype="float32",
                grad_checkpoint=False,
            )
            model = OrganosWMModel(cfg).to(device).eval()
            # Non-zero gates so bigram & limbic paths are actively exercised!
            with torch.no_grad():
                model.bigram_gate.fill_(0.5)
                if model.limbic is not None:
                    model.limbic.q_up.normal_(0.0, 0.2)
                    model.limbic.w_dec_up.normal_(0.0, 0.2)
                for blk in model.wide:
                    if hasattr(blk, "theme_gate"):
                        blk.theme_gate.fill_(0.5)
                    if hasattr(blk, "moe_limbic_gate_w"):
                        blk.moe_limbic_gate_w.normal_(0.0, 0.2)

            b, t_prefill, t_dec = 2, 14, 14
            t_tot = t_prefill + t_dec
            toks = torch.randint(1, 255, (b, t_tot), device=device, dtype=torch.long)
            # Inject EOT boundaries in BOTH prefill (row 0) and decode (row 1) to test reset parity!
            toks[0, 5] = cfg.eot_id
            toks[1, t_prefill + 4] = cfg.eot_id

            h_ref, _, _ = model.forward_hidden(toks)
            cos, sin = precompute_rope(t_tot + 2, cfg.rope_dim, cfg.rope_base, device)
            cache = alloc_kv_cache(cfg, b, t_tot, torch.float32, device, ring_local_prelude=ring_local)
            h_pre = prefill_with_cache(model, toks[:, :t_prefill], cache, cos, sin)
            h_steps = [h_pre]
            for s in range(t_dec):
                h_steps.append(decode_step_with_cache(model, toks[:, t_prefill + s : t_prefill + s + 1], cache, cos, sin, lean_moe=True))
            h_inc = torch.cat(h_steps, dim=1)

            cap = float(cfg.logit_softcap)
            lg_ref = cap * torch.tanh(torch.matmul(h_ref, model.head) / cap)
            lg_inc = cap * torch.tanh(torch.matmul(h_inc, model.head) / cap)
            max_h_diff = float((h_ref - h_inc).abs().max().item())
            max_lg_diff = float((lg_ref - lg_inc).abs().max().item())
            key = f"{kv_mode}_ring{int(ring_local)}"
            results[key] = {"max_hidden_diff": max_h_diff, "max_logit_diff": max_lg_diff}
            assert max_lg_diff < 1e-4, f"Parity FAILED for {key}: max_logit_diff={max_lg_diff}"
    return results


@torch.no_grad()
def bench_one_point(
    model: OrganosWMModel,
    preset: str,
    ctx_len: int,
    batch_size: int,
    device: torch.device,
    *,
    ring_local_prelude: bool,
    n_warmup: int = 8,
    n_steps: int = 40,
    lean_moe: bool = True,
) -> dict[str, Any]:
    """Allocate KV cache for `ctx_len + n_warmup + n_steps`, fill to `ctx_len`, time decode."""
    cfg = model.cfg
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    max_len = ctx_len + n_warmup + n_steps + 2

    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        mem_weights = torch.cuda.memory_allocated(device)
    else:
        mem_weights = sum(p.numel() * p.element_size() for p in model.parameters())

    try:
        cache = alloc_kv_cache(cfg, batch_size, max_len, dtype, device, ring_local_prelude=ring_local_prelude)
        # Fill cache up to `ctx_len` directly (exact same KV memory footprint and read length as after prefill,
        # without requiring O(B*T^2) prefill scratch that isn't part of decode VRAM!)
        for k_s, v_s in zip(cache.k_slots, cache.v_slots):
            k_s.normal_(0.0, 0.02)
            v_s.normal_(0.0, 0.02)
        cache.pos = ctx_len
        cache.prev_token.fill_(42)
        cos, sin = precompute_rope(max_len + 2, cfg.rope_dim, cfg.rope_base, device)
        tok = torch.randint(1, cfg.vocab_size, (batch_size, 1), device=device, dtype=torch.long)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            mem_after_cache = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            mem_after_cache = mem_weights + cache.kv_bytes()

        # Warmup steps
        for _ in range(n_warmup):
            h = decode_step_with_cache(model, tok, cache, cos, sin, lean_moe=lean_moe)
            _ = torch.matmul(h[:, -1, :], model.head.to(dtype))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_steps):
                h = decode_step_with_cache(model, tok, cache, cos, sin, lean_moe=lean_moe)
                _ = torch.matmul(h[:, -1, :], model.head.to(dtype))
            ev1.record()
            torch.cuda.synchronize(device)
            elapsed_ms = float(ev0.elapsed_time(ev1))
            peak_alloc = torch.cuda.max_memory_allocated(device)
            peak_res = torch.cuda.max_memory_reserved(device)
        else:
            t0 = time.perf_counter()
            for _ in range(n_steps):
                h = decode_step_with_cache(model, tok, cache, cos, sin, lean_moe=lean_moe)
                _ = torch.matmul(h[:, -1, :], model.head.to(dtype))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            peak_alloc = mem_after_cache
            peak_res = mem_after_cache

        ms_per_step = elapsed_ms / float(n_steps)
        agg_tok_s = (float(batch_size) * 1000.0) / ms_per_step
        per_seq_tok_s = 1000.0 / ms_per_step

        out = {
            "ok": True,
            "preset": preset,
            "kv_mode": cfg.kv_mode,
            "ring_local_prelude": ring_local_prelude,
            "ctx_len": ctx_len,
            "batch_size": batch_size,
            "weights_mib": round(mem_weights / (1024**2), 2),
            "kv_cache_mib": round(cache.kv_bytes() / (1024**2), 2),
            "limbic_state_kib": round(cache.limbic_state_bytes() / 1024.0, 2),
            "kv_bytes_per_tok_per_seq": round(cache.kv_bytes() / float(batch_size * max_len), 1),
            "peak_alloc_mib": round(peak_alloc / (1024**2), 2),
            "peak_reserved_mib": round(peak_res / (1024**2), 2),
            "ms_per_step": round(ms_per_step, 3),
            "per_seq_tok_per_sec": round(per_seq_tok_s, 2),
            "agg_tok_per_sec": round(agg_tok_s, 2),
        }
        del cache, cos, sin, tok, h
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return out
    except torch.OutOfMemoryError:
        if device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
        return {
            "ok": False,
            "oom": True,
            "preset": preset,
            "kv_mode": cfg.kv_mode,
            "ring_local_prelude": ring_local_prelude,
            "ctx_len": ctx_len,
            "batch_size": batch_size,
            "weights_mib": round(mem_weights / (1024**2), 2),
        }


def run_pair_suite(
    wm_preset: str,
    ctrl_preset: str,
    ctx_lengths: list[int],
    batch_sizes: list[int],
    device: torch.device,
    *,
    ring_local_prelude: bool,
    n_steps: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    for preset in (wm_preset, ctrl_preset):
        cfg = get_preset_config(preset, rope_base=2000000.0, compute_dtype="bfloat16" if device.type == "cuda" else "float32", grad_checkpoint=False)
        torch.manual_seed(0)
        # Cast weights directly to inference dtype (BF16 on CUDA) just like real inference!
        model = OrganosWMModel(cfg).to(device=device, dtype=dtype).eval()
        # Keep norm/bias/gate float32 scalars accurate where tiny, or cast whole model to bf16 for realistic VRAM
        # (in our model, forward casts params via .to(dtype) anyway; keeping weights in bf16 reflects BF16 serving!)
        for ctx in ctx_lengths:
            for bs in batch_sizes:
                r = bench_one_point(
                    model, preset, ctx, bs, device,
                    ring_local_prelude=ring_local_prelude,
                    n_steps=n_steps,
                )
                rows.append(r)
                status = (
                    f"kv={r['kv_cache_mib']:6.1f}MiB peak={r['peak_alloc_mib']:6.1f}MiB "
                    f"{r['ms_per_step']:6.2f}ms/step ({r['agg_tok_per_sec']:7.1f} tok/s)"
                    if r["ok"]
                    else "OOM"
                )
                print(f"  [{preset:18s} ring={int(ring_local_prelude)} T={ctx:5d} B={bs:2d}] {status}", flush=True)
                if not r["ok"]:
                    break  # Larger batch sizes at this ctx_len will also OOM
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("paper/evidence/sources/kv_inference_bench.json"))
    ap.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_total_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 1) if device.type == "cuda" else 0.0
    print(f"Device: {gpu_name} ({vram_total_mib} MiB VRAM) | torch {torch.__version__}", flush=True)

    print("\n[1/4] Verifying exact incremental prefill+decode parity (fp32, incl. EOT resets)...", flush=True)
    parity = verify_decode_parity(device)
    for k, v in parity.items():
        print(f"  PASS {k}: max_hidden_diff={v['max_hidden_diff']:.2e}, max_logit_diff={v['max_logit_diff']:.2e}", flush=True)

    suite_defs = [
        ("50m", "organos_wm_50m", "control_wm_50m", [2048, 4096, 8192, 16384], [1, 4, 8, 16, 32, 48]),
        ("216m", "ff_250m_16exp", "control_250m_16exp", [2048, 4096, 8192, 16384], [1, 4, 8, 16, 24]),
        ("1b", "organos_wm_1b", "control_wm_1b", [2048, 4096, 8192, 16384], [1, 2, 4, 8, 12]),
    ]

    all_results: dict[str, Any] = {
        "device": gpu_name,
        "vram_total_mib": vram_total_mib,
        "torch_version": torch.__version__,
        "dtype": "bfloat16" if device.type == "cuda" else "float32",
        "decode_steps_timed": args.steps,
        "parity_check_fp32": parity,
        "suites": {},
    }

    for idx, (label, wm_p, ctrl_p, ctxs, bss) in enumerate(suite_defs, start=2):
        print(f"\n[{idx}/4] Benchmarking {label} ({wm_p} vs {ctrl_p})...", flush=True)
        full_rows = run_pair_suite(wm_p, ctrl_p, ctxs, bss, device, ring_local_prelude=False, n_steps=args.steps)
        ring_rows = run_pair_suite(wm_p, ctrl_p, [8192, 16384], bss, device, ring_local_prelude=True, n_steps=args.steps)
        all_results["suites"][label] = {
            "wm_preset": wm_p,
            "ctrl_preset": ctrl_p,
            "full_alloc": full_rows,
            "ring_local_prelude": ring_rows,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(all_results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
