#!/usr/bin/env python3
"""GAP-10: Comprehensive Mechanistic & Long-Context Probes on the Finished 50M x 20B Checkpoint.

Loads `~/.cache/wm50m-eval/final.pkl` (step 152,588, BF16-rounded weights evaluated in float32,
identical to `scripts/wm50m_eval_cpu.py`) into an exact JAX-math PyTorch CUDA evaluator,
FIRST verifies bit-level parity against `organos_wm.model.forward_hidden` (JAX CPU) AND against
`eval_t8192.json`, and then runs:

  1. 16K Long-Context Gain (`per_position_16k` on all 33 held-out docs >= 16K in Philosophy & Books).
  2. Passkey Retrieval at 4K / 8K / 16K (`n_trials=8` to match 217M + `n_trials=24` for tighter CIs).
  3. KV-Wipe Carry + Swap Penalty + UN-WIPED Reference (Wipe-Damage Recovery %) at 4x512 and 4x2048
     across Philosophy, Books, and Code, with paired bootstrap 95% CIs.
  4. Slow-Limbic & Limbic-MoE Ablations at 2K and 16K, Wide Cortex domain TVD, and internal parameter
     health (`loop_gain`, `beta` spectrum, `lif_kappa`, `lat_scale`, `slow_scale`, `fire_rate`).
  5. Inference-time `lif_kappa` sensitivity sweep (`3.5, 6, 12 [trained], 24, 50, 200`).

Usage:
  PYTHONPATH=src .venv/bin/python scripts/probe_wm50m.py \
      --ckpt ~/.cache/wm50m-eval/final.pkl \
      --data-dir data_32k_20b \
      --out paper/evidence/sources/wm50m_20b/probes_wm50m.json
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from organos_wm.config import WMConfig
from organos_wm_torch.limbic import parallel_leaky_scan, rms_norm
from organos_wm_torch.model import apply_rotary_pos, precompute_rope
from organos_wm_torch.train import DOMAINS, load_long_docs, load_val_windows

_LOG_ONE_MINUS_MIN = math.log(1.0 - 0.9999)
_LOG_ONE_MINUS_MAX = math.log(1.0 - 0.05)


def _qk_gain_bias(qk_gain_max: float) -> float:
    if qk_gain_max <= 0.0:
        return 0.0
    p0 = (1.0 - 0.5) / (qk_gain_max - 0.5)
    return math.log(p0 / (1.0 - p0))


def _bf16_u16_to_f32_np(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        # Exact IEEE-754 bf16 -> fp32 bit shift
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def _to_torch_tree(tree: Any, device: torch.device) -> Any:
    if isinstance(tree, dict):
        return {k: _to_torch_tree(v, device) for k, v in tree.items()}
    return torch.from_numpy(np.array(_bf16_u16_to_f32_np(tree), dtype=np.float32, copy=True)).to(device)


def _bootstrap_ci95(vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    n = len(vals)
    if n <= 1:
        m = float(np.mean(vals)) if n == 1 else 0.0
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


class JaxExactWM50M:
    """Exact PyTorch CUDA port of `src/organos_wm/model.py` (`kv_mode='ff_wm'`, float32)."""

    def __init__(self, ckpt_path: Path, device: torch.device) -> None:
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        if ck.get("params_dtype") != "bf16_u16":
            raise ValueError(f"Expected params_dtype='bf16_u16', got {ck.get('params_dtype')!r}")
        self.step = int(ck["step"])
        self.cfg = replace(WMConfig(**ck["cfg"]), compute_dtype="float32")
        self.device = device
        self.params = _to_torch_tree(ck["params"], device)
        self.aux_state = _to_torch_tree(ck["aux_state"], device)
        self._rope_cache: dict[tuple[int, float], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_rope(self, max_pos: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
        key = (max_pos, float(base))
        if key not in self._rope_cache:
            self._rope_cache[key] = precompute_rope(max_pos, self.cfg.head_dim, base, self.device)
        return self._rope_cache[key]

    def _embed_tokens(self, tokens: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        p = self.params
        x = F.embedding(tokens, p["embed"])
        if cfg.use_bigram_hash:
            prev = torch.cat([torch.zeros((tokens.shape[0], 1), dtype=torch.long, device=tokens.device), tokens[:, :-1]], dim=1)
            # Exact JAX uint32 wraparound arithmetic done safely in int64 + 32-bit mask
            prev_u = prev & 0xFFFFFFFF
            tok_u = tokens & 0xFFFFFFFF
            h_idx = (((prev_u * 2654435761) & 0xFFFFFFFF) ^ ((tok_u * 2246822519) & 0xFFFFFFFF)) & (cfg.bigram_buckets - 1)
            b_emb = F.embedding(h_idx, p["bigram_table"])
            valid = (~reset_mask).clone()
            valid[:, 0] = False
            b_emb = b_emb * valid.unsqueeze(-1).float()
            b_proj = torch.matmul(b_emb, p["bigram_proj"])
            x = x + p["bigram_gate"] * b_proj
        return x

    def _gqa_sdpa(
        self,
        q_scaled: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        segment_ids: torch.Tensor,
        has_reset: bool,
        local_window: int,
    ) -> torch.Tensor:
        """Exact GQA attention (`q_scaled` already multiplied by gain / sqrt(d)) with O(T) VRAM at 16K!"""
        b, h_q, t, d = q_scaled.shape
        h_kv = k.shape[1]
        use_gqa = h_q != h_kv

        # Fast O(T)-VRAM path for global attention with no internal EOT boundaries
        if local_window == 0 and not has_reset:
            return F.scaled_dot_product_attention(q_scaled, k, v, is_causal=True, scale=1.0, enable_gqa=use_gqa)

        # Fast O(T * W)-VRAM tiled local attention for long sequences (avoids 16K x 16K mask allocation!)
        if local_window > 0 and t > 2048:
            chunk = 1024
            outs = []
            for s0 in range(0, t, chunk):
                s1 = min(t, s0 + chunk)
                k0 = max(0, s0 - local_window + 1)
                q_c = q_scaled[:, :, s0:s1, :]
                k_c = k[:, :, k0:s1, :]
                v_c = v[:, :, k0:s1, :]
                rows = torch.arange(s0, s1, device=q_scaled.device).unsqueeze(1)
                cols = torch.arange(k0, s1, device=q_scaled.device).unsqueeze(0)
                allowed = (cols <= rows) & ((rows - cols) < local_window)
                same_seg = segment_ids[:, s0:s1].unsqueeze(2) == segment_ids[:, k0:s1].unsqueeze(1)
                mask_bool = (same_seg & allowed.unsqueeze(0)).unsqueeze(1)
                outs.append(
                    F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask_bool, is_causal=False, scale=1.0, enable_gqa=use_gqa)
                )
            return torch.cat(outs, dim=2)

        # Chunked global attention when `has_reset` is True on long sequences (O(T * chunk) VRAM!)
        if local_window == 0 and has_reset and t > 2048:
            chunk = 1024
            outs = []
            for s0 in range(0, t, chunk):
                s1 = min(t, s0 + chunk)
                q_c = q_scaled[:, :, s0:s1, :]
                k_c = k[:, :, :s1, :]
                v_c = v[:, :, :s1, :]
                rows = torch.arange(s0, s1, device=q_scaled.device).unsqueeze(1)
                cols = torch.arange(0, s1, device=q_scaled.device).unsqueeze(0)
                allowed = cols <= rows
                same_seg = segment_ids[:, s0:s1].unsqueeze(2) == segment_ids[:, :s1].unsqueeze(1)
                mask_bool = (same_seg & allowed.unsqueeze(0)).unsqueeze(1)
                outs.append(
                    F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask_bool, is_causal=False, scale=1.0, enable_gqa=use_gqa)
                )
            return torch.cat(outs, dim=2)

        # Short sequences (T <= 2048): direct bool mask
        rows = torch.arange(t, device=q_scaled.device).unsqueeze(1)
        cols = torch.arange(t, device=q_scaled.device).unsqueeze(0)
        allowed = cols <= rows
        if local_window > 0:
            allowed = allowed & ((rows - cols) < local_window)
        same_seg = segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)
        mask_bool = (same_seg & allowed.unsqueeze(0)).unsqueeze(1)
        return F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=mask_bool, is_causal=False, scale=1.0, enable_gqa=use_gqa)

    def _project_ff_channel(
        self,
        layer_inputs: list[torch.Tensor],
        ch: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        pool = self.params["wm_pool"]
        stacked = torch.stack(layer_inputs, dim=2)  # (B, T, M, D)
        b, t_s, m, d = stacked.shape
        normed = rms_norm(stacked, cfg.rms_norm_eps)
        sk = normed * pool["pre_mix_k"][:m].view(1, 1, m, d)
        sv = normed * pool["pre_mix_v"][:m].view(1, 1, m, d)

        alpha_k = torch.matmul(sk[:, :, -1, :], pool["router_k_w"][ch, :, :m]) + pool["router_k_b"][ch, :m]
        alpha_v = torch.matmul(sv[:, :, -1, :], pool["router_v_w"][ch, :, :m]) + pool["router_v_b"][ch, :m]

        h_k = torch.einsum("btmd,btm->btd", sk, alpha_k)
        h_v = torch.einsum("btmd,btm->btd", sv, alpha_v)
        h_k = rms_norm(h_k, cfg.wm_mix_norm_eps) * pool["post_mix_k_gain"][ch].view(1, 1, d)
        h_v = rms_norm(h_v, cfg.wm_mix_norm_eps) * pool["post_mix_v_gain"][ch].view(1, 1, d)

        k_out = torch.matmul(h_k, pool["k_proj"][ch]).view(b, t_s, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
        v_out = torch.matmul(h_v, pool["v_proj"][ch]).view(b, t_s, cfg.n_kv_head, cfg.head_dim).transpose(1, 2)
        k_normed = rms_norm(k_out, cfg.rms_norm_eps) * pool["k_norm_weight"][ch].view(1, 1, 1, cfg.head_dim)
        k_rot = apply_rotary_pos(k_normed, cos, sin, pos_ids)
        return k_rot, v_out

    def _trunk_block(
        self,
        x: torch.Tensor,
        blk: dict[str, torch.Tensor],
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_all: torch.Tensor,
        kv_ov: tuple[torch.Tensor, torch.Tensor],
        segment_ids: torch.Tensor,
        has_reset: bool,
        local_window: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        b, t, d = x.shape
        xn = rms_norm(x, cfg.rms_norm_eps)
        q = torch.matmul(xn, blk["w_q"]).view(b, t, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos(rms_norm(q, cfg.rms_norm_eps), cos, sin, pos_all)

        inv_sqrt_d = 1.0 / math.sqrt(float(cfg.head_dim))
        if cfg.qk_gain_max > 0.0:
            bias = _qk_gain_bias(cfg.qk_gain_max)
            gain = 0.5 + (cfg.qk_gain_max - 0.5) * torch.sigmoid(blk["qk_gain_logit"] + bias)
            q_scaled = q * (gain * inv_sqrt_d).view(1, cfg.n_head, 1, 1)
        else:
            q_scaled = q * inv_sqrt_d

        y = self._gqa_sdpa(q_scaled, kv_ov[0], kv_ov[1], segment_ids, has_reset, local_window)
        y_cat = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + torch.matmul(y_cat, blk["w_proj"])

        xm = rms_norm(x, cfg.rms_norm_eps)
        hid = F.silu(torch.matmul(xm, blk["w_gate"])) * torch.matmul(xm, blk["w_up"])
        return x + torch.matmul(hid, blk["w_down"])

    def _limbic_forward(
        self,
        x: torch.Tensor,
        *,
        reset_mask: torch.Tensor,
        u_init: torch.Tensor | None,
        disable_slow: bool,
        kappa_override: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        cfg = self.cfg
        lp = self.params["limbic"]
        ns = cfg.limbic_n_slow
        h = rms_norm(x)

        z_fast = F.silu(torch.matmul(h, lp["w_fast_in"]))
        theme_fast = torch.matmul(z_fast, lp["w_out_fast"])

        u1_in = u_init[:, :ns] if u_init is not None else None
        u2_in = u_init[:, ns:] if u_init is not None else None

        dec_h = F.silu(torch.matmul(h, lp["w_dec_down"]))
        delta_ell = 1.5 * torch.tanh(torch.matmul(dec_h, lp["w_dec_up"]))
        ell_t = (lp["decay_log"].view(1, 1, ns) + delta_ell).clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
        beta_t = 1.0 - torch.exp(ell_t)
        inp_gain = torch.sqrt((1.0 - beta_t * beta_t).clamp(min=1e-5))
        inp_s = torch.matmul(h, lp["w_slow_in"]) * inp_gain
        u1_seq, u1_last = parallel_leaky_scan(inp_s, beta_t, reset_mask=reset_mask, u_init=u1_in)

        theta = F.softplus(lp["lif_theta"]).view(1, 1, ns)
        if kappa_override is not None:
            kappa = torch.tensor(float(kappa_override), device=x.device, dtype=torch.float32)
        elif cfg.limbic_kappa_bound == "smooth":
            kappa = 1.0 + 11.0 * torch.sigmoid(lp["lif_kappa"])
        else:
            kappa = lp["lif_kappa"].clamp(1.0, 12.0)
        p_fire = torch.sigmoid(kappa * (u1_seq.abs() - theta))
        spike1 = p_fire * u1_seq

        lat_h = torch.matmul(spike1, lp["w_lat_down"])
        lat_drive = torch.matmul(lat_h, lp["w_lat_up"])
        beta2 = 1.0 - torch.exp(lp["decay_log2"].clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX))
        lat_gain = torch.sqrt((1.0 - beta2 * beta2).clamp(min=1e-5))
        u2_seq, u2_last = parallel_leaky_scan(lat_drive * lat_gain.view(1, 1, ns), beta2, reset_mask=reset_mask, u_init=u2_in)

        u_seq = spike1 + lp["lat_scale"] * u2_seq
        u_last = torch.cat([u1_last, u2_last], dim=-1)

        if disable_slow:
            theme_slow = torch.zeros_like(theme_fast)
            gate_q_mean = 0.0
        else:
            q_h = F.silu(torch.matmul(h, lp["q_down"]))
            gate_q = 2.0 * torch.sigmoid(torch.matmul(q_h, lp["q_up"]))
            z_slow = u_seq * lp["slow_scale"] * gate_q
            theme_slow = torch.matmul(z_slow, lp["w_out_slow"])
            gate_q_mean = float(gate_q.mean().item())

        return theme_fast + theme_slow, u_last, {
            "limbic_fire_rate": float(p_fire.mean().item()),
            "limbic_kappa": float(kappa.item()),
            "limbic_gate_q_mean": gate_q_mean,
            "limbic_fast_rms": float(theme_fast.pow(2).mean().sqrt().item()),
            "limbic_slow_rms": float(theme_slow.pow(2).mean().sqrt().item()),
            "limbic_u1_rms": float(u1_seq.pow(2).mean().sqrt().item()),
            "limbic_u2_rms": float(u2_seq.pow(2).mean().sqrt().item()),
            "limbic_lat_u2_rms": float((lp["lat_scale"] * u2_seq).pow(2).mean().sqrt().item()),
        }

    def _wide_block(
        self,
        x: torch.Tensor,
        blk: dict[str, torch.Tensor],
        moe_bias: torch.Tensor,
        *,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_all: torch.Tensor,
        kv_ov: tuple[torch.Tensor, torch.Tensor],
        theme_ctx: torch.Tensor,
        segment_ids: torch.Tensor,
        has_reset: bool,
        disable_limbic_moe_bias: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        b, t, d = x.shape
        x = x + blk["theme_gate"] * torch.matmul(theme_ctx, blk["theme_proj"])
        xn = rms_norm(x, cfg.rms_norm_eps)
        q = torch.matmul(xn, blk["w_q"]).view(b, t, cfg.n_head, cfg.head_dim).transpose(1, 2)
        q = apply_rotary_pos(rms_norm(q, cfg.rms_norm_eps), cos, sin, pos_all)

        inv_sqrt_d = 1.0 / math.sqrt(float(cfg.head_dim))
        if cfg.qk_gain_max > 0.0:
            bias = _qk_gain_bias(cfg.qk_gain_max)
            gain = 0.5 + (cfg.qk_gain_max - 0.5) * torch.sigmoid(blk["qk_gain_logit"] + bias)
            q_scaled = q * (gain * inv_sqrt_d).view(1, cfg.n_head, 1, 1)
        else:
            q_scaled = q * inv_sqrt_d

        y = self._gqa_sdpa(q_scaled, kv_ov[0], kv_ov[1], segment_ids, has_reset, 0)
        y_cat = y.transpose(1, 2).contiguous().view(b, t, d)
        x = x + torch.matmul(y_cat, blk["w_proj"])

        xm = rms_norm(x, cfg.rms_norm_eps)
        n_tok = b * t
        xm_flat = xm.reshape(n_tok, d)

        router_logits = torch.matmul(xm_flat, blk["moe_gate_w"])
        if not disable_limbic_moe_bias:
            tc_flat = rms_norm(theme_ctx.reshape(n_tok, cfg.limbic_theme_dim), cfg.rms_norm_eps)
            lim_bias = torch.matmul(tc_flat, blk["moe_limbic_gate_w"])
            router_logits = router_logits + 2.0 * torch.tanh(lim_bias / 2.0)

        sel_scores = router_logits + moe_bias.unsqueeze(0)
        _, top_idx = torch.topk(sel_scores, cfg.wide_top_k, dim=-1)
        top_w = F.softmax(torch.gather(router_logits, -1, top_idx), dim=-1)

        # Exact JAX-matching MoE dispatch (cap_factor=1.75, time-major stable sort)
        e_cnt = cfg.wide_n_experts
        cap_c = max(16, int(math.ceil(1.75 * float(n_tok * cfg.wide_top_k) / float(e_cnt))))
        cap_c = ((cap_c + 7) // 8) * 8

        xm_tb = xm.transpose(0, 1).contiguous().view(n_tok, d)
        ti_tb = top_idx.view(b, t, cfg.wide_top_k).transpose(0, 1).contiguous().view(n_tok, cfg.wide_top_k)
        tw_tb = top_w.view(b, t, cfg.wide_top_k).transpose(0, 1).contiguous().view(n_tok, cfg.wide_top_k)

        flat_e = ti_tb.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        group_sizes = torch.bincount(sorted_e, minlength=e_cnt)
        group_starts = torch.cumsum(group_sizes, dim=0) - group_sizes
        pos_in_exp = torch.arange(n_tok * cfg.wide_top_k, device=x.device) - group_starts[sorted_e]
        valid_slot = pos_in_exp < cap_c
        slot_idx = torch.where(valid_slot, pos_in_exp, torch.full_like(pos_in_exp, cap_c))
        tok_ids = torch.div(order, cfg.wide_top_k, rounding_mode="floor")

        x_buf = torch.zeros((e_cnt, cap_c + 1, d), device=x.device, dtype=torch.float32)
        x_buf[sorted_e, slot_idx] = xm_tb[tok_ids]
        x_in = x_buf[:, :cap_c, :]
        h_e = F.silu(torch.bmm(x_in, blk["w_e_gate"])) * torch.bmm(x_in, blk["w_e_up"])
        y_e = torch.bmm(h_e, blk["w_e_down"])
        safe_slot = torch.where(valid_slot, pos_in_exp, torch.zeros_like(pos_in_exp))
        y_g = y_e[sorted_e, safe_slot] * torch.where(valid_slot, tw_tb.reshape(-1)[order], torch.zeros_like(tw_tb.reshape(-1))).unsqueeze(-1)
        routed_tb = torch.zeros((n_tok, d), device=x.device, dtype=torch.float32)
        routed_tb.index_add_(0, tok_ids, y_g)
        routed_out = routed_tb.view(t, b, d).transpose(0, 1).contiguous().view(n_tok, d)

        h_s = F.silu(torch.matmul(xm_flat, blk["w_s_gate"])) * torch.matmul(xm_flat, blk["w_s_up"])
        shared_out = torch.matmul(h_s, blk["w_s_down"])
        loads = group_sizes.float() / float(max(1, n_tok * cfg.wide_top_k))
        return x + (routed_out + shared_out).view(b, t, d), loads

    @torch.no_grad()
    def forward_hidden(
        self,
        tokens: torch.Tensor,
        *,
        u_init: torch.Tensor | None = None,
        disable_limbic_slow: bool = False,
        disable_limbic_moe_bias: bool = False,
        kappa_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        cfg = self.cfg
        p = self.params
        b, t = tokens.shape
        is_eot = tokens == int(cfg.eot_id)
        reset_mask = torch.zeros_like(is_eot)
        reset_mask[:, 1:] = is_eot[:, :-1]
        segment_ids = torch.cumsum(reset_mask.to(torch.int64), dim=1)
        has_reset = bool(reset_mask.any().item())

        cos, sin = self._get_rope(t + 2, cfg.rope_base)
        pos_all = torch.arange(t, device=tokens.device, dtype=torch.long)
        x_emb = self._embed_tokens(tokens, reset_mask)

        l_src_nom = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels
        layer_inputs: list[torch.Tensor] = []
        ff_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        h = x_emb
        eff = 0

        def _get_kv(eff_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
            if len(ff_kv) <= ch:
                ff_kv.append(self._project_ff_channel(layer_inputs[:l_src_nom], ch, cos, sin, pos_all))
            return ff_kv[ch]

        for i in range(cfg.n_local_prelude):
            layer_inputs.append(h)
            h = self._trunk_block(
                h, p["prelude"][f"l{i}"], cos=cos, sin=sin, pos_all=pos_all,
                kv_ov=_get_kv(eff), segment_ids=segment_ids, has_reset=has_reset, local_window=cfg.local_window,
            )
            eff += 1

        for i in range(cfg.n_global_mid):
            layer_inputs.append(h)
            h = self._trunk_block(
                h, p["mid"][f"l{i}"], cos=cos, sin=sin, pos_all=pos_all,
                kv_ov=_get_kv(eff), segment_ids=segment_ids, has_reset=has_reset, local_window=0,
            )
            eff += 1

        h_anchor = h
        for p_idx in range(cfg.n_loop_passes):
            h_cur = h + p["pass_emb"][p_idx].view(1, 1, -1)
            for i in range(cfg.n_loop_layers):
                layer_inputs.append(h_cur)
                h_cur = self._trunk_block(
                    h_cur, p["loop"][f"l{i}"], cos=cos, sin=sin, pos_all=pos_all,
                    kv_ov=_get_kv(eff), segment_ids=segment_ids, has_reset=has_reset, local_window=0,
                )
                eff += 1
            cat = torch.cat([h_anchor, h_cur], dim=-1)
            g = torch.sigmoid(torch.matmul(cat, p["loop_gate"]) + p["loop_gate_bias"])
            h = h_anchor + p["loop_gain"][p_idx] * g * (h_cur - h_anchor)

        theme_ctx, u_last, diags = self._limbic_forward(
            h, reset_mask=reset_mask, u_init=u_init,
            disable_slow=disable_limbic_slow, kappa_override=kappa_override,
        )

        wide_kv = [ff_kv[min(len(ff_kv) - 1, max(0, len(ff_kv) - cfg.n_wide_cortex + i))] for i in range(cfg.n_wide_cortex)]
        for i in range(cfg.n_wide_cortex):
            h, loads = self._wide_block(
                h, p["wide"][f"l{i}"], self.aux_state[f"wide_moe_bias_l{i}"],
                cos=cos, sin=sin, pos_all=pos_all, kv_ov=wide_kv[i],
                theme_ctx=theme_ctx, segment_ids=segment_ids, has_reset=has_reset,
                disable_limbic_moe_bias=disable_limbic_moe_bias,
            )
            diags[f"wide_loads_l{i}"] = loads

        h_final = rms_norm(h, cfg.rms_norm_eps) * p["final_norm"]
        return h_final, u_last, diags

    @torch.no_grad()
    def per_token_ce(self, h_final: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        b, t, d = h_final.shape
        n = b * t
        hf = h_final.reshape(n, d)
        yf = targets.reshape(n).to(torch.long)
        w = self.params["head"]
        cap = float(cfg.logit_softcap)
        chunk = min(2048, n)
        out = torch.empty(n, device=h_final.device, dtype=torch.float32)
        for s0 in range(0, n, chunk):
            s1 = min(n, s0 + chunk)
            raw = torch.matmul(hf[s0:s1], w)
            logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
            out[s0:s1] = F.cross_entropy(logits, yf[s0:s1], reduction="none")
        return out.view(b, t)


def verify_jax_parity(model: JaxExactWM50M, ckpt_path: Path, data_dir: Path) -> dict[str, Any]:
    """Mandatory Gate 0: prove PyTorch CUDA evaluator matches JAX CPU bit-for-bit (<1e-4)."""
    import jax
    import jax.numpy as jnp
    from organos_wm.model import compute_loss_and_diags as jax_loss_fn, forward_hidden as jax_fwd

    with open(ckpt_path, "rb") as f:
        ck = pickle.load(f)

    def _conv(a):
        a = np.asarray(a)
        if a.dtype == np.uint16:
            return jnp.asarray(a).view(jnp.bfloat16).astype(jnp.float32)
        return jnp.asarray(a)

    j_params = jax.tree_util.tree_map(_conv, ck["params"])
    j_aux = jax.tree_util.tree_map(_conv, ck["aux_state"])
    j_cfg = replace(model.cfg, seq_len=256)

    arr = np.asarray(np.memmap(data_dir / "val_philosophy.bin", dtype=np.uint16, mode="r")[:600], dtype=np.int64)
    x_np = np.stack([arr[:256], arr[256:512]], axis=0)
    y_np = np.stack([arr[1:257], arr[257:513]], axis=0)
    x_np[0, 100] = model.cfg.eot_id  # exercise EOT reset boundary!
    rng = np.random.default_rng(7)
    u_np = rng.standard_normal((2, 2 * model.cfg.limbic_n_slow)).astype(np.float32) * 0.25

    h_j, u_j, _ = jax_fwd(jnp.asarray(x_np), j_params, j_aux, j_cfg, u_init=jnp.asarray(u_np))
    loss_j, _ = jax_loss_fn(j_params, j_aux, jnp.asarray(x_np), jnp.asarray(y_np), j_cfg, u_init=jnp.asarray(u_np))

    x_t = torch.from_numpy(x_np).to(model.device)
    y_t = torch.from_numpy(y_np).to(model.device)
    u_t = torch.from_numpy(u_np).to(model.device)
    h_t, u_last_t, _ = model.forward_hidden(x_t, u_init=u_t)
    loss_t = float(model.per_token_ce(h_t, y_t).mean().item())

    h_j_np = np.asarray(h_j)
    u_j_np = np.asarray(u_j)
    u_t_np = u_last_t.cpu().numpy()
    ns = model.cfg.limbic_n_slow
    max_h = float(np.max(np.abs(h_j_np - h_t.cpu().numpy())))
    max_u1 = float(np.max(np.abs(u_j_np[:, :ns] - u_t_np[:, :ns])))
    max_u2 = float(np.max(np.abs(u_j_np[:, ns:] - u_t_np[:, ns:])))
    u2_absmax = float(np.max(np.abs(u_j_np[:, ns:])))
    rel_u2 = max_u2 / max(u2_absmax, 1e-8)
    loss_diff = abs(float(loss_j) - loss_t)

    # Also cross-check all 32 x 8K FineWeb windows against `eval_t8192.json` (3.162519)!
    fw_batches = load_val_windows(data_dir / "val_fineweb.bin", batch_size=1, seq_len=8192, n_batches=32)
    fw_losses = []
    for xb, yb in fw_batches:
        hf, _, _ = model.forward_hidden(torch.from_numpy(xb).to(model.device))
        fw_losses.append(float(model.per_token_ce(hf, torch.from_numpy(yb).to(model.device)).mean().item()))
    fw_8k = float(np.mean(fw_losses))
    fw_ref = 3.162519223988056
    fw_diff = abs(fw_8k - fw_ref)

    assert max_h < 1e-4, f"JAX-Torch hidden parity failed: {max_h}"
    assert max_u1 < 1e-4, f"JAX-Torch limbic u1 parity failed: {max_u1}"
    assert rel_u2 < 1e-5 and max_u2 < 2e-3, f"JAX-Torch limbic u2 parity failed: abs={max_u2}, rel={rel_u2}"
    assert loss_diff < 1e-5, f"JAX-Torch loss parity failed: {loss_diff}"
    assert fw_diff < 1e-4, f"8K FineWeb cross-check failed: {fw_8k} vs {fw_ref}"
    return {
        "max_hidden_diff_t256": max_h,
        "max_u1_diff_t256": max_u1,
        "max_u2_diff_t256": max_u2,
        "u2_absmax_t256": round(u2_absmax, 3),
        "rel_u2_diff_t256": rel_u2,
        "loss_diff_t256": loss_diff,
        "fineweb_8k_32win_torch": round(fw_8k, 6),
        "fineweb_8k_32win_ref": round(fw_ref, 6),
        "fineweb_8k_abs_diff": fw_diff,
    }


def probe_1_long_context_16k(model: JaxExactWM50M, data_dir: Path) -> dict[str, Any]:
    """Exact same 33-doc 16K vs sliding-2K gain test as 217M (`long_context.py`)."""
    full_len, short_len = 16384, 2048
    half, step_span = full_len // 2, short_len // 2
    docs_list, per_dom_counts = [], {}
    for dom in ("philosophy", "books"):
        p_file = data_dir / f"val_{dom}.bin"
        d = load_long_docs(p_file, model.cfg.eot_id, need_len=full_len + 1, max_docs=32)
        docs_list.append(d)
        per_dom_counts[dom] = int(d.shape[0])
    docs = np.concatenate(docs_list, axis=0)
    n_docs = int(docs.shape[0])
    gains = np.empty(n_docs, dtype=np.float64)
    full_8k16k = np.empty(n_docs, dtype=np.float64)
    short_8k16k = np.empty(n_docs, dtype=np.float64)
    q_len = full_len // 4
    buckets = np.zeros((n_docs, 4), dtype=np.float64)

    for i in range(n_docs):
        doc = docs[i]
        xf = torch.from_numpy(doc[:full_len]).unsqueeze(0).to(model.device)
        yf = torch.from_numpy(doc[1 : full_len + 1]).unsqueeze(0).to(model.device)
        hf, _, _ = model.forward_hidden(xf)
        ce_full = model.per_token_ce(hf, yf).squeeze(0).cpu().numpy()
        for q in range(4):
            buckets[i, q] = float(np.mean(ce_full[q * q_len : (q + 1) * q_len]))
        f_tail = float(np.mean(ce_full[half:full_len]))
        full_8k16k[i] = f_tail

        short_parts = []
        for pos in range(half, full_len, step_span):
            w_end = min(full_len, pos + step_span)
            w_start = max(0, w_end - short_len)
            xs = torch.from_numpy(doc[w_start:w_end]).unsqueeze(0).to(model.device)
            ys = torch.from_numpy(doc[w_start + 1 : w_end + 1]).unsqueeze(0).to(model.device)
            hs, _, _ = model.forward_hidden(xs)
            ce_s = model.per_token_ce(hs, ys).squeeze(0).cpu().numpy()
            short_parts.append(ce_s[-(w_end - pos) :])
        s_tail = float(np.mean(np.concatenate(short_parts)))
        short_8k16k[i] = s_tail
        gains[i] = s_tail - f_tail

    ci_lo, ci_hi = _bootstrap_ci95(gains)
    return {
        "n_docs": n_docs,
        "per_dom_counts": per_dom_counts,
        "full_16k_loss_8k_16k": round(float(np.mean(full_8k16k)), 5),
        "short_2k_loss_8k_16k": round(float(np.mean(short_8k16k)), 5),
        "mean_gain_nats": round(float(np.mean(gains)), 5),
        "bootstrap_ci95": [round(ci_lo, 5), round(ci_hi, 5)],
        "docs_improved": f"{int(np.sum(gains > 0.0))}/{n_docs}",
        "frac_docs_improved": round(float(np.mean(gains > 0.0)), 4),
        "full_4k_buckets": [round(float(np.mean(buckets[:, q])), 5) for q in range(4)],
    }


def probe_2_passkey(model: JaxExactWM50M, data_dir: Path, n_trials: int = 24) -> dict[str, Any]:
    """Passkey retrieval at 4K / 8K / 16K (reporting both first-8 matching 217M and full-24!)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(data_dir / "tokenizer_32k.json"))
    depths = (4096, 8192, 16384)
    docs = load_long_docs(data_dir / "val_books.bin", model.cfg.eot_id, need_len=max(depths) + 128, max_docs=max(n_trials, 14))
    rng = np.random.default_rng(42)  # exact same seed as long_context.py so first 8 trials match!
    out: dict[str, Any] = {}
    cap = float(model.cfg.logit_softcap)

    for depth in depths:
        nll_w, nll_c, acc_tok, acc_exact = [], [], [], []
        for t_idx in range(n_trials):
            key_str = "".join(str(int(d)) for d in rng.integers(0, 10, size=5))
            needle_ids = tok.encode(f" The secret passkey is {key_str}. Remember it.").ids
            query_prefix_ids = tok.encode(" Repeat the secret passkey: The secret passkey is ").ids
            key_ids = tok.encode(key_str).ids
            suffix_ids = query_prefix_ids + key_ids
            filler = docs[t_idx % docs.shape[0]]
            pre_len = max(32, depth // 10)
            mid_len = depth - pre_len - len(needle_ids) - len(suffix_ids)

            seq_with = np.concatenate([
                filler[:pre_len], np.asarray(needle_ids, dtype=np.int64),
                filler[pre_len : pre_len + mid_len], np.asarray(suffix_ids, dtype=np.int64),
            ])
            seq_ctrl = np.concatenate([
                filler[: pre_len + len(needle_ids) + mid_len], np.asarray(suffix_ids, dtype=np.int64),
            ])
            k_len = len(key_ids)
            for is_ctrl, seq_arr in ((False, seq_with), (True, seq_ctrl)):
                x = torch.from_numpy(seq_arr[:-1]).unsqueeze(0).to(model.device)
                y = torch.from_numpy(seq_arr[1:]).unsqueeze(0).to(model.device)
                h, _, _ = model.forward_hidden(x)
                raw = torch.matmul(h[:, -k_len:, :], model.params["head"])
                logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
                ce = float(F.cross_entropy(logits.view(-1, model.cfg.vocab_size), y[:, -k_len:].view(-1)).item())
                if is_ctrl:
                    nll_c.append(ce)
                else:
                    nll_w.append(ce)
                    matches = (logits.argmax(dim=-1) == y[:, -k_len:]).float()
                    acc_tok.append(float(matches.mean().item()))
                    acc_exact.append(float(matches.all().item()))

        out[f"depth_{depth}"] = {
            "first8_token_acc": round(float(np.mean(acc_tok[:8])), 4),
            "first8_exact_match": round(float(np.mean(acc_exact[:8])), 4),
            "first8_nll_gain": round(float(np.mean(nll_c[:8]) - np.mean(nll_w[:8])), 4),
            "n_trials": n_trials,
            "token_acc": round(float(np.mean(acc_tok)), 4),
            "exact_match_5digit": round(float(np.mean(acc_exact)), 4),
            "nll_with_needle": round(float(np.mean(nll_w)), 4),
            "nll_no_needle": round(float(np.mean(nll_c)), 4),
            "nll_gain": round(float(np.mean(nll_c) - np.mean(nll_w)), 4),
        }
    return out


def probe_3_kv_wipe_recovery(model: JaxExactWM50M, data_dir: Path) -> dict[str, Any]:
    """KV-wipe carry, swap penalty, AND un-wiped reference (wipe-damage recovery %) at 4x512 & 4x2048."""
    ns = model.cfg.limbic_n_slow
    out: dict[str, Any] = {}

    for label, seg_len, n_segs, max_docs in (("4x512", 512, 4, 32), ("4x2048", 2048, 4, 24)):
        res_cfg: dict[str, Any] = {}
        need = seg_len * n_segs + 1
        for dom in ("philosophy", "books", "code"):
            p_file = data_dir / f"val_{dom}.bin"
            try:
                docs = load_long_docs(p_file, model.cfg.eot_id, need_len=need, max_docs=max_docs)
            except RuntimeError:
                res_cfg[dom] = {"skipped": True, "reason": f"No docs >= {need}"}
                continue
            n_docs = int(docs.shape[0])
            if n_docs < 2:
                res_cfg[dom] = {"skipped": True, "reason": f"Only {n_docs} doc >= {need}"}
                continue

            # 1) Un-wiped reference: full pass over `seg_len * n_segs` tokens, scoring exact same segs 2..4!
            unwiped_per_doc = np.empty(n_docs, dtype=np.float64)
            for i in range(n_docs):
                xf = torch.from_numpy(docs[i, : seg_len * n_segs]).unsqueeze(0).to(model.device)
                yf = torch.from_numpy(docs[i, 1 : seg_len * n_segs + 1]).unsqueeze(0).to(model.device)
                hf, _, _ = model.forward_hidden(xf)
                ce = model.per_token_ce(hf, yf).squeeze(0)
                unwiped_per_doc[i] = float(ce[seg_len:].mean().item())

            # 2) Wiped passes (carried, reset, swapped): run all docs in chunks of 8
            # Compute all carried u_states first so swapped rolls across the full doc set cleanly
            u_states_per_seg: list[torch.Tensor] = []  # u_carry entering seg s (shape n_docs, 2*ns)
            u_cur = torch.zeros((n_docs, 2 * ns), device=model.device, dtype=torch.float32)
            carried_per_doc = np.zeros(n_docs, dtype=np.float64)
            reset_per_doc = np.zeros(n_docs, dtype=np.float64)
            swapped_per_doc = np.zeros(n_docs, dtype=np.float64)
            u_zero_all = torch.zeros((n_docs, 2 * ns), device=model.device, dtype=torch.float32)

            chunk_b = 8 if seg_len <= 512 else 4
            for seg in range(n_segs):
                s0 = seg * seg_len
                u_swap_all = torch.roll(u_cur, shifts=1, dims=0)
                u_next_parts = []
                for b0 in range(0, n_docs, chunk_b):
                    b1 = min(n_docs, b0 + chunk_b)
                    xs = torch.from_numpy(docs[b0:b1, s0 : s0 + seg_len]).to(model.device)
                    ys = torch.from_numpy(docs[b0:b1, s0 + 1 : s0 + seg_len + 1]).to(model.device)
                    hc, u_next, _ = model.forward_hidden(xs, u_init=u_cur[b0:b1])
                    u_next_parts.append(u_next)
                    if seg >= 1:
                        ce_c = model.per_token_ce(hc, ys).mean(dim=1).cpu().numpy()
                        hr, _, _ = model.forward_hidden(xs, u_init=u_zero_all[b0:b1])
                        ce_r = model.per_token_ce(hr, ys).mean(dim=1).cpu().numpy()
                        hs, _, _ = model.forward_hidden(xs, u_init=u_swap_all[b0:b1])
                        ce_s = model.per_token_ce(hs, ys).mean(dim=1).cpu().numpy()
                        carried_per_doc[b0:b1] += ce_c / float(n_segs - 1)
                        reset_per_doc[b0:b1] += ce_r / float(n_segs - 1)
                        swapped_per_doc[b0:b1] += ce_s / float(n_segs - 1)
                u_cur = torch.cat(u_next_parts, dim=0)

            damage = reset_per_doc - unwiped_per_doc
            carry = reset_per_doc - carried_per_doc
            swap = swapped_per_doc - carried_per_doc
            mean_dmg = float(np.mean(damage))
            mean_carry = float(np.mean(carry))
            mean_swap = float(np.mean(swap))
            rec_pct = (100.0 * mean_carry / mean_dmg) if mean_dmg > 1e-9 else 0.0

            c_lo, c_hi = _bootstrap_ci95(carry)
            s_lo, s_hi = _bootstrap_ci95(swap)
            d_lo, d_hi = _bootstrap_ci95(damage)

            res_cfg[dom] = {
                "n_docs": n_docs,
                "unwiped_s24": round(float(np.mean(unwiped_per_doc)), 5),
                "carried_s24": round(float(np.mean(carried_per_doc)), 5),
                "reset_s24": round(float(np.mean(reset_per_doc)), 5),
                "swapped_s24": round(float(np.mean(swapped_per_doc)), 5),
                "wipe_damage": round(mean_dmg, 5),
                "wipe_damage_ci95": [round(d_lo, 5), round(d_hi, 5)],
                "eval_carry": round(mean_carry, 5),
                "eval_carry_ci95": [round(c_lo, 5), round(c_hi, 5)],
                "swap_penalty": round(mean_swap, 5),
                "swap_penalty_ci95": [round(s_lo, 5), round(s_hi, 5)],
                "wipe_recovery_pct": round(rec_pct, 2),
                "frac_docs_carry_pos": round(float(np.mean(carry > 0.0)), 4),
            }
        out[label] = res_cfg
    return out


def probe_4_ablations_and_internals(model: JaxExactWM50M, data_dir: Path) -> dict[str, Any]:
    """Slow-Limbic & Limbic-MoE ablations (at 2K & 16K), expert TVD, and learned parameter health."""
    val_2k = {dom: load_val_windows(data_dir / f"val_{dom}.bin", batch_size=4, seq_len=2048, n_batches=16) for dom in DOMAINS}
    val_16k = {dom: load_val_windows(data_dir / f"val_{dom}.bin", batch_size=1, seq_len=16384, n_batches=8) for dom in DOMAINS}

    def _eval_suite(vsets, *, disable_slow=False, disable_moe_bias=False, collect_loads=False):
        res: dict[str, float] = {}
        loads_by_layer: list[dict[str, np.ndarray]] = [{}, {}]
        fire_rates, fast_rms, slow_rms, u1_rms, u2_rms, lat_u2_rms = [], [], [], [], [], []
        for dom, batches in vsets.items():
            ls = []
            ld0, ld1 = [], []
            for xb, yb in batches:
                hf, _, d = model.forward_hidden(
                    torch.from_numpy(xb).to(model.device),
                    disable_limbic_slow=disable_slow,
                    disable_limbic_moe_bias=disable_moe_bias,
                )
                ls.append(float(model.per_token_ce(hf, torch.from_numpy(yb).to(model.device)).mean().item()))
                if collect_loads:
                    ld0.append(d["wide_loads_l0"].cpu().numpy())
                    ld1.append(d["wide_loads_l1"].cpu().numpy())
                    fire_rates.append(d["limbic_fire_rate"])
                    fast_rms.append(d["limbic_fast_rms"])
                    slow_rms.append(d["limbic_slow_rms"])
                    u1_rms.append(d["limbic_u1_rms"])
                    u2_rms.append(d["limbic_u2_rms"])
                    lat_u2_rms.append(d["limbic_lat_u2_rms"])
            res[dom] = round(float(np.mean(ls)), 5)
            if collect_loads:
                loads_by_layer[0][dom] = np.mean(ld0, axis=0)
                loads_by_layer[1][dom] = np.mean(ld1, axis=0)
        res["mean_5dom"] = round(float(np.mean([res[d] for d in DOMAINS])), 5)
        extra = {}
        if collect_loads:
            for li in range(2):
                tvds = [
                    float(0.5 * np.sum(np.abs(loads_by_layer[li][DOMAINS[i]] - loads_by_layer[li][DOMAINS[j]])))
                    for i in range(len(DOMAINS))
                    for j in range(i + 1, len(DOMAINS))
                ]
                extra[f"tvd_domain_spec_l{li}"] = round(float(np.mean(tvds)), 5)
            extra["fire_rate_mean"] = round(float(np.mean(fire_rates)), 4)
            extra["fast_rms_mean"] = round(float(np.mean(fast_rms)), 4)
            extra["slow_rms_mean"] = round(float(np.mean(slow_rms)), 4)
            extra["u1_rms_mean"] = round(float(np.mean(u1_rms)), 4)
            extra["u2_rms_mean"] = round(float(np.mean(u2_rms)), 4)
            extra["lat_u2_rms_mean"] = round(float(np.mean(lat_u2_rms)), 4)
        return res, extra

    base_2k, extra_2k = _eval_suite(val_2k, collect_loads=True)
    noslow_2k, _ = _eval_suite(val_2k, disable_slow=True)
    nomoe_2k, _ = _eval_suite(val_2k, disable_moe_bias=True)

    base_16k, extra_16k = _eval_suite(val_16k, collect_loads=True)
    noslow_16k, _ = _eval_suite(val_16k, disable_slow=True)
    nomoe_16k, _ = _eval_suite(val_16k, disable_moe_bias=True)

    lp = model.params["limbic"]
    betas = (1.0 - torch.exp(lp["decay_log"].clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX))).cpu().numpy()
    betas2 = (1.0 - torch.exp(lp["decay_log2"].clamp(_LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX))).cpu().numpy()
    thetas = F.softplus(lp["lif_theta"]).cpu().numpy()
    raw_kap = float(lp["lif_kappa"].item())
    eff_kap = float((1.0 + 11.0 * torch.sigmoid(lp["lif_kappa"])).item())

    return {
        "val_2k_64win": {
            "normal": base_2k,
            "disable_limbic_slow": noslow_2k,
            "delta_no_limbic_slow": round(noslow_2k["mean_5dom"] - base_2k["mean_5dom"], 5),
            "disable_limbic_moe_bias": nomoe_2k,
            "delta_no_limbic_moe_bias": round(nomoe_2k["mean_5dom"] - base_2k["mean_5dom"], 5),
            "diagnostics": extra_2k,
        },
        "val_16k_8win": {
            "normal": base_16k,
            "disable_limbic_slow": noslow_16k,
            "delta_no_limbic_slow": round(noslow_16k["mean_5dom"] - base_16k["mean_5dom"], 5),
            "disable_limbic_moe_bias": nomoe_16k,
            "delta_no_limbic_moe_bias": round(nomoe_16k["mean_5dom"] - base_16k["mean_5dom"], 5),
            "diagnostics": extra_16k,
        },
        "learned_internals": {
            "loop_gain": [round(float(x), 4) for x in model.params["loop_gain"].cpu().tolist()],
            "bigram_gate": round(float(model.params["bigram_gate"].item()), 4),
            "wide_theme_gates": [round(float(model.params["wide"][f"l{i}"]["theme_gate"].item()), 4) for i in range(2)],
            "lif_kappa_raw": round(raw_kap, 4),
            "lif_kappa_effective": round(eff_kap, 4),
            "slow_scale": round(float(lp["slow_scale"].item()), 4),
            "lat_scale": round(float(lp["lat_scale"].item()), 4),
            "theta_mean": round(float(np.mean(thetas)), 4),
            "theta_std": round(float(np.std(thetas)), 4),
            "beta_min": round(float(np.min(betas)), 5),
            "beta_p10": round(float(np.percentile(betas, 10)), 5),
            "beta_median": round(float(np.median(betas)), 5),
            "beta_p90": round(float(np.percentile(betas, 90)), 5),
            "beta_max": round(float(np.max(betas)), 5),
            "beta2_median": round(float(np.median(betas2)), 5),
        },
    }


def probe_5_kappa_sensitivity(model: JaxExactWM50M, data_dir: Path) -> dict[str, Any]:
    """Check inference-time sensitivity around the pegged lif_kappa=12.0 ceiling."""
    val_2k = {dom: load_val_windows(data_dir / f"val_{dom}.bin", batch_size=4, seq_len=2048, n_batches=4) for dom in DOMAINS}
    phil_docs = load_long_docs(data_dir / "val_philosophy.bin", model.cfg.eot_id, need_len=2049, max_docs=16)
    ns = model.cfg.limbic_n_slow
    lp = model.params["limbic"]
    eff_trained = float((1.0 + 11.0 * torch.sigmoid(lp["lif_kappa"])).item())
    rows = []
    for label, kap in (
        ("3.5", 3.5),
        ("6.0", 6.0),
        ("trained", None),
        ("12.0", 12.0),
        ("24.0", 24.0),
        ("50.0", 50.0),
        ("200.0", 200.0),
    ):
        dom_ls = []
        frs = []
        for dom, batches in val_2k.items():
            ls = []
            for xb, yb in batches:
                hf, _, d = model.forward_hidden(torch.from_numpy(xb).to(model.device), kappa_override=kap)
                ls.append(float(model.per_token_ce(hf, torch.from_numpy(yb).to(model.device)).mean().item()))
                frs.append(d["limbic_fire_rate"])
            dom_ls.append(float(np.mean(ls)))
        # Quick 4x512 carry check on 16 Philosophy docs
        u_cur = torch.zeros((len(phil_docs), 2 * ns), device=model.device)
        u_zero = torch.zeros_like(u_cur)
        c_ls, r_ls = [], []
        for seg in range(4):
            s0 = seg * 512
            xs = torch.from_numpy(phil_docs[:, s0 : s0 + 512]).to(model.device)
            ys = torch.from_numpy(phil_docs[:, s0 + 1 : s0 + 513]).to(model.device)
            hc, u_next, _ = model.forward_hidden(xs, u_init=u_cur, kappa_override=kap)
            if seg >= 1:
                c_ls.append(float(model.per_token_ce(hc, ys).mean().item()))
                hr, _, _ = model.forward_hidden(xs, u_init=u_zero, kappa_override=kap)
                r_ls.append(float(model.per_token_ce(hr, ys).mean().item()))
            u_cur = u_next
        rows.append({
            "label": label,
            "kappa": round(eff_trained, 4) if kap is None else kap,
            "val_2k_mean_5dom": round(float(np.mean(dom_ls)), 5),
            "fire_rate": round(float(np.mean(frs)), 4),
            "phil_4x512_carry": round(float(np.mean(r_ls) - np.mean(c_ls)), 5),
        })
    return {"trained_kappa_effective": round(eff_trained, 4), "sweep": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path.home() / ".cache/wm50m-eval/final.pkl")
    ap.add_argument("--data-dir", type=Path, default=Path("data_32k_20b"))
    ap.add_argument("--out", type=Path, default=Path("paper/evidence/sources/wm50m_20b/probes_wm50m.json"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        # True IEEE-754 fp32 matmuls (disable TF32 rounding) for exact parity with JAX fp32 eval
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    print(f"Loading {args.ckpt} onto {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})...", flush=True)
    model = JaxExactWM50M(args.ckpt, device)
    print(f"Loaded step={model.step}, kv_mode={model.cfg.kv_mode}, rope_base={model.cfg.rope_base:g}", flush=True)

    t0 = time.time()
    print("\n[Gate 0] Verifying exact JAX-CPU vs PyTorch-CUDA parity + eval_t8192 cross-check...", flush=True)
    parity = verify_jax_parity(model, args.ckpt, args.data_dir)
    print(f"  PASS parity: {json.dumps(parity)}", flush=True)

    print("\n[Probe 1/5] 16K Long-Context Gain (33 held-out Philosophy & Books docs)...", flush=True)
    p1 = probe_1_long_context_16k(model, args.data_dir)
    print(f"  16K gain: {json.dumps(p1)}", flush=True)

    print("\n[Probe 2/5] Passkey Retrieval at 4K / 8K / 16K (24 trials/depth)...", flush=True)
    p2 = probe_2_passkey(model, args.data_dir, n_trials=24)
    print(f"  Passkey: {json.dumps(p2)}", flush=True)

    print("\n[Probe 3/5] KV-Wipe Carry, Swap Penalty & Wipe-Damage Recovery % (4x512 & 4x2048)...", flush=True)
    p3 = probe_3_kv_wipe_recovery(model, args.data_dir)
    print(f"  KV-wipe recovery: {json.dumps(p3, indent=2)}", flush=True)

    print("\n[Probe 4/5] Slow-Limbic & Limbic-MoE Ablations (2K & 16K), TVD & Internals...", flush=True)
    p4 = probe_4_ablations_and_internals(model, args.data_dir)
    print(f"  Ablations/Internals: {json.dumps(p4, indent=2)}", flush=True)

    print("\n[Probe 5/5] Inference-time lif_kappa sensitivity sweep...", flush=True)
    p5 = probe_5_kappa_sensitivity(model, args.data_dir)
    print(f"  Kappa sweep: {json.dumps(p5)}", flush=True)

    result = {
        "ckpt": str(args.ckpt),
        "step": model.step,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "weights": "final bf16-rounded, evaluated in float32 (exact JAX math)",
        "wall_sec": round(time.time() - t0, 1),
        "gate0_jax_parity": parity,
        "probe1_long_context_16k": p1,
        "probe2_passkey": p2,
        "probe3_kv_wipe_recovery": p3,
        "probe4_ablations_and_internals": p4,
        "probe5_kappa_sensitivity": p5,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out} in {result['wall_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
