"""Pure-JAX Organos-WM Architecture:
  Embedding (+ Bigram Reflex)
  -> 6-layer WhiteMatter Trunk (2 Local Prelude + 2 Global Mid + 2 Looped Core x R = 10 eff layers)
     with DualPathLeakyLimbic tapped after Local Prelude L1
  -> 2 Wide Cortex Layers (16-expert top-4 + shared Limbic-primed MoE via lax.ragged_dot, OUTSIDE cyclic loop!)
  -> Untied LM Head (logit softcap + chunked CE)

Supports all 4 shootout arms:
  - control:   standard same-depth KV, no Limbic
  - arm_a:     DualPathLeakyLimbic + Feedforward-Only WM KV (k=5, 0..l, 1x speed)
  - arm_b:     DualPathLeakyLimbic + Full Cyclic Gauss-Seidel WM KV (k=5, all 10 depths, g=8)
  - arm_c:     Full Cyclic Gauss-Seidel WM KV (no Limbic)
"""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from organos_wm.config import WMConfig
from organos_wm.limbic import init_limbic_params, limbic_forward, limbic_state_dim, rms_norm


# ---------------------------------------------------------------------------
# RoPE & helpers
# ---------------------------------------------------------------------------


def precompute_rope(max_pos: int, head_dim: int, base: float = 10000.0) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (base ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim)))
    pos = jnp.arange(max_pos, dtype=jnp.float32)
    angles = jnp.outer(pos, inv_freq)
    return jnp.cos(angles), jnp.sin(angles)


def apply_rotary_pos(x: jax.Array, cos: jax.Array, sin: jax.Array, pos_ids: jax.Array) -> jax.Array:
    """Apply interleaved reshape RoPE (`x: (B, H, T_q, D)`) at arbitrary integer positions `pos_ids: (T_q,)`."""
    d = x.shape[-1]
    c = cos[pos_ids].astype(x.dtype)[None, None, :, :]
    s = sin[pos_ids].astype(x.dtype)[None, None, :, :]
    xr = x.reshape(x.shape[:-1] + (d // 2, 2))
    x1, x2 = xr[..., 0], xr[..., 1]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return jnp.stack((out1, out2), axis=-1).reshape(x.shape)


def _qk_gain_bias(qk_gain_max: float) -> float:
    if qk_gain_max <= 0.0:
        return 0.0
    p0 = (1.0 - 0.5) / (qk_gain_max - 0.5)
    return math.log(p0 / (1.0 - p0))


def compute_segment_and_reset(tokens: jax.Array, eot_id: int) -> tuple[jax.Array, jax.Array]:
    """From `tokens: (B, T)`, return `(segment_ids, reset_mask)` with exact EOS document boundaries.

    If `tokens[b, t-1] == eot_id`, then position `t` starts a new document:
      - `reset_mask[b, t] = True` (resets Limbic carry & masks bigram hash)
      - `segment_ids[b, t]` increments by 1 (blocks cross-document attention)
    """
    b, t = tokens.shape
    is_new_doc = jnp.concatenate(
        [jnp.zeros((b, 1), dtype=jnp.bool_), tokens[:, :-1] == int(eot_id)],
        axis=1,
    )
    segment_ids = jnp.cumsum(is_new_doc.astype(jnp.int32), axis=1)
    return segment_ids, is_new_doc


def _tpu_splash_gqa_attention(
    q_scaled: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    local_window: int,
    compute_dtype: jnp.dtype,
) -> jax.Array:
    """O(T) HBM Pallas TPU SplashAttention with exact causal/local window + document SegmentIds."""
    from jax.experimental.pallas.ops.tpu import splash_attention as sa

    b, h_q, t, d = q_scaled.shape
    h_kv = k.shape[1]
    g = h_q // h_kv
    q_c = q_scaled.astype(compute_dtype)
    k_c = jnp.repeat(k.astype(compute_dtype), g, axis=1)
    v_c = jnp.repeat(v.astype(compute_dtype), g, axis=1)

    if local_window > 0:
        base_mask = sa.LocalMask(shape=(t, t), window_size=(int(local_window) - 1, 0), offset=0)
    else:
        base_mask = sa.CausalMask(shape=(t, t))
    multi_mask = sa.MultiHeadMask([base_mask] * h_q)
    bs = min(256, t)
    bkv_comp = min(128, bs)
    block_sizes = sa.BlockSizes(
        block_q=bs,
        block_kv=bs,
        block_kv_compute=bkv_comp,
        block_q_dkv=bs,
        block_kv_dkv=bs,
        block_kv_dkv_compute=bkv_comp,
        block_q_dq=bs,
        block_kv_dq=bs,
    )
    kernel = sa.make_splash_mha_single_device(multi_mask, block_sizes=block_sizes, is_mqa=False)

    def _one(q1, k1, v1, seg1):
        return kernel(q1, k1, v1, segment_ids=sa.SegmentIds(q=seg1, kv=seg1))

    out = jax.vmap(_one, in_axes=(0, 0, 0, 0))(q_c, k_c, v_c, segment_ids.astype(jnp.int32))
    return out.astype(v.dtype)


def _gqa_attention(
    q_scaled: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array | None,
    compute_dtype: jnp.dtype,
    *,
    segment_ids: jax.Array | None = None,
    local_window: int = 0,
) -> jax.Array:
    """Exact GQA attention supporting rectangular `(T_q, T_kv)` strided/causal masks.

    Uses Pallas TPU SplashAttention on TPU (`mask is None`, `T % 128 == 0`, O(T) HBM up to 16K+),
    native cuDNN FlashAttention-2 on CUDA GPUs, and exact einsum on CPU / T_q=1 AR.
    """
    b, h_q, t_q, d = q_scaled.shape
    t_kv = k.shape[2]
    if (
        mask is None
        and segment_ids is not None
        and jax.default_backend() == "tpu"
        and t_q == t_kv
        and t_q >= 128
        and (t_q % 128 == 0)
    ):
        return _tpu_splash_gqa_attention(q_scaled, k, v, segment_ids, local_window, compute_dtype)

    if mask is None:
        if segment_ids is None:
            raise ValueError("_gqa_attention requires either `mask` or `segment_ids`")
        mask = _standard_causal_mask(segment_ids, local_window=local_window)

    use_cudnn = (
        compute_dtype == jnp.bfloat16
        and jax.default_backend() == "gpu"
        and (t_q % 8 == 0)
        and (t_kv % 8 == 0)
        and (d % 8 == 0)
    )
    if use_cudnn:
        # jax.nn.dot_product_attention expects (B, T, H, D); q_scaled already includes gain / sqrt(D)
        qt = q_scaled.astype(jnp.bfloat16).transpose((0, 2, 1, 3))
        kt = k.astype(jnp.bfloat16).transpose((0, 2, 1, 3))
        vt = v.astype(jnp.bfloat16).transpose((0, 2, 1, 3))
        out = jax.nn.dot_product_attention(qt, kt, vt, mask=mask, scale=1.0, implementation="cudnn")
        return out.transpose((0, 2, 1, 3)).astype(v.dtype)

    h_kv = k.shape[1]
    g = h_q // h_kv
    q_g = q_scaled.reshape((b, h_kv, g, t_q, d)).astype(compute_dtype)
    k_c = k.astype(compute_dtype)
    v_c = v.astype(compute_dtype)
    scores = jnp.einsum("bhgqd,bhkd->bhgqk", q_g, k_c, preferred_element_type=jnp.float32)
    mask_g = mask[:, :, None, :, :]  # (B|1, 1, 1, T_q, T_kv)
    scores = jnp.where(mask_g, scores, jnp.asarray(-1e30, dtype=jnp.float32))
    probs = jax.nn.softmax(scores, axis=-1).astype(compute_dtype)
    out = jnp.einsum("bhgqk,bhkd->bhgqd", probs, v_c, preferred_element_type=jnp.float32)
    return out.reshape((b, h_q, t_q, d)).astype(v.dtype)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


def _init_linear(key: jax.Array, fan_in: int, fan_out: int, scale: float = 1.0) -> jax.Array:
    std = scale / math.sqrt(float(fan_in))
    return jax.random.normal(key, (fan_in, fan_out), dtype=jnp.float32) * std


def _init_trunk_block(
    key: jax.Array,
    cfg: WMConfig,
    *,
    has_own_kv: bool,
    has_theme: bool,
    resid_scale: float,
) -> dict[str, jax.Array]:
    ks = jax.random.split(key, 8)
    d = cfg.d_model
    kv_dim = cfg.n_kv_head * cfg.head_dim
    ff = cfg.trunk_ffn_dim

    blk: dict[str, jax.Array] = {
        "w_q": _init_linear(ks[0], d, d),
        "w_proj": _init_linear(ks[1], d, d, scale=resid_scale),
        "w_gate": _init_linear(ks[2], d, ff),
        "w_up": _init_linear(ks[3], d, ff),
        "w_down": _init_linear(ks[4], ff, d, scale=resid_scale),
        "qk_gain_logit": jnp.zeros((cfg.n_head,), dtype=jnp.float32),
    }
    if has_own_kv:
        blk["w_k"] = _init_linear(ks[5], d, kv_dim)
        blk["w_v"] = _init_linear(ks[6], d, kv_dim)
    if has_theme:
        blk["theme_proj"] = _init_linear(ks[7], cfg.limbic_theme_dim, d, scale=0.5)
        blk["theme_gate"] = jnp.zeros((1,), dtype=jnp.float32)
    return blk


def _init_wide_cortex_block(
    key: jax.Array,
    cfg: WMConfig,
    *,
    has_own_kv: bool,
    has_theme: bool,
    resid_scale: float,
) -> dict[str, jax.Array]:
    ks = jax.random.split(key, 12)
    d = cfg.d_model
    kv_dim = cfg.n_kv_head * cfg.head_dim

    blk: dict[str, jax.Array] = {
        "w_q": _init_linear(ks[0], d, d),
        "w_proj": _init_linear(ks[1], d, d, scale=resid_scale),
        "qk_gain_logit": jnp.zeros((cfg.n_head,), dtype=jnp.float32),
    }
    if cfg.wide_mode == "moe":
        e = cfg.wide_n_experts
        ed = cfg.wide_expert_dim
        sd = cfg.wide_shared_dim
        blk["moe_gate_w"] = _init_linear(ks[2], d, e, scale=0.5)
        blk["w_e_gate"] = jax.random.normal(ks[3], (e, d, ed), dtype=jnp.float32) * (1.0 / math.sqrt(d))
        blk["w_e_up"] = jax.random.normal(ks[4], (e, d, ed), dtype=jnp.float32) * (1.0 / math.sqrt(d))
        blk["w_e_down"] = jax.random.normal(ks[5], (e, ed, d), dtype=jnp.float32) * (resid_scale / math.sqrt(ed))
        blk["w_s_gate"] = _init_linear(ks[6], d, sd)
        blk["w_s_up"] = _init_linear(ks[7], d, sd)
        blk["w_s_down"] = _init_linear(ks[8], sd, d, scale=resid_scale)
    else:
        ff = cfg.wide_dense_dim if cfg.wide_mode == "dense_wide" else cfg.trunk_ffn_dim
        blk["w_s_gate"] = _init_linear(ks[6], d, ff)
        blk["w_s_up"] = _init_linear(ks[7], d, ff)
        blk["w_s_down"] = _init_linear(ks[8], ff, d, scale=resid_scale)

    if has_own_kv:
        blk["w_k"] = _init_linear(ks[9], d, kv_dim)
        blk["w_v"] = _init_linear(ks[10], d, kv_dim)
    if has_theme:
        if cfg.wide_mode == "moe":
            # Zero-init Limbic router bias so Limbic cleanly learns to prime cortical experts!
            blk["moe_limbic_gate_w"] = jnp.zeros((cfg.limbic_theme_dim, cfg.wide_n_experts), dtype=jnp.float32)
        blk["theme_proj"] = _init_linear(ks[11], cfg.limbic_theme_dim, d, scale=0.5)
        blk["theme_gate"] = jnp.zeros((1,), dtype=jnp.float32)
    return blk


def _init_wm_pool_cyclic(key: jax.Array, cfg: WMConfig) -> dict[str, jax.Array]:
    """Exact WhiteMatter all-to-all KVPool matching `Cy-47/White-Matter` (`kv_pool.py` + `routing.py`)."""
    k1, k2 = jax.random.split(key, 2)
    l_src = cfg.n_trunk_effective
    k_ch = cfg.wm_num_channels
    d = cfg.d_model
    kv_dim = cfg.n_kv_head * cfg.head_dim
    stride = cfg.wm_router_stride
    source_start = (l_src - 1) % stride
    n_router_src = len(range(source_start, l_src, stride))

    # Cyclic prior bias: logits[col % k, col] = 0.25 (matching WhiteMatter App. B)
    bias = jnp.zeros((k_ch, l_src), dtype=jnp.float32)
    for col in range(l_src):
        bias = bias.at[col % k_ch, col].set(cfg.wm_router_prior)

    return {
        "pre_mix_k": jnp.ones((l_src, d), dtype=jnp.float32),
        "pre_mix_v": jnp.ones((l_src, d), dtype=jnp.float32),
        "router_k_w": jnp.zeros((n_router_src * d, k_ch * l_src), dtype=jnp.float32),
        "router_k_b": bias.reshape((-1,)),
        "router_v_w": jnp.zeros((n_router_src * d, k_ch * l_src), dtype=jnp.float32),
        "router_v_b": bias.reshape((-1,)),
        "post_mix_k_gain": jnp.ones((k_ch, d), dtype=jnp.float32),
        "post_mix_v_gain": jnp.ones((k_ch, d), dtype=jnp.float32),
        "k_proj": jax.random.normal(k1, (k_ch, d, kv_dim), dtype=jnp.float32) * 0.02,
        "v_proj": jax.random.normal(k2, (k_ch, d, kv_dim), dtype=jnp.float32) * 0.02,
        "k_norm_weight": jnp.ones((k_ch, cfg.head_dim), dtype=jnp.float32),
    }


def _init_wm_pool_ff(key: jax.Array, cfg: WMConfig) -> dict[str, jax.Array]:
    """Feedforward-only WhiteMatter KVPool (k=5 channels produced at depths 0,2,4,6,8 from depths 0..2c)."""
    k1, k2 = jax.random.split(key, 2)
    l_src = cfg.n_trunk_effective
    k_ch = cfg.wm_num_channels
    d = cfg.d_model
    kv_dim = cfg.n_kv_head * cfg.head_dim

    # Each channel c mixes states 0..depth_c (causal depth mask applied in forward); router reads current h_{depth_c}
    bias = jnp.zeros((k_ch, l_src), dtype=jnp.float32)
    for c in range(k_ch):
        depth = min((c * l_src) // k_ch, l_src - 1)
        bias = bias.at[c, depth].set(cfg.wm_router_prior)

    return {
        "pre_mix_k": jnp.ones((l_src, d), dtype=jnp.float32),
        "pre_mix_v": jnp.ones((l_src, d), dtype=jnp.float32),
        "router_k_w": jnp.zeros((k_ch, d, l_src), dtype=jnp.float32),
        "router_k_b": bias,
        "router_v_w": jnp.zeros((k_ch, d, l_src), dtype=jnp.float32),
        "router_v_b": bias,
        "post_mix_k_gain": jnp.ones((k_ch, d), dtype=jnp.float32),
        "post_mix_v_gain": jnp.ones((k_ch, d), dtype=jnp.float32),
        "k_proj": jax.random.normal(k1, (k_ch, d, kv_dim), dtype=jnp.float32) * 0.02,
        "v_proj": jax.random.normal(k2, (k_ch, d, kv_dim), dtype=jnp.float32) * 0.02,
        "k_norm_weight": jnp.ones((k_ch, cfg.head_dim), dtype=jnp.float32),
    }


def init_model(key: jax.Array, cfg: WMConfig) -> tuple[dict[str, Any], dict[str, jax.Array]]:
    """Initialize `(params, aux_state)` where `aux_state` holds non-grad MoE load-balancing biases."""
    ks = jax.random.split(key, 20)
    d = cfg.d_model
    resid_scale = 1.0 / math.sqrt(2.0 * float(cfg.n_total_effective))
    own_kv_trunk = cfg.kv_mode == "standard"
    own_kv_wide = (cfg.kv_mode == "standard") or (not cfg.wide_use_wm_kv)

    params: dict[str, Any] = {
        "embed": jax.random.normal(ks[0], (cfg.vocab_size, d), dtype=jnp.float32) * 0.02,
        "head": jax.random.normal(ks[1], (d, cfg.vocab_size), dtype=jnp.float32) * (1.0 / math.sqrt(d)),
        "final_norm": jnp.ones((d,), dtype=jnp.float32),
        # Looped core controls (Inkling-style prelude anchor blend + per-pass gain + pass embedding)
        "loop_gain": jnp.full((cfg.n_loop_passes,), 0.5, dtype=jnp.float32),
        "loop_gate": _init_linear(ks[2], 2 * d, d, scale=0.25),
        "loop_gate_bias": jnp.full((d,), 1.0, dtype=jnp.float32),  # sigmoid(1.0) ~ 0.73 initial loop carry
        "pass_emb": jax.random.normal(ks[3], (cfg.n_loop_passes, d), dtype=jnp.float32) * 0.02,
    }

    if cfg.use_bigram_hash:
        params["bigram_table"] = jax.random.normal(ks[4], (cfg.bigram_buckets, cfg.bigram_dim), dtype=jnp.float32) * 0.02
        params["bigram_proj"] = _init_linear(ks[5], cfg.bigram_dim, d, scale=0.5)
        params["bigram_gate"] = jnp.zeros((1,), dtype=jnp.float32)

    if cfg.use_limbic:
        params["limbic"] = init_limbic_params(ks[6], cfg)

    if cfg.kv_mode == "cyclic_wm":
        params["wm_pool"] = _init_wm_pool_cyclic(ks[7], cfg)
        params["dummy_emb"] = jax.random.normal(ks[8], (d,), dtype=jnp.float32) * 0.02
    elif cfg.kv_mode == "ff_wm":
        params["wm_pool"] = _init_wm_pool_ff(ks[7], cfg)

    # Trunk blocks: preserve legacy ks[9..16] indices for <=2 layers per stage; fold_in extra keys beyond 2
    trunk_has_theme = cfg.use_limbic and (cfg.limbic_tap == "prelude")
    params["prelude"] = {
        f"l{i}": _init_trunk_block(
            ks[9 + i] if i < 2 else jax.random.fold_in(ks[17], i),
            cfg,
            has_own_kv=own_kv_trunk,
            has_theme=False,
            resid_scale=resid_scale,
        )
        for i in range(cfg.n_local_prelude)
    }
    params["mid"] = {
        f"l{i}": _init_trunk_block(
            ks[11 + i] if i < 2 else jax.random.fold_in(ks[18], i),
            cfg,
            has_own_kv=own_kv_trunk,
            has_theme=trunk_has_theme,
            resid_scale=resid_scale,
        )
        for i in range(cfg.n_global_mid)
    }
    params["loop"] = {
        f"l{i}": _init_trunk_block(
            ks[13 + i] if i < 2 else jax.random.fold_in(ks[19], i),
            cfg,
            has_own_kv=own_kv_trunk,
            has_theme=trunk_has_theme,
            resid_scale=resid_scale,
        )
        for i in range(cfg.n_loop_layers)
    }
    params["wide"] = {
        f"l{i}": _init_wide_cortex_block(
            ks[15 + i] if i < 2 else jax.random.fold_in(ks[19], 1000 + i),
            cfg,
            has_own_kv=own_kv_wide,
            has_theme=cfg.use_limbic,
            resid_scale=resid_scale,
        )
        for i in range(cfg.n_wide_cortex)
    }

    aux_state = {
        f"wide_moe_bias_l{i}": jnp.zeros((cfg.wide_n_experts,), dtype=jnp.float32)
        for i in range(cfg.n_wide_cortex)
    }
    return params, aux_state


def count_params(params: dict[str, Any]) -> dict[str, int]:
    by_top: dict[str, int] = {}
    total = 0
    for k, v in params.items():
        n = sum(int(x.size) for x in jax.tree_util.tree_leaves(v))
        by_top[k] = n
        total += n
    by_top["total"] = total
    by_top["non_embed"] = total - by_top.get("embed", 0) - by_top.get("head", 0)
    return by_top


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _embed_tokens(tokens: jax.Array, reset_mask: jax.Array, params: dict[str, Any], cfg: WMConfig, dtype: jnp.dtype) -> jax.Array:
    x = params["embed"][tokens].astype(dtype)
    if cfg.use_bigram_hash:
        prev = jnp.concatenate([jnp.zeros((tokens.shape[0], 1), dtype=tokens.dtype), tokens[:, :-1]], axis=1)
        h_idx = ((prev.astype(jnp.uint32) * jnp.uint32(2654435761)) ^ (tokens.astype(jnp.uint32) * jnp.uint32(2246822519))) & jnp.uint32(cfg.bigram_buckets - 1)
        b_emb = params["bigram_table"][h_idx].astype(dtype)
        # Zero out at pos 0 and doc boundaries so no cross-doc bigram leak!
        valid_bigram = (~reset_mask).at[:, 0].set(False)
        b_emb = b_emb * valid_bigram[:, :, None].astype(dtype)
        b_proj = jnp.matmul(b_emb, params["bigram_proj"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
        x = x + params["bigram_gate"].astype(dtype) * b_proj
    return x


def _trunk_block_forward(
    x: jax.Array,
    blk: dict[str, jax.Array],
    *,
    cos: jax.Array,
    sin: jax.Array,
    q_pos: jax.Array,
    mask: jax.Array | None,
    kv_override: tuple[jax.Array, jax.Array] | None,
    theme_ctx: jax.Array | None,
    cfg: WMConfig,
    dtype: jnp.dtype,
    segment_ids: jax.Array | None = None,
    local_window: int = 0,
) -> jax.Array:
    b, t_q, d = x.shape
    if theme_ctx is not None and "theme_proj" in blk:
        tp = jnp.matmul(theme_ctx.astype(dtype), blk["theme_proj"].astype(dtype), preferred_element_type=jnp.float32)
        x = x + (blk["theme_gate"].astype(jnp.float32) * tp).astype(dtype)

    xn = rms_norm(x, cfg.rms_norm_eps).astype(dtype)
    q = jnp.matmul(xn, blk["w_q"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    q = q.reshape((b, t_q, cfg.n_head, cfg.head_dim)).transpose((0, 2, 1, 3))
    q = apply_rotary_pos(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)

    inv_sqrt_d = 1.0 / math.sqrt(float(cfg.head_dim))
    if cfg.qk_gain_max > 0.0:
        bias = _qk_gain_bias(cfg.qk_gain_max)
        gain = 0.5 + (cfg.qk_gain_max - 0.5) * jax.nn.sigmoid(blk["qk_gain_logit"].astype(jnp.float32) + bias)
        q_scaled = (q.astype(jnp.float32) * (gain * inv_sqrt_d)[None, :, None, None]).astype(dtype)
    else:
        q_scaled = (q.astype(jnp.float32) * inv_sqrt_d).astype(dtype)

    if kv_override is not None:
        k, v = kv_override
    else:
        k = jnp.matmul(xn, blk["w_k"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
        v = jnp.matmul(xn, blk["w_v"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
        k = k.reshape((b, t_q, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))
        v = v.reshape((b, t_q, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))
        k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, q_pos)

    y = _gqa_attention(q_scaled, k, v, mask, dtype, segment_ids=segment_ids, local_window=local_window)
    y_cat = y.transpose((0, 2, 1, 3)).reshape((b, t_q, d))
    attn_out = jnp.matmul(y_cat, blk["w_proj"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    x = x + attn_out

    # SwiGLU FFN
    xm = rms_norm(x, cfg.rms_norm_eps).astype(dtype)
    g1 = jnp.matmul(xm, blk["w_gate"].astype(dtype), preferred_element_type=jnp.float32)
    u1 = jnp.matmul(xm, blk["w_up"].astype(dtype), preferred_element_type=jnp.float32)
    hid = (jax.nn.silu(g1) * u1).astype(dtype)
    ffn_out = jnp.matmul(hid, blk["w_down"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    return x + ffn_out


def _wide_cortex_block_forward(
    x: jax.Array,
    blk: dict[str, jax.Array],
    moe_bias: jax.Array,
    *,
    cos: jax.Array,
    sin: jax.Array,
    q_pos: jax.Array,
    mask: jax.Array | None,
    kv_override: tuple[jax.Array, jax.Array] | None,
    theme_ctx: jax.Array | None,
    cfg: WMConfig,
    dtype: jnp.dtype,
    disable_limbic_moe_bias: bool = False,
    segment_ids: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Wide Cortex block: Global attention + Wide FFN (MoE, Dense-Wide, or Uniform SwiGLU)."""
    b, t_q, d = x.shape
    if theme_ctx is not None and "theme_proj" in blk:
        tp = jnp.matmul(theme_ctx.astype(dtype), blk["theme_proj"].astype(dtype), preferred_element_type=jnp.float32)
        x = x + (blk["theme_gate"].astype(jnp.float32) * tp).astype(dtype)

    # Global Attention (reads WM KV pool if available -> 0 extra KV cache!)
    xn = rms_norm(x, cfg.rms_norm_eps).astype(dtype)
    q = jnp.matmul(xn, blk["w_q"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    q = q.reshape((b, t_q, cfg.n_head, cfg.head_dim)).transpose((0, 2, 1, 3))
    q = apply_rotary_pos(rms_norm(q, cfg.rms_norm_eps), cos, sin, q_pos)

    inv_sqrt_d = 1.0 / math.sqrt(float(cfg.head_dim))
    if cfg.qk_gain_max > 0.0:
        bias = _qk_gain_bias(cfg.qk_gain_max)
        gain = 0.5 + (cfg.qk_gain_max - 0.5) * jax.nn.sigmoid(blk["qk_gain_logit"].astype(jnp.float32) + bias)
        q_scaled = (q.astype(jnp.float32) * (gain * inv_sqrt_d)[None, :, None, None]).astype(dtype)
    else:
        q_scaled = (q.astype(jnp.float32) * inv_sqrt_d).astype(dtype)

    if kv_override is not None:
        k, v = kv_override
    else:
        k = jnp.matmul(xn, blk["w_k"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
        v = jnp.matmul(xn, blk["w_v"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
        k = k.reshape((b, t_q, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))
        v = v.reshape((b, t_q, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))
        k = apply_rotary_pos(rms_norm(k, cfg.rms_norm_eps), cos, sin, q_pos)

    y = _gqa_attention(q_scaled, k, v, mask, dtype, segment_ids=segment_ids, local_window=0)
    y_cat = y.transpose((0, 2, 1, 3)).reshape((b, t_q, d))
    x = x + jnp.matmul(y_cat, blk["w_proj"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)

    xm = rms_norm(x, cfg.rms_norm_eps).astype(dtype)
    n_tok = b * t_q
    xm_flat = xm.reshape((n_tok, d))

    # Non-MoE Wide Dense or Uniform SwiGLU branch
    if cfg.wide_mode != "moe":
        g_s = jnp.matmul(xm_flat, blk["w_s_gate"].astype(dtype), preferred_element_type=jnp.float32)
        u_s = jnp.matmul(xm_flat, blk["w_s_up"].astype(dtype), preferred_element_type=jnp.float32)
        h_s = (jax.nn.silu(g_s) * u_s).astype(dtype)
        ffn_out = jnp.matmul(h_s, blk["w_s_down"].astype(dtype), preferred_element_type=jnp.float32).reshape((b, t_q, d)).astype(dtype)
        dummy_loads = jnp.full((cfg.wide_n_experts,), 1.0 / float(cfg.wide_n_experts), dtype=jnp.float32)
        return x + ffn_out, dummy_loads

    # Wide Fine-Grained MoE FFN (16/32 experts + 1 shared SwiGLU)
    router_logits = jnp.matmul(xm_flat, blk["moe_gate_w"].astype(dtype), preferred_element_type=jnp.float32)
    if theme_ctx is not None and "moe_limbic_gate_w" in blk and not disable_limbic_moe_bias:
        # RMS-normalize theme_ctx and softly bound Limbic router bias so it primes experts without collapsing MoE!
        tc_flat = rms_norm(theme_ctx.reshape((n_tok, cfg.limbic_theme_dim)), cfg.rms_norm_eps).astype(dtype)
        lim_bias = jnp.matmul(tc_flat, blk["moe_limbic_gate_w"].astype(dtype), preferred_element_type=jnp.float32)
        router_logits = router_logits + 2.0 * jnp.tanh(lim_bias / 2.0)

    # DeepSeek-V3 aux-free load balancing: biased scores select experts, unbiased logits weight them
    sel_scores = router_logits + moe_bias[None, :]
    _, top_idx = lax.top_k(sel_scores, cfg.wide_top_k)  # (N, top_k)
    top_raw = jnp.take_along_axis(router_logits, top_idx, axis=-1)
    top_w = jax.nn.softmax(top_raw, axis=-1).astype(jnp.float32)  # (N, top_k)

    # Time-major (T, B, top_k) + stable argsort guarantees 100% strict causality:
    # tokens at t < t_cut ALWAYS get identical expert slots regardless of any token at t >= t_cut!
    e_cnt = cfg.wide_n_experts
    cap_c = max(16, int(math.ceil(1.75 * float(n_tok * cfg.wide_top_k) / float(e_cnt))))
    # Round cap_c up to multiple of 8 for Tensor Core alignment
    cap_c = ((cap_c + 7) // 8) * 8

    xm_tb = xm.transpose((1, 0, 2)).reshape((n_tok, d))
    top_idx_tb = top_idx.reshape((b, t_q, cfg.wide_top_k)).transpose((1, 0, 2)).reshape((n_tok, cfg.wide_top_k))
    top_w_tb = top_w.reshape((b, t_q, cfg.wide_top_k)).transpose((1, 0, 2)).reshape((n_tok, cfg.wide_top_k))

    flat_e = top_idx_tb.reshape((-1,))  # (T * B * top_k,)
    order = jnp.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    group_sizes = jnp.bincount(sorted_e, length=e_cnt).astype(jnp.int32)
    group_starts = jnp.cumsum(group_sizes) - group_sizes
    pos_in_exp = jnp.arange(n_tok * cfg.wide_top_k, dtype=jnp.int32) - group_starts[sorted_e]
    valid_slot = pos_in_exp < cap_c
    # Overflow routes to trash slot `cap_c` so slot `cap_c - 1` is never overwritten
    slot_idx = jnp.where(valid_slot, pos_in_exp, cap_c)

    tok_ids = order // cfg.wide_top_k
    x_sorted = xm_tb[tok_ids]
    w_sorted = top_w_tb.reshape((-1,))[order]

    x_buf = jnp.zeros((e_cnt, cap_c + 1, d), dtype=dtype).at[sorted_e, slot_idx].set(x_sorted)[:, :cap_c, :]
    g_exp = jnp.einsum("ecd,edh->ech", x_buf, blk["w_e_gate"].astype(dtype), preferred_element_type=jnp.float32)
    u_exp = jnp.einsum("ecd,edh->ech", x_buf, blk["w_e_up"].astype(dtype), preferred_element_type=jnp.float32)
    h_exp = (jax.nn.silu(g_exp) * u_exp).astype(dtype)
    y_exp = jnp.einsum("ech,ehd->ecd", h_exp, blk["w_e_down"].astype(dtype), preferred_element_type=jnp.float32)

    safe_slot = jnp.where(valid_slot, pos_in_exp, 0)
    y_gathered = y_exp[sorted_e, safe_slot]
    y_exp_weighted = y_gathered * jnp.where(valid_slot, w_sorted, 0.0)[:, None]

    routed_out_tb = jnp.zeros((n_tok, d), dtype=jnp.float32).at[tok_ids].add(y_exp_weighted)
    routed_out = routed_out_tb.reshape((t_q, b, d)).transpose((1, 0, 2)).reshape((n_tok, d))

    # Shared SwiGLU expert
    g_s = jnp.matmul(xm_flat, blk["w_s_gate"].astype(dtype), preferred_element_type=jnp.float32)
    u_s = jnp.matmul(xm_flat, blk["w_s_up"].astype(dtype), preferred_element_type=jnp.float32)
    h_s = (jax.nn.silu(g_s) * u_s).astype(dtype)
    shared_out = jnp.matmul(h_s, blk["w_s_down"].astype(dtype), preferred_element_type=jnp.float32)

    ffn_out = (routed_out + shared_out).reshape((b, t_q, d)).astype(dtype)
    expert_loads = group_sizes.astype(jnp.float32) / float(max(1, n_tok * cfg.wide_top_k))
    return x + ffn_out, expert_loads


def _loop_blend(
    h_anchor: jax.Array,
    h_loop: jax.Array,
    params: dict[str, Any],
    pass_idx: int,
    dtype: jnp.dtype,
) -> jax.Array:
    """Inkling-style prelude-anchored blend gate + per-pass loop_gain (clamps pass_idx for test-time R > R_train)."""
    cat = jnp.concatenate([h_anchor.astype(dtype), h_loop.astype(dtype)], axis=-1)
    g = jax.nn.sigmoid(
        jnp.matmul(cat, params["loop_gate"].astype(dtype), preferred_element_type=jnp.float32)
        + params["loop_gate_bias"].astype(jnp.float32)
    )
    p_clamped = min(pass_idx, params["loop_gain"].shape[0] - 1)
    gain = params["loop_gain"][p_clamped].astype(jnp.float32)
    out = h_anchor.astype(jnp.float32) + gain * g * (h_loop.astype(jnp.float32) - h_anchor.astype(jnp.float32))
    return out.astype(dtype)


# ---------------------------------------------------------------------------
# WhiteMatter KV Pool Projections
# ---------------------------------------------------------------------------


def wm_pool_project_cyclic(
    stacked: jax.Array,
    pool: dict[str, jax.Array],
    cos: jax.Array,
    sin: jax.Array,
    pos_ids: jax.Array,
    cfg: WMConfig,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Project `(B, T_s, L_src, D)` stacked trunk states into `(k, B, H_kv, T_s, head_dim)` K, V."""
    b, t_s, l_src, d = stacked.shape
    k_ch = cfg.wm_num_channels
    stride = cfg.wm_router_stride
    source_start = (l_src - 1) % stride

    normed = rms_norm(stacked, cfg.rms_norm_eps).astype(dtype)
    stacked_k = normed * pool["pre_mix_k"].astype(dtype)[None, None, :, :]
    stacked_v = normed * pool["pre_mix_v"].astype(dtype)[None, None, :, :]

    ctx_k = stacked_k[:, :, source_start::stride, :].reshape((b, t_s, -1))
    ctx_v = stacked_v[:, :, source_start::stride, :].reshape((b, t_s, -1))

    alpha_k = (
        jnp.matmul(ctx_k, pool["router_k_w"].astype(dtype), preferred_element_type=jnp.float32)
        + pool["router_k_b"].astype(jnp.float32)
    ).reshape((b, t_s, k_ch, l_src))
    alpha_v = (
        jnp.matmul(ctx_v, pool["router_v_w"].astype(dtype), preferred_element_type=jnp.float32)
        + pool["router_v_b"].astype(jnp.float32)
    ).reshape((b, t_s, k_ch, l_src))

    h_k = jnp.einsum("btld,btkl->btkd", stacked_k.astype(jnp.float32), alpha_k, preferred_element_type=jnp.float32)
    h_v = jnp.einsum("btld,btkl->btkd", stacked_v.astype(jnp.float32), alpha_v, preferred_element_type=jnp.float32)

    h_k = (rms_norm(h_k, cfg.wm_mix_norm_eps) * pool["post_mix_k_gain"].astype(jnp.float32)[None, None, :, :]).astype(dtype)
    h_v = (rms_norm(h_v, cfg.wm_mix_norm_eps) * pool["post_mix_v_gain"].astype(jnp.float32)[None, None, :, :]).astype(dtype)

    k_flat = jnp.einsum("btkd,kdf->btkf", h_k, pool["k_proj"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    v_flat = jnp.einsum("btkd,kdf->btkf", h_v, pool["v_proj"].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)

    # Reshape to (k, B, H_kv, T_s, head_dim)
    k_out = k_flat.reshape((b, t_s, k_ch, cfg.n_kv_head, cfg.head_dim)).transpose((2, 0, 3, 1, 4))
    v_out = v_flat.reshape((b, t_s, k_ch, cfg.n_kv_head, cfg.head_dim)).transpose((2, 0, 3, 1, 4))

    # Per-channel K RMSNorm + RoPE
    k_normed = rms_norm(k_out, cfg.rms_norm_eps) * pool["k_norm_weight"].astype(dtype)[:, None, None, None, :]
    k_rot = jax.vmap(lambda kc: apply_rotary_pos(kc, cos, sin, pos_ids), in_axes=0)(k_normed)
    return k_rot, v_out


def wm_pool_project_ff_channel(
    layer_inputs: list[jax.Array],
    ch: int,
    pool: dict[str, jax.Array],
    cos: jax.Array,
    sin: jax.Array,
    pos_ids: jax.Array,
    cfg: WMConfig,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Feedforward-only WM channel `ch`: dynamically mixes states `0 .. len(layer_inputs)-1` only!"""
    stacked = jnp.stack(layer_inputs, axis=2)  # (B, T, M, D) where M <= L_src
    b, t_s, m, d = stacked.shape

    normed = rms_norm(stacked, cfg.rms_norm_eps).astype(dtype)
    sk = normed * pool["pre_mix_k"][:m].astype(dtype)[None, None, :, :]
    sv = normed * pool["pre_mix_v"][:m].astype(dtype)[None, None, :, :]

    # Dynamic router reads the latest normalized state h_{m-1} and outputs signed weights over 0..m-1
    ctx_k = sk[:, :, -1, :]  # (B, T, D)
    ctx_v = sv[:, :, -1, :]
    alpha_k = (
        jnp.matmul(ctx_k, pool["router_k_w"][ch, :, :m].astype(dtype), preferred_element_type=jnp.float32)
        + pool["router_k_b"][ch, :m].astype(jnp.float32)
    )  # (B, T, M)
    alpha_v = (
        jnp.matmul(ctx_v, pool["router_v_w"][ch, :, :m].astype(dtype), preferred_element_type=jnp.float32)
        + pool["router_v_b"][ch, :m].astype(jnp.float32)
    )

    h_k = jnp.einsum("btmd,btm->btd", sk, alpha_k.astype(dtype), preferred_element_type=jnp.float32)
    h_v = jnp.einsum("btmd,btm->btd", sv, alpha_v.astype(dtype), preferred_element_type=jnp.float32)

    h_k = (rms_norm(h_k, cfg.wm_mix_norm_eps) * pool["post_mix_k_gain"][ch].astype(jnp.float32)[None, None, :]).astype(dtype)
    h_v = (rms_norm(h_v, cfg.wm_mix_norm_eps) * pool["post_mix_v_gain"][ch].astype(jnp.float32)[None, None, :]).astype(dtype)

    k_flat = jnp.matmul(h_k, pool["k_proj"][ch].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)
    v_flat = jnp.matmul(h_v, pool["v_proj"][ch].astype(dtype), preferred_element_type=jnp.float32).astype(dtype)

    k_out = k_flat.reshape((b, t_s, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))
    v_out = v_flat.reshape((b, t_s, cfg.n_kv_head, cfg.head_dim)).transpose((0, 2, 1, 3))

    k_normed = rms_norm(k_out, cfg.rms_norm_eps) * pool["k_norm_weight"][ch].astype(dtype)[None, None, None, :]
    k_rot = apply_rotary_pos(k_normed, cos, sin, pos_ids)
    return k_rot, v_out


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------


def _standard_causal_mask(segment_ids: jax.Array, local_window: int = 0) -> jax.Array:
    t = segment_ids.shape[1]
    rows = jnp.arange(t)[:, None]
    cols = jnp.arange(t)[None, :]
    allowed = cols <= rows
    if local_window > 0:
        allowed = allowed & ((rows - cols) < int(local_window))
    same_seg = segment_ids[:, :, None] == segment_ids[:, None, :]
    return (same_seg & allowed[None, :, :])[:, None, :, :]  # (B, 1, T, T)


def _strict_causal_cyclic_mask(
    q_idx: jax.Array,
    segment_ids: jax.Array,
    local_window: int = 0,
) -> jax.Array:
    """Strictly causal mask for query positions `q_idx: (T_q,)` reading compact KV slots `[boundary, 0..T-2]` (`T` slots).

    Drops unread final slot T (token T-1 is never < i for i <= T-1), matching Cy-47/White-Matter's
    `_compact_channel_major` AND keeping KV length exact power-of-2 `T` for cuDNN FlashAttention-2!
    """
    b, t = segment_ids.shape
    t_q = q_idx.shape[0]
    s_idx = jnp.arange(t - 1)[None, :]  # (1, T-1): tokens 0..T-2 occupy slots 1..T-1
    q_col = q_idx[:, None]  # (T_q, 1)
    allowed_real = s_idx < q_col  # strict s < i
    if local_window > 0:
        allowed_real = allowed_real & ((q_col - s_idx) <= int(local_window))
    q_seg = segment_ids[:, q_idx]  # (B, T_q)
    same_seg = q_seg[:, :, None] == segment_ids[:, None, : t - 1]  # (B, T_q, T-1)
    real_mask = same_seg & allowed_real[None, :, :]  # (B, T_q, T-1)
    boundary_mask = jnp.ones((b, t_q, 1), dtype=jnp.bool_)
    return jnp.concatenate([boundary_mask, real_mask], axis=-1)[:, None, :, :]  # (B, 1, T_q, T)


# ---------------------------------------------------------------------------
# Trunk forward runners
# ---------------------------------------------------------------------------


def _run_cyclic_group_prelude(
    x_group: jax.Array,
    q_idx: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    segment_ids: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    params: dict[str, Any],
    cfg: WMConfig,
    dtype: jnp.dtype,
) -> tuple[jax.Array, list[jax.Array]]:
    """Run Local Sliding-Window Prelude (L0, L1) for one cyclic group `q_idx`."""
    k_ch = cfg.wm_num_channels
    t_len = segment_ids.shape[1]
    q_pos = q_idx + 1
    mask_local = _strict_causal_cyclic_mask(q_idx, segment_ids, local_window=cfg.local_window)
    layer_inputs: list[jax.Array] = []
    h = x_group
    for i in range(cfg.n_local_prelude):
        layer_inputs.append(h)
        ch = i % k_ch
        h = _trunk_block_forward(
            h,
            params["prelude"][f"l{i}"],
            cos=cos,
            sin=sin,
            q_pos=q_pos,
            mask=mask_local,
            kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]),
            theme_ctx=None,
            cfg=cfg,
            dtype=dtype,
        )
    return h, layer_inputs


def _run_cyclic_group_post_prelude(
    h_pre: jax.Array,
    pre_inputs: list[jax.Array],
    q_idx: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    theme_group: jax.Array | None,
    segment_ids: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    params: dict[str, Any],
    cfg: WMConfig,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """Run Global Mid (L2, L3) + Looped Core (L4, L5 x R) for one cyclic group `q_idx`."""
    k_ch = cfg.wm_num_channels
    t_len = segment_ids.shape[1]
    q_pos = q_idx + 1
    mask_global = _strict_causal_cyclic_mask(q_idx, segment_ids, local_window=0)
    layer_inputs = list(pre_inputs)
    h = h_pre
    eff = cfg.n_local_prelude

    # 2. Global Mid Layers (L2, L3)
    for i in range(cfg.n_global_mid):
        layer_inputs.append(h)
        ch = eff % k_ch
        h = _trunk_block_forward(
            h,
            params["mid"][f"l{i}"],
            cos=cos,
            sin=sin,
            q_pos=q_pos,
            mask=mask_global,
            kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]),
            theme_ctx=theme_group,
            cfg=cfg,
            dtype=dtype,
        )
        eff += 1

    # 3. Looped Global Core (L4, L5 x R passes)
    h_anchor = h
    for p_idx in range(cfg.n_loop_passes):
        h_cur = h + params["pass_emb"][p_idx].astype(dtype)[None, None, :]
        for i in range(cfg.n_loop_layers):
            layer_inputs.append(h_cur)
            ch = eff % k_ch
            h_cur = _trunk_block_forward(
                h_cur,
                params["loop"][f"l{i}"],
                cos=cos,
                sin=sin,
                q_pos=q_pos,
                mask=mask_global,
                kv_override=(k_cache[ch, :, :, :t_len, :], v_cache[ch, :, :, :t_len, :]),
                theme_ctx=theme_group,
                cfg=cfg,
                dtype=dtype,
            )
            eff += 1
        h = _loop_blend(h_anchor, h_cur, params, p_idx, dtype)

    stacked = jnp.stack(layer_inputs, axis=2)  # (B, T_q, 10, D)
    return h, stacked


def forward_hidden(
    tokens: jax.Array,
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    *,
    u_init: jax.Array | None = None,
    disable_limbic_slow: bool = False,
    disable_limbic_moe_bias: bool = False,
    n_nograd_passes_override: int | None = None,
    n_grad_passes_override: int | None = None,
    cyclic_groups_override: int | None = None,
    n_loop_passes_override: int | None = None,
    return_prev_loop_hidden: bool = False,
    apply_train_kv_evict: bool = False,
    kv_evict_frac_override: float | jax.Array | None = None,
    kv_evict_row_mask: jax.Array | None = None,
    return_limbic_traces: bool = False,
    return_loop_hiddens: bool = False,
) -> tuple[jax.Array, jax.Array | None, dict[str, jax.Array]]:
    """Full forward pass returning `(final_hidden: (B,T,D), limbic_u_last, diagnostics)`."""
    dtype = jnp.bfloat16 if cfg.compute_dtype == "bfloat16" else jnp.float32
    b, t = tokens.shape
    segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)
    if kv_evict_row_mask is not None and t >= 4:
        evict_row = kv_evict_row_mask.astype(jnp.bool_)[:, None]
        after_mid = (jnp.arange(t, dtype=jnp.int32) >= (t // 2))[None, :]
        segment_ids = segment_ids + (evict_row & after_mid).astype(jnp.int32)
    elif kv_evict_frac_override is not None and t >= 4:
        # Traced dynamic eviction fraction (zero XLA recompilation during Stage-1 75%->100% anneal!)
        frac = jnp.asarray(kv_evict_frac_override, dtype=jnp.float32)
        n_evict = jnp.where(frac > 0.0, jnp.maximum(1, jnp.round(float(b) * frac).astype(jnp.int32)), 0)
        evict_row = (jnp.arange(b, dtype=jnp.int32) < n_evict)[:, None]
        after_mid = (jnp.arange(t, dtype=jnp.int32) >= (t // 2))[None, :]
        segment_ids = segment_ids + (evict_row & after_mid).astype(jnp.int32)
    elif apply_train_kv_evict and cfg.kv_evict_train_frac > 0.0 and t >= 4:
        # Insert synthetic mid-sequence KV-cache boundary on `kv_evict_train_frac` of sequences
        # WITHOUT resetting Limbic `reset_mask`, teaching Limbic to bridge KV evictions!
        n_evict = max(1, int(round(b * cfg.kv_evict_train_frac)))
        evict_row = (jnp.arange(b) < n_evict)[:, None]
        after_mid = (jnp.arange(t) >= (t // 2))[None, :]
        segment_ids = segment_ids + (evict_row & after_mid).astype(jnp.int32)
    cos, sin = precompute_rope(t + 2, cfg.head_dim, cfg.rope_base)

    x_emb = _embed_tokens(tokens, reset_mask, params, cfg, dtype)
    diags: dict[str, jax.Array] = {}
    limbic_u_last: jax.Array | None = None
    theme_ctx: jax.Array | None = None
    h_prev_loop: jax.Array | None = None
    n_loops = cfg.n_loop_passes if n_loop_passes_override is None else int(n_loop_passes_override)

    # ------------------------------------------------------------------
    # Mode 1 & 2: Single-pass ("standard" Control or "ff_wm" Arm A)
    # ------------------------------------------------------------------
    if cfg.kv_mode in ("standard", "ff_wm"):
        pos_all = jnp.arange(t, dtype=jnp.int32)
        use_tpu_splash = jax.default_backend() == "tpu" and t >= 128 and (t % 128 == 0)
        mask_local = None if use_tpu_splash else _standard_causal_mask(segment_ids, local_window=cfg.local_window)
        mask_global = None if use_tpu_splash else _standard_causal_mask(segment_ids, local_window=0)
        is_ff = cfg.kv_mode == "ff_wm"
        l_src_nom = cfg.n_trunk_effective
        k_ch = cfg.wm_num_channels

        layer_inputs: list[jax.Array] = []
        ff_kv: list[tuple[jax.Array, jax.Array]] = []
        h = x_emb
        eff = 0
        _remat = jax.checkpoint_policies.nothing_saveable

        def _maybe_build_ff_kv(eff_idx: int, cur_inputs: list[jax.Array]) -> tuple[jax.Array, jax.Array] | None:
            if not is_ff:
                return None
            ch = min((eff_idx * k_ch) // l_src_nom, k_ch - 1)
            if len(ff_kv) <= ch:
                # Truncate inputs to l_src_nom in case test-time n_loops > cfg.n_loop_passes;
                # checkpoint to avoid saving O(M*B*T*D) fp32 residuals across all 7 channels!
                in_tuple = tuple(cur_inputs[:l_src_nom])
                kv_pair = jax.checkpoint(
                    lambda xs, wp: wm_pool_project_ff_channel(
                        list(xs), ch, wp, cos, sin, pos_all, cfg, dtype
                    ),
                    policy=_remat,
                )(in_tuple, params["wm_pool"])
                ff_kv.append(kv_pair)
            return ff_kv[ch]

        # 1. Local Prelude (L0, L1)
        for i in range(cfg.n_local_prelude):
            layer_inputs.append(h)
            kv_ov = _maybe_build_ff_kv(eff, layer_inputs)
            h = jax.checkpoint(
                lambda hx, kv: _trunk_block_forward(
                    hx, params["prelude"][f"l{i}"],
                    cos=cos, sin=sin, q_pos=pos_all, mask=mask_local,
                    kv_override=kv, theme_ctx=None, cfg=cfg, dtype=dtype,
                    segment_ids=segment_ids, local_window=cfg.local_window,
                ),
                policy=_remat,
            )(h, kv_ov)
            eff += 1

        # Limbic tap after Local Prelude L1 (when limbic_tap == "prelude")
        if cfg.use_limbic and cfg.limbic_tap == "prelude":
            theme_ctx, limbic_u_last, l_aux = jax.checkpoint(
                lambda hx, lp: limbic_forward(
                    hx, lp, reset_mask=reset_mask, u_init=u_init,
                    disable_slow=disable_limbic_slow, return_traces=return_limbic_traces,
                    limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
                ),
                policy=_remat,
            )(h, params["limbic"])
            diags.update(l_aux)

        # 2. Global Mid (L2, L3)
        for i in range(cfg.n_global_mid):
            layer_inputs.append(h)
            kv_ov = _maybe_build_ff_kv(eff, layer_inputs)
            h = jax.checkpoint(
                lambda hx, kv, tc: _trunk_block_forward(
                    hx, params["mid"][f"l{i}"],
                    cos=cos, sin=sin, q_pos=pos_all, mask=mask_global,
                    kv_override=kv, theme_ctx=tc, cfg=cfg, dtype=dtype,
                    segment_ids=segment_ids, local_window=0,
                ),
                policy=_remat,
            )(h, kv_ov, theme_ctx)
            eff += 1

        # 3. Looped Core (L4, L5 x n_loops)
        h_anchor = h
        loop_states: list[jax.Array] = [h_anchor] if return_loop_hiddens else []
        for p_idx in range(n_loops):
            pe_idx = min(p_idx, params["pass_emb"].shape[0] - 1)
            h_cur = h + params["pass_emb"][pe_idx].astype(dtype)[None, None, :]
            for i in range(cfg.n_loop_layers):
                layer_inputs.append(h_cur)
                kv_ov = _maybe_build_ff_kv(eff, layer_inputs)
                h_cur = jax.checkpoint(
                    lambda hx, kv, tc: _trunk_block_forward(
                        hx, params["loop"][f"l{i}"],
                        cos=cos, sin=sin, q_pos=pos_all, mask=mask_global,
                        kv_override=kv, theme_ctx=tc, cfg=cfg, dtype=dtype,
                        segment_ids=segment_ids, local_window=0,
                    ),
                    policy=_remat,
                )(h_cur, kv_ov, theme_ctx)
                eff += 1
            h = _loop_blend(h_anchor, h_cur, params, p_idx, dtype)
            if return_loop_hiddens:
                loop_states.append(h)
            if return_prev_loop_hidden and n_loops >= 2 and p_idx == (n_loops - 2):
                h_prev_loop = h
        if return_loop_hiddens:
            diags["_loop_states"] = jnp.stack(loop_states, axis=0)

        # Deep-Tap Limbic right after Looped Core L5 (when limbic_tap == "post_loop")
        if cfg.use_limbic and cfg.limbic_tap == "post_loop":
            theme_ctx, limbic_u_last, l_aux = jax.checkpoint(
                lambda hx, lp: limbic_forward(
                    hx, lp, reset_mask=reset_mask, u_init=u_init,
                    disable_slow=disable_limbic_slow, return_traces=return_limbic_traces,
                    limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
                ),
                policy=_remat,
            )(h, params["limbic"])
            diags.update(l_aux)

        # 4. Wide Cortex (2 layers, 1x pass!)
        wide_mask = mask_global
        wide_q_pos = pos_all
        wide_segment_ids = segment_ids if use_tpu_splash else None
        if is_ff and cfg.wide_use_wm_kv:
            # Handle arbitrary n_wide_cortex and k_ch safely
            wide_kv_list = [
                ff_kv[min(len(ff_kv) - 1, max(0, len(ff_kv) - cfg.n_wide_cortex + i))]
                for i in range(cfg.n_wide_cortex)
            ]
        else:
            wide_kv_list = [None] * cfg.n_wide_cortex

    # ------------------------------------------------------------------
    # Mode 3: Full Cyclic Gauss-Seidel WhiteMatter ("cyclic_wm" Arm B & C)
    # ------------------------------------------------------------------
    else:
        n_nograd = cfg.wm_nograd_passes if n_nograd_passes_override is None else int(n_nograd_passes_override)
        n_grad = cfg.wm_grad_passes if n_grad_passes_override is None else int(n_grad_passes_override)
        g = cfg.wm_cyclic_groups if cyclic_groups_override is None else int(cyclic_groups_override)
        l_src = cfg.n_trunk_effective

        # Initialize KV cache (k, B, H_kv, T+1, head_dim) from [dummy_emb, x_emb] repeated across all depths
        dummy_tok = jnp.broadcast_to(params["dummy_emb"].astype(dtype)[None, None, :], (b, 1, cfg.d_model))
        init_seq = jnp.concatenate([dummy_tok, x_emb], axis=1)  # (B, T+1, D)
        init_stacked = jnp.broadcast_to(init_seq[:, :, None, :], (b, t + 1, l_src, cfg.d_model))
        pos_full = jnp.arange(t + 1, dtype=jnp.int32)
        k_cache, v_cache = wm_pool_project_cyclic(init_stacked, params["wm_pool"], cos, sin, pos_full, cfg, dtype)

        # Track contextualized L1 prelude outputs across groups
        h_pre_full = x_emb
        theme_ctx = None
        use_group_limbic = cfg.use_limbic and (cfg.limbic_tap == "prelude") and (cfg.wm_limbic_refresh == "group")
        use_pass_limbic = cfg.use_limbic and (cfg.limbic_tap == "prelude") and (cfg.wm_limbic_refresh == "pass")
        if use_pass_limbic:
            theme_ctx, limbic_u_last, _ = limbic_forward(
                x_emb, params["limbic"], reset_mask=reset_mask, u_init=u_init,
                disable_slow=disable_limbic_slow, limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
            )

        q_groups_arr = jnp.stack([jnp.arange(q, t, g, dtype=jnp.int32) for q in range(g)], axis=0)  # (g, T/g)
        total_passes = n_nograd + n_grad
        h = x_emb
        _remat = jax.checkpoint_policies.nothing_saveable

        for p_idx in range(total_passes):
            is_nograd = p_idx < n_nograd
            if is_nograd:
                k_cache = lax.stop_gradient(k_cache)
                v_cache = lax.stop_gradient(v_cache)
                h_pre_full = lax.stop_gradient(h_pre_full)
                if theme_ctx is not None:
                    theme_ctx = lax.stop_gradient(theme_ctx)
            elif p_idx == n_nograd:
                # Refresh boundary slot 0 with live gradients at the start of gradient-carrying passes
                dummy_stacked = jnp.broadcast_to(dummy_tok[:, :, None, :], (b, 1, l_src, cfg.d_model))
                k0, v0 = wm_pool_project_cyclic(
                    dummy_stacked, params["wm_pool"], cos, sin, jnp.array([0], dtype=jnp.int32), cfg, dtype
                )
                k_cache = k_cache.at[:, :, :, 0:1, :].set(k0)
                v_cache = v_cache.at[:, :, :, 0:1, :].set(v0)

            h_out_init = jnp.zeros_like(x_emb)
            tc_pass = theme_ctx

            def _scan_one_group(carry, q_idx):
                kc, vc, h_pre_buf, h_out_buf = carry
                x_g = x_emb[:, q_idx, :]
                hpg, pre_in = _run_cyclic_group_prelude(
                    x_g, q_idx, kc, vc, segment_ids, cos, sin, params, cfg, dtype
                )
                h_pre_next = h_pre_buf.at[:, q_idx, :].set(hpg)
                if use_group_limbic:
                    tc_full, _, _ = limbic_forward(
                        h_pre_next, params["limbic"], reset_mask=reset_mask, u_init=u_init,
                        disable_slow=disable_limbic_slow, limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
                    )
                    tc_g = tc_full[:, q_idx, :]
                elif use_pass_limbic and tc_pass is not None:
                    tc_g = tc_pass[:, q_idx, :]
                else:
                    tc_g = None
                hg, stg = _run_cyclic_group_post_prelude(
                    hpg, pre_in, q_idx, kc, vc, tc_g, segment_ids, cos, sin, params, cfg, dtype
                )
                kn, vn = wm_pool_project_cyclic(stg, params["wm_pool"], cos, sin, q_idx + 1, cfg, dtype)
                kc_next = kc.at[:, :, :, q_idx + 1, :].set(kn)
                vc_next = vc.at[:, :, :, q_idx + 1, :].set(vn)
                h_out_next = h_out_buf.at[:, q_idx, :].set(hg)
                return (kc_next, vc_next, h_pre_next, h_out_next), None

            scan_body = _scan_one_group if is_nograd else jax.checkpoint(_scan_one_group, policy=_remat)
            (k_cache, v_cache, h_pre_full, h), _ = lax.scan(
                scan_body,
                (k_cache, v_cache, h_pre_full, h_out_init),
                q_groups_arr,
            )
            if is_nograd:
                k_cache = lax.stop_gradient(k_cache)
                v_cache = lax.stop_gradient(v_cache)
                h_pre_full = lax.stop_gradient(h_pre_full)
                h = lax.stop_gradient(h)
            if use_pass_limbic:
                theme_ctx, limbic_u_last, _ = limbic_forward(
                    h_pre_full, params["limbic"], reset_mask=reset_mask, u_init=u_init,
                    disable_slow=disable_limbic_slow, limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
                )

        # Final converged Limbic theme_ctx & diagnostics (feeds Wide Cortex 1x!)
        if cfg.use_limbic:
            lim_src = h if cfg.limbic_tap == "post_loop" else h_pre_full
            theme_ctx, limbic_u_last, l_aux_final = limbic_forward(
                lim_src, params["limbic"], reset_mask=reset_mask, u_init=u_init,
                disable_slow=disable_limbic_slow, return_traces=return_limbic_traces,
                limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
            )
            diags.update(l_aux_final)

        # Wide Cortex sits OUTSIDE the cyclic loop -> runs 1x ONLY on converged compact KV cache (len T)!
        wide_q_pos = jnp.arange(1, t + 1, dtype=jnp.int32)
        wide_mask = _strict_causal_cyclic_mask(jnp.arange(t, dtype=jnp.int32), segment_ids, local_window=0)
        wide_segment_ids = None
        wide_kv_list = (
            [(k_cache[cfg.wm_num_channels - 2, :, :, :t, :], v_cache[cfg.wm_num_channels - 2, :, :, :t, :]),
             (k_cache[cfg.wm_num_channels - 1, :, :, :t, :], v_cache[cfg.wm_num_channels - 1, :, :, :t, :])]
            if cfg.wide_use_wm_kv
            else [None, None]
        )

    # ------------------------------------------------------------------
    # Stage 2: Wide Cortex (2 layers, 1x pass on ALL 4 arms!)
    # ------------------------------------------------------------------
    def _run_wide(h_in: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
        hw = h_in
        w_diags: dict[str, jax.Array] = {}
        for i in range(cfg.n_wide_cortex):
            kv_ov = wide_kv_list[i]
            moe_bias = aux_state[f"wide_moe_bias_l{i}"]
            hw, loads = jax.checkpoint(
                lambda hx, mb, kv, tc: _wide_cortex_block_forward(
                    hx, params["wide"][f"l{i}"], mb,
                    cos=cos, sin=sin, q_pos=wide_q_pos, mask=wide_mask,
                    kv_override=kv, theme_ctx=tc, cfg=cfg, dtype=dtype,
                    disable_limbic_moe_bias=disable_limbic_moe_bias,
                    segment_ids=wide_segment_ids,
                ),
                policy=jax.checkpoint_policies.nothing_saveable,
            )(hw, moe_bias, kv_ov, theme_ctx)
            w_diags[f"wide_loads_l{i}"] = loads
        return rms_norm(hw, cfg.rms_norm_eps) * params["final_norm"].astype(hw.dtype), w_diags

    h_final, w_diags = _run_wide(h)
    diags.update(w_diags)
    if return_prev_loop_hidden and h_prev_loop is not None:
        h_prev_final, _ = _run_wide(h_prev_loop)
        diags["_h_prev_final"] = h_prev_final
    return h_final, limbic_u_last, diags


# ---------------------------------------------------------------------------
# Exact Autoregressive Reference (for cyclic_wm parity check!)
# ---------------------------------------------------------------------------


def forward_hidden_autoregressive_exact(
    tokens: jax.Array,
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    *,
    u_init: jax.Array | None = None,
) -> jax.Array:
    """Exact token-by-token autoregressive execution for `cyclic_wm` (reference for parity tests)."""
    assert cfg.kv_mode == "cyclic_wm"
    dtype = jnp.bfloat16 if cfg.compute_dtype == "bfloat16" else jnp.float32
    b, t = tokens.shape
    segment_ids, reset_mask = compute_segment_and_reset(tokens, cfg.eot_id)
    cos, sin = precompute_rope(t + 2, cfg.head_dim, cfg.rope_base)
    x_emb = _embed_tokens(tokens, reset_mask, params, cfg, dtype)
    l_src = cfg.n_trunk_effective
    k_ch = cfg.wm_num_channels

    # Slot 0 = boundary token; real slots 1..T filled sequentially 0..T-1
    dummy_tok = jnp.broadcast_to(params["dummy_emb"].astype(dtype)[None, None, :], (b, 1, cfg.d_model))
    dummy_stacked = jnp.broadcast_to(dummy_tok[:, :, None, :], (b, 1, l_src, cfg.d_model))
    k0, v0 = wm_pool_project_cyclic(dummy_stacked, params["wm_pool"], cos, sin, jnp.array([0], dtype=jnp.int32), cfg, dtype)

    k_cache = jnp.zeros((k_ch, b, cfg.n_kv_head, t + 1, cfg.head_dim), dtype=dtype).at[:, :, :, 0:1, :].set(k0)
    v_cache = jnp.zeros((k_ch, b, cfg.n_kv_head, t + 1, cfg.head_dim), dtype=dtype).at[:, :, :, 0:1, :].set(v0)

    h_out_list = []
    theme_list = []
    u_cur = (
        jnp.zeros((b, limbic_state_dim(cfg)), dtype=jnp.float32)
        if u_init is None
        else u_init.astype(jnp.float32)
    )

    for i in range(t):
        q_idx = jnp.array([i], dtype=jnp.int32)
        q_pos = q_idx + 1
        mask_local = _strict_causal_cyclic_mask(q_idx, segment_ids, local_window=cfg.local_window)
        mask_global = _strict_causal_cyclic_mask(q_idx, segment_ids, local_window=0)
        h_tok = x_emb[:, i : i + 1, :]
        layer_inputs: list[jax.Array] = []
        eff = 0

        for j in range(cfg.n_local_prelude):
            layer_inputs.append(h_tok)
            ch = eff % k_ch
            h_tok = _trunk_block_forward(
                h_tok, params["prelude"][f"l{j}"],
                cos=cos, sin=sin, q_pos=q_pos, mask=mask_local,
                kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]), theme_ctx=None, cfg=cfg, dtype=dtype,
            )
            eff += 1

        tc_tok = None
        if cfg.use_limbic and cfg.limbic_tap == "prelude":
            tc_tok, u_cur, _ = limbic_forward(
                h_tok, params["limbic"], reset_mask=reset_mask[:, i : i + 1], u_init=u_cur,
                limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
            )
            theme_list.append(tc_tok)

        for j in range(cfg.n_global_mid):
            layer_inputs.append(h_tok)
            ch = eff % k_ch
            h_tok = _trunk_block_forward(
                h_tok, params["mid"][f"l{j}"],
                cos=cos, sin=sin, q_pos=q_pos, mask=mask_global,
                kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]), theme_ctx=tc_tok, cfg=cfg, dtype=dtype,
            )
            eff += 1

        h_anchor = h_tok
        for p_idx in range(cfg.n_loop_passes):
            h_cur = h_tok + params["pass_emb"][p_idx].astype(dtype)[None, None, :]
            for j in range(cfg.n_loop_layers):
                layer_inputs.append(h_cur)
                ch = eff % k_ch
                h_cur = _trunk_block_forward(
                    h_cur, params["loop"][f"l{j}"],
                    cos=cos, sin=sin, q_pos=q_pos, mask=mask_global,
                    kv_override=(k_cache[ch, :, :, :t, :], v_cache[ch, :, :, :t, :]), theme_ctx=tc_tok, cfg=cfg, dtype=dtype,
                )
                eff += 1
            h_tok = _loop_blend(h_anchor, h_cur, params, p_idx, dtype)

        if cfg.use_limbic and cfg.limbic_tap == "post_loop":
            tc_tok, u_cur, _ = limbic_forward(
                h_tok, params["limbic"], reset_mask=reset_mask[:, i : i + 1], u_init=u_cur,
                limbic_kappa_bound=cfg.limbic_kappa_bound, compute_dtype=dtype,
            )
            theme_list.append(tc_tok)

        stacked_i = jnp.stack(layer_inputs, axis=2)
        ki, vi = wm_pool_project_cyclic(stacked_i, params["wm_pool"], cos, sin, q_pos, cfg, dtype)
        k_cache = k_cache.at[:, :, :, i + 1 : i + 2, :].set(ki)
        v_cache = v_cache.at[:, :, :, i + 1 : i + 2, :].set(vi)
        h_out_list.append(h_tok)

    h = jnp.concatenate(h_out_list, axis=1)
    theme_ctx = jnp.concatenate(theme_list, axis=1) if cfg.use_limbic else None

    wide_q_pos = jnp.arange(1, t + 1, dtype=jnp.int32)
    wide_mask = _strict_causal_cyclic_mask(jnp.arange(t, dtype=jnp.int32), segment_ids, local_window=0)
    wide_kv_list = (
        [(k_cache[k_ch - 2, :, :, :t, :], v_cache[k_ch - 2, :, :, :t, :]),
         (k_cache[k_ch - 1, :, :, :t, :], v_cache[k_ch - 1, :, :, :t, :])]
        if cfg.wide_use_wm_kv
        else [None, None]
    )
    for i in range(cfg.n_wide_cortex):
        h, _ = _wide_cortex_block_forward(
            h, params["wide"][f"l{i}"], aux_state[f"wide_moe_bias_l{i}"],
            cos=cos, sin=sin, q_pos=wide_q_pos, mask=wide_mask,
            kv_override=wide_kv_list[i], theme_ctx=theme_ctx, cfg=cfg, dtype=dtype,
        )

    return rms_norm(h, cfg.rms_norm_eps) * params["final_norm"].astype(h.dtype)


# ---------------------------------------------------------------------------
# Chunked Softcapped Cross-Entropy Loss
# ---------------------------------------------------------------------------


def chunked_cross_entropy(
    h_final: jax.Array,
    targets: jax.Array,
    head_w: jax.Array,
    cfg: WMConfig,
) -> tuple[jax.Array, jax.Array]:
    """Memory-lean chunked cross-entropy with logit softcap (avoids materializing B*T*V logits!).

    Returns `(mean_loss_fp32, sat_share_gt15)`.
    """
    dtype = jnp.bfloat16 if cfg.compute_dtype == "bfloat16" else jnp.float32
    b, t, d = h_final.shape
    n = b * t
    hf = h_final.reshape((n, d)).astype(dtype)
    yf = targets.reshape((n,))
    w = head_w.astype(dtype)
    cap = float(cfg.logit_softcap)
    chunk = min(int(cfg.ce_chunk_tokens), n)
    n_chunks = (n + chunk - 1) // chunk
    pad = n_chunks * chunk - n
    if pad > 0:
        hf = jnp.concatenate([hf, jnp.zeros((pad, d), dtype=dtype)], axis=0)
        yf = jnp.concatenate([yf, jnp.full((pad,), -100, dtype=yf.dtype)], axis=0)

    hf_c = hf.reshape((n_chunks, chunk, d))
    yf_c = yf.reshape((n_chunks, chunk))

    def _chunk_loss(carry, pair):
        h_ch, y_ch = pair
        raw = jnp.matmul(h_ch, w, preferred_element_type=jnp.float32)
        valid = y_ch >= 0
        y_safe = jnp.where(valid, y_ch, 0)
        sat = jnp.sum(jnp.where(valid[:, None], jnp.abs(raw) > 15.0, False))
        logits = cap * jnp.tanh(raw / cap) if cap > 0.0 else raw
        log_z = jax.nn.logsumexp(logits, axis=-1)
        tgt_logit = jnp.take_along_axis(logits, y_safe[:, None], axis=-1).squeeze(-1)
        nll = jnp.where(valid, log_z - tgt_logit, 0.0)
        loss_sum, sat_sum, valid_sum = carry
        return (loss_sum + jnp.sum(nll), sat_sum + sat.astype(jnp.float32), valid_sum + jnp.sum(valid).astype(jnp.float32)), None

    (loss_sum, sat_sum, valid_sum), _ = lax.scan(
        jax.checkpoint(_chunk_loss, policy=jax.checkpoint_policies.nothing_saveable),
        (jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32)),
        (hf_c, yf_c),
    )
    mean_loss = loss_sum / jnp.maximum(valid_sum, 1.0)
    sat_share = sat_sum / jnp.maximum(valid_sum * float(cfg.vocab_size), 1.0)
    return mean_loss, sat_share


def compute_loss_and_diags(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    x: jax.Array,
    y: jax.Array,
    cfg: WMConfig,
    *,
    u_init: jax.Array | None = None,
    disable_limbic_slow: bool = False,
    disable_limbic_moe_bias: bool = False,
    n_nograd_passes_override: int | None = None,
    n_grad_passes_override: int | None = None,
    n_loop_passes_override: int | None = None,
    include_aux_loop_loss: bool = False,
    apply_train_kv_evict: bool = False,
    kv_evict_frac_override: float | jax.Array | None = None,
    kv_evict_row_mask: jax.Array | None = None,
) -> tuple[jax.Array, tuple[jax.Array | None, dict[str, jax.Array]]]:
    want_prev = include_aux_loop_loss and (cfg.aux_loop_loss_weight > 0.0) and (cfg.kv_mode != "cyclic_wm")
    h_final, u_last, diags = forward_hidden(
        x, params, aux_state, cfg,
        u_init=u_init,
        disable_limbic_slow=disable_limbic_slow,
        disable_limbic_moe_bias=disable_limbic_moe_bias,
        n_nograd_passes_override=n_nograd_passes_override,
        n_grad_passes_override=n_grad_passes_override,
        n_loop_passes_override=n_loop_passes_override,
        return_prev_loop_hidden=want_prev,
        apply_train_kv_evict=apply_train_kv_evict,
        kv_evict_frac_override=kv_evict_frac_override,
        kv_evict_row_mask=kv_evict_row_mask,
    )
    loss, sat_share = chunked_cross_entropy(h_final, y, params["head"], cfg)
    diags["logit_sat_gt15"] = sat_share
    diags["main_loss"] = loss
    if want_prev and "_h_prev_final" in diags:
        h_prev = diags.pop("_h_prev_final")
        prev_loss, _ = chunked_cross_entropy(h_prev, y, params["head"], cfg)
        diags["prev_loop_loss"] = prev_loss
        loss = loss + float(cfg.aux_loop_loss_weight) * prev_loss
    return loss, (u_last, diags)


def update_moe_biases(
    aux_state: dict[str, jax.Array],
    diags: dict[str, jax.Array],
    cfg: WMConfig,
    bias_lr_scale: float | jax.Array = 1.0,
    step_ok: bool | jax.Array = True,
) -> dict[str, jax.Array]:
    """DeepSeek-V3 aux-free load-balancing bias update (NaN-safe, zero loss distortion, supports freeze!)."""
    target = 1.0 / float(cfg.wide_n_experts)
    gamma = jnp.asarray(cfg.moe_bias_lr, dtype=jnp.float32) * jnp.asarray(bias_lr_scale, dtype=jnp.float32)
    ok = jnp.asarray(step_ok, dtype=jnp.bool_) & (gamma > 0.0)
    new_aux = dict(aux_state)
    for i in range(cfg.n_wide_cortex):
        k_load = f"wide_loads_l{i}"
        k_bias = f"wide_moe_bias_l{i}"
        if k_load in diags:
            loads = diags[k_load].astype(jnp.float32)
            loads_ok = ok & jnp.all(jnp.isfinite(loads))
            safe_loads = jnp.where(jnp.isfinite(loads), loads, target)
            delta = jnp.sign(target - safe_loads)
            updated = jnp.clip(aux_state[k_bias] + gamma * delta, -4.0, 4.0)
            new_aux[k_bias] = jnp.where(loads_ok, updated, aux_state[k_bias])
    return new_aux
