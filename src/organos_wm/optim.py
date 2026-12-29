"""Pure-JAX Optimizer Suite for Organos-WM (Muon + BatchedMuon3D + AdamW + Linear-to-Zero).

Honors every hard-won rule across Optimiser Nate, connectome-lm Stage 2N (HEADLOW), and Organos Steps 7B-9:
- Muon (5-step quintic NS in bf16, fp32 momentum 0.95, wd=0.035) on ALL 2D/3D hidden matrices,
  INCLUDING WhiteMatter k_proj/v_proj and Wide Cortex MoE expert banks (BatchedMuon3D with dormant skip)!
- AdamW (betas=(0.9, 0.95), wd=0.0, adam_mult=0.5) on embed, head (HEADLOW!), bigram table, norms,
  qk_gain, loop_gain, pass_emb, Limbic decay/gates, and WhiteMatter routers.
- Straight-to-zero linear LR decay (min_lr_ratio=0.0).
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from organos_wm.config import WMConfig, WMTrainConfig

_MUON_NS_COEFFS = (3.4445, -4.7750, 2.0315)


class WMOptimizerState(NamedTuple):
    step: jax.Array
    muon_buf: dict[str, Any]
    adam_m: dict[str, Any]
    adam_v: dict[str, Any]


def lr_schedule_linear(
    step: int | jax.Array,
    total_steps: int,
    warmup_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.0,
) -> jax.Array:
    """Linear warmup followed by straight-to-zero linear decay (Step 7B winner)."""
    s = jnp.asarray(step, dtype=jnp.float32)
    w = float(max(1, warmup_steps))
    tot = float(max(warmup_steps + 1, total_steps))
    min_lr = float(peak_lr) * float(min_lr_ratio)
    warm = float(peak_lr) * ((s + 1.0) / w)
    prog = jnp.clip((s - w) / max(1.0, tot - w), 0.0, 1.0)
    dec = float(peak_lr) + (min_lr - float(peak_lr)) * prog
    return jnp.where(s < w, warm, dec)


def lr_schedule_wsd(
    step: int | jax.Array,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.0,
) -> jax.Array:
    """Warmup-Stable-Decay (WSD) schedule: linear warmup, constant peak, linear decay over final `decay_steps`."""
    s = jnp.asarray(step, dtype=jnp.float32)
    w = max(0, int(warmup_steps))
    tot = max(w + 1, int(total_steps))
    dec = max(1, min(int(decay_steps), tot - w))
    decay_start = float(tot - dec)
    peak = float(peak_lr)
    min_lr = peak * float(min_lr_ratio)
    warm = peak * ((s + 1.0) / float(max(1, w)))
    prog = jnp.clip((s - decay_start) / float(dec), 0.0, 1.0)
    dec_lr = peak + (min_lr - peak) * prog
    if w > 0:
        return jnp.where(s < float(w), warm, jnp.where(s < decay_start, peak, dec_lr))
    return jnp.where(s < decay_start, peak, dec_lr)


def newton_schulz_2d(
    g: jax.Array,
    *,
    ns_steps: int = 5,
    ns_dtype: jnp.dtype = jnp.bfloat16,
    eps: float = 1e-7,
) -> jax.Array:
    a, b, c = _MUON_NS_COEFFS
    x = g.astype(ns_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = jnp.maximum(
        jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)))).astype(ns_dtype),
        jnp.asarray(eps, dtype=ns_dtype),
    )
    x = (x / norm).astype(ns_dtype)
    prec = lax.Precision.HIGHEST if ns_dtype == jnp.float32 else lax.Precision.DEFAULT
    for _ in range(ns_steps):
        gram = jnp.matmul(x, x.T, precision=prec, preferred_element_type=jnp.float32).astype(ns_dtype)
        gram_sq = jnp.matmul(gram, gram, precision=prec, preferred_element_type=jnp.float32)
        gram_upd = (b * gram.astype(jnp.float32) + c * gram_sq).astype(ns_dtype)
        x = (
            a * x.astype(jnp.float32)
            + jnp.matmul(gram_upd, x, precision=prec, preferred_element_type=jnp.float32)
        ).astype(ns_dtype)
    if transposed:
        x = x.T
    return x.astype(jnp.float32)


def classify_leaf(path: tuple[str, ...], arr: jax.Array, tcfg: WMTrainConfig) -> tuple[str, float, float]:
    """Return `(opt_kind, lr_mult, weight_decay)`.

    opt_kind in {"muon2d", "batched_muon3d", "adamw"}.
    """
    top = path[0]
    leaf = path[-1]
    wd = float(tcfg.weight_decay)
    am = float(tcfg.adam_mult)
    hm = float(tcfg.head_lr_mult)
    lm = float(tcfg.limbic_lr_mult)

    # Embeddings, untied LM head (HEADLOW!), bigram table, boundary token, pass embeddings, 1D/scalar params -> AdamW
    if top in ("embed", "bigram_table", "dummy_emb", "pass_emb", "loop_gain", "loop_gate_bias", "final_norm"):
        return ("adamw", am, 0.0)
    if top == "head":
        return ("adamw", hm, 0.0)
    if top == "bigram_proj":
        return ("muon2d", 1.0, wd)
    if top == "bigram_gate":
        return ("adamw", am, 0.0)
    if top == "loop_gate":
        return ("muon2d", 1.0, wd)

    # WhiteMatter router weights/biases & gains -> AdamW; KV projection banks (k, D, kv_dim) -> BatchedMuon3D
    if top == "wm_pool":
        if leaf in ("k_proj", "v_proj") and arr.ndim == 3:
            return ("batched_muon3d", 1.0, wd)
        return ("adamw", am, 0.0)

    # Limbic: 2D projections -> Muon; decay_log, slow_scale, q_up / w_dec_up (zero-init), LIF params -> AdamW
    if top == "limbic":
        if leaf in ("w_fast_in", "w_out_fast", "w_slow_in", "w_out_slow", "q_down", "w_dec_down", "w_lat_down") and arr.ndim == 2:
            return ("muon2d", lm, wd)
        return ("adamw", am * lm, 0.0)

    # Wide Cortex & Trunk layers
    if leaf in ("qk_gain_logit", "theme_gate", "moe_gate_w", "moe_limbic_gate_w"):
        return ("adamw", am, 0.0)
    if arr.ndim == 3:
        # Stacked layers or MoE expert banks (E, R, C) -> BatchedMuon3D (with active-slice skip!)
        return ("batched_muon3d", 1.0, wd)
    if arr.ndim == 2:
        return ("muon2d", 1.0, wd)
    return ("adamw", am, 0.0)


def init_optimizer_state(params: dict[str, Any], tcfg: WMTrainConfig) -> WMOptimizerState:
    def _build(path: tuple[str, ...], node: Any):
        if isinstance(node, dict):
            mb, am, av = {}, {}, {}
            for k, v in node.items():
                mb[k], am[k], av[k] = _build(path + (k,), v)
            return mb, am, av
        kind, _, _ = classify_leaf(path, node, tcfg)
        if kind == "adamw":
            return (
                jnp.zeros((), dtype=jnp.float32),
                jnp.zeros_like(node, dtype=jnp.float32),
                jnp.zeros_like(node, dtype=jnp.float32),
            )
        return (
            jnp.zeros_like(node, dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.float32),
        )

    mb, am, av = _build((), params)
    return WMOptimizerState(step=jnp.asarray(0, dtype=jnp.int32), muon_buf=mb, adam_m=am, adam_v=av)


def clip_grads_global_norm(grads: dict[str, Any], max_norm: float) -> tuple[dict[str, Any], jax.Array, jax.Array]:
    leaves = jax.tree_util.tree_leaves(grads)
    sq_sum = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves)
    gnorm = jnp.sqrt(sq_sum)
    is_finite = jnp.isfinite(gnorm)
    scale = jnp.where(gnorm > max_norm, max_norm / (gnorm + 1e-6), 1.0)
    clipped = jax.tree_util.tree_map(lambda g: (g.astype(jnp.float32) * scale).astype(g.dtype), grads)
    return clipped, gnorm, is_finite


def _muon_update_2d(
    p: jax.Array,
    g: jax.Array,
    buf: jax.Array,
    lr: jax.Array,
    wd: float,
    momentum: float,
    ns_steps: int,
    ns_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    pf = p.astype(jnp.float32)
    gf = g.astype(jnp.float32)
    new_buf = momentum * buf + gf
    update_in = gf + momentum * new_buf  # Nesterov
    orth = newton_schulz_2d(update_in, ns_steps=ns_steps, ns_dtype=ns_dtype)
    # Match AdamW RMS scale: 0.2 * sqrt(max(R, C))
    rms_scale = 0.2 * math.sqrt(float(max(p.shape[0], p.shape[1])))
    new_p = pf * (1.0 - lr * wd) - lr * rms_scale * orth
    return new_p.astype(p.dtype), new_buf


def _batched_muon_update_3d(
    p: jax.Array,
    g: jax.Array,
    buf: jax.Array,
    lr: jax.Array,
    wd: float,
    momentum: float,
    ns_steps: int,
    ns_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array]:
    """vmap Muon2D over axis 0 `(M, R, C)`, skipping strictly dormant slices (`max(|g|) == 0`)."""
    def _one(pi, gi, bi):
        active = jnp.max(jnp.abs(gi.astype(jnp.float32))) > 0.0
        np_i, nb_i = _muon_update_2d(pi, gi, bi, lr, wd, momentum, ns_steps, ns_dtype)
        return jnp.where(active, np_i, pi), jnp.where(active, nb_i, bi)

    return jax.vmap(_one, in_axes=(0, 0, 0))(p, g, buf)


def _adamw_update(
    p: jax.Array,
    g: jax.Array,
    m: jax.Array,
    v: jax.Array,
    lr: jax.Array,
    step: jax.Array,
    wd: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    pf = p.astype(jnp.float32)
    gf = g.astype(jnp.float32)
    new_m = beta1 * m + (1.0 - beta1) * gf
    new_v = beta2 * v + (1.0 - beta2) * (gf * gf)
    s = step.astype(jnp.float32)
    m_hat = new_m / (1.0 - beta1 ** s)
    v_hat = new_v / (1.0 - beta2 ** s)
    new_p = pf * (1.0 - lr * wd) - lr * m_hat / (jnp.sqrt(v_hat) + eps)
    return new_p.astype(p.dtype), new_m, new_v


def optimizer_step(
    params: dict[str, Any],
    grads: dict[str, Any],
    opt_state: WMOptimizerState,
    lr: jax.Array,
    tcfg: WMTrainConfig,
) -> tuple[dict[str, Any], WMOptimizerState, jax.Array, jax.Array]:
    """Clip gradients and apply Muon + BatchedMuon3D + AdamW (skipping update if non-finite)."""
    clipped, gnorm, is_finite = clip_grads_global_norm(grads, tcfg.grad_clip)
    next_step = opt_state.step + jnp.asarray(1, dtype=jnp.int32)
    ns_dtype = jnp.bfloat16 if tcfg.muon_ns_dtype == "bfloat16" else jnp.float32

    def _apply(path: tuple[str, ...], p_node: Any, g_node: Any, mb_node: Any, am_node: Any, av_node: Any):
        if isinstance(p_node, dict):
            np_d, nmb_d, nam_d, nav_d = {}, {}, {}, {}
            for k in p_node:
                np_d[k], nmb_d[k], nam_d[k], nav_d[k] = _apply(
                    path + (k,), p_node[k], g_node[k], mb_node[k], am_node[k], av_node[k]
                )
            return np_d, nmb_d, nam_d, nav_d

        kind, mult, wd = classify_leaf(path, p_node, tcfg)
        leaf_lr = lr * jnp.asarray(mult, dtype=jnp.float32)

        if kind == "adamw":
            new_p, new_m, new_v = _adamw_update(p_node, g_node, am_node, av_node, leaf_lr, next_step, wd)
            new_mb = mb_node
        elif kind == "batched_muon3d":
            new_p, new_mb = _batched_muon_update_3d(
                p_node, g_node, mb_node, leaf_lr, wd, tcfg.muon_momentum, tcfg.muon_ns_steps, ns_dtype
            )
            new_m, new_v = am_node, av_node
        else:
            new_p, new_mb = _muon_update_2d(
                p_node, g_node, mb_node, leaf_lr, wd, tcfg.muon_momentum, tcfg.muon_ns_steps, ns_dtype
            )
            new_m, new_v = am_node, av_node

        # Post-step constraint: unit-normalize Limbic slow prototypes & clamp decay_log
        if path[0] == "limbic" and path[-1] == "w_slow_in":
            norm = jnp.maximum(jnp.linalg.norm(new_p.astype(jnp.float32), axis=0, keepdims=True), 1e-6)
            new_p = (new_p.astype(jnp.float32) / norm).astype(new_p.dtype)

        new_p = jnp.where(is_finite, new_p, p_node)
        new_mb = jnp.where(is_finite, new_mb, mb_node)
        new_m = jnp.where(is_finite, new_m, am_node)
        new_v = jnp.where(is_finite, new_v, av_node)
        return new_p, new_mb, new_m, new_v

    new_params, new_mb, new_am, new_av = _apply(
        (), params, clipped, opt_state.muon_buf, opt_state.adam_m, opt_state.adam_v
    )
    new_state = WMOptimizerState(
        step=jnp.where(is_finite, next_step, opt_state.step),
        muon_buf=new_mb,
        adam_m=new_am,
        adam_v=new_av,
    )
    return new_params, new_state, gnorm, is_finite
