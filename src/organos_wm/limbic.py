"""Pure-JAX DualPathLeakyLimbic with O(log T) lax.associative_scan & exact EOS document resets.

Port of the Phase 1 confirmed winner (`src/organos/limbic.py::DualPathLeakyLimbic`):
- Fast path: stateless SiLU projection (`n_fast` units)
- Slow path: continuous multi-timescale leaky integrator (`n_slow` units, beta in [0.80, 0.9993])
  with variance-preserving input gain `sqrt(1 - beta^2)` and exact parallel prefix scan
- Multiplicative context-query gate: `2 * sigmoid(q_up(silu(q_down(h))))` (zero-init q_up -> gate=1.0 at init)
- Supports initial carried state `u_init` and returns final state `u_last` for streaming / KV-eviction eval.
"""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from organos_wm.config import WMConfig

_LOG_ONE_MINUS_MIN = math.log(1.0 - 0.9999)
_LOG_ONE_MINUS_MAX = math.log(1.0 - 0.05)


def rms_norm(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    inv = lax.rsqrt(jnp.mean(jnp.square(xf), axis=-1, keepdims=True) + eps)
    return (xf * inv).astype(x.dtype)


def init_limbic_params(key: jax.Array, cfg: WMConfig) -> dict[str, jax.Array]:
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
    d = cfg.d_model
    nf = cfg.limbic_n_fast
    ns = cfg.limbic_n_slow
    td = cfg.limbic_theme_dim
    qr = cfg.limbic_query_rank

    # Log-uniform half-life initialization for beta in [beta_min, beta_max]
    lo = math.log(1.0 - cfg.limbic_beta_max)
    hi = math.log(1.0 - cfg.limbic_beta_min)
    decay_log = jnp.linspace(hi, lo, ns, dtype=jnp.float32)

    # Row-normalized slow input prototypes (isotropic unit-norm start)
    w_slow_in = jax.random.normal(k1, (d, ns), dtype=jnp.float32)
    w_slow_in = w_slow_in / jnp.maximum(jnp.linalg.norm(w_slow_in, axis=0, keepdims=True), 1e-6)

    w_fast_in = jax.random.normal(k2, (d, nf), dtype=jnp.float32) * (1.0 / math.sqrt(d))
    w_out_fast = jax.random.normal(k3, (nf, td), dtype=jnp.float32) * (0.5 / math.sqrt(nf))
    w_out_slow = jax.random.normal(k4, (ns, td), dtype=jnp.float32) * (0.5 / math.sqrt(ns))

    q_down = jax.random.normal(k5, (d, qr), dtype=jnp.float32) * (1.0 / math.sqrt(d))
    # Zero-init q_up -> 2 * sigmoid(0) == 1.0 identity gate at step 0
    q_up = jnp.zeros((qr, ns), dtype=jnp.float32)

    out: dict[str, jax.Array] = {
        "w_fast_in": w_fast_in,
        "w_out_fast": w_out_fast,
        "w_slow_in": w_slow_in,
        "w_out_slow": w_out_slow,
        "decay_log": decay_log,
        "q_down": q_down,
        "q_up": q_up,
        "slow_scale": jnp.asarray(1.0, dtype=jnp.float32),
    }

    if cfg.limbic_mode == "gated_lif":
        rl = cfg.limbic_lat_rank
        # Content-gated decay modulation (zero-init w_dec_up -> starts identically to linear beta!)
        out["w_dec_down"] = jax.random.normal(k6, (d, rl), dtype=jnp.float32) * (1.0 / math.sqrt(d))
        out["w_dec_up"] = jnp.zeros((rl, ns), dtype=jnp.float32)
        # Soft-threshold LIF parameters: softplus(-0.3) ~ 0.55 initial firing threshold, effective kappa=3.5
        out["lif_theta"] = jnp.full((ns,), -0.3, dtype=jnp.float32)
        if cfg.limbic_kappa_bound == "smooth":
            kappa_init = math.log((3.5 - 1.0) / (12.0 - 3.5))
        elif cfg.limbic_kappa_bound == "clamp":
            kappa_init = 3.5
        else:
            raise ValueError(f"unknown limbic_kappa_bound {cfg.limbic_kappa_bound!r}; expected 'clamp' or 'smooth'")
        out["lif_kappa"] = jnp.asarray(kappa_init, dtype=jnp.float32)
        # Low-rank lateral synaptic coupling across the N_slow units -> drives 2nd-stage cascade scan
        out["w_lat_down"] = jax.random.normal(k7, (ns, rl), dtype=jnp.float32) * (1.0 / math.sqrt(ns))
        out["w_lat_up"] = jax.random.normal(k8, (rl, ns), dtype=jnp.float32) * (0.15 / math.sqrt(rl))
        lo2 = math.log(1.0 - 0.98)
        hi2 = math.log(1.0 - 0.50)
        out["decay_log2"] = jnp.linspace(hi2, lo2, ns, dtype=jnp.float32)
        out["lat_scale"] = jnp.asarray(0.25, dtype=jnp.float32)

    return out


def limbic_state_dim(cfg: WMConfig) -> int:
    return 2 * cfg.limbic_n_slow if cfg.limbic_mode == "gated_lif" else cfg.limbic_n_slow


def current_beta(decay_log: jax.Array) -> jax.Array:
    ell = jnp.clip(decay_log.astype(jnp.float32), _LOG_ONE_MINUS_MIN, _LOG_ONE_MINUS_MAX)
    return 1.0 - jnp.exp(ell)


def effective_lif_kappa(raw_kappa: jax.Array, bound: str = "clamp") -> jax.Array:
    """Effective LIF sharpness in [1, 12] from the raw parameter; shared by runtime and diagnostics."""
    raw = jnp.asarray(raw_kappa, dtype=jnp.float32)
    if bound == "clamp":
        return jnp.clip(raw, 1.0, 12.0)
    if bound == "smooth":
        return 1.0 + 11.0 * jax.nn.sigmoid(raw)
    raise ValueError(f"unknown limbic_kappa_bound {bound!r}; expected 'clamp' or 'smooth'")


def parallel_leaky_scan(
    inp: jax.Array,
    beta: jax.Array,
    reset_mask: jax.Array | None = None,
    u_init: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Exact O(log T) parallel linear recurrence `u_t = a_t * u_{t-1} + inp_t`.

    Supports both static `beta: (N_slow,)` and dynamic content-gated `beta: (B, T, N_slow)`!
    """
    b, t, n = inp.shape
    if beta.ndim == 1:
        a = jnp.broadcast_to(beta[None, None, :], (b, t, n))
        beta_0 = beta[None, :]
    else:
        a = beta.astype(jnp.float32)
        beta_0 = a[:, 0, :]
    if reset_mask is not None:
        a = jnp.where(reset_mask[:, :, None], jnp.zeros_like(a), a)

    rhs = inp
    if u_init is not None:
        u0 = u_init.astype(jnp.float32)
        if reset_mask is not None:
            u0 = jnp.where(reset_mask[:, 0:1], jnp.zeros_like(u0), u0)
        rhs = rhs.at[:, 0, :].add(beta_0 * u0)

    def _combine(left: tuple[jax.Array, jax.Array], right: tuple[jax.Array, jax.Array]):
        a1, b1 = left
        a2, b2 = right
        return a2 * a1, a2 * b1 + b2

    _, u_seq = lax.associative_scan(_combine, (a, rhs), axis=1)
    return u_seq, u_seq[:, -1, :]


def limbic_forward(
    x: jax.Array,
    params: dict[str, jax.Array],
    *,
    reset_mask: jax.Array | None = None,
    u_init: jax.Array | None = None,
    disable_slow: bool = False,
    norm_u: bool = False,
    return_traces: bool = False,
    limbic_kappa_bound: str = "clamp",
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
    """Run DualPathLeakyLimbic (`linear` or `gated_lif`) on hidden states `x: (B, T, D)`."""
    if limbic_kappa_bound not in ("clamp", "smooth"):
        raise ValueError(f"unknown limbic_kappa_bound {limbic_kappa_bound!r}; expected 'clamp' or 'smooth'")
    h = rms_norm(x).astype(compute_dtype)
    is_lif = "w_dec_down" in params
    ns = params["decay_log"].shape[0]

    # Fast stateless SiLU branch
    z_fast = jax.nn.silu(
        jnp.matmul(h, params["w_fast_in"].astype(compute_dtype), preferred_element_type=jnp.float32)
    ).astype(compute_dtype)
    theme_fast = jnp.matmul(z_fast, params["w_out_fast"].astype(compute_dtype), preferred_element_type=jnp.float32)

    # Slow branch: either static linear leaky scan OR content-gated LIF + lateral cascade scan
    base_beta = current_beta(params["decay_log"])
    if is_lif:
        u1_in = u_init[:, :ns] if u_init is not None else None
        u2_in = u_init[:, ns:] if u_init is not None else None

        dec_h = jax.nn.silu(
            jnp.matmul(h, params["w_dec_down"].astype(compute_dtype), preferred_element_type=jnp.float32)
        ).astype(compute_dtype)
        delta_ell = 1.5 * jnp.tanh(
            jnp.matmul(dec_h, params["w_dec_up"].astype(compute_dtype), preferred_element_type=jnp.float32)
        )
        ell_t = jnp.clip(
            params["decay_log"].astype(jnp.float32)[None, None, :] + delta_ell,
            _LOG_ONE_MINUS_MIN,
            _LOG_ONE_MINUS_MAX,
        )
        beta_t = 1.0 - jnp.exp(ell_t)
        inp_gain = jnp.sqrt(jnp.maximum(1.0 - beta_t * beta_t, 1e-5))
        inp_s = (
            jnp.matmul(h, params["w_slow_in"].astype(compute_dtype), preferred_element_type=jnp.float32)
            * inp_gain
        )
        u1_seq, u1_last = parallel_leaky_scan(inp_s, beta_t, reset_mask=reset_mask, u_init=u1_in)

        # Soft-threshold LIF firing
        theta = jax.nn.softplus(params["lif_theta"].astype(jnp.float32))[None, None, :]
        kappa = effective_lif_kappa(params["lif_kappa"], limbic_kappa_bound)
        p_fire = jax.nn.sigmoid(kappa * (jnp.abs(u1_seq) - theta))
        spike1 = p_fire * u1_seq

        # Lateral synaptic coupling -> 2nd-stage cascade propagation scan (O(log T)!)
        lat_h = jnp.matmul(
            spike1.astype(compute_dtype), params["w_lat_down"].astype(compute_dtype), preferred_element_type=jnp.float32
        ).astype(compute_dtype)
        lat_drive = jnp.matmul(
            lat_h, params["w_lat_up"].astype(compute_dtype), preferred_element_type=jnp.float32
        )
        beta2 = current_beta(params["decay_log2"])
        lat_gain = jnp.sqrt(jnp.maximum(1.0 - beta2 * beta2, 1e-5))
        u2_seq, u2_last = parallel_leaky_scan(
            lat_drive * lat_gain[None, None, :], beta2, reset_mask=reset_mask, u_init=u2_in
        )
        u_seq = spike1 + params["lat_scale"].astype(jnp.float32) * u2_seq
        u_last = jnp.concatenate([u1_last, u2_last], axis=-1)
        fire_rate = jnp.mean(p_fire)
    else:
        inp_gain = jnp.sqrt(jnp.maximum(1.0 - base_beta * base_beta, 1e-5))
        inp_s = (
            jnp.matmul(h, params["w_slow_in"].astype(compute_dtype), preferred_element_type=jnp.float32)
            * inp_gain[None, None, :]
        )
        u_seq, u_last = parallel_leaky_scan(inp_s, base_beta, reset_mask=reset_mask, u_init=u_init)
        p_fire = None
        fire_rate = jnp.asarray(1.0, dtype=jnp.float32)

    if disable_slow:
        theme_slow = jnp.zeros_like(theme_fast)
        z_slow_fp32 = jnp.zeros_like(u_seq)
        gate_q_mean = jnp.asarray(0.0, dtype=jnp.float32)
    else:
        u_eff = rms_norm(u_seq, eps=1e-5) if norm_u else u_seq
        q_h = jax.nn.silu(
            jnp.matmul(h, params["q_down"].astype(compute_dtype), preferred_element_type=jnp.float32)
        ).astype(compute_dtype)
        q_logits = jnp.matmul(q_h, params["q_up"].astype(compute_dtype), preferred_element_type=jnp.float32)
        gate_q = 2.0 * jax.nn.sigmoid(q_logits)
        z_slow_fp32 = u_eff * params["slow_scale"].astype(jnp.float32) * gate_q
        theme_slow = jnp.matmul(
            z_slow_fp32.astype(compute_dtype), params["w_out_slow"].astype(compute_dtype), preferred_element_type=jnp.float32
        )
        gate_q_mean = jnp.mean(gate_q)

    theme_ctx = (theme_fast + theme_slow).astype(x.dtype)
    aux: dict[str, jax.Array] = {
        "limbic_fast_rms": jnp.sqrt(jnp.mean(jnp.square(theme_fast)) + 1e-12),
        "limbic_slow_rms": jnp.sqrt(jnp.mean(jnp.square(theme_slow)) + 1e-12),
        "limbic_u_rms": jnp.sqrt(jnp.mean(jnp.square(u_seq)) + 1e-12),
        "limbic_gate_q_mean": gate_q_mean,
        "limbic_fire_rate": fire_rate,
        "limbic_beta_min": jnp.min(base_beta),
        "limbic_beta_max": jnp.max(base_beta),
    }
    if is_lif:
        aux["limbic_kappa"] = kappa
    if return_traces:
        aux["_trace_u_seq"] = u_seq
        aux["_trace_z_slow"] = z_slow_fp32
        if p_fire is not None:
            aux["_trace_p_fire"] = p_fire
    return theme_ctx, u_last, aux
