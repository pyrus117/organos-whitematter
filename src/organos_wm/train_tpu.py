"""Pure-JAX TPU v5e-1 Trainer & 4-Arm Equal-Wall-Clock Shootout Runner for Organos-WM v1."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from organos_wm.config import ARM_PRESETS, WMConfig, WMTrainConfig, get_arm_config
from organos_wm.limbic import current_beta, effective_lif_kappa, limbic_state_dim
from organos_wm.model import (
    compute_loss_and_diags,
    count_params,
    forward_hidden,
    forward_hidden_autoregressive_exact,
    init_model,
    update_moe_biases,
    chunked_cross_entropy,
)
from organos_wm.optim import init_optimizer_state, lr_schedule_linear, optimizer_step


DOMAINS = ("fineweb", "philosophy", "code", "math", "books")


def sample_train_batch(
    stream: np.memmap,
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stateless O(1) deterministic `(seed, step)` batch sampler — identical data across all 4 arms!"""
    max_start = len(stream) - (seq_len + 1)
    rng = np.random.default_rng([int(seed), int(step)])
    starts = rng.integers(0, max_start, size=batch_size, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    buf = np.asarray(stream[starts[:, None] + offsets], dtype=np.int32)
    return buf[:, :-1], buf[:, 1:]


def load_val_windows(val_path: Path, batch_size: int, seq_len: int, n_batches: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic contiguous validation windows for fast, zero-recompilation multi-domain eval."""
    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    stride = seq_len
    total_windows = min(n_batches * batch_size, (len(arr) - 1) // stride)
    n_full_batches = max(1, total_windows // batch_size)
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    for bi in range(n_full_batches):
        xs = np.empty((batch_size, seq_len), dtype=np.int32)
        ys = np.empty((batch_size, seq_len), dtype=np.int32)
        for j in range(batch_size):
            idx = (bi * batch_size + j) * stride
            chunk = np.asarray(arr[idx : idx + seq_len + 1], dtype=np.int32)
            xs[j] = chunk[:-1]
            ys[j] = chunk[1:]
        batches.append((xs, ys))
    return batches


def load_long_docs_for_eviction(val_path: Path, eot_id: int, seg_len: int = 256, n_segs: int = 4, max_docs: int = 32) -> np.ndarray:
    """Extract `max_docs` single documents of length `>= seg_len * n_segs + 1` (no internal EOT!)."""
    arr = np.asarray(np.memmap(val_path, dtype=np.uint16, mode="r"), dtype=np.int32)
    need = seg_len * n_segs + 1
    eots = np.flatnonzero(arr == int(eot_id))
    starts = np.concatenate([[0], eots + 1])
    ends = np.concatenate([eots, [len(arr)]])
    docs = []
    for s, e in zip(starts, ends):
        if (e - s) >= need:
            docs.append(arr[s : s + need])
            if len(docs) >= max_docs:
                break
    if not docs:
        raise RuntimeError(f"No documents >= {need} tokens found in {val_path}")
    return np.stack(docs, axis=0)  # (N_docs, seg_len*n_segs + 1)


def run_eval_domains(
    eval_fn,
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    *,
    disable_limbic_slow: bool = False,
) -> dict[str, float]:
    out: dict[str, float] = {}
    vals = []
    for dom, batches in val_sets.items():
        losses = []
        for x_np, y_np in batches:
            loss, _ = eval_fn(params, aux_state, jnp.asarray(x_np), jnp.asarray(y_np), disable_limbic_slow)
            losses.append(float(loss))
        m = float(np.mean(losses))
        out[dom] = m
        vals.append(m)
    out["mean_5dom"] = float(np.mean(vals))
    return out


def run_eviction_carry_eval(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    data_dir: Path,
    seg_len: int = 256,
    n_segs: int = 4,
    n_docs: int = 32,
) -> dict[str, Any]:
    """KV-Eviction Streaming Carry Benchmark (`4 x 256` segments):
    At every 256-token boundary, the KV cache is completely WIPED (simulating hard StreamingLLM eviction),
    testing whether Limbic carried state beats zero-reset (`eval_carry`) and cross-doc swapped state (`swap_penalty`).
    """
    if not cfg.use_limbic:
        return {"skipped": True, "reason": "use_limbic=False"}

    # Build a clean eval config with seq_len=seg_len (cyclic groups divides 256 cleanly: g=8 -> 32/group)
    eval_cfg = replace(cfg, seq_len=seg_len)

    @jax.jit
    def _seg_eval(p, aux, x, y, u_in):
        loss, (u_last, _) = compute_loss_and_diags(
            p, aux, x, y, eval_cfg, u_init=u_in, n_grad_passes_override=eval_cfg.wm_grad_passes
        )
        return loss, u_last

    results: dict[str, Any] = {}
    for dom in ("philosophy", "books"):
        p_file = data_dir / f"val_{dom}.bin"
        if not p_file.exists():
            continue
        docs = load_long_docs_for_eviction(p_file, cfg.eot_id, seg_len=seg_len, n_segs=n_segs, max_docs=n_docs)
        b_docs = docs.shape[0]
        u_zero = jnp.zeros((b_docs, limbic_state_dim(cfg)), dtype=jnp.float32)

        carried_s24 = []
        reset_s24 = []
        swapped_s24 = []
        u_carry = u_zero

        for seg in range(n_segs):
            s0 = seg * seg_len
            x_seg = jnp.asarray(docs[:, s0 : s0 + seg_len])
            y_seg = jnp.asarray(docs[:, s0 + 1 : s0 + seg_len + 1])

            loss_c, u_next = _seg_eval(params, aux_state, x_seg, y_seg, u_carry)
            loss_r, _ = _seg_eval(params, aux_state, x_seg, y_seg, u_zero)
            # Cross-document swapped state (cyclic shift by 1 document)
            u_swap = jnp.roll(u_carry, shift=1, axis=0)
            loss_s, _ = _seg_eval(params, aux_state, x_seg, y_seg, u_swap)

            if seg >= 1:
                carried_s24.append(float(loss_c))
                reset_s24.append(float(loss_r))
                swapped_s24.append(float(loss_s))
            u_carry = u_next

        c_m = float(np.mean(carried_s24))
        r_m = float(np.mean(reset_s24))
        s_m = float(np.mean(swapped_s24))
        results[dom] = {
            "n_docs": int(b_docs),
            "carried_s24": c_m,
            "reset_s24": r_m,
            "swapped_s24": s_m,
            "eval_carry": r_m - c_m,      # positive = carried state helps after KV wipe!
            "swap_penalty": s_m - c_m,    # positive = carried state is genuinely document-specific!
        }
    return results


def run_ar_parity_check(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    val_file: Path,
    seq_len: int = 128,
    batch_size: int = 4,
) -> dict[str, float]:
    """Compare cyclic prefill PPL vs exact token-by-token autoregressive PPL on held-out text."""
    if cfg.kv_mode != "cyclic_wm":
        return {"skipped": 1.0}
    arr = np.memmap(val_file, dtype=np.uint16, mode="r")
    xs = np.stack([np.asarray(arr[i * seq_len : (i + 1) * seq_len], dtype=np.int32) for i in range(batch_size)], axis=0)
    ys = np.stack([np.asarray(arr[i * seq_len + 1 : (i + 1) * seq_len + 1], dtype=np.int32) for i in range(batch_size)], axis=0)
    x_j, y_j = jnp.asarray(xs), jnp.asarray(ys)
    sub_cfg = replace(cfg, seq_len=seq_len)

    # Train-schedule cyclic passes
    h_cyc_tr, _, _ = forward_hidden(
        x_j, params, aux_state, sub_cfg,
        n_nograd_passes_override=sub_cfg.wm_nograd_passes,
        n_grad_passes_override=sub_cfg.wm_grad_passes,
    )
    loss_cyc_tr, _ = chunked_cross_entropy(h_cyc_tr, y_j, params["head"], sub_cfg)

    # 6-pass cyclic
    h_cyc6, _, _ = forward_hidden(x_j, params, aux_state, sub_cfg, n_nograd_passes_override=6, n_grad_passes_override=0)
    loss_cyc6, _ = chunked_cross_entropy(h_cyc6, y_j, params["head"], sub_cfg)

    # Exact AR
    h_ar = forward_hidden_autoregressive_exact(x_j, params, aux_state, sub_cfg)
    loss_ar, _ = chunked_cross_entropy(h_ar, y_j, params["head"], sub_cfg)

    l_tr, l6, lar = float(loss_cyc_tr), float(loss_cyc6), float(loss_ar)
    ppl_tr, ppl6, pplar = math.exp(l_tr), math.exp(l6), math.exp(lar)
    return {
        "train_passes": int(sub_cfg.wm_nograd_passes + sub_cfg.wm_grad_passes),
        "loss_cyc_train": l_tr,
        "loss_cyc6": l6,
        "loss_ar": lar,
        "ppl_cyc_train": ppl_tr,
        "ppl_ar": pplar,
        "rel_ppl_gap_pct": 100.0 * abs(ppl_tr - pplar) / max(pplar, 1e-8),
        "rel_ppl_gap6_pct": 100.0 * abs(ppl6 - pplar) / max(pplar, 1e-8),
    }


def run_domain_expert_probe(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    max_batches: int = 8,
) -> dict[str, Any]:
    """Measure per-domain Wide Cortex MoE expert firing histograms & Limbic-to-MoE ablation."""
    if cfg.wide_mode != "moe":
        return {"skipped": True, "reason": f"wide_mode={cfg.wide_mode}"}

    @jax.jit
    def _probe_step(p, aux, x, y):
        loss, (_, diags) = compute_loss_and_diags(p, aux, x, y, cfg)
        return loss, diags["wide_loads_l0"], diags["wide_loads_l1"]

    @jax.jit
    def _no_lim_moe_step(p, aux, x, y):
        loss, _ = compute_loss_and_diags(p, aux, x, y, cfg, disable_limbic_moe_bias=True)
        return loss

    dom_l0: dict[str, list[float]] = {}
    dom_l1: dict[str, list[float]] = {}
    no_lim_moe_losses: dict[str, float] = {}
    base_losses: dict[str, float] = {}

    for dom, batches in val_sets.items():
        sub = batches[:max_batches]
        l0s, l1s, bls, nls = [], [], [], []
        for x_np, y_np in sub:
            xj, yj = jnp.asarray(x_np), jnp.asarray(y_np)
            bl, ld0, ld1 = _probe_step(params, aux_state, xj, yj)
            bls.append(float(bl))
            l0s.append(np.asarray(ld0, dtype=np.float64))
            l1s.append(np.asarray(ld1, dtype=np.float64))
            if cfg.use_limbic:
                nl = _no_lim_moe_step(params, aux_state, xj, yj)
                nls.append(float(nl))
        dom_l0[dom] = [round(float(v), 5) for v in np.mean(l0s, axis=0)]
        dom_l1[dom] = [round(float(v), 5) for v in np.mean(l1s, axis=0)]
        base_losses[dom] = float(np.mean(bls))
        if nls:
            no_lim_moe_losses[dom] = float(np.mean(nls))

    # Compute mean pairwise L1 distance across domains for L0 and L1 expert histograms (domain specialization!)
    doms = list(dom_l0.keys())
    def _mean_l1(dmap):
        ds = []
        for i in range(len(doms)):
            for j in range(i + 1, len(doms)):
                p = np.asarray(dmap[doms[i]], dtype=np.float64)
                q = np.asarray(dmap[doms[j]], dtype=np.float64)
                ds.append(float(0.5 * np.sum(np.abs(p - q))))  # Total Variation Distance in [0, 1]
        return float(np.mean(ds)) if ds else 0.0

    out: dict[str, Any] = {
        "tvd_domain_spec_l0": _mean_l1(dom_l0),
        "tvd_domain_spec_l1": _mean_l1(dom_l1),
        "loads_l0": dom_l0,
        "loads_l1": dom_l1,
    }
    if no_lim_moe_losses:
        b_mean = float(np.mean(list(base_losses.values())))
        n_mean = float(np.mean(list(no_lim_moe_losses.values())))
        out["ablation_no_limbic_moe_bias_delta"] = n_mean - b_mean  # positive = Limbic MoE priming helped!
    return out


def run_test_time_loop_scaling(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    loop_counts: tuple[int, ...] = (1, 2, 3, 4, 5),
    max_batches: int = 8,
) -> dict[str, Any]:
    """Evaluate validation loss as a function of test-time loop passes R = 1..5."""
    if cfg.kv_mode == "cyclic_wm":
        return {"skipped": True, "reason": "cyclic_wm has fixed L_src router"}
    out: dict[str, dict[str, float]] = {}
    for r in loop_counts:
        eval_r = jax.jit(lambda p, aux, x, y: compute_loss_and_diags(p, aux, x, y, cfg, n_loop_passes_override=r)[0])
        res_r: dict[str, float] = {}
        for dom in ("fineweb", "philosophy", "code"):
            if dom not in val_sets:
                continue
            ls = [float(eval_r(params, aux_state, jnp.asarray(x), jnp.asarray(y))) for x, y in val_sets[dom][:max_batches]]
            res_r[dom] = float(np.mean(ls))
        res_r["mean"] = float(np.mean(list(res_r.values())))
        out[f"R={r}"] = res_r
    return out


def _psd_slope(arr: np.ndarray) -> float:
    """Log-log 1/f^alpha spectral slope of `(B, T, N)` temporal traces over freq bins 2..T//4."""
    x = arr.astype(np.float64) - np.mean(arr.astype(np.float64), axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(x, axis=1)) ** 2  # (B, T//2 + 1, N)
    p_mean = np.mean(spec, axis=(0, 2))  # (T//2 + 1,)
    f_hi = min(len(p_mean) - 1, max(16, arr.shape[1] // 4))
    freqs = np.arange(2, f_hi, dtype=np.float64)
    vals = np.maximum(p_mean[2:f_hi], 1e-18)
    slope, _ = np.polyfit(np.log10(freqs), np.log10(vals), 1)
    return float(-slope)  # positive alpha means 1/f^alpha (alpha~1.0 = critical pink noise!)


def _avalanche_and_branching(activity: np.ndarray) -> dict[str, float]:
    """Compute Beggs-Plenz / Wilting-Priesemann branching ratio & avalanche stats on `(B, T)` activity counts."""
    a = activity.astype(np.float64)
    a_cur = a[:, :-1].reshape(-1)
    a_nxt = a[:, 1:].reshape(-1)
    pos = a_cur > 0.0
    sigma_cond = float(np.mean(a_nxt[pos] / a_cur[pos])) if np.any(pos) else 0.0
    var_c = float(np.var(a_cur))
    sigma_mr = float(np.cov(a_cur, a_nxt)[0, 1] / var_c) if var_c > 1e-12 else 0.0

    # Contiguous non-zero bursts (avalanches) when population activity exceeds median baseline
    thresh = float(np.percentile(a, 70))
    above = a > thresh
    sizes: list[float] = []
    for row_a, row_ab in zip(a, above):
        cur = 0.0
        for val, flag in zip(row_a, row_ab):
            if flag:
                cur += float(val - thresh)
            elif cur > 0.0:
                sizes.append(cur)
                cur = 0.0
        if cur > 0.0:
            sizes.append(cur)
    s_arr = np.asarray(sizes, dtype=np.float64)
    if len(s_arr) >= 5:
        s_min = max(1.0, float(np.percentile(s_arr, 20)))
        tail = s_arr[s_arr >= s_min]
        tau = float(1.0 + len(tail) / max(np.sum(np.log(tail / s_min)), 1e-9)) if len(tail) >= 5 else 0.0
        return {
            "branching_sigma_cond": round(sigma_cond, 4),
            "branching_sigma_mr": round(sigma_mr, 4),
            "n_avalanches": int(len(s_arr)),
            "mean_size": round(float(np.mean(s_arr)), 2),
            "p95_size": round(float(np.percentile(s_arr, 95)), 2),
            "max_size": round(float(np.max(s_arr)), 2),
            "powerlaw_tau": round(tau, 3),
        }
    return {
        "branching_sigma_cond": round(sigma_cond, 4),
        "branching_sigma_mr": round(sigma_mr, 4),
        "n_avalanches": int(len(s_arr)),
    }


def run_criticality_probe(
    params: dict[str, Any],
    aux_state: dict[str, jax.Array],
    cfg: WMConfig,
    data_dir: Path,
    n_docs: int = 16,
) -> dict[str, Any]:
    """Measure learned timescale spectrum, 1/f^alpha PSD, firing branching ratio, avalanches & loop contraction."""
    out: dict[str, Any] = {}
    p_file = data_dir / "val_philosophy.bin"
    if not p_file.exists():
        p_file = data_dir / "val_fineweb.bin"
    docs = load_long_docs_for_eviction(p_file, cfg.eot_id, seg_len=cfg.seq_len, n_segs=1, max_docs=n_docs)
    x_j = jnp.asarray(docs[:, : cfg.seq_len])

    # 1) Loop-pass contraction ratios (R=1..5) on non-cyclic models
    if cfg.kv_mode != "cyclic_wm":
        _, _, d_loop = forward_hidden(
            x_j[:4], params, aux_state, cfg, n_loop_passes_override=5, return_loop_hiddens=True
        )
        ls = np.asarray(d_loop["_loop_states"], dtype=np.float32)  # (6, B, T, D)
        deltas = [float(np.sqrt(np.mean((ls[r + 1] - ls[r]) ** 2))) for r in range(ls.shape[0] - 1)]
        ratios = [round(deltas[r + 1] / max(deltas[r], 1e-9), 4) for r in range(len(deltas) - 1)]
        out["loop_delta_rms"] = [round(v, 4) for v in deltas]
        out["loop_contraction_ratios"] = ratios

    if not cfg.use_limbic:
        return out

    # 2) Learned Limbic beta / timescale spectrum
    lp = params["limbic"]
    beta = np.asarray(current_beta(lp["decay_log"]), dtype=np.float64)
    lo = math.log(1.0 - cfg.limbic_beta_max)
    hi = math.log(1.0 - cfg.limbic_beta_min)
    init_dl = np.linspace(hi, lo, len(beta), dtype=np.float64)
    cur_dl = np.asarray(lp["decay_log"], dtype=np.float64)
    out["beta_spectrum"] = {
        "min": round(float(np.min(beta)), 5),
        "p10": round(float(np.percentile(beta, 10)), 5),
        "median": round(float(np.median(beta)), 5),
        "p90": round(float(np.percentile(beta, 90)), 5),
        "max": round(float(np.max(beta)), 5),
        "frac_gt_099": round(float(np.mean(beta > 0.99)), 4),
        "mean_decay_log_shift": round(float(np.mean(cur_dl - init_dl)), 4),
        "slow_scale": round(float(np.asarray(lp["slow_scale"])), 4),
    }
    if "lif_theta" in lp:
        th = np.asarray(jax.nn.softplus(lp["lif_theta"]), dtype=np.float64)
        b2 = np.asarray(current_beta(lp["decay_log2"]), dtype=np.float64)
        out["lif_params"] = {
            "theta_mean": round(float(np.mean(th)), 4),
            "theta_std": round(float(np.std(th)), 4),
            "kappa": round(float(effective_lif_kappa(lp["lif_kappa"], cfg.limbic_kappa_bound)), 4),
            "lat_scale": round(float(np.asarray(lp["lat_scale"])), 4),
            "beta2_median": round(float(np.median(b2)), 4),
        }

    # 3) Trace 1/f^alpha spectral slope + firing branching ratio + avalanches on held-out 1024-tok docs
    _, _, d_tr = forward_hidden(x_j, params, aux_state, cfg, return_limbic_traces=True)
    u_tr = np.asarray(d_tr["_trace_u_seq"], dtype=np.float32)  # (B, T, N_slow)
    z_tr = np.asarray(d_tr["_trace_z_slow"], dtype=np.float32)  # (B, T, N_slow)
    out["psd_alpha_u"] = round(_psd_slope(u_tr), 4)
    out["psd_alpha_z"] = round(_psd_slope(z_tr), 4)

    # Active firing count per token: units exceeding 2x per-unit RMS
    z_rms = np.sqrt(np.mean(z_tr ** 2, axis=(0, 1), keepdims=True)) + 1e-8
    act_z = np.sum(np.abs(z_tr) > (2.0 * z_rms), axis=-1)  # (B, T)
    out["z_firing_criticality"] = _avalanche_and_branching(act_z)

    if "_trace_p_fire" in d_tr:
        pf = np.asarray(d_tr["_trace_p_fire"], dtype=np.float32)
        out["lif_fire_rate_mean"] = round(float(np.mean(pf)), 4)
        out["lif_fire_rate_std"] = round(float(np.std(pf)), 4)
        act_pf = np.sum(pf > 0.5, axis=-1)
        out["lif_spike_criticality"] = _avalanche_and_branching(act_pf)
    return out


def run_arm(
    arm: str,
    data_dir: Path,
    out_dir: Path,
    tcfg: WMTrainConfig,
    cfg_overrides: dict[str, Any] | None = None,
    *,
    run_loop_scaling: bool = False,
    save_ckpt: bool = False,
) -> dict[str, Any]:
    cfg = get_arm_config(arm, **(cfg_overrides or {}))
    out_dir.mkdir(parents=True, exist_ok=True)
    p_counts = count_params(init_model(jax.random.PRNGKey(tcfg.seed), cfg)[0])
    print(f"\n{'='*72}", flush=True)
    print(
        f"[ARM: {arm}] kv_mode={cfg.kv_mode} k={cfg.wm_num_channels} use_limbic={cfg.use_limbic} "
        f"tap={cfg.limbic_tap} wide={cfg.wide_mode}({cfg.wide_n_experts}x{cfg.wide_expert_dim}) "
        f"moe_blr={cfg.moe_bias_lr} aux_loop={cfg.aux_loop_loss_weight}",
        flush=True,
    )
    print(f"[ARM: {arm}] params={p_counts}", flush=True)
    print(f"[ARM: {arm}] devices={jax.devices()} budget={tcfg.wall_clock_minutes:.1f}m eq_tok={tcfg.equal_token_mark/1e6:.1f}M", flush=True)

    stream = np.memmap(data_dir / "shard_0000.bin", dtype=np.uint16, mode="r")
    val_sets = {
        dom: load_val_windows(data_dir / f"val_{dom}.bin", tcfg.batch_size, cfg.seq_len, tcfg.eval_batches_per_domain)
        for dom in DOMAINS
        if (data_dir / f"val_{dom}.bin").exists()
    }

    params, aux_state = init_model(jax.random.PRNGKey(tcfg.seed), cfg)
    opt_state = init_optimizer_state(params, tcfg)
    toks_per_step = tcfg.batch_size * cfg.seq_len

    @jax.jit
    def train_step(p, aux, ost, x, y, lr, moe_scale):
        (loss, (_, diags)), grads = jax.value_and_grad(
            lambda pp, aa, xx, yy: compute_loss_and_diags(
                pp, aa, xx, yy, cfg, include_aux_loop_loss=True, apply_train_kv_evict=True
            ),
            has_aux=True,
        )(p, aux, x, y)
        new_p, new_ost, gnorm, is_finite = optimizer_step(p, grads, ost, lr, tcfg)
        new_aux = update_moe_biases(aux, diags, cfg, bias_lr_scale=moe_scale)
        return new_p, new_aux, new_ost, diags["main_loss"], gnorm, is_finite, diags

    @jax.jit
    def eval_step(p, aux, x, y, disable_slow):
        # static disable_slow not needed if traced as bool? Wait: use static_argnums for disable_slow!
        loss, (_, diags) = compute_loss_and_diags(p, aux, x, y, cfg)
        return loss, diags

    eval_step_static = jax.jit(
        lambda p, aux, x, y, ds: compute_loss_and_diags(p, aux, x, y, cfg, disable_limbic_slow=ds)[0],
        static_argnums=(4,),
    )

    def _eval_wrapper(p, aux, x, y, ds):
        return eval_step_static(p, aux, x, y, ds), {}

    # 1) Compile + throughput calibration (excluded from wall-clock budget)
    t_comp0 = time.perf_counter()
    x0, y0 = sample_train_batch(stream, step=0, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
    lr0 = lr_schedule_linear(0, 1000, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio)
    params, aux_state, opt_state, loss0, _, _, _ = train_step(
        params, aux_state, opt_state, jnp.asarray(x0), jnp.asarray(y0), lr0, jnp.asarray(1.0, dtype=jnp.float32)
    )
    jax.block_until_ready(loss0)
    compile_sec = time.perf_counter() - t_comp0
    print(f"[ARM: {arm}] Cold compile done in {compile_sec:.1f}s (step0 loss={float(loss0):.4f})", flush=True)

    # Re-initialize cleanly after compile probe so step 0 starts identically with calibrated total_steps!
    params, aux_state = init_model(jax.random.PRNGKey(tcfg.seed), cfg)
    opt_state = init_optimizer_state(params, tcfg)

    # Measure steady-state step time over 10 quick calibration steps (then reset to step 0)
    t_cal0 = time.perf_counter()
    cal_steps = 10
    for s in range(cal_steps):
        xb, yb = sample_train_batch(stream, step=s, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
        lr = lr_schedule_linear(s, 1000, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio)
        params, aux_state, opt_state, l_cal, _, _, _ = train_step(
            params, aux_state, opt_state, jnp.asarray(xb), jnp.asarray(yb), lr, jnp.asarray(1.0, dtype=jnp.float32)
        )
    jax.block_until_ready(l_cal)
    sec_per_step = (time.perf_counter() - t_cal0) / float(cal_steps)
    est_tok_s = toks_per_step / max(sec_per_step, 1e-6)

    budget_sec = float(tcfg.wall_clock_minutes) * 60.0
    if tcfg.fixed_steps is not None:
        total_steps = int(tcfg.fixed_steps)
        mode_desc = f"FIXED {total_steps} steps"
    else:
        total_steps = min(tcfg.max_steps, max(tcfg.warmup_steps + 20, int(round(budget_sec / max(sec_per_step, 1e-6)))))
        mode_desc = f"{tcfg.wall_clock_minutes:.1f}m wall-clock"
    eq_tok_step = int(round(tcfg.equal_token_mark / toks_per_step))
    print(
        f"[ARM: {arm}] Calibrated: {sec_per_step*1000:.1f} ms/step ({est_tok_s/1e3:.1f}k tok/s) -> "
        f"total_steps={total_steps} ({total_steps*toks_per_step/1e6:.1f}M tok, {mode_desc}), "
        f"eq_tok_step={eq_tok_step}",
        flush=True,
    )

    # Reset cleanly for the real timed run
    params, aux_state = init_model(jax.random.PRNGKey(tcfg.seed), cfg)
    opt_state = init_optimizer_state(params, tcfg)

    t_train0 = time.perf_counter()
    skips = 0
    eq_tok_eval: dict[str, float] | None = None
    history: list[dict[str, float]] = []
    last_diags: dict[str, jax.Array] = {}
    eval_pause_sec = 0.0
    moe_freeze_step = int(round(0.80 * total_steps))

    for step in range(total_steps):
        xb, yb = sample_train_batch(stream, step=step, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
        lr = lr_schedule_linear(step, total_steps, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio)
        moe_scale = jnp.asarray(1.0 if step < moe_freeze_step else 0.0, dtype=jnp.float32)
        params, aux_state, opt_state, loss, gnorm, is_finite, diags = train_step(
            params, aux_state, opt_state, jnp.asarray(xb), jnp.asarray(yb), lr, moe_scale
        )
        last_diags = diags

        if (step + 1) % tcfg.log_every == 0 or (step + 1) == total_steps:
            jax.block_until_ready(loss)
            elapsed = time.perf_counter() - t_train0 - eval_pause_sec
            tok_seen = (step + 1) * toks_per_step
            tok_s = tok_seen / max(elapsed, 1e-6)
            if not bool(is_finite):
                skips += 1
            sat = float(diags.get("logit_sat_gt15", 0.0)) * 100.0
            l0_loads = np.asarray(diags["wide_loads_l0"]) if "wide_loads_l0" in diags else np.ones(1)
            min_load_rel = float(l0_loads.min() * len(l0_loads))
            msg = (
                f"[{arm}] step {step+1:5d}/{total_steps} ({tok_seen/1e6:6.1f}M tok) "
                f"loss={float(loss):.4f} lr={float(lr):.5f} gnorm={float(gnorm):.2f} "
                f"sat={sat:.2f}% moe_min={min_load_rel:.2f}x tok/s={tok_s/1e3:.1f}k t={elapsed:.0f}s"
            )
            if cfg.use_limbic and "limbic_slow_rms" in diags:
                msg += f" lim_f={float(diags['limbic_fast_rms']):.3f} lim_s={float(diags['limbic_slow_rms']):.3f}"
            print(msg, flush=True)
            history.append({
                "step": int(step + 1),
                "tokens": int(tok_seen),
                "train_loss": float(loss),
                "lr": float(lr),
                "gnorm": float(gnorm),
                "sat_pct": sat,
                "moe_min_load_rel": min_load_rel,
                "tok_per_sec": tok_s,
                "elapsed_sec": elapsed,
            })

        # Equal-token mid-run eval (paused out of training clock!)
        if eq_tok_eval is None and (step + 1) == eq_tok_step and (step + 1) < total_steps:
            t_ev0 = time.perf_counter()
            eq_tok_eval = run_eval_domains(_eval_wrapper, params, aux_state, val_sets, disable_limbic_slow=False)
            eval_pause_sec += time.perf_counter() - t_ev0
            print(f"[{arm}] EQUAL-TOKEN EVAL ({(step+1)*toks_per_step/1e6:.1f}M tok): {eq_tok_eval}", flush=True)

    jax.block_until_ready(loss)
    train_wall_sec = time.perf_counter() - t_train0 - eval_pause_sec
    final_tokens = total_steps * toks_per_step

    # Final evaluations
    print(f"[{arm}] Running final 5-domain eval...", flush=True)
    val_final = run_eval_domains(_eval_wrapper, params, aux_state, val_sets, disable_limbic_slow=False)
    print(f"[{arm}] FINAL 5-DOMAIN VAL: {val_final}", flush=True)

    val_no_slow: dict[str, float] | None = None
    if cfg.use_limbic:
        val_no_slow = run_eval_domains(_eval_wrapper, params, aux_state, val_sets, disable_limbic_slow=True)
        print(f"[{arm}] ABLATION (disable_limbic_slow): mean_5dom={val_no_slow['mean_5dom']:.4f} (delta={val_no_slow['mean_5dom']-val_final['mean_5dom']:+.4f})", flush=True)

    eviction_res = run_eviction_carry_eval(params, aux_state, cfg, data_dir)
    print(f"[{arm}] KV-EVICTION CARRY EVAL: {eviction_res}", flush=True)

    ar_parity = run_ar_parity_check(params, aux_state, cfg, data_dir / "val_fineweb.bin")
    print(f"[{arm}] CYCLIC vs AR PARITY: {ar_parity}", flush=True)

    expert_probe = run_domain_expert_probe(params, aux_state, cfg, val_sets)
    print(
        f"[{arm}] WIDE CORTEX PROBE: tvd_l0={expert_probe.get('tvd_domain_spec_l0', 0):.4f} "
        f"tvd_l1={expert_probe.get('tvd_domain_spec_l1', 0):.4f} "
        f"no_lim_moe_delta={expert_probe.get('ablation_no_limbic_moe_bias_delta', 0):+.5f}",
        flush=True,
    )

    loop_scale_res = None
    if run_loop_scaling or cfg.aux_loop_loss_weight > 0.0:
        loop_scale_res = run_test_time_loop_scaling(params, aux_state, cfg, val_sets)
        print(f"[{arm}] TEST-TIME LOOP SCALING: {loop_scale_res}", flush=True)

    crit_res = run_criticality_probe(params, aux_state, cfg, data_dir)
    print(f"[{arm}] CRITICALITY PROBE: {crit_res}", flush=True)

    if save_ckpt:
        import pickle
        ckpt_path = out_dir / f"ckpt_{arm}.pkl"
        with ckpt_path.open("wb") as f:
            pickle.dump(
                {
                    "arm": arm,
                    "cfg": cfg.to_dict(),
                    "params": jax.tree_util.tree_map(np.asarray, params),
                    "aux_state": jax.tree_util.tree_map(np.asarray, aux_state),
                },
                f,
            )
        print(f"[{arm}] Saved checkpoint -> {ckpt_path}", flush=True)

    # Loop gains & MoE final diagnostics
    loop_gains = [float(x) for x in np.asarray(params["loop_gain"])]
    moe_balance = {
        f"l{i}_min_rel": float(np.asarray(last_diags[f"wide_loads_l{i}"]).min() * cfg.wide_n_experts)
        for i in range(cfg.n_wide_cortex)
        if f"wide_loads_l{i}" in last_diags
    }
    res = {
        "arm": arm,
        "cfg": cfg.to_dict(),
        "train_cfg": tcfg.to_dict(),
        "params": p_counts,
        "compile_sec": compile_sec,
        "train_wall_sec": train_wall_sec,
        "total_steps": total_steps,
        "final_tokens": final_tokens,
        "tok_per_sec": final_tokens / max(train_wall_sec, 1e-6),
        "skips": skips,
        "loop_gains": loop_gains,
        "moe_balance": moe_balance,
        "equal_token_eval": eq_tok_eval,
        "final_val": val_final,
        "ablation_no_limbic_slow": val_no_slow,
        "eviction_carry": eviction_res,
        "ar_parity": ar_parity,
        "expert_probe": expert_probe,
        "loop_scaling": loop_scale_res,
        "criticality_probe": crit_res,
        "history": history,
    }
    out_file = out_dir / f"results_{arm}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{arm}] Saved -> {out_file}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Organos-WM v1 TPU v5e-1 4-arm equal-wall-clock shootout")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", default=["control", "arm_a", "arm_b", "arm_c"], choices=list(ARM_PRESETS))
    ap.add_argument("--wall-clock-minutes", type=float, default=15.0)
    ap.add_argument("--equal-token-mark", type=int, default=120_000_000)
    ap.add_argument("--fixed-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--peak-lr", type=float, default=0.004)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--moe-bias-lr", type=float, default=None)
    ap.add_argument("--wm-num-channels", type=int, default=None)
    ap.add_argument("--run-loop-scaling", action="store_true")
    ap.add_argument("--save-ckpt", action="store_true")
    args = ap.parse_args()

    tcfg = WMTrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        peak_lr=args.peak_lr,
        wall_clock_minutes=args.wall_clock_minutes,
        equal_token_mark=args.equal_token_mark,
        fixed_steps=args.fixed_steps,
        eval_batches_per_domain=args.eval_batches,
        log_every=args.log_every,
        max_steps=args.max_steps,
    )
    overrides: dict[str, Any] = {}
    if args.moe_bias_lr is not None:
        overrides["moe_bias_lr"] = args.moe_bias_lr
    if args.wm_num_channels is not None:
        overrides["wm_num_channels"] = args.wm_num_channels

    summary: dict[str, Any] = {}
    for arm in args.arms:
        summary[arm] = run_arm(
            arm, args.data_dir, args.out_dir, tcfg,
            cfg_overrides=overrides or None,
            run_loop_scaling=args.run_loop_scaling,
            save_ckpt=args.save_ckpt,
        )

    sum_path = args.out_dir / "shootout_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL ARMS COMPLETE -> {sum_path}", flush=True)
    print("\n=== SHOOTOUT SUMMARY (Equal Wall-Clock Final 5-Domain Mean Loss) ===", flush=True)
    for arm, r in summary.items():
        fv = r["final_val"]["mean_5dom"]
        eq = r["equal_token_eval"]["mean_5dom"] if r["equal_token_eval"] else float("nan")
        print(
            f"  {arm:8s}: final_5dom={fv:.4f} ({r['final_tokens']/1e6:5.1f}M tok @ {r['tok_per_sec']/1e3:5.1f}k tok/s) "
            f"| eq_tok_5dom={eq:.4f} | skips={r['skips']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
