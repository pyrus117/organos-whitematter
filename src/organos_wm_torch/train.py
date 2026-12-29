"""PyTorch ROCm/CUDA Trainer & 250M-Class Scale-Up Runner for Organos-WM.

Features:
- Microbatch gradient accumulation (exact 32,768 tok/step inside 15 GB RX 9060 XT VRAM).
- Annealed synthetic KV-eviction training (12% -> 0% over final 25% cooldown).
- DeepSeek-V3 MoE load-balancing bias freeze at 80% of steps.
- Rolling auto-resume checkpointing (`latest_ckpt.pt` + final `final_ckpt.pt`).
- Full diagnostics: 5-domain val, KV-eviction carry/swap (4x512 & 4x256), Cyclic-vs-AR parity,
  Wide Cortex TVD domain specialization, and Criticality Probe (sigma_cond, sigma_mr, 1/f^alpha, tau).
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from organos_wm_torch.config import PRESETS, WMTorchConfig, WMTorchTrainConfig, get_preset_config, validate_resume_cfg
from organos_wm_torch.dist import (
    DistContext,
    all_reduce_mean_dict,
    all_reduce_mean_scalar,
    destroy_dist,
    init_dist,
    shard_batch_for_rank,
    sync_barrier,
    validate_ddp_batch_size,
)
from organos_wm_torch.limbic import current_beta, effective_lif_kappa, limbic_state_dim
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers, lr_schedule_linear, set_optimizers_lr

DOMAINS = ("fineweb", "philosophy", "code", "math", "books")


def sample_train_batch(
    stream: np.memmap,
    *,
    step: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    max_start = len(stream) - (seq_len + 1)
    rng = np.random.default_rng([int(seed), int(step)])
    starts = rng.integers(0, max_start, size=batch_size, dtype=np.int64)
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]
    buf = np.asarray(stream[starts[:, None] + offsets], dtype=np.int64)
    return buf[:, :-1], buf[:, 1:]


def load_val_windows(val_path: Path, batch_size: int, seq_len: int, n_batches: int) -> list[tuple[np.ndarray, np.ndarray]]:
    arr = np.memmap(val_path, dtype=np.uint16, mode="r")
    stride = seq_len
    total_windows = min(n_batches * batch_size, (len(arr) - 1) // stride)
    n_full_batches = max(1, total_windows // batch_size)
    batches: list[tuple[np.ndarray, np.ndarray]] = []
    for bi in range(n_full_batches):
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for j in range(batch_size):
            idx = (bi * batch_size + j) * stride
            chunk = np.asarray(arr[idx : idx + seq_len + 1], dtype=np.int64)
            xs[j] = chunk[:-1]
            ys[j] = chunk[1:]
        batches.append((xs, ys))
    return batches


def load_long_docs(val_path: Path, eot_id: int, need_len: int, max_docs: int = 32) -> np.ndarray:
    arr = np.asarray(np.memmap(val_path, dtype=np.uint16, mode="r"), dtype=np.int64)
    eots = np.flatnonzero(arr == int(eot_id))
    starts = np.concatenate([[0], eots + 1])
    ends = np.concatenate([eots, [len(arr)]])
    docs = []
    for s, e in zip(starts, ends):
        if (e - s) >= need_len:
            docs.append(arr[s : s + need_len])
            if len(docs) >= max_docs:
                break
    if not docs:
        raise RuntimeError(f"No documents >= {need_len} tokens found in {val_path}")
    return np.stack(docs, axis=0)


@torch.no_grad()
def run_eval_domains(
    model: OrganosWMModel,
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    device: torch.device,
    *,
    disable_limbic_slow: bool = False,
    mc_draws: int = 8,
) -> dict[str, float]:
    model.eval()
    is_diff = model.cfg.diffusion_mode == "block_mdlm"
    out: dict[str, float] = {}
    vals = []
    for dom_i, (dom, batches) in enumerate(val_sets.items()):
        losses = []
        gen = torch.Generator(device=device).manual_seed(1000 + dom_i) if is_diff else None
        for x_np, y_np in batches:
            xj = torch.from_numpy(x_np).to(device, non_blocking=True)
            yj = torch.from_numpy(y_np).to(device, non_blocking=True)
            if is_diff:
                draw_losses = []
                for _ in range(max(1, int(mc_draws))):
                    loss, _, _ = model.compute_loss_and_diags(
                        xj, yj, disable_limbic_slow=disable_limbic_slow, generator=gen
                    )
                    draw_losses.append(float(loss.item()))
                losses.append(float(np.mean(draw_losses)))
            else:
                loss, _, _ = model.compute_loss_and_diags(xj, yj, disable_limbic_slow=disable_limbic_slow)
                losses.append(float(loss.item()))
        m = float(np.mean(losses))
        out[dom] = m
        vals.append(m)
    out["mean_5dom"] = float(np.mean(vals))
    return out


@torch.no_grad()
def run_eviction_carry_eval(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    seg_len: int = 512,
    n_segs: int = 4,
    n_docs: int = 16,
) -> dict[str, Any]:
    cfg = model.cfg
    if not cfg.use_limbic:
        return {"skipped": True, "reason": "use_limbic=False"}
    model.eval()
    results: dict[str, Any] = {}
    for dom in ("philosophy", "books"):
        p_file = data_dir / f"val_{dom}.bin"
        if not p_file.exists():
            continue
        docs = load_long_docs(p_file, cfg.eot_id, need_len=seg_len * n_segs + 1, max_docs=n_docs)
        b_docs = docs.shape[0]
        # Process in chunks of 8 docs to keep eval VRAM small
        c_all, r_all, s_all = [], [], []
        chunk_b = min(8, b_docs)
        for b0 in range(0, b_docs, chunk_b):
            sub = docs[b0 : b0 + chunk_b]
            bs = sub.shape[0]
            u_zero = torch.zeros((bs, limbic_state_dim(cfg)), device=device, dtype=torch.float32)
            u_carry = u_zero
            for seg in range(n_segs):
                s0 = seg * seg_len
                xs = torch.from_numpy(sub[:, s0 : s0 + seg_len]).to(device)
                ys = torch.from_numpy(sub[:, s0 + 1 : s0 + seg_len + 1]).to(device)
                extra_kw: dict[str, Any] = {}
                if cfg.diffusion_mode == "block_mdlm":
                    gen = torch.Generator(device=device).manual_seed(777 + seg * 31 + b0)
                    mb, tp = model.sample_block_diffusion_noise(xs, generator=gen)
                    extra_kw = {"mask_bool": mb, "t_per_tok": tp}
                lc, u_next, _ = model.compute_loss_and_diags(xs, ys, u_init=u_carry, **extra_kw)
                lr, _, _ = model.compute_loss_and_diags(xs, ys, u_init=u_zero, **extra_kw)
                u_swap = torch.roll(u_carry, shifts=1, dims=0)
                ls, _, _ = model.compute_loss_and_diags(xs, ys, u_init=u_swap, **extra_kw)
                if seg >= 1:
                    c_all.append(float(lc.item()))
                    r_all.append(float(lr.item()))
                    s_all.append(float(ls.item()))
                u_carry = u_next
        c_m, r_m, s_m = float(np.mean(c_all)), float(np.mean(r_all)), float(np.mean(s_all))
        results[dom] = {
            "n_docs": int(b_docs),
            "seg_len": int(seg_len),
            "carried_s24": c_m,
            "reset_s24": r_m,
            "swapped_s24": s_m,
            "eval_carry": r_m - c_m,
            "swap_penalty": s_m - c_m,
        }
    return results


@torch.no_grad()
def run_ar_parity_check(
    model: OrganosWMModel,
    val_file: Path,
    device: torch.device,
    seq_len: int = 128,
    batch_size: int = 4,
) -> dict[str, float]:
    cfg = model.cfg
    if cfg.kv_mode != "cyclic_wm":
        return {"skipped": 1.0}
    model.eval()
    arr = np.memmap(val_file, dtype=np.uint16, mode="r")
    xs = np.stack([np.asarray(arr[i * seq_len : (i + 1) * seq_len], dtype=np.int64) for i in range(batch_size)], axis=0)
    ys = np.stack([np.asarray(arr[i * seq_len + 1 : (i + 1) * seq_len + 1], dtype=np.int64) for i in range(batch_size)], axis=0)
    xj = torch.from_numpy(xs).to(device)
    yj = torch.from_numpy(ys).to(device)

    h_tr, _, _ = model.forward_hidden(xj, n_nograd_passes_override=cfg.wm_nograd_passes, n_grad_passes_override=cfg.wm_grad_passes)
    l_tr = float(model.chunked_cross_entropy(h_tr, yj)[0].item())

    h_6, _, _ = model.forward_hidden(xj, n_nograd_passes_override=6, n_grad_passes_override=0)
    l_6 = float(model.chunked_cross_entropy(h_6, yj)[0].item())

    h_ar = model.forward_hidden_autoregressive_exact(xj)
    l_ar = float(model.chunked_cross_entropy(h_ar, yj)[0].item())

    ppl_tr, ppl_6, ppl_ar = math.exp(l_tr), math.exp(l_6), math.exp(l_ar)
    return {
        "train_passes": int(cfg.wm_nograd_passes + cfg.wm_grad_passes),
        "loss_cyc_train": l_tr,
        "loss_cyc6": l_6,
        "loss_ar": l_ar,
        "ppl_cyc_train": ppl_tr,
        "ppl_ar": ppl_ar,
        "rel_ppl_gap_pct": 100.0 * abs(ppl_tr - ppl_ar) / max(ppl_ar, 1e-8),
        "rel_ppl_gap6_pct": 100.0 * abs(ppl_6 - ppl_ar) / max(ppl_ar, 1e-8),
    }


@torch.no_grad()
def run_domain_expert_probe(
    model: OrganosWMModel,
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    device: torch.device,
    max_batches: int = 4,
) -> dict[str, Any]:
    cfg = model.cfg
    if cfg.wide_mode != "moe":
        return {"skipped": True, "reason": f"wide_mode={cfg.wide_mode}"}
    model.eval()
    n_wide = cfg.n_wide_cortex
    dom_loads: list[dict[str, np.ndarray]] = [{} for _ in range(n_wide)]
    base_losses, no_lim_losses = {}, {}
    for dom, batches in val_sets.items():
        loads_per_layer: list[list[np.ndarray]] = [[] for _ in range(n_wide)]
        bls, nls = [], []
        for x_np, y_np in batches[:max_batches]:
            xj = torch.from_numpy(x_np).to(device)
            yj = torch.from_numpy(y_np).to(device)
            bl, _, diags = model.compute_loss_and_diags(xj, yj)
            bls.append(float(bl.item()))
            for i in range(n_wide):
                loads_per_layer[i].append(diags[f"wide_loads_l{i}"].cpu().numpy().astype(np.float64))
            if cfg.use_limbic:
                nl, _, _ = model.compute_loss_and_diags(xj, yj, disable_limbic_moe_bias=True)
                nls.append(float(nl.item()))
        for i in range(n_wide):
            dom_loads[i][dom] = np.mean(loads_per_layer[i], axis=0)
        base_losses[dom] = float(np.mean(bls))
        if nls:
            no_lim_losses[dom] = float(np.mean(nls))

    doms = list(val_sets.keys())
    def _mean_tvd(dmap):
        ds = [float(0.5 * np.sum(np.abs(dmap[doms[i]] - dmap[doms[j]]))) for i in range(len(doms)) for j in range(i + 1, len(doms))]
        return float(np.mean(ds)) if ds else 0.0

    out: dict[str, Any] = {
        f"tvd_domain_spec_l{i}": _mean_tvd(dom_loads[i]) for i in range(n_wide)
    }
    if no_lim_losses:
        out["ablation_no_limbic_moe_bias_delta"] = float(np.mean(list(no_lim_losses.values())) - np.mean(list(base_losses.values())))
    if cfg.diffusion_mode == "block_mdlm" and val_sets:
        # Measure noise-level expert specialization: high-noise (t=0.85) vs low-noise (t=0.15)
        first_batches = next(iter(val_sets.values()))[:max_batches]
        hi_loads: list[list[np.ndarray]] = [[] for _ in range(n_wide)]
        lo_loads: list[list[np.ndarray]] = [[] for _ in range(n_wide)]
        gen_n = torch.Generator(device=device).manual_seed(999)
        for x_np, y_np in first_batches:
            xj = torch.from_numpy(x_np).to(device)
            yj = torch.from_numpy(y_np).to(device)
            _, _, d_hi = model.compute_loss_and_diags(xj, yj, fixed_t=0.85, generator=gen_n)
            _, _, d_lo = model.compute_loss_and_diags(xj, yj, fixed_t=0.15, generator=gen_n)
            for i in range(n_wide):
                hi_loads[i].append(d_hi[f"wide_loads_l{i}"].cpu().numpy().astype(np.float64))
                lo_loads[i].append(d_lo[f"wide_loads_l{i}"].cpu().numpy().astype(np.float64))
        for i in range(n_wide):
            out[f"tvd_noise_spec_l{i}"] = float(0.5 * np.sum(np.abs(np.mean(hi_loads[i], axis=0) - np.mean(lo_loads[i], axis=0))))
    return out


def _psd_slope(arr: np.ndarray) -> float:
    x = arr.astype(np.float64) - np.mean(arr.astype(np.float64), axis=1, keepdims=True)
    spec = np.abs(np.fft.rfft(x, axis=1)) ** 2
    p_mean = np.mean(spec, axis=(0, 2))
    f_hi = min(len(p_mean) - 1, max(16, arr.shape[1] // 4))
    freqs = np.arange(2, f_hi, dtype=np.float64)
    vals = np.maximum(p_mean[2:f_hi], 1e-18)
    slope, _ = np.polyfit(np.log10(freqs), np.log10(vals), 1)
    return float(-slope)


def _avalanche_and_branching(activity: np.ndarray) -> dict[str, float]:
    a = activity.astype(np.float64)
    a_cur = a[:, :-1].reshape(-1)
    a_nxt = a[:, 1:].reshape(-1)
    pos = a_cur > 0.0
    sigma_cond = float(np.mean(a_nxt[pos] / a_cur[pos])) if np.any(pos) else 0.0
    var_c = float(np.var(a_cur))
    sigma_mr = float(np.cov(a_cur, a_nxt)[0, 1] / var_c) if var_c > 1e-12 else 0.0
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
    return {"branching_sigma_cond": round(sigma_cond, 4), "branching_sigma_mr": round(sigma_mr, 4), "n_avalanches": int(len(s_arr))}


@torch.no_grad()
def run_criticality_probe(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    n_docs: int = 8,
) -> dict[str, Any]:
    cfg = model.cfg
    model.eval()
    out: dict[str, Any] = {}
    p_file = data_dir / "val_philosophy.bin"
    if not p_file.exists():
        p_file = data_dir / "val_fineweb.bin"
    docs = load_long_docs(p_file, cfg.eot_id, need_len=cfg.seq_len, max_docs=n_docs)
    xj = torch.from_numpy(docs[:, : cfg.seq_len]).to(device)

    if cfg.kv_mode != "cyclic_wm":
        _, _, d_loop = model.forward_hidden(xj[:2], n_loop_passes_override=5, return_loop_hiddens=True)
        ls = d_loop["_loop_states"].float().cpu().numpy()
        deltas = [float(np.sqrt(np.mean((ls[r + 1] - ls[r]) ** 2))) for r in range(ls.shape[0] - 1)]
        out["loop_delta_rms"] = [round(v, 4) for v in deltas]
        out["loop_contraction_ratios"] = [round(deltas[r + 1] / max(deltas[r], 1e-9), 4) for r in range(len(deltas) - 1)]

    if not cfg.use_limbic or model.limbic is None:
        return out

    lim = model.limbic
    beta = current_beta(lim.decay_log).detach().cpu().numpy().astype(np.float64)
    lo = math.log(1.0 - cfg.limbic_beta_max)
    hi = math.log(1.0 - cfg.limbic_beta_min)
    init_dl = np.linspace(hi, lo, len(beta), dtype=np.float64)
    cur_dl = lim.decay_log.detach().float().cpu().numpy().astype(np.float64)
    out["beta_spectrum"] = {
        "min": round(float(np.min(beta)), 5),
        "p10": round(float(np.percentile(beta, 10)), 5),
        "median": round(float(np.median(beta)), 5),
        "p90": round(float(np.percentile(beta, 90)), 5),
        "max": round(float(np.max(beta)), 5),
        "frac_gt_099": round(float(np.mean(beta > 0.99)), 4),
        "mean_decay_log_shift": round(float(np.mean(cur_dl - init_dl)), 4),
        "slow_scale": round(float(lim.slow_scale.item()), 4),
    }
    if lim.is_lif:
        th = torch.nn.functional.softplus(lim.lif_theta.detach().float()).cpu().numpy().astype(np.float64)
        b2 = current_beta(lim.decay_log2).detach().cpu().numpy().astype(np.float64)
        out["lif_params"] = {
            "theta_mean": round(float(np.mean(th)), 4),
            "theta_std": round(float(np.std(th)), 4),
            "kappa": round(float(effective_lif_kappa(lim.lif_kappa.detach(), lim.cfg.limbic_kappa_bound).item()), 4),
            "lat_scale": round(float(lim.lat_scale.item()), 4),
            "beta2_median": round(float(np.median(b2)), 4),
        }

    # Collect traces in chunks of 4 docs to stay lean on VRAM
    u_parts, z_parts, pf_parts = [], [], []
    for b0 in range(0, xj.shape[0], 4):
        sub_x = xj[b0 : b0 + 4]
        if cfg.diffusion_mode == "block_mdlm":
            mb, tp = model.sample_block_diffusion_noise(sub_x, fixed_t=0.5)
            _, _, d_tr = model.forward_hidden_block_diffusion(sub_x, mb, tp, return_limbic_traces=True)
        else:
            _, _, d_tr = model.forward_hidden(sub_x, return_limbic_traces=True)
        u_parts.append(d_tr["_trace_u_seq"].float().cpu().numpy())
        z_parts.append(d_tr["_trace_z_slow"].float().cpu().numpy())
        if "_trace_p_fire" in d_tr:
            pf_parts.append(d_tr["_trace_p_fire"].float().cpu().numpy())

    u_tr = np.concatenate(u_parts, axis=0)
    z_tr = np.concatenate(z_parts, axis=0)
    out["psd_alpha_u"] = round(_psd_slope(u_tr), 4)
    out["psd_alpha_z"] = round(_psd_slope(z_tr), 4)
    z_rms = np.sqrt(np.mean(z_tr ** 2, axis=(0, 1), keepdims=True)) + 1e-8
    act_z = np.sum(np.abs(z_tr) > (2.0 * z_rms), axis=-1)
    out["z_firing_criticality"] = _avalanche_and_branching(act_z)
    if pf_parts:
        pf = np.concatenate(pf_parts, axis=0)
        out["lif_fire_rate_mean"] = round(float(np.mean(pf)), 4)
        out["lif_fire_rate_std"] = round(float(np.std(pf)), 4)
        out["lif_spike_criticality"] = _avalanche_and_branching(np.sum(pf > 0.5, axis=-1))
    return out


@torch.no_grad()
def run_interoception_and_calibration_probe(
    model: OrganosWMModel,
    val_sets: dict[str, list[tuple[np.ndarray, np.ndarray]]],
    device: torch.device,
    max_batches: int = 4,
) -> dict[str, Any]:
    """Measure calibration (ECE, top1-Brier), post-high-entropy/surprise recovery, and interoception ablation/swap."""
    cfg = model.cfg
    if cfg.diffusion_mode == "block_mdlm":
        return {"skipped": True, "reason": "block_mdlm"}
    model.eval()
    cap = float(cfg.logit_softcap)
    w_head = model.head.to(torch.bfloat16 if cfg.compute_dtype == "bfloat16" else torch.float32)

    all_nll, all_conf, all_corr, all_prev_ent, all_prev_surp = [], [], [], [], []
    base_losses, dis_losses, swap_losses = [], [], []

    for dom, batches in val_sets.items():
        for x_np, y_np in batches[:max_batches]:
            xj = torch.from_numpy(x_np).to(device)
            yj = torch.from_numpy(y_np).to(device)
            h_fin, _, diags = model.forward_hidden(xj)
            b, t, d = h_fin.shape
            # Chunked logits -> exact per-token NLL, entropy, confidence, correctness
            nll_rows, ent_rows, conf_rows, corr_rows = [], [], [], []
            hf = h_fin.reshape(b * t, d)
            yf = yj.reshape(b * t)
            chunk = min(int(cfg.ce_chunk_tokens), b * t)
            for s0 in range(0, b * t, chunk):
                s1 = min(b * t, s0 + chunk)
                raw = torch.matmul(hf[s0:s1], w_head).float()
                logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
                log_p = torch.nn.functional.log_softmax(logits, dim=-1)
                p = log_p.exp()
                nll_c = -log_p.gather(-1, yf[s0:s1].unsqueeze(-1)).squeeze(-1)
                ent_c = -(p * log_p).sum(dim=-1)
                conf_c, pred_c = p.max(dim=-1)
                corr_c = (pred_c == yf[s0:s1]).float()
                nll_rows.append(nll_c.cpu())
                ent_rows.append(ent_c.cpu())
                conf_rows.append(conf_c.cpu())
                corr_rows.append(corr_c.cpu())
            nll_bt = torch.cat(nll_rows).view(b, t).numpy()
            ent_bt = torch.cat(ent_rows).view(b, t).numpy()
            conf_bt = torch.cat(conf_rows).view(b, t).numpy()
            corr_bt = torch.cat(corr_rows).view(b, t).numpy()

            # Token t's NLL paired with previous step (t-1)'s entropy & surprise!
            all_nll.append(nll_bt[:, 1:].reshape(-1))
            all_conf.append(conf_bt[:, 1:].reshape(-1))
            all_corr.append(corr_bt[:, 1:].reshape(-1))
            all_prev_ent.append(ent_bt[:, :-1].reshape(-1))
            all_prev_surp.append(nll_bt[:, :-1].reshape(-1))

            if cfg.use_interoception:
                base_losses.append(float(np.mean(nll_bt)))
                ld, _, _ = model.compute_loss_and_diags(xj, yj, disable_interoception=True)
                ls, _, _ = model.compute_loss_and_diags(xj, yj, swap_interoception=True)
                dis_losses.append(float(ld.item()))
                swap_losses.append(float(ls.item()))

    nll = np.concatenate(all_nll)
    conf = np.concatenate(all_conf)
    corr = np.concatenate(all_corr)
    prev_ent = np.concatenate(all_prev_ent)
    prev_surp = np.concatenate(all_prev_surp)

    # 10-bin ECE & top-1 Brier
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < 9 else conf <= edges[i + 1])
        if np.any(m):
            ece += float(np.mean(m) * abs(np.mean(corr[m]) - np.mean(conf[m])))
    brier_top1 = float(np.mean((conf - corr) ** 2))

    # Post-high-uncertainty (top 20% prev entropy) & post-high-surprise (top 20% prev NLL) recovery
    ent_thr = float(np.percentile(prev_ent, 80))
    surp_thr = float(np.percentile(prev_surp, 80))
    out: dict[str, Any] = {
        "top1_acc": round(float(np.mean(corr)), 5),
        "ece_10bin": round(ece, 5),
        "brier_top1": round(brier_top1, 5),
        "nll_post_high_ent_top20": round(float(np.mean(nll[prev_ent >= ent_thr])), 4),
        "nll_post_low_ent_bot80": round(float(np.mean(nll[prev_ent < ent_thr])), 4),
        "nll_post_high_surp_top20": round(float(np.mean(nll[prev_surp >= surp_thr])), 4),
        "nll_post_low_surp_bot80": round(float(np.mean(nll[prev_surp < surp_thr])), 4),
    }
    if cfg.use_interoception and base_losses:
        b_m = float(np.mean(base_losses))
        d_m = float(np.mean(dis_losses))
        s_m = float(np.mean(swap_losses))
        out["intero_base_nll"] = round(b_m, 4)
        out["intero_disable_delta"] = round(d_m - b_m, 5)
        out["intero_swap_penalty"] = round(s_m - b_m, 5)
        out["intero_proj_rms"] = {
            "to_loop": round(float(model.intero_to_loop.detach().float().pow(2).mean().sqrt().item()), 5),
            "to_limbic": round(float(model.intero_to_limbic.detach().float().pow(2).mean().sqrt().item()), 5),
            "to_theme": round(float(model.intero_to_theme.detach().float().pow(2).mean().sqrt().item()), 5) if model.intero_to_theme is not None else 0.0,
        }
    return out


def compute_kv_evict_frac(step: int, total_steps: int, cfg: WMTorchConfig) -> float:
    base = float(cfg.kv_evict_train_frac)
    if base <= 0.0:
        return 0.0
    start_step = int(round(float(cfg.kv_evict_anneal_start) * total_steps))
    if step < start_step:
        return base
    rem = max(1, total_steps - start_step)
    prog = min(1.0, max(0.0, float(step - start_step) / float(rem)))
    return base * (1.0 - prog)


def compute_step_lr(
    step: int,
    tcfg: WMTorchTrainConfig,
    *,
    resume_step: int = 0,
    resume_lr_start: float | None = None,
    resume_lr_ramp_steps: int = 0,
) -> float:
    target_lr = lr_schedule_linear(step, tcfg.total_steps, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio)
    if resume_lr_ramp_steps > 0 and resume_lr_start is not None and step >= resume_step:
        elapsed_resume = step - resume_step
        if elapsed_resume < resume_lr_ramp_steps:
            ramp_end_step = min(tcfg.total_steps - 1, resume_step + resume_lr_ramp_steps)
            ramp_end_lr = lr_schedule_linear(
                ramp_end_step, tcfg.total_steps, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio
            )
            frac = float(elapsed_resume + 1) / float(resume_lr_ramp_steps)
            return float(resume_lr_start) + (ramp_end_lr - float(resume_lr_start)) * frac
    return target_lr


def run_preset(
    preset: str,
    data_dir: Path,
    out_dir: Path,
    tcfg: WMTorchTrainConfig,
    cfg_overrides: dict[str, Any] | None = None,
    *,
    bench_only: bool = False,
    resume: bool = True,
    compile_trunk: bool = False,
    resume_lr_ramp_steps: int = 0,
    resume_lr_start: float | None = None,
    dist_ctx: DistContext | None = None,
) -> dict[str, Any]:
    ctx = dist_ctx if dist_ctx is not None else DistContext()
    accum = validate_ddp_batch_size(tcfg.batch_size, tcfg.micro_batch_size, ctx.world_size)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{ctx.local_rank}" if ctx.distributed else "cuda")
    else:
        device = torch.device("cpu")
    torch.manual_seed(tcfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(tcfg.seed)
        torch.cuda.reset_peak_memory_stats(device)

    cfg = get_preset_config(preset, **(cfg_overrides or {}))
    if ctx.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = OrganosWMModel(cfg).to(device)
    p_counts = raw_model.param_counts()
    opts = build_optimizers(raw_model, tcfg)

    toks_per_step = tcfg.batch_size * cfg.seq_len

    if ctx.is_main:
        print(f"\n{'='*76}", flush=True)
        print(
            f"[PRESET: {preset}] dev={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'} "
            f"kv={cfg.kv_mode}(k={cfg.wm_num_channels}, g={cfg.wm_cyclic_groups}) "
            f"limbic={cfg.use_limbic}({cfg.limbic_tap}/{cfg.limbic_mode}) "
            f"wide={cfg.wide_n_experts}x{cfg.wide_expert_dim}(k={cfg.wide_top_k}) "
            f"T={cfg.seq_len} bs={tcfg.batch_size}(micro={tcfg.micro_batch_size}x{accum}x{ctx.world_size}r)",
            flush=True,
        )
        print(f"[PRESET: {preset}] params={p_counts}", flush=True)

    stream = np.memmap(data_dir / "shard_0000.bin", dtype=np.uint16, mode="r")

    if bench_only:
        if ctx.distributed:
            ddp_kwargs: dict[str, Any] = {}
            if device.type == "cuda":
                ddp_kwargs["device_ids"] = [ctx.local_rank]
                ddp_kwargs["output_device"] = ctx.local_rank
            train_model: torch.nn.Module = DDP(raw_model, **ddp_kwargs)
        else:
            train_model = raw_model
        train_model.train()
        times = []
        last_loss = float("nan")
        for s in range(12):
            t0 = time.perf_counter()
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            xb_full, yb_full = sample_train_batch(stream, step=s, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
            xb_local, yb_local = shard_batch_for_rank(xb_full, yb_full, ctx.rank, ctx.world_size)
            step_loss = 0.0
            for m in range(accum):
                x_m = torch.from_numpy(xb_local[m * tcfg.micro_batch_size : (m + 1) * tcfg.micro_batch_size]).to(device, non_blocking=True)
                y_m = torch.from_numpy(yb_local[m * tcfg.micro_batch_size : (m + 1) * tcfg.micro_batch_size]).to(device, non_blocking=True)
                sync_ctx = train_model.no_sync() if (ctx.distributed and m < accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    loss_m, _, diags_m = train_model(x_m, y_m, kv_evict_frac_active=cfg.kv_evict_train_frac)
                    (loss_m / float(accum)).backward()
                step_loss += float(loss_m.item()) / float(accum)
            step_loss = all_reduce_mean_scalar(step_loss, device, ctx)
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip).item())
            set_optimizers_lr(opts, lr_schedule_linear(s, tcfg.total_steps, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio))
            for opt in opts:
                opt.step()
            raw_model.post_step_constraints_()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            last_loss = step_loss
            if s >= 2:
                times.append(dt)
            if ctx.is_main:
                print(f"  [bench s={s:2d}] loss={step_loss:.4f} gnorm={gnorm:.2f} dt={dt*1000:.1f}ms ({toks_per_step/dt/1e3:.1f}k tok/s)", flush=True)
        sync_barrier(ctx)
        if not ctx.is_main:
            return {}
        med = float(np.median(times))
        peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
        bres = {
            "preset": preset,
            "params": p_counts,
            "median_step_s": round(med, 4),
            "tok_per_sec": round(toks_per_step / med, 1),
            "est_500m_hours": round((500_000_000.0 / (toks_per_step / med)) / 3600.0, 2),
            "peak_vram_mib": round(peak_mib, 1),
            "last_loss": round(last_loss, 4),
            "nan_free": math.isfinite(last_loss),
        }
        print(f"[BENCH RESULT] {json.dumps(bres)}", flush=True)
        return bres

    val_sets = (
        {
            dom: load_val_windows(data_dir / f"val_{dom}.bin", tcfg.eval_batch_size, cfg.seq_len, tcfg.eval_batches_per_domain)
            for dom in DOMAINS
            if (data_dir / f"val_{dom}.bin").exists()
        }
        if ctx.is_main
        else {}
    )

    start_step = 0
    skips = 0
    mid_eval: dict[str, float] | None = None
    history: list[dict[str, float]] = []
    ckpt_path = out_dir / f"latest_{preset}.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "cfg" in ck:
            validate_resume_cfg(ck["cfg"], cfg)
        raw_model.load_state_dict({k.replace("._orig_mod.", "."): v for k, v in ck["model"].items()})
        for opt, st in zip(opts, ck["opts"]):
            opt.load_state_dict(st)
        start_step = int(ck["step"])
        skips = int(ck.get("skips", 0))
        mid_eval = ck.get("mid_eval")
        history = ck.get("history", [])
        if resume_lr_ramp_steps > 0 and resume_lr_start is None and history:
            resume_lr_start = float(history[-1]["lr"])
        ramp_msg = (
            f" (LR ramp {resume_lr_start:.5f} -> schedule over {resume_lr_ramp_steps} steps)"
            if resume_lr_ramp_steps > 0 and resume_lr_start is not None
            else ""
        )
        if ctx.is_main:
            print(f"[{preset}] RESUMED from {ckpt_path} at step {start_step}/{tcfg.total_steps}{ramp_msg}", flush=True)

    if compile_trunk and device.type == "cuda":
        if ctx.is_main:
            print(f"[{preset}] Compiling TrunkBlocks with torch.compile (Inductor/Triton)...", flush=True)
        for i in range(len(raw_model.prelude)):
            raw_model.prelude[i] = torch.compile(raw_model.prelude[i])
        for i in range(len(raw_model.mid)):
            raw_model.mid[i] = torch.compile(raw_model.mid[i])
        for i in range(len(raw_model.loop)):
            raw_model.loop[i] = torch.compile(raw_model.loop[i])

    if ctx.distributed:
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [ctx.local_rank]
            ddp_kwargs["output_device"] = ctx.local_rank
        train_model = DDP(raw_model, **ddp_kwargs)
    else:
        train_model = raw_model

    moe_freeze_step = int(round(0.80 * tcfg.total_steps))
    t_train0 = time.perf_counter()
    eval_pause = 0.0
    last_diags: dict[str, Any] = {}

    for step in range(start_step, tcfg.total_steps):
        train_model.train()
        lr = compute_step_lr(
            step,
            tcfg,
            resume_step=start_step,
            resume_lr_start=resume_lr_start,
            resume_lr_ramp_steps=resume_lr_ramp_steps,
        )
        set_optimizers_lr(opts, lr)
        evict_frac = compute_kv_evict_frac(step, tcfg.total_steps, cfg)

        for opt in opts:
            opt.zero_grad(set_to_none=True)

        xb_full, yb_full = sample_train_batch(stream, step=step, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
        xb_local, yb_local = shard_batch_for_rank(xb_full, yb_full, ctx.rank, ctx.world_size)
        step_loss = 0.0
        sat_sum = 0.0
        loads_acc: dict[str, torch.Tensor] = {}

        for m in range(accum):
            x_m = torch.from_numpy(xb_local[m * tcfg.micro_batch_size : (m + 1) * tcfg.micro_batch_size]).to(device, non_blocking=True)
            y_m = torch.from_numpy(yb_local[m * tcfg.micro_batch_size : (m + 1) * tcfg.micro_batch_size]).to(device, non_blocking=True)
            sync_ctx = train_model.no_sync() if (ctx.distributed and m < accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                loss_m, _, d_m = train_model(x_m, y_m, kv_evict_frac_active=evict_frac)
                (loss_m / float(accum)).backward()
            step_loss += float(loss_m.item()) / float(accum)
            sat_sum += float(d_m["logit_sat_gt15"].item()) / float(accum)
            for i in range(cfg.n_wide_cortex):
                k = f"wide_loads_l{i}"
                if k in d_m:
                    loads_acc[k] = loads_acc[k] + d_m[k].detach() / float(accum) if k in loads_acc else d_m[k].detach() / float(accum)
            last_diags = d_m

        step_loss = all_reduce_mean_scalar(step_loss, device, ctx)
        sat_sum = all_reduce_mean_scalar(sat_sum, device, ctx)
        loads_acc = all_reduce_mean_dict(loads_acc, ctx)

        gnorm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip)
        gnorm = float(gnorm_t.item())
        if math.isfinite(gnorm) and math.isfinite(step_loss):
            for opt in opts:
                opt.step()
            raw_model.post_step_constraints_()
            moe_scale = 1.0 if step < moe_freeze_step else 0.0
            raw_model.update_moe_biases_(loads_acc, bias_lr_scale=moe_scale)
        else:
            skips += 1

        if ctx.is_main and ((step + 1) % tcfg.log_every == 0 or (step + 1) == tcfg.total_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_train0 - eval_pause
            done_steps = (step + 1) - start_step
            tok_seen = (step + 1) * toks_per_step
            tok_s = (done_steps * toks_per_step) / max(elapsed, 1e-6)
            layer_loads = [loads_acc[f"wide_loads_l{i}"] for i in range(cfg.n_wide_cortex) if f"wide_loads_l{i}" in loads_acc]
            if not layer_loads:
                layer_loads = [torch.ones(1, device=device)]
            min_rel = min(float(ld.min() * ld.numel()) for ld in layer_loads)
            msg = (
                f"[{preset}] step {step+1:5d}/{tcfg.total_steps} ({tok_seen/1e6:6.1f}M tok) "
                f"loss={step_loss:.4f} lr={lr:.5f} gnorm={gnorm:.2f} ev={evict_frac:.2f} "
                f"moe_min={min_rel:.2f}x tok/s={tok_s/1e3:.1f}k t={elapsed:.0f}s"
            )
            if cfg.use_limbic and "limbic_slow_rms" in last_diags:
                msg += f" lim_f={float(last_diags['limbic_fast_rms']):.2f} lim_s={float(last_diags['limbic_slow_rms']):.2f}"
            if "limbic_kappa" in last_diags:
                msg += f" kap={float(last_diags['limbic_kappa']):.3f}"
            print(msg, flush=True)
            history.append({
                "step": int(step + 1),
                "tokens": int(tok_seen),
                "train_loss": step_loss,
                "lr": lr,
                "gnorm": gnorm,
                "evict_frac": evict_frac,
                "sat_pct": sat_sum * 100.0,
                "moe_min_load_rel": min_rel,
                "tok_per_sec": tok_s,
                "elapsed_sec": elapsed,
                **({"lif_kappa": float(last_diags["limbic_kappa"])} if "limbic_kappa" in last_diags else {}),
            })

        if ctx.is_main and mid_eval is None and (step + 1) == tcfg.midpoint_eval_step and (step + 1) < tcfg.total_steps:
            te0 = time.perf_counter()
            mid_eval = run_eval_domains(raw_model, val_sets, device)
            eval_pause += time.perf_counter() - te0
            print(f"[{preset}] MIDPOINT EVAL ({(step+1)*toks_per_step/1e6:.1f}M tok): {mid_eval}", flush=True)

        if ctx.is_main and tcfg.ckpt_every > 0 and (step + 1) % tcfg.ckpt_every == 0 and (step + 1) < tcfg.total_steps:
            te0 = time.perf_counter()
            torch.save(
                {
                    "step": step + 1,
                    "preset": preset,
                    "cfg": cfg.to_dict(),
                    "model": {k.replace("._orig_mod.", "."): v for k, v in raw_model.state_dict().items()},
                    "opts": [o.state_dict() for o in opts],
                    "skips": skips,
                    "mid_eval": mid_eval,
                    "history": history,
                },
                ckpt_path,
            )
            eval_pause += time.perf_counter() - te0
            print(f"[{preset}] Saved rolling checkpoint -> {ckpt_path} (step {step+1})", flush=True)

    if not ctx.is_main:
        sync_barrier(ctx)
        return {}

    train_wall_sec = time.perf_counter() - t_train0 - eval_pause
    final_tokens = tcfg.total_steps * toks_per_step
    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    print(f"[{preset}] Running final 5-domain eval...", flush=True)
    val_final = run_eval_domains(raw_model, val_sets, device)
    print(f"[{preset}] FINAL 5-DOMAIN VAL: {val_final}", flush=True)

    val_no_slow = None
    if cfg.use_limbic:
        val_no_slow = run_eval_domains(raw_model, val_sets, device, disable_limbic_slow=True)
        print(f"[{preset}] ABLATION (disable_limbic_slow): mean_5dom={val_no_slow['mean_5dom']:.4f} (delta={val_no_slow['mean_5dom']-val_final['mean_5dom']:+.4f})", flush=True)

    eviction_512 = run_eviction_carry_eval(raw_model, data_dir, device, seg_len=512, n_segs=4, n_docs=16)
    print(f"[{preset}] KV-EVICTION CARRY (4x512): {eviction_512}", flush=True)

    ar_parity = run_ar_parity_check(raw_model, data_dir / "val_fineweb.bin", device, seq_len=128, batch_size=4)
    print(f"[{preset}] CYCLIC vs AR PARITY: {ar_parity}", flush=True)

    expert_probe = run_domain_expert_probe(raw_model, val_sets, device)
    print(f"[{preset}] WIDE CORTEX PROBE: {expert_probe}", flush=True)

    crit_res = run_criticality_probe(raw_model, data_dir, device, n_docs=8)
    print(f"[{preset}] CRITICALITY PROBE: {crit_res}", flush=True)

    intero_res = run_interoception_and_calibration_probe(raw_model, val_sets, device, max_batches=4)
    print(f"[{preset}] INTEROCEPTION & CALIBRATION PROBE: {intero_res}", flush=True)

    # Save final weights-only checkpoint (lean ~460 MB in bf16!) and remove bulky rolling optimizer ckpt
    final_ckpt = out_dir / f"final_{preset}_bf16.pt"
    torch.save(
        {
            "preset": preset,
            "cfg": cfg.to_dict(),
            "model_bf16": {
                k.replace("._orig_mod.", "."): (v.bfloat16().cpu() if v.is_floating_point() else v.cpu())
                for k, v in raw_model.state_dict().items()
            },
        },
        final_ckpt,
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[{preset}] Saved final bf16 checkpoint -> {final_ckpt}", flush=True)

    res = {
        "preset": preset,
        "cfg": cfg.to_dict(),
        "train_cfg": tcfg.to_dict(),
        "params": p_counts,
        "train_wall_sec": train_wall_sec,
        "final_tokens": final_tokens,
        "tok_per_sec": final_tokens / max(train_wall_sec, 1e-6),
        "peak_vram_mib": round(peak_mib, 1),
        "skips": skips,
        "loop_gains": [round(float(x), 4) for x in raw_model.loop_gain.detach().cpu().tolist()],
        "midpoint_eval": mid_eval,
        "final_val": val_final,
        "ablation_no_limbic_slow": val_no_slow,
        "eviction_carry_512": eviction_512,
        "ar_parity": ar_parity,
        "expert_probe": expert_probe,
        "criticality_probe": crit_res,
        "interoception_probe": intero_res,
        "history": history,
    }
    out_file = out_dir / f"results_{preset}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{preset}] Saved -> {out_file}", flush=True)
    sync_barrier(ctx)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Organos-WM PyTorch ROCm/CUDA 250M-Class Scale-Up Trainer")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--presets", nargs="+", default=["apex_250m_64exp"], choices=list(PRESETS))
    ap.add_argument("--total-steps", type=int, default=15258)
    ap.add_argument("--midpoint-step", type=int, default=7629)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch-size", type=int, default=2)
    ap.add_argument("--peak-lr", type=float, default=0.003)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=4)
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--compile-trunk", action="store_true")
    ap.add_argument("--resume-lr-ramp-steps", type=int, default=0)
    ap.add_argument("--resume-lr-start", type=float, default=None)
    args = ap.parse_args()

    tcfg = WMTorchTrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        peak_lr=args.peak_lr,
        total_steps=args.total_steps,
        midpoint_eval_step=args.midpoint_step,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        eval_batches_per_domain=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
    )

    dist_ctx = init_dist()
    try:
        summary = {}
        for preset in args.presets:
            summary[preset] = run_preset(
                preset, args.data_dir, args.out_dir, tcfg,
                bench_only=args.bench_only,
                resume=not args.no_resume,
                compile_trunk=args.compile_trunk,
                resume_lr_ramp_steps=args.resume_lr_ramp_steps,
                resume_lr_start=args.resume_lr_start,
                dist_ctx=dist_ctx,
            )
        if not args.bench_only and dist_ctx.is_main:
            sum_path = args.out_dir / "shootout_summary.json"
            sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"\nALL PRESETS COMPLETE -> {sum_path}", flush=True)
    finally:
        destroy_dist(dist_ctx)


if __name__ == "__main__":
    main()
