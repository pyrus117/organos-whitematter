"""Phase 1 Trainer & Evaluator for Organos Limbic Layer on Frozen LiquidAI/LFM3-Omni-2B.

Supports all Phase 1 & Option A arms:
  - `carried`:              HybridAssociativeLimbic, reset_every=0 (use --persist-mode for L_persist)
  - `segment_reset`:        HybridAssociativeLimbic, reset_every=512 (Control C2)
  - `stateless`:            HybridAssociativeLimbic, stateless=True (Control C1)
  - `dense_leaky`:          DenseLeakyLimbic, reset_every=0 (Control C4)
  - `dual_leaky`:           DualPathLeakyLimbic, reset_every=0 (Option A carried)
  - `dual_leaky_reset`:     DualPathLeakyLimbic, reset_every=512 (Option A C2_dual_reset)
  - `dual_leaky_stateless`: DualPathLeakyLimbic, stateless=True (Option A C1_dual_stateless)

Enforces every Phase 1 hard-stop guard:
  - BOS attention sink pinned at pos 0, stripped before Limbic, never perturbed by injection
  - Step-0 bit-exact gate=0 identity assertion against stock LFM3-Omni-2B
  - Calibration strictly on last 16 reserved streams (segmented BOS-pinned h_10)
  - F10 handover equivalence assert (|split_(1+3) - single_pass| < 1e-5)
  - Work-clustered 1,000x bootstrap CIs on philosophy_ethics_val_work_ids.npy
  - Bar 5 swap-segment control, Bar 6 lateral ablations, OOD FineWeb eval, Bar 7 chat NLL
  - Atomic trainable-only checkpointing (~15 MB) + seamless --resume
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from organos.config import ModelConfig
from organos.lfm3 import Lfm3Backbone, Lfm3OrganosLM
from organos.limbic import DualPathLeakyLimbic, HybridAssociativeLimbic, build_limbic


def cluster_bootstrap_ci(
    doc_deltas: np.ndarray,
    work_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """1,000x bootstrap CI resampling by whole work (cluster)."""
    rng = np.random.default_rng(seed)
    n = len(doc_deltas)
    mean = float(doc_deltas.mean())
    if work_ids is None:
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = doc_deltas[idx].mean(axis=1)
    else:
        uniq = np.unique(work_ids)
        # Group indices by work_id
        groups = [doc_deltas[work_ids == w] for w in uniq]
        n_w = len(groups)
        if all(len(g) == 1 for g in groups):
            # Fast path when every stream is a distinct work (e.g. 211 streams / 211 works)
            idx = rng.integers(0, n, size=(n_boot, n))
            boots = doc_deltas[idx].mean(axis=1)
        else:
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                pick = rng.integers(0, n_w, size=n_w)
                vals = np.concatenate([groups[p] for p in pick])
                boots[b] = vals.mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi)}


def beta_third_health(limbic: nn.Module) -> dict[str, Any]:
    """Summarize timescale health across fast/mid/slow beta thirds for Hybrid or DualPathLeaky."""
    if isinstance(limbic, DualPathLeakyLimbic):
        if limbic.stateless or limbic.n_slow == 0:
            return {
                "n_fast": limbic.n_fast,
                "n_slow": limbic.n_slow,
                "slow_scale": round(float(limbic.slow_scale.item()), 5),
                "stateless": bool(limbic.stateless),
            }
        with torch.no_grad():
            beta = limbic.current_beta().detach().float().cpu().numpy()
            assert limbic.w_out_slow is not None
            col_norm = limbic.w_out_slow.weight.detach().float().norm(dim=0).cpu().numpy()
            order = np.argsort(beta)
            n = len(beta)
            t1, t2 = n // 3, (2 * n) // 3
            out: dict[str, Any] = {
                "n_fast": limbic.n_fast,
                "n_slow": limbic.n_slow,
                "query_rank": limbic.query_rank,
                "slow_scale": round(float(limbic.slow_scale.item()), 5),
            }
            for name, sl in [("fast", order[:t1]), ("mid", order[t1:t2]), ("slow", order[t2:])]:
                b = beta[sl]
                cn = col_norm[sl]
                out[name] = {
                    "beta_range": [round(float(b.min()), 5), round(float(b.max()), 5)],
                    "w_out_col_norm_mean": round(float(cn.mean()), 5),
                }
            return out

    if not isinstance(limbic, HybridAssociativeLimbic) or limbic.stateless:
        return {}
    with torch.no_grad():
        beta = limbic.current_beta().detach().float().cpu().numpy()
        ema = limbic.ema_rate.detach().float().cpu().numpy()
        theta = limbic.theta.detach().float().cpu().numpy()
        order = np.argsort(beta)
        n = len(beta)
        t1, t2 = n // 3, (2 * n) // 3
        out = {}
        for name, sl in [("fast", order[:t1]), ("mid", order[t1:t2]), ("slow", order[t2:])]:
            e = ema[sl]
            th = theta[sl]
            b = beta[sl]
            out[name] = {
                "beta_range": [round(float(b.min()), 5), round(float(b.max()), 5)],
                "ema_mean": round(float(e.mean()), 5),
                "theta_mean": round(float(th.mean()), 4),
                "dead": int((e < 0.002).sum()),
                "hyper": int((e > 0.30).sum()),
            }
        return out


@torch.no_grad()
def evaluate_corpus(
    model: Lfm3OrganosLM,
    arr: np.ndarray,
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    batch_docs: int = 4,
    device: torch.device,
    work_ids: np.ndarray | None = None,
    run_swap: bool = True,
    run_ablations: bool = False,
    check_f10_handover: bool = False,
) -> dict[str, Any]:
    """Run matched split-(1+3) self, reset, zero, swap-seg, and optional lateral ablations."""
    was_training = model.training
    model.eval()
    try:
        n_docs = arr.shape[0]
        stream_len = seg_len * n_seg
        can_carry = not getattr(model.limbic, "stateless", False)

        seg_zero = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_reset = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_self = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_swap = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_no_fast = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_no_wlat = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_no_slow = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_no_query = np.zeros((n_docs, n_seg), dtype=np.float64)

        f10_max_diff = 0.0
        for start in range(0, n_docs, batch_docs):
            end = min(n_docs, start + batch_docs)
            batch = torch.from_numpy(arr[start:end, : stream_len + 1].astype(np.int64)).to(device)
            inp = batch[:, :-1]
            tgt = batch[:, 1:]
            b_cur = inp.shape[0]
            tgt_seg = tgt.reshape(b_cur * n_seg, seg_len)
            bos_off = 1 if model.prepend_bos else 0

            # Extract frozen prefix ONCE at fixed batch size (b_cur * n_seg) -> zero bf16 batch-size drift & 3x faster eval!
            hs_raw, hs_doc = model.extract_segmented_tap(inp, seg_len=seg_len)

            def score_theme(theme_t: torch.Tensor | None) -> np.ndarray:
                if theme_t is None:
                    proj_seg = torch.zeros((b_cur * n_seg, seg_len, model.d_model), device=device, dtype=torch.float32)
                else:
                    proj_seg = model.theme_proj(theme_t.to(model.theme_proj.weight.dtype)).reshape(
                        b_cur * n_seg, seg_len, model.d_model
                    )
                h_doc, _ = model._run_suffix(hs_raw, proj_seg, bos_off=bos_off, compute_aux=False)
                per_tok = model.backbone.segment_cross_entropy_fp32(h_doc, tgt_seg).reshape(b_cur, n_seg, seg_len)
                return per_tok.mean(dim=2).detach().cpu().numpy()

            # 1. Zero baseline (exact stock LFM3-Omni-2B 512-window)
            seg_zero[start:end] = score_theme(None)

            # 2. Segment-reset evaluation (independent 512-token segments, zero cross-seg carry)
            th_reset_chunks = [
                model.limbic(hs_doc[:, s * seg_len : (s + 1) * seg_len, :], compute_aux=False, state=None)[0]
                for s in range(n_seg)
            ]
            seg_reset[start:end] = score_theme(torch.cat(th_reset_chunks, dim=1))

            # 3. Matched split-(1+3) carried evaluation (exact handover from seg0 -> segs 1..3)
            if can_carry:
                th_s0, aux_s0 = model.limbic(hs_doc[:, :seg_len, :], compute_aux=False, state=None, return_state=True)
                st0 = aux_s0["state"]
                th_s13, _ = model.limbic(hs_doc[:, seg_len:, :], compute_aux=False, state=st0, return_state=False)
                th_self = torch.cat([th_s0, th_s13], dim=1)
                seg_self[start:end] = score_theme(th_self)

                if check_f10_handover and start == 0 and getattr(model.limbic, "reset_every", 0) == 0:
                    th_full, _ = model.limbic(hs_doc, compute_aux=False, return_state=True)
                    diff = float((th_full - th_self).abs().max().item())
                    f10_max_diff = max(f10_max_diff, diff)
                    if diff > 1e-5:
                        raise RuntimeError(f"F10 handover mismatch: max |single_pass - split_(1+3)| = {diff:.6e}")

                # 4. Bar 5 Swap-Segment control (roll st0 across batch so doc i gets doc (i-1)'s state)
                if run_swap and b_cur > 1:
                    st0_swap = {k: torch.roll(v, shifts=1, dims=0) for k, v in st0.items()}
                    th_sw13, _ = model.limbic(hs_doc[:, seg_len:, :], compute_aux=False, state=st0_swap, return_state=False)
                    seg_swap[start:end] = score_theme(torch.cat([th_s0, th_sw13], dim=1))
                else:
                    seg_swap[start:end] = seg_self[start:end]

                # 5. Bar 6 Lateral / Dual-Path ablations
                if run_ablations and isinstance(model.limbic, HybridAssociativeLimbic):
                    th_nf, _ = model.limbic(hs_doc, compute_aux=False, disable_fast_lat=True)
                    th_nw, _ = model.limbic(hs_doc, compute_aux=False, disable_w_lat=True)
                    seg_no_fast[start:end] = score_theme(th_nf)
                    seg_no_wlat[start:end] = score_theme(th_nw)
                elif run_ablations and isinstance(model.limbic, DualPathLeakyLimbic):
                    th_ns, _ = model.limbic(hs_doc, compute_aux=False, disable_slow=True)
                    th_nf, _ = model.limbic(hs_doc, compute_aux=False, disable_fast=True)
                    th_nq, _ = model.limbic(hs_doc, compute_aux=False, disable_query=True)
                    seg_no_slow[start:end] = score_theme(th_ns)
                    seg_no_fast[start:end] = score_theme(th_nf)
                    seg_no_query[start:end] = score_theme(th_nq)
            else:
                seg_self[start:end] = seg_reset[start:end]
                seg_swap[start:end] = seg_reset[start:end]
                if run_ablations and isinstance(model.limbic, DualPathLeakyLimbic):
                    th_ns, _ = model.limbic(hs_doc, compute_aux=False, disable_slow=True)
                    th_nf, _ = model.limbic(hs_doc, compute_aux=False, disable_fast=True)
                    th_nq, _ = model.limbic(hs_doc, compute_aux=False, disable_query=True)
                    seg_no_slow[start:end] = score_theme(th_ns)
                    seg_no_fast[start:end] = score_theme(th_nf)
                    seg_no_query[start:end] = score_theme(th_nq)

        s24_zero = seg_zero[:, 1:].mean(axis=1)
        s24_reset = seg_reset[:, 1:].mean(axis=1)
        s24_self = seg_self[:, 1:].mean(axis=1)
        s24_swap = seg_swap[:, 1:].mean(axis=1)

        # Positive gain means lower NLL (better)
        gain_raw = s24_zero - s24_self
        eval_carry = s24_reset - s24_self
        seg1_delta = seg_zero[:, 0] - seg_self[:, 0]
        swap_penalty = s24_swap - s24_self  # positive = wrong-doc state hurts (good!)

        out: dict[str, Any] = {
            "n_docs": int(n_docs),
            "ce_zero_s24": float(s24_zero.mean()),
            "ce_reset_s24": float(s24_reset.mean()),
            "ce_self_s24": float(s24_self.mean()),
            "ce_zero_s1": float(seg_zero[:, 0].mean()),
            "ce_self_s1": float(seg_self[:, 0].mean()),
            "gain_raw_s24": cluster_bootstrap_ci(gain_raw, work_ids),
            "eval_carry_s24": cluster_bootstrap_ci(eval_carry, work_ids),
            "seg1_delta": cluster_bootstrap_ci(seg1_delta, work_ids),
            "swap_penalty_s24": cluster_bootstrap_ci(swap_penalty, work_ids),
            "per_seg_zero": [round(float(seg_zero[:, s].mean()), 6) for s in range(n_seg)],
            "per_seg_reset": [round(float(seg_reset[:, s].mean()), 6) for s in range(n_seg)],
            "per_seg_self": [round(float(seg_self[:, s].mean()), 6) for s in range(n_seg)],
            "f10_handover_max_diff": f10_max_diff,
        }
        if run_ablations and can_carry and isinstance(model.limbic, HybridAssociativeLimbic):
            s24_nf = seg_no_fast[:, 1:].mean(axis=1)
            s24_nw = seg_no_wlat[:, 1:].mean(axis=1)
            out["ablation_no_fast_lat_delta"] = float((s24_nf - s24_self).mean())
            out["ablation_no_w_lat_delta"] = float((s24_nw - s24_self).mean())
        elif run_ablations and isinstance(model.limbic, DualPathLeakyLimbic):
            s24_ns = seg_no_slow[:, 1:].mean(axis=1)
            s24_nf = seg_no_fast[:, 1:].mean(axis=1)
            s24_nq = seg_no_query[:, 1:].mean(axis=1)
            out["ablation_no_slow_delta"] = float((s24_ns - s24_self).mean())
            out["ablation_no_fast_delta"] = float((s24_nf - s24_self).mean())
            out["ablation_no_query_delta"] = float((s24_nq - s24_self).mean())
            out["ablation_no_slow_s1_delta"] = float((seg_no_slow[:, 0] - seg_self[:, 0]).mean())
            out["ablation_no_fast_s1_delta"] = float((seg_no_fast[:, 0] - seg_self[:, 0]).mean())
            out["ablation_no_query_s1_delta"] = float((seg_no_query[:, 0] - seg_self[:, 0]).mean())
        return out
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_chat_bar7(
    model: Lfm3OrganosLM,
    chat_npz: Path,
    *,
    batch_size: int = 10,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate Bar 7: stock (disable_limbic=True) vs trained-gate assistant NLL on 50 no-think chat turns."""
    was_training = model.training
    model.eval()
    try:
        d = np.load(chat_npz)
        ids = torch.from_numpy(d["input_ids"].astype(np.int64)).to(device)
        mask = torch.from_numpy(d["loss_mask"].astype(np.float32)).to(device)
        n = ids.shape[0]

        nll_zero = tok_zero = 0.0
        nll_tr = tok_tr = 0.0
        for i in range(0, n, batch_size):
            xb = ids[i : i + batch_size]
            mb = mask[i : i + batch_size]
            nz, tz = model.forward_chat_with_bos(xb[:, :-1], xb[:, 1:], mb, disable_limbic=True)
            nt, tt = model.forward_chat_with_bos(xb[:, :-1], xb[:, 1:], mb, disable_limbic=False)
            nll_zero += nz
            tok_zero += tz
            nll_tr += nt
            tok_tr += tt
        ce_z = nll_zero / max(1.0, tok_zero)
        ce_t = nll_tr / max(1.0, tok_tr)
        return {
            "chat_nll_zero": ce_z,
            "chat_nll_trained": ce_t,
            "chat_nll_delta": ce_t - ce_z,
            "assistant_tokens": int(tok_tr),
        }
    finally:
        model.train(was_training)


def build_model_config(args: argparse.Namespace, d_model: int) -> ModelConfig:
    if args.arm == "dense_leaky":
        arch = "dense_leaky"
        stateless = False
        reset_every = 0
    elif args.arm in ("dual_leaky", "dual_leaky_reset", "dual_leaky_stateless"):
        arch = "dual_leaky"
        stateless = args.arm == "dual_leaky_stateless"
        reset_every = args.seg_len if args.arm == "dual_leaky_reset" else 0
    else:
        arch = "hybrid"
        stateless = args.arm == "stateless"
        reset_every = args.seg_len if args.arm == "segment_reset" else 0

    return ModelConfig(
        arch=arch,
        d_model=d_model,
        theme_dim=args.theme_dim,
        limbic_nodes=args.limbic_nodes,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=args.decay_min,
        limbic_decay_max=args.decay_max,
        limbic_nuclei=args.limbic_nuclei,
        limbic_stateless=stateless,
        limbic_reset_every=reset_every,
        limbic_channel_norm=False,
        limbic_target_rate=args.target_rate,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.0 if args.persist_mode else 0.5,
        limbic_persist_mode=args.persist_mode,
        limbic_fast_nodes=args.fast_nodes,
        limbic_query_rank=args.query_rank,
        limbic_homeo_lr=args.homeo_lr,
        limbic_hebb_lr=0.05,
        limbic_center=0.99,
        limbic_fast_decay=0.9,
        limbic_fast_scale=0.25,
        limbic_fast_every=args.fast_every,
        limbic_surrogate_alpha=4.0,
    )


def cosine_lr(step: int, total_steps: int, warmup_steps: int, lr: float, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return lr * (min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog)))


def main() -> None:
    p = argparse.ArgumentParser(description="Train Organos Limbic Layer on Frozen LFM3-Omni-2B (Phase 1).")
    p.add_argument("--model-dir", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B"))
    p.add_argument("--train-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/lfm3_phil_train_2049_16k.npy"))
    p.add_argument("--val-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_2049.npy"))
    p.add_argument("--val-work-ids", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_work_ids.npy"))
    p.add_argument("--ood-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/fineweb_edu_val_2049.npy"))
    p.add_argument("--chat-npz", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/val_chat_nothink.npz"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--arm",
        choices=[
            "carried",
            "segment_reset",
            "stateless",
            "dense_leaky",
            "dual_leaky",
            "dual_leaky_reset",
            "dual_leaky_stateless",
        ],
        required=True,
    )
    p.add_argument("--persist-mode", action="store_true", help="Enable F1/F2 L_persist fix (reset_scale=0, (1-beta)*lat, read-time spread)")
    p.add_argument("--fast-nodes", type=int, default=320, help="DualPathLeakyLimbic: stateless fast nodes (n_slow = limbic_nodes - fast_nodes)")
    p.add_argument("--query-rank", type=int, default=64, help="DualPathLeakyLimbic: low-rank context-query gate bottleneck (0 disables)")
    p.add_argument("--tokens", type=int, default=5_000_000)
    p.add_argument("--batch-docs", type=int, default=8)
    p.add_argument("--micro-docs", type=int, default=2)
    p.add_argument("--seg-len", type=int, default=512)
    p.add_argument("--n-seg", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--limbic-nodes", type=int, default=1024)
    p.add_argument("--limbic-nuclei", type=int, default=16)
    p.add_argument("--theme-dim", type=int, default=128)
    p.add_argument("--decay-min", type=float, default=0.60)
    p.add_argument("--decay-max", type=float, default=0.999)
    p.add_argument("--target-rate", type=float, default=0.04)
    p.add_argument("--homeo-lr", type=float, default=0.01)
    p.add_argument("--fast-every", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--ckpt-every", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    if args.batch_docs % args.micro_docs != 0:
        raise ValueError(f"batch_docs ({args.batch_docs}) must be divisible by micro_docs ({args.micro_docs})")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.perf_counter()
    print(f"[init] arm={args.arm} persist_mode={args.persist_mode} seed={args.seed} tokens={args.tokens:,}", flush=True)

    backbone = Lfm3Backbone.from_pretrained(args.model_dir, device=device, dtype=torch.bfloat16)
    cfg = build_model_config(args, d_model=backbone.hidden_size)
    limbic = build_limbic(cfg)
    assert limbic is not None
    limbic = limbic.to(device=device)

    model = Lfm3OrganosLM(
        backbone,
        limbic,
        tap_layer=10,
        inject_layers=(11, 14, 18),
        site_res_rms=(0.0626, 0.0819, 0.1360),
        theme_dim=args.theme_dim,
        gate_cap=0.25,
        grad_checkpoint=True,
        prepend_bos=True,
    ).to(device=device)
    print(f"[model] trainable_params={model.trainable_params():,}", flush=True)

    # Load data packs
    train_all = np.load(args.train_npy, mmap_mode="r")
    calib_arr = np.asarray(train_all[-16:])
    n_train_docs = int(train_all.shape[0] - 16)
    val_arr = np.load(args.val_npy)
    work_ids = np.load(args.val_work_ids) if args.val_work_ids.exists() else None
    ood_arr = np.load(args.ood_npy) if args.ood_npy.exists() else None
    print(f"[data] train_docs={n_train_docs:,} calib_docs=16 val_docs={val_arr.shape[0]} ood_docs={ood_arr.shape[0] if ood_arr is not None else 0}", flush=True)

    # Optimizer (AdamW over trainable parameters only)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    stream_len = args.seg_len * args.n_seg
    tokens_per_step = args.batch_docs * stream_len
    total_steps = max(1, math.ceil(args.tokens / tokens_per_step))
    grad_accum = args.batch_docs // args.micro_docs

    ckpt_path = args.out_dir / "ckpt_latest.pt"
    log_path = args.out_dir / "train_log.jsonl"
    start_step = 0
    cal_stats: dict[str, float] = {}
    rng = np.random.default_rng(args.seed)

    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_trainable_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        cal_stats = dict(ck.get("cal_stats", {}))
        rng.bit_generator.state = ck["rng_state"]
        print(f"[resume] Resumed from step {start_step}/{total_steps}", flush=True)
    else:
        # Step-0 bit-exact gate=0 identity check (Bar 7)
        with torch.no_grad():
            probe = torch.from_numpy(val_arr[:2, : stream_len + 1].astype(np.int64)).to(device)
            h_zero, _, _ = model.forward_segments(probe[:, :-1], None, seg_len=args.seg_len, carry_mode="zero", compute_aux=False)
            h_def, _, _ = model.forward_segments(probe[:, :-1], None, seg_len=args.seg_len, carry_mode="default", compute_aux=False)
            assert h_zero is not None and h_def is not None
            gate0_diff = float((h_zero.float() - h_def.float()).abs().max().item())
            if gate0_diff != 0.0:
                raise RuntimeError(f"Step-0 gate=0 identity failed: max_abs_diff={gate0_diff}")
            print(f"[bar7-init] Step-0 gate=0 bit-exact identity verified (max_abs_diff=0.0)", flush=True)

        # Calibrate port_scale and theta strictly on reserved last 16 segmented BOS-pinned streams
        calib_batches = [
            torch.from_numpy(calib_arr[i : i + 4, :stream_len].astype(np.int64)).to(device)
            for i in range(0, len(calib_arr), 4)
        ]
        cal_stats = model.calibrate_port_and_theta(calib_batches, seg_len=args.seg_len, n_iters=3)
        print(f"[calib] {json.dumps(cal_stats)}", flush=True)

    # Epoch-shuffled stream order without replacement
    epoch_order = rng.permutation(n_train_docs)
    cursor = (start_step * args.batch_docs) % n_train_docs

    def next_batch_docs(k: int) -> np.ndarray:
        nonlocal epoch_order, cursor
        if cursor + k > n_train_docs:
            epoch_order = rng.permutation(n_train_docs)
            cursor = 0
        idxs = epoch_order[cursor : cursor + k]
        cursor += k
        return np.asarray(train_all[idxs, : stream_len + 1])

    def save_ckpt(step_idx: int) -> None:
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "step": step_idx,
                "model": model.trainable_state_dict(),
                "opt": opt.state_dict(),
                "cal_stats": cal_stats,
                "rng_state": rng.bit_generator.state,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            },
            tmp,
        )
        tmp.replace(ckpt_path)

    eval_history: list[dict[str, Any]] = []
    skipped_steps = 0
    t_train = time.perf_counter()
    tok_seen = start_step * tokens_per_step

    model.train()
    for step in range(start_step, total_steps):
        lr_cur = cosine_lr(step, total_steps, args.warmup_steps, args.lr, args.min_lr_ratio)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        batch_np = next_batch_docs(args.batch_docs)
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        last_aux: dict[str, Any] = {}

        for m in range(grad_accum):
            mb = torch.from_numpy(
                batch_np[m * args.micro_docs : (m + 1) * args.micro_docs].astype(np.int64)
            ).to(device)
            _, loss, aux = model.forward_segments(
                mb[:, :-1],
                mb[:, 1:],
                seg_len=args.seg_len,
                carry_mode="default",
                compute_aux=(m == grad_accum - 1),
            )
            assert loss is not None
            (loss / grad_accum).backward()
            loss_val += float(loss.item()) / grad_accum
            if m == grad_accum - 1:
                last_aux = aux

        trainable = [p for p in model.parameters() if p.requires_grad]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip).item())
        if math.isfinite(grad_norm) and math.isfinite(loss_val):
            opt.step()
            if hasattr(model.limbic, "post_step_update"):
                model.limbic.post_step_update()
        else:
            opt.zero_grad(set_to_none=True)
            skipped_steps += 1
            print(f"[warn] step {step+1}: non-finite grad_norm={grad_norm} loss={loss_val}, skipped!", flush=True)

        tok_seen += tokens_per_step
        step_num = step + 1

        if step_num % args.log_every == 0 or step_num == total_steps:
            dt = max(1e-6, time.perf_counter() - t_train)
            tps = (tok_seen - start_step * tokens_per_step) / dt
            vram_mib = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
            rec = {
                "step": step_num,
                "tokens": tok_seen,
                "loss": round(loss_val, 5),
                "lr": round(lr_cur, 6),
                "grad_norm": round(grad_norm, 4),
                "fire_rate": round(float(last_aux.get("fire_rate", 0.0)), 5),
                "theta_mean": round(float(last_aux.get("mean_threshold", last_aux.get("theta_mean", 0.0))), 4),
                "inj_rms": round(float(last_aux.get("inj_rms_ratio_mean", 0.0)), 5),
                "gates": [round(g, 5) for g in last_aux.get("site_gates", [])],
                "tok_s": round(tps, 1),
                "vram_mib": round(vram_mib, 1),
                "skips": skipped_steps,
            }
            if isinstance(model.limbic, DualPathLeakyLimbic):
                rec["slow_share"] = round(float(last_aux.get("slow_share", 0.0)), 4)
                rec["gate_q_std"] = round(float(last_aux.get("gate_q_std", 0.0)), 4)
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if isinstance(model.limbic, DualPathLeakyLimbic):
                print(
                    f"step {step_num:4d}/{total_steps} ({tok_seen/1e6:5.2f}M) | loss={loss_val:.4f} "
                    f"slow_sh={rec['slow_share']:.3f} gq_std={rec['gate_q_std']:.3f} inj={rec['inj_rms']:.4f} "
                    f"gates={rec['gates']} {tps:.0f} tok/s VRAM={vram_mib:.0f}MiB",
                    flush=True,
                )
            else:
                print(
                    f"step {step_num:4d}/{total_steps} ({tok_seen/1e6:5.2f}M) | loss={loss_val:.4f} "
                    f"fire={rec['fire_rate']:.4f} th={rec['theta_mean']:.2f} inj={rec['inj_rms']:.4f} "
                    f"gates={rec['gates']} {tps:.0f} tok/s VRAM={vram_mib:.0f}MiB",
                    flush=True,
                )

        is_final = step_num == total_steps
        if step_num % args.eval_every == 0 or is_final:
            ev_phil = evaluate_corpus(
                model,
                val_arr,
                seg_len=args.seg_len,
                n_seg=args.n_seg,
                batch_docs=4,
                device=device,
                work_ids=work_ids,
                run_swap=True,
                run_ablations=is_final,
                check_f10_handover=(step_num == args.eval_every or is_final),
            )
            ev_rec: dict[str, Any] = {
                "step": step_num,
                "tokens": tok_seen,
                "phil": ev_phil,
                "beta_thirds": beta_third_health(model.limbic),
                "gates": [round(float(g.item()), 6) for g in model.site_gates().detach()],
            }
            if is_final and ood_arr is not None:
                ev_rec["ood_fineweb"] = evaluate_corpus(
                    model,
                    ood_arr,
                    seg_len=args.seg_len,
                    n_seg=args.n_seg,
                    batch_docs=4,
                    device=device,
                    work_ids=None,
                    run_swap=True,
                    run_ablations=isinstance(model.limbic, DualPathLeakyLimbic),
                    check_f10_handover=False,
                )
            if is_final and args.chat_npz.exists():
                ev_rec["chat_bar7"] = evaluate_chat_bar7(model, args.chat_npz, device=device)

            eval_history.append(ev_rec)
            print(
                f"[EVAL step {step_num}] phil: gain_raw={ev_phil['gain_raw_s24']['mean']:+.5f} "
                f"eval_carry={ev_phil['eval_carry_s24']['mean']:+.5f} "
                f"[{ev_phil['eval_carry_s24']['ci_lo']:+.5f}, {ev_phil['eval_carry_s24']['ci_hi']:+.5f}] "
                f"seg1={ev_phil['seg1_delta']['mean']:+.5f} swap={ev_phil['swap_penalty_s24']['mean']:+.5f} "
                f"f10={ev_phil['f10_handover_max_diff']:.2e}",
                flush=True,
            )
            if "ood_fineweb" in ev_rec:
                ood = ev_rec["ood_fineweb"]
                print(
                    f"[EVAL OOD ] fineweb: gain_raw={ood['gain_raw_s24']['mean']:+.5f} "
                    f"eval_carry={ood['eval_carry_s24']['mean']:+.5f} "
                    f"seg1={ood['seg1_delta']['mean']:+.5f} swap={ood['swap_penalty_s24']['mean']:+.5f}",
                    flush=True,
                )
            if "chat_bar7" in ev_rec:
                ch = ev_rec["chat_bar7"]
                print(
                    f"[EVAL BAR7] chat_nll: zero={ch['chat_nll_zero']:.5f} trained={ch['chat_nll_trained']:.5f} "
                    f"delta={ch['chat_nll_delta']:+.5f}",
                    flush=True,
                )

        if step_num % args.ckpt_every == 0 or is_final:
            save_ckpt(step_num)

    summary = {
        "arm": args.arm,
        "persist_mode": args.persist_mode,
        "train_npy": str(args.train_npy),
        "limbic_nodes": args.limbic_nodes,
        "fast_nodes": args.fast_nodes,
        "query_rank": args.query_rank,
        "decay_min": args.decay_min,
        "decay_max": args.decay_max,
        "seed": args.seed,
        "tokens": tok_seen,
        "total_steps": total_steps,
        "trainable_params": model.trainable_params(),
        "skipped_steps": skipped_steps,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "max_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "cal_stats": cal_stats,
        "final_eval": eval_history[-1] if eval_history else {},
        "eval_history": eval_history,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Summary saved -> {args.out_dir / 'summary.json'} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
