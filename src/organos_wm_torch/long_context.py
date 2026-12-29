"""Long-Context Extension (2K -> 8K -> 16K) De-Risk Trainer & Evaluation Suite for Organos-WM.

Implements Section 6 & 7 of `notes/wm1b_context_schedule_plan_2026-12-11.md`:
- `LongDocPool`: EOT-indexed long-document pool + 60/40 long/short batch sampler.
- Two-stage continuation (`8K` then `16K`) from a converged 2K `final_*_bf16.pt` checkpoint
  with constant tokens/step (`32,768`), one continuous LR curve, `kv_evict=0`, and frozen MoE bias.
- Full long-context de-risk evaluation suite:
  1. Per-position `8K-16K` loss gain (full 16K context vs preceding 1K-2K context) on all val docs >= 16K.
  2. Short-context 2K 5-domain validation regression check.
  3. Teacher-forced passkey retrieval at 4K, 8K, and 16K depth.
  4. Cyclic-to-AR parity at 2K, 8K, and 16K (2-pass vs 6-pass + exact AR on short/2K subset).
  5. Limbic criticality readouts (`lif_kappa`, `lat_scale`, `slow_scale`, `1/f^alpha`, `sigma`) at 2K, 8K, 16K.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from organos_wm_torch.config import WMTorchConfig, WMTorchTrainConfig
from organos_wm_torch.limbic import current_beta, effective_lif_kappa
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers, lr_schedule_wsd, set_optimizers_lr
from organos_wm_torch.train import (
    DOMAINS,
    _avalanche_and_branching,
    _psd_slope,
    load_long_docs,
    load_val_windows,
    run_ar_parity_check,
    run_eval_domains,
    sample_train_batch,
)


@dataclass(frozen=True)
class ContextStage:
    name: str
    seq_len: int
    tokens: int
    batch_size: int
    micro_batch_size: int
    long_frac: float = 0.60

    @property
    def steps(self) -> int:
        toks_per_step = self.batch_size * self.seq_len
        return max(1, int(round(float(self.tokens) / float(toks_per_step))))


class LongDocPool:
    """EOT-indexed document table over a uint16 token stream for length-filtered sampling."""

    def __init__(self, stream: np.memmap | np.ndarray, eot_id: int = 0) -> None:
        self.stream = stream
        self.eot_id = int(eot_id)
        arr = np.asarray(stream)
        eots = np.flatnonzero(arr == self.eot_id)
        starts = np.concatenate([[0], eots + 1]).astype(np.int64)
        ends = np.concatenate([eots, [len(arr)]]).astype(np.int64)
        self.starts = starts
        self.ends = ends
        self.lengths = ends - starts

    def docs_at_least(self, min_len: int) -> tuple[np.ndarray, np.ndarray]:
        mask = self.lengths >= int(min_len)
        return self.starts[mask], self.ends[mask]

    def sample_mixed_batch(
        self,
        *,
        step: int,
        batch_size: int,
        seq_len: int,
        seed: int,
        long_frac: float = 0.60,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(x, y)` of shape `(batch_size, seq_len)` with `long_frac` coherent long docs."""
        need = int(seq_len) + 1
        long_starts, long_ends = self.docs_at_least(need)
        has_long = len(long_starts) > 0 and float(long_frac) > 0.0

        rng = np.random.default_rng([int(seed), int(step), int(seq_len)])
        max_start = len(self.stream) - need
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)

        for i in range(batch_size):
            use_long = has_long and (rng.random() < float(long_frac))
            if use_long:
                d_idx = int(rng.integers(0, len(long_starts)))
                ds = int(long_starts[d_idx])
                de = int(long_ends[d_idx])
                slack = de - ds - need
                s0 = ds + (int(rng.integers(0, slack + 1)) if slack > 0 else 0)
            else:
                s0 = int(rng.integers(0, max(1, max_start)))
            chunk = np.asarray(self.stream[s0 : s0 + need], dtype=np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        return xs, ys


def _per_token_ce(model: OrganosWMModel, h_final: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute per-token softcapped cross-entropy `(B, T)` in chunks (immune to gfx1200 GEMM bug)."""
    cfg = model.cfg
    dtype = h_final.dtype
    b, t, d = h_final.shape
    n = b * t
    hf = h_final.reshape(n, d)
    yf = targets.reshape(n).to(torch.long)
    w = model.head.to(dtype)
    cap = float(cfg.logit_softcap)
    chunk = min(int(cfg.ce_chunk_tokens), n)
    out = torch.empty(n, device=h_final.device, dtype=torch.float32)
    for s0 in range(0, n, chunk):
        s1 = min(n, s0 + chunk)
        raw = torch.matmul(hf[s0:s1], w).float()
        logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
        out[s0:s1] = F.cross_entropy(logits, yf[s0:s1], reduction="none")
    return out.view(b, t)


@torch.no_grad()
def eval_per_position_long_gain(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    *,
    full_len: int = 16384,
    short_len: int = 2048,
    max_docs_per_dom: int = 32,
) -> dict[str, Any]:
    """Check 1: Per-position loss on tokens `[full_len//2 : full_len]` given full `16K` vs preceding `1K-2K` context."""
    model.eval()
    cfg = model.cfg
    half = full_len // 2
    step_span = short_len // 2  # Evaluate second half [short_len//2 : short_len] so every token has 1K-2K context

    docs_list: list[np.ndarray] = []
    per_dom_counts: dict[str, int] = {}
    for dom in ("philosophy", "books"):
        p_file = data_dir / f"val_{dom}.bin"
        if not p_file.exists():
            continue
        try:
            d = load_long_docs(p_file, cfg.eot_id, need_len=full_len + 1, max_docs=max_docs_per_dom)
            docs_list.append(d)
            per_dom_counts[dom] = int(d.shape[0])
        except RuntimeError:
            per_dom_counts[dom] = 0

    if not docs_list:
        return {"skipped": True, "reason": f"No val docs >= {full_len + 1} tokens"}

    docs = np.concatenate(docs_list, axis=0)
    n_docs = int(docs.shape[0])
    gains = np.empty(n_docs, dtype=np.float64)
    full_8k16k = np.empty(n_docs, dtype=np.float64)
    short_8k16k = np.empty(n_docs, dtype=np.float64)
    # 4K-bucket losses under full 16K context: [0..4K), [4K..8K), [8K..12K), [12K..16K)
    q_len = full_len // 4
    buckets = np.zeros((n_docs, 4), dtype=np.float64)

    for i in range(n_docs):
        doc = docs[i]
        xf = torch.from_numpy(doc[:full_len]).unsqueeze(0).to(device)
        yf = torch.from_numpy(doc[1 : full_len + 1]).unsqueeze(0).to(device)
        hf, _, _ = model.forward_hidden(xf)
        ce_full = _per_token_ce(model, hf, yf).squeeze(0).cpu().numpy()

        for q in range(4):
            buckets[i, q] = float(np.mean(ce_full[q * q_len : (q + 1) * q_len]))
        f_tail = float(np.mean(ce_full[half:full_len]))
        full_8k16k[i] = f_tail

        # Score the exact same target positions [half : full_len] with only preceding [1K..2K] context
        short_ce_parts: list[np.ndarray] = []
        for pos in range(half, full_len, step_span):
            w_end = min(full_len, pos + step_span)
            w_start = max(0, w_end - short_len)
            xs = torch.from_numpy(doc[w_start:w_end]).unsqueeze(0).to(device)
            ys = torch.from_numpy(doc[w_start + 1 : w_end + 1]).unsqueeze(0).to(device)
            hs, _, _ = model.forward_hidden(xs)
            ce_s = _per_token_ce(model, hs, ys).squeeze(0).cpu().numpy()
            keep = w_end - pos
            short_ce_parts.append(ce_s[-keep:])
        s_tail = float(np.mean(np.concatenate(short_ce_parts, axis=0)))
        short_8k16k[i] = s_tail
        gains[i] = s_tail - f_tail  # Positive = full 16K context beats 2K context!

    mean_gain = float(np.mean(gains))
    std_gain = float(np.std(gains, ddof=1)) if n_docs > 1 else 0.0
    se_gain = std_gain / math.sqrt(max(1, n_docs))
    ci95 = 1.96 * se_gain
    return {
        "n_docs": n_docs,
        "per_dom_counts": per_dom_counts,
        "full_16k_loss_8k_16k": round(float(np.mean(full_8k16k)), 5),
        "short_2k_loss_8k_16k": round(float(np.mean(short_8k16k)), 5),
        "mean_gain_nats": round(mean_gain, 5),
        "ci95_low": round(mean_gain - ci95, 5),
        "ci95_high": round(mean_gain + ci95, 5),
        "frac_docs_improved": round(float(np.mean(gains > 0.0)), 4),
        "full_4k_buckets": [round(float(np.mean(buckets[:, q])), 5) for q in range(4)],
    }


@torch.no_grad()
def eval_passkey_retrieval(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    *,
    depths: tuple[int, ...] = (4096, 8192, 16384),
    n_trials: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Check 3: Teacher-forced passkey likelihood & top-1 accuracy at 4K, 8K, 16K depth."""
    tok_path = data_dir / "tokenizer_32k.json"
    if not tok_path.exists():
        return {"skipped": True, "reason": "tokenizer_32k.json not found"}
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return {"skipped": True, "reason": "tokenizers package not installed"}

    tok = Tokenizer.from_file(str(tok_path))
    model.eval()
    cfg = model.cfg
    max_depth = max(depths)

    filler_file = data_dir / "val_books.bin"
    if not filler_file.exists():
        filler_file = data_dir / "val_philosophy.bin"
    docs = load_long_docs(filler_file, cfg.eot_id, need_len=max_depth + 128, max_docs=max(n_trials, 8))
    rng = np.random.default_rng(int(seed))
    results: dict[str, Any] = {}

    for depth in depths:
        nll_with, nll_ctrl, acc_with = [], [], []
        for t_idx in range(n_trials):
            key_str = "".join(str(int(d)) for d in rng.integers(0, 10, size=5))
            needle_ids = tok.encode(f" The secret passkey is {key_str}. Remember it.").ids
            query_prefix_ids = tok.encode(" Repeat the secret passkey: The secret passkey is ").ids
            key_ids = tok.encode(key_str).ids
            suffix_ids = query_prefix_ids + key_ids

            filler = docs[t_idx % docs.shape[0]]
            # Place needle ~10% into the window so retrieval distance is ~90% of `depth`
            pre_len = max(32, depth // 10)
            mid_len = depth - pre_len - len(needle_ids) - len(suffix_ids)
            if mid_len < 16:
                continue

            seq_with = np.concatenate([
                filler[:pre_len],
                np.asarray(needle_ids, dtype=np.int64),
                filler[pre_len : pre_len + mid_len],
                np.asarray(suffix_ids, dtype=np.int64),
            ])
            # Control: same length, same query, no needle
            seq_ctrl = np.concatenate([
                filler[: pre_len + len(needle_ids) + mid_len],
                np.asarray(suffix_ids, dtype=np.int64),
            ])

            k_len = len(key_ids)
            for is_ctrl, seq_arr in ((False, seq_with), (True, seq_ctrl)):
                x = torch.from_numpy(seq_arr[:-1]).unsqueeze(0).to(device)
                y = torch.from_numpy(seq_arr[1:]).unsqueeze(0).to(device)
                h, _, _ = model.forward_hidden(x)
                h_key = h[:, -k_len:, :]
                y_key = y[:, -k_len:]
                cap = float(cfg.logit_softcap)
                raw = torch.matmul(h_key, model.head.to(h_key.dtype)).float()
                logits = cap * torch.tanh(raw / cap) if cap > 0.0 else raw
                ce = float(F.cross_entropy(logits.view(-1, cfg.vocab_size), y_key.view(-1)).item())
                if is_ctrl:
                    nll_ctrl.append(ce)
                else:
                    nll_with.append(ce)
                    acc = float((logits.argmax(dim=-1) == y_key).float().mean().item())
                    acc_with.append(acc)

        m_with = float(np.mean(nll_with))
        m_ctrl = float(np.mean(nll_ctrl))
        results[f"depth_{depth}"] = {
            "n_trials": len(nll_with),
            "nll_with_needle": round(m_with, 4),
            "nll_no_needle": round(m_ctrl, 4),
            "nll_gain": round(m_ctrl - m_with, 4),
            "token_acc": round(float(np.mean(acc_with)), 4),
        }
    return results


@torch.no_grad()
def eval_cyclic_parity_at_lengths(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    *,
    lengths: tuple[int, ...] = (2048, 8192, 16384),
) -> dict[str, Any]:
    """Check 4: Cyclic 2-pass vs 6-pass convergence gap at 2K, 8K, 16K (+ exact AR at T=128)."""
    cfg = model.cfg
    if cfg.kv_mode != "cyclic_wm":
        return {"skipped": True}
    model.eval()
    val_file = data_dir / "val_philosophy.bin"
    if not val_file.exists():
        val_file = data_dir / "val_fineweb.bin"

    out: dict[str, Any] = {
        "exact_ar_128": run_ar_parity_check(model, data_dir / "val_fineweb.bin", device, seq_len=128, batch_size=4)
    }
    docs = load_long_docs(val_file, cfg.eot_id, need_len=max(lengths) + 1, max_docs=2)
    for seq_len in lengths:
        l2_list, l6_list = [], []
        for i in range(docs.shape[0]):
            x = torch.from_numpy(docs[i, :seq_len]).unsqueeze(0).to(device)
            y = torch.from_numpy(docs[i, 1 : seq_len + 1]).unsqueeze(0).to(device)
            h2, _, _ = model.forward_hidden(x, n_nograd_passes_override=cfg.wm_nograd_passes, n_grad_passes_override=cfg.wm_grad_passes)
            l2_list.append(float(model.chunked_cross_entropy(h2, y)[0].item()))
            h6, _, _ = model.forward_hidden(x, n_nograd_passes_override=6, n_grad_passes_override=0)
            l6_list.append(float(model.chunked_cross_entropy(h6, y)[0].item()))
        l2 = float(np.mean(l2_list))
        l6 = float(np.mean(l6_list))
        ppl2 = math.exp(min(20.0, l2))
        ppl6 = math.exp(min(20.0, l6))
        out[f"T_{seq_len}"] = {
            "loss_2pass": round(l2, 5),
            "loss_6pass": round(l6, 5),
            "rel_ppl_gap_2_vs_6_pct": round(((ppl2 - ppl6) / max(ppl6, 1e-8)) * 100.0, 4),
        }
    return out


@torch.no_grad()
def eval_limbic_criticality_at_lengths(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    *,
    lengths: tuple[int, ...] = (2048, 8192, 16384),
    n_docs: int = 4,
) -> dict[str, Any]:
    """Check 5: Limbic criticality readouts at 2K, 8K, and 16K."""
    cfg = model.cfg
    if not cfg.use_limbic or model.limbic is None:
        return {"skipped": True}
    model.eval()
    lim = model.limbic
    betas = current_beta(lim.decay_log).detach().cpu().numpy().astype(np.float64)
    params_summary: dict[str, Any] = {
        "beta_median": round(float(np.median(betas)), 5),
        "beta_p90": round(float(np.percentile(betas, 90)), 5),
        "slow_scale": round(float(lim.slow_scale.item()), 4),
    }
    if cfg.limbic_mode == "gated_lif":
        params_summary["lif_kappa"] = round(float(effective_lif_kappa(lim.lif_kappa.detach(), cfg.limbic_kappa_bound).item()), 4)
        params_summary["lat_scale"] = round(float(lim.lat_scale.item()), 4)

    val_file = data_dir / "val_philosophy.bin"
    if not val_file.exists():
        val_file = data_dir / "val_books.bin"
    docs = load_long_docs(val_file, cfg.eot_id, need_len=max(lengths) + 1, max_docs=n_docs)
    by_len: dict[str, Any] = {"params": params_summary}

    for seq_len in lengths:
        u_parts, z_parts, pf_parts = [], [], []
        for i in range(docs.shape[0]):
            x = torch.from_numpy(docs[i, :seq_len]).unsqueeze(0).to(device)
            _, _, d_tr = model.forward_hidden(x, return_limbic_traces=True)
            u_parts.append(d_tr["_trace_u_seq"].float().cpu().numpy())
            z_parts.append(d_tr["_trace_z_slow"].float().cpu().numpy())
            if "_trace_p_fire" in d_tr:
                pf_parts.append(d_tr["_trace_p_fire"].float().cpu().numpy())
        u_tr = np.concatenate(u_parts, axis=0)
        z_tr = np.concatenate(z_parts, axis=0)
        entry: dict[str, Any] = {
            "psd_alpha_u": round(_psd_slope(u_tr), 4),
            "psd_alpha_z": round(_psd_slope(z_tr), 4),
        }
        if pf_parts:
            pf = np.concatenate(pf_parts, axis=0)
            entry["lif_fire_rate_mean"] = round(float(np.mean(pf)), 4)
            entry["lif_spike_criticality"] = _avalanche_and_branching(np.sum(pf > 0.5, axis=-1))
        by_len[f"T_{seq_len}"] = entry
    return by_len


@torch.no_grad()
def run_long_context_eval_suite(
    model: OrganosWMModel,
    data_dir: Path,
    device: torch.device,
    *,
    eval_batches_2k: int = 16,
    eval_bs_2k: int = 4,
) -> dict[str, Any]:
    """Run all 5 de-risk checks from Section 6/7."""
    val_2k = {
        dom: load_val_windows(data_dir / f"val_{dom}.bin", eval_bs_2k, 2048, eval_batches_2k)
        for dom in DOMAINS
        if (data_dir / f"val_{dom}.bin").exists()
    }
    res: dict[str, Any] = {}
    res["val_2k"] = run_eval_domains(model, val_2k, device)
    res["per_position_16k"] = eval_per_position_long_gain(model, data_dir, device, full_len=16384, short_len=2048)
    res["passkey"] = eval_passkey_retrieval(model, data_dir, device, depths=(4096, 8192, 16384), n_trials=8)
    res["cyclic_parity"] = eval_cyclic_parity_at_lengths(model, data_dir, device, lengths=(2048, 8192, 16384))
    res["limbic_criticality"] = eval_limbic_criticality_at_lengths(model, data_dir, device, lengths=(2048, 8192, 16384), n_docs=4)
    return res


def load_weights_from_final_bf16(ckpt_path: Path, device: torch.device) -> tuple[WMTorchConfig, dict[str, torch.Tensor]]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = dict(ck["cfg"])
    cfg = WMTorchConfig(**cfg_dict)
    raw_sd = ck.get("model_bf16", ck.get("model"))
    if raw_sd is None:
        raise KeyError(f"Checkpoint {ckpt_path} has neither 'model_bf16' nor 'model'")
    sd = {k.replace("._orig_mod.", "."): v for k, v in raw_sd.items()}
    return cfg, sd


def run_derisk_arm(
    *,
    init_ckpt: Path,
    data_dir: Path,
    out_dir: Path,
    arm_name: str,
    rope_base: float,
    stages: list[ContextStage],
    peak_lr: float = 0.0006,
    warmup_steps: int = 100,
    seed: int = 0,
    log_every: int = 50,
    ckpt_every: int = 500,
    compile_trunk: bool = False,
    bench_only: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    base_cfg, init_sd = load_weights_from_final_bf16(init_ckpt, device)
    cfg = replace(
        base_cfg,
        rope_base=float(rope_base),
        kv_evict_train_frac=0.0,
        moe_bias_lr=0.0,
        seq_len=stages[0].seq_len,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model = OrganosWMModel(cfg).to(device)
    model.load_state_dict(init_sd, strict=True)

    total_steps = sum(st.steps for st in stages)
    tcfg = WMTorchTrainConfig(
        seed=seed,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        log_every=log_every,
        ckpt_every=ckpt_every,
    )
    opts = build_optimizers(model, tcfg)

    stream = np.memmap(data_dir / "shard_0000.bin", dtype=np.uint16, mode="r")
    t_idx0 = time.perf_counter()
    pool = LongDocPool(stream, eot_id=cfg.eot_id)
    idx_s = time.perf_counter() - t_idx0
    n_8k = int(len(pool.docs_at_least(8193)[0]))
    n_16k = int(len(pool.docs_at_least(16385)[0]))
    print(
        f"\n{'='*76}\n[DERISK: {arm_name}] init={init_ckpt.name} rope_base={rope_base:g} "
        f"stages={[(s.name, s.seq_len, s.steps) for s in stages]} total_steps={total_steps} "
        f"peak_lr={peak_lr} pool_idx={idx_s:.2f}s (docs>=8K: {n_8k}, >=16K: {n_16k})",
        flush=True,
    )

    if bench_only:
        if compile_trunk and device.type == "cuda":
            print(f"[{arm_name}] Compiling TrunkBlocks (dynamic=True for multi-stage 8K/16K)...", flush=True)
            for i in range(len(model.prelude)):
                model.prelude[i] = torch.compile(model.prelude[i], dynamic=True)
            for i in range(len(model.mid)):
                model.mid[i] = torch.compile(model.mid[i], dynamic=True)
            for i in range(len(model.loop)):
                model.loop[i] = torch.compile(model.loop[i], dynamic=True)

        bench_out: dict[str, Any] = {"arm": arm_name, "rope_base": rope_base, "stages": {}}
        model.train()
        for st in stages:
            assert st.batch_size % st.micro_batch_size == 0
            accum = st.batch_size // st.micro_batch_size
            toks_per_step = st.batch_size * st.seq_len
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            times: list[float] = []
            last_loss = float("nan")
            for s in range(6):
                t0 = time.perf_counter()
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                xb, yb = pool.sample_mixed_batch(
                    step=s, batch_size=st.batch_size, seq_len=st.seq_len, seed=seed, long_frac=st.long_frac
                )
                step_loss = 0.0
                for m in range(accum):
                    xm = torch.from_numpy(xb[m * st.micro_batch_size : (m + 1) * st.micro_batch_size]).to(device, non_blocking=True)
                    ym = torch.from_numpy(yb[m * st.micro_batch_size : (m + 1) * st.micro_batch_size]).to(device, non_blocking=True)
                    lm, _, _ = model.compute_loss_and_diags(xm, ym, kv_evict_frac_active=0.0)
                    (lm / float(accum)).backward()
                    step_loss += float(lm.item()) / float(accum)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
                set_optimizers_lr(opts, peak_lr * 0.1)
                for opt in opts:
                    opt.step()
                model.post_step_constraints_()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                last_loss = step_loss
                if s >= 2:
                    times.append(dt)
                print(
                    f"  [bench {st.name} T={st.seq_len} micro={st.micro_batch_size}x{accum} s={s}] "
                    f"loss={step_loss:.4f} dt={dt:.2f}s ({toks_per_step/dt/1e3:.2f}k tok/s)",
                    flush=True,
                )
            med = float(np.median(times))
            peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
            est_h = (st.steps * med) / 3600.0
            bench_out["stages"][st.name] = {
                "seq_len": st.seq_len,
                "steps": st.steps,
                "tokens": st.tokens,
                "micro_batch_size": st.micro_batch_size,
                "median_step_s": round(med, 3),
                "tok_per_sec": round(toks_per_step / med, 1),
                "peak_vram_mib": round(peak_mib, 1),
                "est_stage_hours": round(est_h, 2),
                "last_loss": round(last_loss, 4),
            }
        bench_out["est_arm_hours"] = round(sum(v["est_stage_hours"] for v in bench_out["stages"].values()), 2)
        print(f"[DERISK BENCH] {json.dumps(bench_out)}", flush=True)
        return bench_out

    start_global_step = 0
    skips = 0
    history: list[dict[str, Any]] = []
    ckpt_path = out_dir / f"latest_{arm_name}.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict({k.replace("._orig_mod.", "."): v for k, v in ck["model"].items()})
        for opt, st_dict in zip(opts, ck["opts"]):
            opt.load_state_dict(st_dict)
        start_global_step = int(ck["step"])
        skips = int(ck.get("skips", 0))
        history = ck.get("history", [])
        print(f"[{arm_name}] RESUMED from {ckpt_path} at global step {start_global_step}/{total_steps}", flush=True)

    if compile_trunk and device.type == "cuda":
        print(f"[{arm_name}] Compiling TrunkBlocks with torch.compile (dynamic=True)...", flush=True)
        for i in range(len(model.prelude)):
            model.prelude[i] = torch.compile(model.prelude[i], dynamic=True)
        for i in range(len(model.mid)):
            model.mid[i] = torch.compile(model.mid[i], dynamic=True)
        for i in range(len(model.loop)):
            model.loop[i] = torch.compile(model.loop[i], dynamic=True)

    # One continuous warmup + linear decay across all stages
    decay_steps = max(1, total_steps - warmup_steps)
    stage_stats: dict[str, Any] = {}
    global_step = 0
    t_all0 = time.perf_counter()

    for st in stages:
        stage_end = global_step + st.steps
        if start_global_step >= stage_end:
            global_step = stage_end
            continue

        assert st.batch_size % st.micro_batch_size == 0
        accum = st.batch_size // st.micro_batch_size
        toks_per_step = st.batch_size * st.seq_len
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        st_t0 = time.perf_counter()
        st_done = 0
        for local_s in range(st.steps):
            cur_g = global_step + local_s
            if cur_g < start_global_step:
                continue

            model.train()
            lr = lr_schedule_wsd(cur_g, total_steps, warmup_steps, decay_steps, peak_lr, min_lr_ratio=0.0)
            set_optimizers_lr(opts, lr)
            for opt in opts:
                opt.zero_grad(set_to_none=True)

            xb, yb = pool.sample_mixed_batch(
                step=cur_g, batch_size=st.batch_size, seq_len=st.seq_len, seed=seed, long_frac=st.long_frac
            )
            step_loss = 0.0
            last_diags: dict[str, Any] = {}
            for m in range(accum):
                xm = torch.from_numpy(xb[m * st.micro_batch_size : (m + 1) * st.micro_batch_size]).to(device, non_blocking=True)
                ym = torch.from_numpy(yb[m * st.micro_batch_size : (m + 1) * st.micro_batch_size]).to(device, non_blocking=True)
                lm, _, dm = model.compute_loss_and_diags(xm, ym, kv_evict_frac_active=0.0)
                (lm / float(accum)).backward()
                step_loss += float(lm.item()) / float(accum)
                last_diags = dm

            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip).item())
            if math.isfinite(gnorm) and math.isfinite(step_loss):
                for opt in opts:
                    opt.step()
                model.post_step_constraints_()
            else:
                skips += 1
            st_done += 1

            if (cur_g + 1) % log_every == 0 or (cur_g + 1) == stage_end:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                el = time.perf_counter() - st_t0
                tok_s = (st_done * toks_per_step) / max(el, 1e-6)
                msg = (
                    f"[{arm_name}|{st.name}] step {cur_g+1:5d}/{total_steps} "
                    f"(stage {local_s+1}/{st.steps}) loss={step_loss:.4f} lr={lr:.6f} "
                    f"gnorm={gnorm:.2f} tok/s={tok_s/1e3:.2f}k t={el:.0f}s"
                )
                if cfg.use_limbic and "limbic_slow_rms" in last_diags:
                    msg += f" lim_f={float(last_diags['limbic_fast_rms']):.2f} lim_s={float(last_diags['limbic_slow_rms']):.2f}"
                print(msg, flush=True)
                history.append({
                    "step": cur_g + 1,
                    "stage": st.name,
                    "seq_len": st.seq_len,
                    "train_loss": step_loss,
                    "lr": lr,
                    "gnorm": gnorm,
                    "tok_per_sec": tok_s,
                })

            if ckpt_every > 0 and (cur_g + 1) % ckpt_every == 0 and (cur_g + 1) < total_steps:
                torch.save(
                    {
                        "step": cur_g + 1,
                        "arm": arm_name,
                        "cfg": cfg.to_dict(),
                        "model": {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()},
                        "opts": [o.state_dict() for o in opts],
                        "skips": skips,
                        "history": history,
                    },
                    ckpt_path,
                )
                print(f"[{arm_name}] Saved rolling checkpoint -> {ckpt_path} (step {cur_g+1})", flush=True)

        st_wall = time.perf_counter() - st_t0
        peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
        stage_stats[st.name] = {
            "seq_len": st.seq_len,
            "steps": st.steps,
            "tokens": st.steps * toks_per_step,
            "wall_sec": round(st_wall, 1),
            "tok_per_sec": round((st_done * toks_per_step) / max(st_wall, 1e-6), 1),
            "peak_vram_mib": round(peak_mib, 1),
        }
        global_step = stage_end

    total_wall = time.perf_counter() - t_all0
    print(f"[{arm_name}] Training complete in {total_wall/3600:.2f}h. Running long-context eval suite...", flush=True)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    eval_res = run_long_context_eval_suite(model, data_dir, device)
    print(f"[{arm_name}] EVAL SUMMARY: {json.dumps(eval_res, indent=2)}", flush=True)

    final_ckpt = out_dir / f"final_{arm_name}_bf16.pt"
    torch.save(
        {
            "arm": arm_name,
            "cfg": replace(cfg, seq_len=stages[-1].seq_len).to_dict(),
            "model_bf16": {
                k.replace("._orig_mod.", "."): (v.bfloat16().cpu() if v.is_floating_point() else v.cpu())
                for k, v in model.state_dict().items()
            },
        },
        final_ckpt,
    )
    if ckpt_path.exists():
        ckpt_path.unlink()

    res = {
        "arm": arm_name,
        "init_ckpt": str(init_ckpt),
        "rope_base": rope_base,
        "peak_lr": peak_lr,
        "warmup_steps": warmup_steps,
        "skips": skips,
        "total_wall_sec": round(total_wall, 1),
        "stages": stage_stats,
        "eval": eval_res,
        "history": history,
    }
    out_json = out_dir / f"results_{arm_name}.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{arm_name}] Saved -> {out_json} and {final_ckpt}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Organos-WM 217M Long-Context (8K -> 16K) De-Risk Runner")
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rope-bases", type=float, nargs="+", default=[50000.0, 2000000.0])
    ap.add_argument("--tokens-8k", type=int, default=100_000_000)
    ap.add_argument("--tokens-16k", type=int, default=50_000_000)
    ap.add_argument("--micro-8k", type=int, default=1)
    ap.add_argument("--micro-16k", type=int, default=1)
    ap.add_argument("--peak-lr", type=float, default=0.0006)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--compile-trunk", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true", help="Evaluate init-ckpt directly without training")
    args = ap.parse_args()

    if args.eval_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg, sd = load_weights_from_final_bf16(args.init_ckpt, device)
        model = OrganosWMModel(cfg).to(device)
        model.load_state_dict(sd, strict=True)
        res = run_long_context_eval_suite(model, args.data_dir, device)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        out_f = args.out_dir / f"eval_baseline_{args.init_ckpt.stem}.json"
        out_f.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return

    stages = [
        ContextStage("stage1_8k", seq_len=8192, tokens=args.tokens_8k, batch_size=4, micro_batch_size=args.micro_8k, long_frac=0.60),
        ContextStage("stage2_16k", seq_len=16384, tokens=args.tokens_16k, batch_size=2, micro_batch_size=args.micro_16k, long_frac=0.60),
    ]

    summary: dict[str, Any] = {}
    for rb in args.rope_bases:
        tag = f"{int(rb // 1000)}k" if rb < 1_000_000 else f"{int(rb // 1_000_000)}m"
        arm_name = f"derisk_16exp_rope{tag}"
        summary[arm_name] = run_derisk_arm(
            init_ckpt=args.init_ckpt,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            arm_name=arm_name,
            rope_base=rb,
            stages=stages,
            peak_lr=args.peak_lr,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
            log_every=args.log_every,
            ckpt_every=args.ckpt_every,
            compile_trunk=args.compile_trunk,
            bench_only=args.bench_only,
            resume=not args.no_resume,
        )

    if not args.bench_only:
        sum_path = args.out_dir / "derisk_summary.json"
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nALL DERISK ARMS COMPLETE -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()
