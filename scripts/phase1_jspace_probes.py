#!/usr/bin/env python3
"""Phase 1 Local J-Space Diagnostics (Murphy & Brostow 2026, arXiv:2611.33304v1).

Runs two zero-CU diagnostic probes on the homelab RX 9060 XT (or CUDA):
  - Probe 1A: Theme J-Lens & Depth/Loop J-Space on Organos-16.5M (Step 9),
              Organos-110M (Gate 2 hybrid), and loop_flat-110M (Gate 2 flat).
  - Probe 1B: Ouro-1.4B pass-boundary J-Space singular spectrum, within-model
              steering check, and cross-model whiten-rotate-recolor thought-swap
              transfer from a strong open LM (e.g. Qwen3-4B / Qwen3-1.7B).

Mathematical definitions follow arXiv:2611.33304v1 Sec. 3, Preliminaries (Eqs. S1-S3),
Appendix D.1 (whiten-rotate-recolor), Appendix N (persona transfer), and Appendix T (K_S).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import struct
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.model import OrganosLM, build_model, rms_norm
from organos.ouro import OuroBackbone


# ---------------------------------------------------------------------------
# Shared math utilities (exact Eqs. 4, 7, 8, 11, S1-S3, D.1, T)
# ---------------------------------------------------------------------------

def debiased_cka(K: np.ndarray, L: np.ndarray) -> float:
    """Debiased CKA (Song et al. 2012 / Kornblith et al. 2019; Murphy & Brostow Eq. 4)."""
    n = K.shape[0]
    assert n > 3 and K.shape == (n, n) and L.shape == (n, n)
    Kt = K.astype(np.float64, copy=True)
    Lt = L.astype(np.float64, copy=True)
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)

    def _hsic1(A: np.ndarray, B: np.ndarray) -> float:
        term1 = float(np.sum(A * B))
        sumA = float(np.sum(A))
        sumB = float(np.sum(B))
        term2 = (sumA * sumB) / ((n - 1) * (n - 2))
        term3 = (2.0 / (n - 2)) * float(np.dot(A.sum(axis=1), B.sum(axis=1)))
        return (term1 + term2 - term3) / (n * (n - 3))

    h_kl = _hsic1(Kt, Lt)
    h_kk = _hsic1(Kt, Kt)
    h_ll = _hsic1(Lt, Lt)
    if h_kk <= 1e-18 or h_ll <= 1e-18:
        return 0.0
    return float(h_kl / math.sqrt(h_kk * h_ll))


def cosine_kernel(V: np.ndarray) -> np.ndarray:
    """Centered cosine similarity kernel K[s, t] = cos(v_s - mean, v_t - mean) (Eq. 4)."""
    Vc = V.astype(np.float64) - V.astype(np.float64).mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Vc, axis=1, keepdims=True)
    Vn = Vc / np.maximum(norms, 1e-12)
    K = Vn @ Vn.T
    return np.clip(K, -1.0, 1.0)


def shuffled_cka_null(K: np.ndarray, L: np.ndarray, n_perm: int = 100, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = K.shape[0]
    vals = []
    for _ in range(n_perm):
        p = rng.permutation(n)
        vals.append(debiased_cka(K, L[np.ix_(p, p)]))
    arr = np.array(vals, dtype=np.float64)
    return {"mean": float(arr.mean()), "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


def matrix_sqrt_invsqrt(C: np.ndarray, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric positive-definite C^{1/2} and C^{-1/2} via eigendecomposition."""
    C64 = 0.5 * (C.astype(np.float64) + C.astype(np.float64).T)
    evals, evecs = np.linalg.eigh(C64)
    floor = max(eps * float(np.mean(np.maximum(evals, 0.0))), 1e-8)
    evals_clamped = np.maximum(evals, floor)
    c_sqrt = (evecs * np.sqrt(evals_clamped)) @ evecs.T
    c_invsqrt = (evecs * (1.0 / np.sqrt(evals_clamped))) @ evecs.T
    return c_sqrt, c_invsqrt


def fit_procrustes(X: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit orthogonal Procrustes R (Eq. 8): maps centered X (N, dA) -> centered Y (N, dB).

    Returns (R [dB, dA], x_mean [dA], y_mean [dB]) where y_hat = (x - x_mean) @ R.T + y_mean.
    """
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    Xc = (X - xm).astype(np.float64)
    Yc = (Y - ym).astype(np.float64)
    M = Yc.T @ Xc  # (dB, dA)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt  # (dB, dA)
    return R, xm, ym


def fit_whiten_rotate_recolor(X: np.ndarray, Y: np.ndarray, eps: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-model whiten-rotate-recolor map C_B^{1/2} R C_A^{-1/2} (Sec. 6 & Appendix D.1)."""
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    Xc = (X - xm).astype(np.float64)
    Yc = (Y - ym).astype(np.float64)
    n = max(1, Xc.shape[0])
    Ca = (Xc.T @ Xc) / n
    Cb = (Yc.T @ Yc) / n
    _, Ca_invsqrt = matrix_sqrt_invsqrt(Ca, eps=eps)
    Cb_sqrt, Cb_invsqrt = matrix_sqrt_invsqrt(Cb, eps=eps)
    Xw = Xc @ Ca_invsqrt
    Yw = Yc @ Cb_invsqrt
    U, _, Vt = np.linalg.svd(Yw.T @ Xw, full_matrices=False)
    Rw = U @ Vt
    M = Cb_sqrt @ Rw @ Ca_invsqrt  # (dB, dA)
    return M, xm, ym


def fit_ridge(X: np.ndarray, Y: np.ndarray, lambdas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0)) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Ridge regression W (Eq. 9) with 5-fold CV over lambdas."""
    xm = X.mean(axis=0)
    ym = Y.mean(axis=0)
    Xc = (X - xm).astype(np.float64)
    Yc = (Y - ym).astype(np.float64)
    n = Xc.shape[0]
    idx = np.arange(n)
    best_lam = lambdas[0]
    best_mse = float("inf")
    k_folds = 5
    folds = np.array_split(idx, k_folds)
    for lam in lambdas:
        mses = []
        for f in range(k_folds):
            va = folds[f]
            tr = np.concatenate([folds[j] for j in range(k_folds) if j != f])
            Xtr, Ytr = Xc[tr], Yc[tr]
            Xva, Yva = Xc[va], Yc[va]
            d = Xtr.shape[1]
            A = Xtr.T @ Xtr + lam * np.eye(d)
            W_T = np.linalg.solve(A, Xtr.T @ Ytr)
            pred = Xva @ W_T
            mses.append(float(np.mean((pred - Yva) ** 2)))
        m = float(np.mean(mses))
        if m < best_mse:
            best_mse = m
            best_lam = lam
    d = Xc.shape[1]
    W_T = np.linalg.solve(Xc.T @ Xc + best_lam * np.eye(d), Xc.T @ Yc)
    return W_T.T, xm, ym, float(best_lam)


def spectral_summary(J: np.ndarray) -> dict[str, Any]:
    """Singular value spectrum, effective rank (Roy & Vetterli 2007), and energy concentration."""
    s = np.linalg.svd(J.astype(np.float64), compute_uv=False)
    s2 = s * s
    tot = float(s2.sum()) + 1e-18
    p = s2 / tot
    p_nz = p[p > 1e-15]
    eff_rank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    cum = np.cumsum(p)
    out = {
        "shape": list(J.shape),
        "frobenius_norm": float(math.sqrt(tot)),
        "spectral_norm": float(s[0]),
        "effective_rank": round(eff_rank, 2),
        "top_10_sv": [round(float(x), 4) for x in s[:10]],
    }
    for k in (16, 32, 64, 128, 256, 512):
        if k <= len(cum):
            out[f"energy_top_{k}"] = round(float(cum[k - 1]), 4)
    for thresh in (0.50, 0.80, 0.90, 0.95):
        rank_t = int(np.searchsorted(cum, thresh) + 1)
        out[f"rank_for_{int(thresh*100)}pct"] = rank_t
    return out


def double_center(M: np.ndarray) -> np.ndarray:
    """Double-center matrix M (Eq. 7): M - row_mean - col_mean + grand_mean."""
    return M - M.mean(axis=1, keepdims=True) - M.mean(axis=0, keepdims=True) + M.mean()


# ---------------------------------------------------------------------------
# Pure-PyTorch Organos loaders (supports both .pt and JAX .safetensors)
# ---------------------------------------------------------------------------

def load_organos_pt(ckpt_path: str | Path, device: torch.device) -> tuple[OrganosLM, ModelConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    mcfg = ModelConfig(**raw_cfg["model"])
    model = build_model(mcfg, seed=int(ckpt.get("seed", 0))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, mcfg


def load_organos_jax_safetensors(st_path: str | Path, device: torch.device) -> tuple[OrganosLM, ModelConfig, dict[str, Any]]:
    """Load scale-350m JAX final.safetensors directly into main's OrganosLM (zero JAX dep)."""
    from safetensors.torch import load_file

    st_path = Path(st_path)
    with open(st_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    meta = hdr.get("__metadata__", {})
    raw_mcfg = json.loads(meta["model_config"])
    valid_fields = set(ModelConfig.__dataclass_fields__.keys())
    filtered_cfg = {k: v for k, v in raw_mcfg.items() if k in valid_fields}
    mcfg = ModelConfig(**filtered_cfg)

    raw = load_file(str(st_path), device="cpu")
    sd: dict[str, torch.Tensor] = {}
    sd["embed.weight"] = raw["params.embed"].float().clone()
    if mcfg.tie_embeddings:
        sd["head.weight"] = sd["embed.weight"]
    else:
        sd["head.weight"] = raw["params.head"].float().T.contiguous()

    if mcfg.loop_passes > 1:
        sd["loop_gain"] = raw["params.loop_gain"].float().clone()
        if mcfg.loop_anchor == "gated":
            sd["loop_gate.weight"] = raw["params.loop_gate"].float().T.contiguous()
            sd["loop_gate_bias"] = raw["params.loop_gate_bias"].float().clone()

    # Homogeneous layer groups matching bridge.py _group_slices
    p_end = int(mcfg.loop_prelude)
    c_end = int(mcfg.n_layer) - int(mcfg.loop_coda)
    slices: list[tuple[str, int, int]] = []
    if mcfg.loop_passes > 1:
        if p_end > 0:
            slices.append(("prelude", 0, p_end))
        slices.append(("core", p_end, c_end))
        if c_end < mcfg.n_layer:
            slices.append(("coda", c_end, int(mcfg.n_layer)))
    else:
        slices.append(("core", 0, int(mcfg.n_layer)))

    for g_name, start, end in slices:
        gp = f"params.blocks.{g_name}."
        for offset, i in enumerate(range(start, end)):
            bp = f"blocks.{i}."
            wq = raw[f"{gp}w_q"][offset].float().T.contiguous()
            wk = raw[f"{gp}w_k"][offset].float().T.contiguous()
            wv = raw[f"{gp}w_v"][offset].float().T.contiguous()
            sd[f"{bp}attn.qkv.weight"] = torch.cat([wq, wk, wv], dim=0).contiguous()
            sd[f"{bp}attn.proj.weight"] = raw[f"{gp}w_proj"][offset].float().T.contiguous()
            sd[f"{bp}mlp.up.weight"] = raw[f"{gp}w_up"][offset].float().T.contiguous()
            sd[f"{bp}mlp.down.weight"] = raw[f"{gp}w_down"][offset].float().T.contiguous()
            if f"{gp}qk_gain_logit" in raw:
                sd[f"{bp}attn.qk_gain_logit"] = raw[f"{gp}qk_gain_logit"][offset].float().clone()
            if f"{gp}theme_proj" in raw:
                sd[f"{bp}theme_proj.weight"] = raw[f"{gp}theme_proj"][offset].float().T.contiguous()
                sd[f"{bp}theme_gate"] = raw[f"{gp}theme_gate"][offset].float().clone()

    if mcfg.arch != "flat":
        sd["limbic.w_in.weight"] = raw["params.limbic.w_in"].float().T.contiguous()
        sd["limbic.w_lat"] = raw["params.limbic.w_lat"].float().clone()
        if "params.limbic.decay_log" in raw:
            sd["limbic.decay_log"] = raw["params.limbic.decay_log"].float().clone()
        if "params.limbic.decay_logit" in raw:
            sd["limbic.decay_logit"] = raw["params.limbic.decay_logit"].float().clone()
        if mcfg.limbic_mode == "mode_a":
            sd["limbic.w_out.weight"] = raw["params.limbic.w_out"].float().T.contiguous()
        else:
            sd["limbic.micro_bank.w1"] = raw["params.limbic.micro_w1"].float().clone()
            sd["limbic.micro_bank.w2"] = raw["params.limbic.micro_w2"].float().clone()
        sd["limbic.theta"] = raw["buffers.limbic.theta"].float().clone()
        sd["limbic.ema_rate"] = raw["buffers.limbic.ema_rate"].float().clone()
        sd["limbic.in_mean"] = raw["buffers.limbic.in_mean"].float().clone()
        if "buffers.limbic.in_var" in raw:
            sd["limbic.in_var"] = raw["buffers.limbic.in_var"].float().clone()
        sd["limbic.in_mean_ready"] = torch.tensor(1, dtype=torch.bool)

    model = build_model(mcfg, seed=0)
    # Match exact buffer keys present on main's OrganosLM (e.g. diag_mask, cos, sin, local_attn_mask)
    cur_sd = model.state_dict()
    for k in cur_sd:
        if k not in sd and (k.endswith(("diag_mask", "cos", "sin", "local_attn_mask"))):
            sd[k] = cur_sd[k]
    # Drop extra keys not in main's limbic if any (e.g. in_var if not a buffer)
    for k in list(sd.keys()):
        if k not in cur_sd:
            del sd[k]
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device=device, dtype=torch.bfloat16)
    # Keep limbic in fp32 for gfx1200 safety and exact recurrence
    if model.limbic is not None:
        model.limbic.float()
    model.eval()
    return model, mcfg, meta


# ---------------------------------------------------------------------------
# Fast exact / batched VJP Jacobian-lens engine
# ---------------------------------------------------------------------------

def compute_j_matrix_vjp(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    inputs_list: list[torch.Tensor],
    *,
    d_out: int,
    d_in: int,
    basis_out: torch.Tensor | None = None,
    start_pos: int = 0,
    vjp_chunk: int = 64,
    use_math_sdpa: bool = True,
    verbose_label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute context-averaged causal Jacobian J = E_{x,p}[sum_{p'>=p} dh_{L,p'}/dh_{ell,p}].

    If `basis_out` is None, computes exact full (d_out, d_in) matrix.
    If `basis_out` is (K, d_out) orthonormal rows, computes exact projected (K, d_in) = basis_out @ J.
    Also returns empirical input covariance Sigma_h (d_in, d_in) across the same positions.
    """
    device = inputs_list[0].device
    if basis_out is None:
        P = torch.eye(d_out, device=device, dtype=torch.float32)
    else:
        P = basis_out.to(device=device, dtype=torch.float32)
    K = P.shape[0]

    J_acc = torch.zeros((K, d_in), device=device, dtype=torch.float64)
    sum_h = torch.zeros((d_in,), device=device, dtype=torch.float64)
    sum_hh = torch.zeros((d_in, d_in), device=device, dtype=torch.float64)
    total_pos = 0

    t0 = time.perf_counter()
    # Decide whether batched VJP works cleanly on this forward_fn
    batched_ok = vjp_chunk > 1

    for b_idx, h0 in enumerate(inputs_list):
        h_in = h0.detach().clone().requires_grad_(True)
        # Collect h stats for covariance Sigma_h
        with torch.no_grad():
            hs = h_in[:, start_pos:, :].float().reshape(-1, d_in)
            sum_h += hs.sum(dim=0, dtype=torch.float64)
            sum_hh += (hs.T @ hs).to(torch.float64)
            n_pos = int(hs.shape[0])
            total_pos += n_pos

        ctx_mgr = (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            if use_math_sdpa
            else torch.enable_grad()
        )
        with ctx_mgr:
            h_L = forward_fn(h_in)  # (B, T, d_out)
            # Sum h_L over batch and all readout positions p' >= start_pos -> (d_out,)
            S = h_L[:, start_pos:, :].float().sum(dim=(0, 1))  # (d_out,)

            if batched_ok:
                try:
                    for c0 in range(0, K, vjp_chunk):
                        c1 = min(K, c0 + vjp_chunk)
                        P_blk = P[c0:c1]  # (C, d_out)
                        # (C, B, T, d_in)
                        retain = (c1 < K)
                        (grads,) = torch.autograd.grad(
                            S,
                            h_in,
                            grad_outputs=P_blk,
                            retain_graph=retain,
                            is_grads_batched=True,
                        )
                        # Sum over (B, p >= start_pos) -> (C, d_in)
                        J_acc[c0:c1] += grads[:, :, start_pos:, :].sum(dim=(1, 2), dtype=torch.float64)
                except RuntimeError as e:
                    if b_idx == 0 and c0 == 0:
                        print(f"  [{verbose_label}] batched VJP fallback ({e.__class__.__name__}: {str(e)[:80]}); using sequential VJP")
                        batched_ok = False
                        # Re-run forward cleanly for sequential loop
                        del h_L, S
                        h_in = h0.detach().clone().requires_grad_(True)
                        h_L = forward_fn(h_in)
                        S = h_L[:, start_pos:, :].float().sum(dim=(0, 1))
                        for k in range(K):
                            scalar = torch.dot(P[k], S)
                            (g,) = torch.autograd.grad(scalar, h_in, retain_graph=(k + 1 < K))
                            J_acc[k] += g[:, start_pos:, :].sum(dim=(0, 1), dtype=torch.float64)
                    else:
                        raise
            else:
                for k in range(K):
                    scalar = torch.dot(P[k], S)
                    (g,) = torch.autograd.grad(scalar, h_in, retain_graph=(k + 1 < K))
                    J_acc[k] += g[:, start_pos:, :].sum(dim=(0, 1), dtype=torch.float64)

        del h_in, h_L, S
        if (b_idx + 1) % max(1, len(inputs_list) // 4) == 0 or b_idx == len(inputs_list) - 1:
            dt = time.perf_counter() - t0
            print(f"  [{verbose_label}] batch {b_idx+1}/{len(inputs_list)} ({total_pos} pos) elapsed {dt:.1f}s", flush=True)

    J = (J_acc / max(1, total_pos)).cpu().numpy()
    mu = (sum_h / max(1, total_pos)).cpu().numpy()
    Sigma = (sum_hh / max(1, total_pos)).cpu().numpy() - np.outer(mu, mu)
    return J, Sigma


# ---------------------------------------------------------------------------
# Text passage & shared single-token vocabulary helpers
# ---------------------------------------------------------------------------

def decode_passages_from_val_bin(bin_path: Path, tok_path: Path, n_passages: int = 128, tok_per_passage: int = 180) -> list[str]:
    """Decode clean English text passages from an Organos uint16 val.bin so all models read identical text."""
    tok = Tokenizer.from_file(str(tok_path))
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    stride = max(tok_per_passage, len(arr) // (n_passages + 4))
    passages = []
    for i in range(n_passages):
        s = i * stride
        chunk = arr[s : s + tok_per_passage].tolist()
        text = tok.decode(chunk, skip_special_tokens=True).strip()
        if len(text) > 100:
            passages.append(text)
    return passages


def tokenize_passages_organos(tok: Tokenizer, passages: list[str], seq_len: int = 128) -> torch.Tensor:
    seqs = []
    for p in passages:
        ids = tok.encode(p).ids
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])
    return torch.tensor(seqs, dtype=torch.long)


def extract_single_token_words_tokenizers_lib(tok: Tokenizer) -> dict[str, int]:
    """Return {lowercase_word: token_id} for clean leading-space alphabetic >=3-letter single tokens."""
    vocab = tok.get_vocab()
    words: dict[str, int] = {}
    for s, tid in vocab.items():
        # Handle GPT-2 BPE 'Ġword' or SentencePiece '▁word' or literal ' word'
        if s.startswith(("Ġ", "▁", " ")):
            w = s[1:]
        else:
            continue
        if len(w) >= 3 and w.isalpha() and w.islower():
            # Verify round-trip single token
            enc = tok.encode(" " + w).ids
            if len(enc) == 1 and enc[0] == tid:
                words[w] = int(tid)
    return words


def extract_single_token_words_hf(hf_tok: Any) -> dict[str, int]:
    """Return {lowercase_word: token_id} for HF AutoTokenizer."""
    vocab = hf_tok.get_vocab()
    words: dict[str, int] = {}
    for s, tid in vocab.items():
        if s.startswith(("Ġ", "▁", " ")):
            w = s[1:]
        else:
            continue
        if len(w) >= 3 and w.isalpha() and w.islower():
            enc = hf_tok.encode(" " + w, add_special_tokens=False)
            if len(enc) == 1 and enc[0] == int(tid):
                words[w] = int(tid)
    return words


def stem_disjoint_split(words: list[str], n_test: int, seed: int = 42) -> tuple[list[str], list[str]]:
    """Split words into stem-disjoint (prefix-5 disjoint) fit and test sets."""
    rng = np.random.default_rng(seed)
    by_stem: dict[str, list[str]] = {}
    for w in sorted(words):
        stem = w[:5] if len(w) >= 5 else w
        by_stem.setdefault(stem, []).append(w)
    stems = list(by_stem.keys())
    rng.shuffle(stems)
    test_words: list[str] = []
    fit_words: list[str] = []
    for st in stems:
        if len(test_words) < n_test:
            # Take 1 word per test stem to match Table 1 style
            test_words.append(by_stem[st][0])
        else:
            fit_words.extend(by_stem[st])
    return fit_words, test_words[:n_test]


# ---------------------------------------------------------------------------
# Organos Forward Helpers (Theme J-lens & Loop-Pass J-lens)
# ---------------------------------------------------------------------------

def organos_split_forward(model: OrganosLM, idx: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run OrganosLM and capture pre-loop, post-loop1, post-loop2, post-loop3, theme_ctx, and pre-norm h_L."""
    x = rms_norm(model.embed(idx))
    for i in range(model.limbic_layer):
        x = model.blocks[i](x, model.cos, model.sin, theme_ctx=None, local_mask=model.local_attn_mask)

    theme_ctx = None
    act_seq = None
    micro_outs = None
    if model.limbic is not None:
        limbic_in = x.detach() if model.cfg.limbic_detach_input else x
        # Capture act_seq via spy
        captured: list[torch.Tensor] = []
        orig_readout = model.limbic._readout
        def _spy(h_norm: torch.Tensor, s_seq: torch.Tensor) -> torch.Tensor:
            captured.append(s_seq.detach().float())
            return orig_readout(h_norm, s_seq)
        model.limbic._readout = _spy
        try:
            theme_ctx, _ = model.limbic(limbic_in, idx, compute_aux=False)
        finally:
            model.limbic._readout = orig_readout
        act_seq = captured[0]  # (B, T, M)
        # Also compute per-node Mode B average vector contributions if Mode B
        if hasattr(model.limbic, "micro_bank") and model.limbic.micro_bank is not None:
            mb = model.limbic.micro_bank
            with torch.no_grad():
                h_in_m = limbic_in.float()
                # Compute per-node MLP output only where active (done per-node outside if needed)
                micro_outs = (h_in_m, act_seq)

    # Prelude
    h = x
    p_end = model.loop_prelude
    c_start = len(model.blocks) - model.loop_coda
    for i in range(model.limbic_layer, p_end):
        h = model.blocks[i](h, model.cos, model.sin, theme_ctx=theme_ctx, local_mask=model.local_attn_mask)
    x_prelude = h

    states = {"x_embed_norm": x, "theme_ctx": theme_ctx, "act_seq": act_seq, "x_prelude": x_prelude, "micro_in": micro_outs}
    # Looped core
    for r in range(model.loop_passes):
        if r == 0 or model.loop_gate is None:
            hr = h
        else:
            g_in = torch.cat((rms_norm(x_prelude), rms_norm(h)), dim=-1)
            g = torch.sigmoid(model.loop_gate(g_in) + model.loop_gate_bias)
            hr = x_prelude + g * (h - x_prelude)
        y = hr
        for i in range(p_end, c_start):
            y = model.blocks[i](y, model.cos, model.sin, theme_ctx=theme_ctx, local_mask=model.local_attn_mask)
        h = hr + model.loop_gain[r] * (y - hr)
        states[f"after_pass_{r+1}"] = h

    for i in range(c_start, len(model.blocks)):
        h = model.blocks[i](h, model.cos, model.sin, theme_ctx=theme_ctx, local_mask=model.local_attn_mask)
    states["h_L"] = h
    return states


def organos_tail_from_theme(model: OrganosLM, x_start: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return differentiable f(theme_ctx) -> h_L (pre-final-RMSNorm)."""
    p_end = model.loop_prelude
    c_start = len(model.blocks) - model.loop_coda

    def _fn(tctx: torch.Tensor) -> torch.Tensor:
        tctx_cast = tctx.to(dtype=x_start.dtype)
        h = x_start
        for i in range(model.limbic_layer, p_end):
            h = model.blocks[i](h, model.cos, model.sin, theme_ctx=tctx_cast, local_mask=model.local_attn_mask)
        x_pre = h
        for r in range(model.loop_passes):
            if r == 0 or model.loop_gate is None:
                hr = h
            else:
                g_in = torch.cat((rms_norm(x_pre), rms_norm(h)), dim=-1)
                g = torch.sigmoid(model.loop_gate(g_in) + model.loop_gate_bias)
                hr = x_pre + g * (h - x_pre)
            y = hr
            for i in range(p_end, c_start):
                y = model.blocks[i](y, model.cos, model.sin, theme_ctx=tctx_cast, local_mask=model.local_attn_mask)
            h = hr + model.loop_gain[r] * (y - hr)
        for i in range(c_start, len(model.blocks)):
            h = model.blocks[i](h, model.cos, model.sin, theme_ctx=tctx_cast, local_mask=model.local_attn_mask)
        return h

    return _fn


def organos_tail_from_loop_stage(
    model: OrganosLM,
    stage: str,
    x_prelude_fixed: torch.Tensor,
    theme_ctx_fixed: torch.Tensor | None,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return differentiable f(h_stage) -> h_L from 'x_prelude', 'after_pass_1', 'after_pass_2', or 'after_pass_3'."""
    p_end = model.loop_prelude
    c_start = len(model.blocks) - model.loop_coda
    start_pass = {
        "x_prelude": 0,
        "after_pass_1": 1,
        "after_pass_2": 2,
        "after_pass_3": 3,
    }[stage]

    def _fn(h_in: torch.Tensor) -> torch.Tensor:
        h = h_in
        x_pre = h_in if stage == "x_prelude" else x_prelude_fixed
        for r in range(start_pass, model.loop_passes):
            if r == 0 or model.loop_gate is None:
                hr = h
            else:
                g_in = torch.cat((rms_norm(x_pre), rms_norm(h)), dim=-1)
                g = torch.sigmoid(model.loop_gate(g_in) + model.loop_gate_bias)
                hr = x_pre + g * (h - x_pre)
            y = hr
            for i in range(p_end, c_start):
                y = model.blocks[i](y, model.cos, model.sin, theme_ctx=theme_ctx_fixed, local_mask=model.local_attn_mask)
            h = hr + model.loop_gain[r] * (y - hr)
        for i in range(c_start, len(model.blocks)):
            h = model.blocks[i](h, model.cos, model.sin, theme_ctx=theme_ctx_fixed, local_mask=model.local_attn_mask)
        return h

    return _fn


# ---------------------------------------------------------------------------
# Probe 1A: Theme J-Lens & Organos-16.5M / 110M Hybrid vs Flat J-Space
# ---------------------------------------------------------------------------

def run_organos_model_probe(
    name: str,
    model: OrganosLM,
    tok: Tokenizer,
    seq_batches: list[torch.Tensor],
    device: torch.device,
    out_dir: Path,
    *,
    do_theme_jlens: bool = True,
    stages: tuple[str, ...] = ("x_prelude", "after_pass_1", "after_pass_2", "after_pass_3"),
    vjp_chunk: int = 64,
) -> dict[str, Any]:
    print(f"\n==================== PROBE 1A: {name} ====================", flush=True)
    d = model.cfg.d_model
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Sanity CE loss check (proves loader parity)
    ce_losses = []
    with torch.no_grad():
        for x in seq_batches[:4]:
            x = x.to(device)
            logits, loss, _ = model(x[:, :-1], x[:, 1:], compute_aux=False)
            ce_losses.append(float(loss.item()))
    mean_ce = float(np.mean(ce_losses))
    print(f"  [{name}] Sanity CE loss (4 batches): {mean_ce:.4f} nats (finite={math.isfinite(mean_ce)})", flush=True)

    # 2. Precompute cached forward states across batches
    cached_batches = []
    # Also accumulate per-node trigger token counts and Mode B mean output vectors d_m
    has_limbic = model.limbic is not None
    n_nodes = model.cfg.limbic_nodes if has_limbic else 0
    d_theme = model.cfg.theme_dim if has_limbic else 0
    node_fire_cnt = np.zeros(n_nodes, dtype=np.int64)
    node_dir_sum = np.zeros((n_nodes, d_theme), dtype=np.float64)
    node_tok_counts: list[dict[int, int]] = [dict() for _ in range(n_nodes)]
    total_toks = 0

    with torch.no_grad():
        for x_cpu in seq_batches:
            x = x_cpu.to(device)
            st = organos_split_forward(model, x)
            cached_batches.append({
                "x": x_cpu,
                "x_embed_norm": st["x_embed_norm"].detach(),
                "theme_ctx": st["theme_ctx"].detach() if st["theme_ctx"] is not None else None,
                "x_prelude": st["x_prelude"].detach(),
                "after_pass_1": st["after_pass_1"].detach(),
                "after_pass_2": st["after_pass_2"].detach(),
                "after_pass_3": st["after_pass_3"].detach(),
            })
            if has_limbic and st["act_seq"] is not None:
                act = st["act_seq"]  # (B, T, M)
                B, T, M = act.shape
                total_toks += B * T
                act_flat = act.reshape(-1, M)
                x_flat = x_cpu.reshape(-1).numpy()
                active_mask = act_flat > 0.0
                node_fire_cnt += active_mask.sum(dim=0).cpu().numpy()

                if hasattr(model.limbic, "micro_bank") and model.limbic.micro_bank is not None:
                    mb = model.limbic.micro_bank
                    h_flat = st["x_embed_norm"].float().reshape(-1, d)
                    w1 = mb.w1.float()  # (M, d, h)
                    w2 = mb.w2.float()  # (M, h, d_theme)
                    for m in range(M):
                        idx_m = torch.nonzero(active_mask[:, m], as_tuple=False).squeeze(-1)
                        if idx_m.numel() == 0:
                            continue
                        hm = h_flat[idx_m]  # (nm, d)
                        z = F.leaky_relu(hm @ w1[m], negative_slope=0.5).square()
                        out_m = (z @ w2[m])  # (nm, d_theme), unit firing direction before scaling by s
                        # Weight by firing strength s to match actual mean theme contribution direction
                        sm = act_flat[idx_m, m].unsqueeze(-1)
                        node_dir_sum[m] += (out_m * sm).sum(dim=0, dtype=torch.float64).cpu().numpy()
                        for tid in x_flat[idx_m.cpu().numpy()]:
                            tid_i = int(tid)
                            node_tok_counts[m][tid_i] = node_tok_counts[m].get(tid_i, 0) + 1
                elif hasattr(model.limbic, "w_out"):
                    # Mode A: constant direction per node = column m of w_out
                    w_out = model.limbic.w_out.weight.detach().float().cpu().numpy()  # (d_theme, M)
                    for m in range(M):
                        node_dir_sum[m] = w_out[:, m] * max(1, node_fire_cnt[m])

    # Effective readout matrix U = head.weight (Organos uses parameter-free rms_norm so g = 1)
    U = model.head.weight.detach().float().cpu().numpy()  # (V, d)
    result: dict[str, Any] = {
        "name": name,
        "d_model": d,
        "vocab": model.cfg.vocab,
        "sanity_ce_nats": round(mean_ce, 5),
        "n_batches": len(seq_batches),
    }

    # 3. Theme J-Lens (for hybrid Organos models)
    if has_limbic and do_theme_jlens:
        print(f"  [{name}] Computing exact Theme J-Lens J_theme ({d} x {d_theme})...", flush=True)
        # Compute J_theme using one forward per batch
        J_theme_acc = torch.zeros((d, d_theme), device=device, dtype=torch.float64)
        total_p = 0
        t0 = time.perf_counter()
        P_eye = torch.eye(d, device=device, dtype=torch.float32)
        batched_ok = vjp_chunk > 1
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for bi, cb in enumerate(cached_batches):
                tctx0 = cb["theme_ctx"].detach().clone().float().requires_grad_(True)
                fn = organos_tail_from_theme(model, cb["x_embed_norm"])
                h_L = fn(tctx0)
                S = h_L.float().sum(dim=(0, 1))  # (d,)
                total_p += int(tctx0.shape[0] * tctx0.shape[1])
                if batched_ok:
                    try:
                        for c0 in range(0, d, vjp_chunk):
                            c1 = min(d, c0 + vjp_chunk)
                            (grads,) = torch.autograd.grad(
                                S, tctx0, grad_outputs=P_eye[c0:c1], retain_graph=(c1 < d), is_grads_batched=True
                            )
                            J_theme_acc[c0:c1] += grads.sum(dim=(1, 2), dtype=torch.float64)
                    except RuntimeError as e:
                        print(f"  [{name}] theme batched VJP fallback: {str(e)[:80]}")
                        batched_ok = False
                        tctx0 = cb["theme_ctx"].detach().clone().float().requires_grad_(True)
                        h_L = fn(tctx0)
                        S = h_L.float().sum(dim=(0, 1))
                        for k in range(d):
                            (g,) = torch.autograd.grad(S[k], tctx0, retain_graph=(k + 1 < d))
                            J_theme_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
                else:
                    for k in range(d):
                        (g,) = torch.autograd.grad(S[k], tctx0, retain_graph=(k + 1 < d))
                        J_theme_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
                del tctx0, h_L, S
        J_theme = (J_theme_acc / max(1, total_p)).cpu().numpy()  # (d, d_theme)
        print(f"  [{name}] Theme J-Lens done in {time.perf_counter()-t0:.1f}s", flush=True)
        np.save(out_dir / f"{name}_J_theme.npy", J_theme.astype(np.float32))

        theme_spec = spectral_summary(J_theme)
        # V_theme = U @ J_theme -> (V, d_theme)
        V_theme = U @ J_theme  # row t is v_t^{theme}
        # Node mean directions d_m
        d_nodes = np.zeros((n_nodes, d_theme), dtype=np.float64)
        for m in range(n_nodes):
            if node_fire_cnt[m] > 0:
                d_nodes[m] = node_dir_sum[m] / node_fire_cnt[m]

        # Score every node's causal J-lens vocabulary readout: scores[m, t] = (v_t^{theme})^T d_m
        # Filter clean printable words for human inspection
        clean_tids = []
        clean_strs = []
        for tid in range(model.cfg.vocab):
            s = tok.decode([tid])
            if len(s.strip()) >= 3 and s.strip().isalpha():
                clean_tids.append(tid)
                clean_strs.append(s)
        clean_tids_arr = np.array(clean_tids, dtype=np.int64)
        V_clean = V_theme[clean_tids_arr]  # (V_clean, d_theme)

        # Inspect top 10 most active nodes
        fire_rates = node_fire_cnt / max(1, total_toks)
        top_nodes = np.argsort(fire_rates)[::-1][:10]
        node_reports = []
        for m in top_nodes:
            m = int(m)
            dm = d_nodes[m]
            dn = np.linalg.norm(dm)
            if dn < 1e-12:
                continue
            dm_u = dm / dn
            logits_pred = V_clean @ dm_u  # (V_clean,)
            top_pos = np.argsort(logits_pred)[::-1][:8]
            top_neg = np.argsort(logits_pred)[:6]
            top_trig = sorted(node_tok_counts[m].items(), key=lambda kv: -kv[1])[:6]
            node_reports.append({
                "node": m,
                "fire_rate": round(float(fire_rates[m]), 4),
                "mean_dir_norm": round(float(dn), 4),
                "j_gain_norm": round(float(np.linalg.norm(J_theme @ dm_u)), 4),
                "top_triggers": [tok.decode([t]).strip() for t, _ in top_trig],
                "j_promoted": [clean_strs[i].strip() for i in top_pos],
                "j_suppressed": [clean_strs[i].strip() for i in top_neg],
            })

        # Within-model causal steering verification of Theme J-lens (Eq. 6):
        # Perturb theme_ctx along top-12 Limbic node directions on 16 held-out passages and correlate
        # predicted logit shifts (V_clean @ dm_u) with actual observed double-centered log-prob shifts!
        steer_nodes = [int(m) for m in np.argsort(fire_rates)[::-1][:12] if np.linalg.norm(d_nodes[m]) > 1e-12]
        obs_mat = []
        pred_mat = []
        with torch.no_grad():
            eval_cbs = cached_batches[:2]
            tctx_rms = float(np.median([cb["theme_ctx"].float().norm(dim=-1).median().item() for cb in eval_cbs]))
            # Baseline log-probs
            base_lps = []
            for cb in eval_cbs:
                hL0 = organos_tail_from_theme(model, cb["x_embed_norm"])(cb["theme_ctx"])
                lg0 = model.head(rms_norm(hL0)).float()
                if model.cfg.softcap > 0:
                    lg0 = model.cfg.softcap * torch.tanh(lg0 / model.cfg.softcap)
                lp0 = F.log_softmax(lg0[:, 16:, :], dim=-1).mean(dim=(0, 1))
                base_lps.append(lp0)
            base_lp = torch.stack(base_lps).mean(dim=0)[clean_tids_arr].cpu().numpy()

            for m in steer_nodes:
                dm_u = d_nodes[m] / np.linalg.norm(d_nodes[m])
                delta = torch.tensor(dm_u * (0.5 * tctx_rms), device=device, dtype=torch.float32)
                steered_lps = []
                for cb in eval_cbs:
                    tc = cb["theme_ctx"].float().clone()
                    tc[:, 16:, :] = tc[:, 16:, :] + delta
                    hL1 = organos_tail_from_theme(model, cb["x_embed_norm"])(tc)
                    lg1 = model.head(rms_norm(hL1)).float()
                    if model.cfg.softcap > 0:
                        lg1 = model.cfg.softcap * torch.tanh(lg1 / model.cfg.softcap)
                    lp1 = F.log_softmax(lg1[:, 16:, :], dim=-1).mean(dim=(0, 1))
                    steered_lps.append(lp1)
                st_lp = torch.stack(steered_lps).mean(dim=0)[clean_tids_arr].cpu().numpy()
                obs_mat.append(st_lp - base_lp)
                pred_mat.append(V_clean @ dm_u)

        obs_dc = double_center(np.array(obs_mat))
        pred_dc = double_center(np.array(pred_mat))
        row_rhos = [float(spearmanr(pred_dc[i], obs_dc[i]).statistic) for i in range(len(steer_nodes))]

        # Lateral chain J-space cosine check
        w_lat = model.limbic.w_lat.detach().float().cpu().numpy()  # (M, M)
        np.fill_diagonal(w_lat, 0.0)
        # J-space projected node outputs: out_J[m] = J_theme @ d_nodes[m]
        out_J = (J_theme @ d_nodes.T).T  # (M, d)
        out_Jn = out_J / np.maximum(np.linalg.norm(out_J, axis=1, keepdims=True), 1e-12)
        flat_idx = np.argsort(w_lat.ravel())[::-1][:10]
        top_chains = []
        for idx_f in flat_idx:
            dst, src = divmod(int(idx_f), n_nodes)
            cos_j = float(np.dot(out_Jn[src], out_Jn[dst]))
            # Top 4 promoted words of src and dst
            src_top = [clean_strs[i].strip() for i in np.argsort(V_clean @ (d_nodes[src] / (np.linalg.norm(d_nodes[src]) + 1e-12)))[::-1][:4]]
            dst_top = [clean_strs[i].strip() for i in np.argsort(V_clean @ (d_nodes[dst] / (np.linalg.norm(d_nodes[dst]) + 1e-12)))[::-1][:4]]
            top_chains.append({
                "src": int(src), "dst": int(dst), "w_lat": round(float(w_lat[dst, src]), 3),
                "j_output_cos": round(cos_j, 4),
                "src_promoted": src_top, "dst_promoted": dst_top,
            })

        # Compare cosine of top-50 positive lateral edges vs random pairs
        top50_cos = []
        for idx_f in np.argsort(w_lat.ravel())[::-1][:50]:
            dst, src = divmod(int(idx_f), n_nodes)
            top50_cos.append(float(np.dot(out_Jn[src], out_Jn[dst])))
        all_cos = out_Jn @ out_Jn.T
        off_diag = all_cos[~np.eye(n_nodes, dtype=bool)]

        result["theme_jlens"] = {
            "spectrum": theme_spec,
            "causal_steering_spearman_mean": round(float(np.mean(row_rhos)), 4),
            "causal_steering_spearman_min": round(float(np.min(row_rhos)), 4),
            "causal_steering_spearman_max": round(float(np.max(row_rhos)), 4),
            "lateral_top50_j_cos_mean": round(float(np.mean(top50_cos)), 4),
            "all_node_pairs_j_cos_mean": round(float(np.mean(off_diag)), 4),
            "all_node_pairs_j_abs_cos_mean": round(float(np.mean(np.abs(off_diag))), 4),
            "top_nodes": node_reports,
            "top_lateral_chains": top_chains[:6],
        }
        print(
            f"  [{name}] Theme J-Lens: eff_rank={theme_spec['effective_rank']}/{d_theme}, "
            f"causal_spearman={result['theme_jlens']['causal_steering_spearman_mean']:.3f}, "
            f"top50_lat_j_cos={result['theme_jlens']['lateral_top50_j_cos_mean']:+.3f} "
            f"(bg {result['theme_jlens']['all_node_pairs_j_cos_mean']:+.3f})",
            flush=True,
        )

    # 4. Residual-stream J-Lens across loop stages
    stage_metrics: dict[str, Any] = {}
    for stg in stages:
        print(f"  [{name}] Computing residual J-Lens at stage={stg} ({d} x {d})...", flush=True)
        # Compute batch-by-batch because each batch has its own x_prelude / theme_ctx
        J_acc = torch.zeros((d, d), device=device, dtype=torch.float64)
        sum_h = torch.zeros((d,), device=device, dtype=torch.float64)
        sum_hh = torch.zeros((d, d), device=device, dtype=torch.float64)
        total_p = 0
        P_eye = torch.eye(d, device=device, dtype=torch.float32)
        batched_ok = vjp_chunk > 1
        t0 = time.perf_counter()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for bi, cb in enumerate(cached_batches):
                h0 = cb[stg].detach().clone().requires_grad_(True)
                with torch.no_grad():
                    hs = h0.float().reshape(-1, d)
                    sum_h += hs.sum(dim=0, dtype=torch.float64)
                    sum_hh += (hs.T @ hs).to(torch.float64)
                    total_p += int(hs.shape[0])
                fn = organos_tail_from_loop_stage(model, stg, cb["x_prelude"], cb["theme_ctx"])
                h_L = fn(h0)
                S = h_L.float().sum(dim=(0, 1))
                if batched_ok:
                    try:
                        for c0 in range(0, d, vjp_chunk):
                            c1 = min(d, c0 + vjp_chunk)
                            (grads,) = torch.autograd.grad(
                                S, h0, grad_outputs=P_eye[c0:c1], retain_graph=(c1 < d), is_grads_batched=True
                            )
                            J_acc[c0:c1] += grads.sum(dim=(1, 2), dtype=torch.float64)
                    except RuntimeError as e:
                        print(f"  [{name}:{stg}] batched VJP fallback: {str(e)[:80]}")
                        batched_ok = False
                        h0 = cb[stg].detach().clone().requires_grad_(True)
                        h_L = fn(h0)
                        S = h_L.float().sum(dim=(0, 1))
                        for k in range(d):
                            (g,) = torch.autograd.grad(S[k], h0, retain_graph=(k + 1 < d))
                            J_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
                else:
                    for k in range(d):
                        (g,) = torch.autograd.grad(S[k], h0, retain_graph=(k + 1 < d))
                        J_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
                del h0, h_L, S

        J = (J_acc / max(1, total_p)).cpu().numpy()
        mu = (sum_h / max(1, total_p)).cpu().numpy()
        Sigma = (sum_hh / max(1, total_p)).cpu().numpy() - np.outer(mu, mu)
        np.save(out_dir / f"{name}_J_{stg}.npy", J.astype(np.float32))
        np.save(out_dir / f"{name}_Sigma_{stg}.npy", Sigma.astype(np.float32))
        spec = spectral_summary(J)
        stage_metrics[stg] = {"spectrum": spec, "elapsed_s": round(time.perf_counter() - t0, 1)}
        print(
            f"  [{name}:{stg}] eff_rank={spec['effective_rank']}/{d}, "
            f"sv0={spec['spectral_norm']:.2f}, top64_E={spec.get('energy_top_64')}, "
            f"elapsed={stage_metrics[stg]['elapsed_s']}s",
            flush=True,
        )

    np.save(out_dir / f"{name}_U.npy", U.astype(np.float32))
    result["stages"] = stage_metrics
    return result


# ---------------------------------------------------------------------------
# Probe 1B: Ouro-1.4B J-Space + Cross-Model Thought-Swap Sanity Test
# ---------------------------------------------------------------------------

def ouro_compute_pass_jacobians(
    backbone: OuroBackbone,
    seq_batches: list[torch.Tensor],
    taps: tuple[int, ...] = (0, 1, 2),
    *,
    basis_out: torch.Tensor | None = None,
    vjp_chunk: int = 32,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute exact (or basis_out-projected) J_{tap -> final_pre_norm} for Ouro-1.4B."""
    device = next(backbone.parameters()).device
    d = backbone.hidden_size
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    # Pre-run forward passes under no_grad to cache pre-injection h_tap
    cached_taps: dict[int, list[torch.Tensor]] = {t: [] for t in taps}
    with torch.no_grad():
        for x_cpu in seq_batches:
            x = x_cpu.to(device)
            h_list, _ = backbone.forward_passes(x, n_passes=backbone.total_ut_steps)
            for t in taps:
                cached_taps[t].append(h_list[t].detach())

    J_map: dict[int, np.ndarray] = {}
    Sigma_map: dict[int, np.ndarray] = {}
    for tap in taps:
        def _tail(h_in: torch.Tensor, _tap: int = tap) -> torch.Tensor:
            cos, sin = backbone.get_rope(h_in.shape[1], h_in.device, h_in.dtype)
            h = h_in
            for step_idx in range(_tap + 1, backbone.total_ut_steps):
                # Inside run_pass, all passes apply layers then self.norm EXCEPT we want pre-final-norm at final step!
                for layer in backbone.layers:
                    h = layer(h, cos, sin)
                if step_idx < backbone.total_ut_steps - 1:
                    h = backbone.norm(h)
            return h  # exact pre-final-norm h_L of final pass!

        print(f"  [Ouro-1.4B] Computing J_pass_{tap}->3...", flush=True)
        J_t, Sig_t = compute_j_matrix_vjp(
            _tail,
            cached_taps[tap],
            d_out=d,
            d_in=d,
            basis_out=basis_out,
            start_pos=0,
            vjp_chunk=vjp_chunk,
            use_math_sdpa=True,
            verbose_label=f"Ouro-tap{tap}",
        )
        J_map[tap] = J_t
        Sigma_map[tap] = Sig_t
    return J_map, Sigma_map


def hf_compute_layer_jacobian(
    hf_model: nn.Module,
    seq_batches: list[torch.Tensor],
    layer_frac: float = 0.75,
    *,
    basis_out: torch.Tensor | None = None,
    vjp_chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute exact (or basis_out-projected) J_ell for a HuggingFace Qwen3/Llama CausalLM."""
    device = next(hf_model.parameters()).device
    base = hf_model.model
    layers = base.layers
    n_layers = len(layers)
    ell = max(1, min(n_layers - 2, int(round(layer_frac * n_layers))))
    d = hf_model.config.hidden_size
    for p in hf_model.parameters():
        p.requires_grad_(False)
    hf_model.eval()

    # Build causal mask once (all batches same T)
    T = seq_batches[0].shape[1]
    model_dtype = next(hf_model.parameters()).dtype
    causal_mask = torch.full((1, 1, T, T), float("-inf"), device=device, dtype=model_dtype)
    causal_mask = torch.triu(causal_mask, diagonal=1)

    # Capture h_ell (residual stream AFTER layer ell-1) with exact causal mask
    cached_h: list[tuple[torch.Tensor, Any, Any]] = []
    with torch.no_grad():
        for b_idx, x_cpu in enumerate(seq_batches):
            x = x_cpu.to(device)
            h = base.embed_tokens(x)
            pos_ids = torch.arange(x.shape[1], device=device).unsqueeze(0)
            pos_emb = base.rotary_emb(h, pos_ids)
            for i in range(ell):
                out = layers[i](h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out[0] if isinstance(out, tuple) else out
            cached_h.append((h.detach(), pos_emb, pos_ids))
            if b_idx == 0:
                # Parity sanity check against hf_model.forward on batch 0
                h_chk = h.clone()
                for i in range(ell, n_layers):
                    out = layers[i](h_chk, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                    h_chk = out[0] if isinstance(out, tuple) else out
                h_chk_norm = base.norm(h_chk)
                ref_out = base(x, use_cache=False).last_hidden_state
                max_diff = float((h_chk_norm.float() - ref_out.float()).abs().max().item())
                print(f"  [HF-L{ell}/{n_layers}] Split-forward parity vs model.forward max_diff={max_diff:.2e}", flush=True)
                assert max_diff < 1e-1, f"Split-forward parity failed: {max_diff}"

    P = torch.eye(d, device=device, dtype=torch.float32) if basis_out is None else basis_out.to(device=device, dtype=torch.float32)
    K = P.shape[0]
    J_acc = torch.zeros((K, d), device=device, dtype=torch.float64)
    sum_h = torch.zeros((d,), device=device, dtype=torch.float64)
    sum_hh = torch.zeros((d, d), device=device, dtype=torch.float64)
    total_pos = 0
    batched_ok = vjp_chunk > 1
    t0 = time.perf_counter()

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for bi, (h_det, pos_emb, pos_ids) in enumerate(cached_h):
            h0 = h_det.clone().requires_grad_(True)
            with torch.no_grad():
                hs = h0.float().reshape(-1, d)
                sum_h += hs.sum(dim=0, dtype=torch.float64)
                sum_hh += (hs.T @ hs).to(torch.float64)
                total_pos += int(hs.shape[0])

            h = h0
            for i in range(ell, n_layers):
                out = layers[i](h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                h = out[0] if isinstance(out, tuple) else out
            # h is exact pre-final-RMSNorm h_L
            S = h.float().sum(dim=(0, 1))
            if batched_ok:
                try:
                    for c0 in range(0, K, vjp_chunk):
                        c1 = min(K, c0 + vjp_chunk)
                        (grads,) = torch.autograd.grad(
                            S, h0, grad_outputs=P[c0:c1], retain_graph=(c1 < K), is_grads_batched=True
                        )
                        J_acc[c0:c1] += grads.sum(dim=(1, 2), dtype=torch.float64)
                except RuntimeError as e:
                    print(f"  [HF-L{ell}] batched VJP fallback: {str(e)[:80]}")
                    batched_ok = False
                    del h, S
                    h0 = h_det.clone().requires_grad_(True)
                    h = h0
                    for i in range(ell, n_layers):
                        out = layers[i](h, attention_mask=causal_mask, position_ids=pos_ids, position_embeddings=pos_emb)
                        h = out[0] if isinstance(out, tuple) else out
                    S = h.float().sum(dim=(0, 1))
                    for k in range(K):
                        (g,) = torch.autograd.grad(torch.dot(P[k], S), h0, retain_graph=(k + 1 < K))
                        J_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
            else:
                for k in range(K):
                    (g,) = torch.autograd.grad(torch.dot(P[k], S), h0, retain_graph=(k + 1 < K))
                    J_acc[k] += g.sum(dim=(0, 1), dtype=torch.float64)
            del h0, h, S
            if (bi + 1) % max(1, len(cached_h) // 4) == 0 or bi == len(cached_h) - 1:
                print(f"  [HF-L{ell}/{n_layers}] batch {bi+1}/{len(cached_h)} elapsed {time.perf_counter()-t0:.1f}s", flush=True)

    J = (J_acc / max(1, total_pos)).cpu().numpy()
    mu = (sum_h / max(1, total_pos)).cpu().numpy()
    Sigma = (sum_hh / max(1, total_pos)).cpu().numpy() - np.outer(mu, mu)
    return J, Sigma, ell


@torch.no_grad()
def ouro_steer_eval(
    backbone: OuroBackbone,
    prompt_ids: torch.Tensor,
    tap: int,
    steer_vecs: np.ndarray,
    eval_tids: np.ndarray,
    target_pos_in_eval: np.ndarray,
    alpha: float = 0.75,
) -> dict[str, Any]:
    """Steer Ouro-1.4B at pass boundary `tap` (Eq. 5) and measure Δ_rel (Eq. 11) + log-prob matrix."""
    device = next(backbone.parameters()).device
    x = prompt_ids.to(device)
    cos, sin = backbone.get_rope(x.shape[1], device, backbone.embed_tokens.weight.dtype)
    h_list, _ = backbone.forward_passes(x, n_passes=backbone.total_ut_steps)
    h_tap = h_list[tap]  # (B, T, d)
    # Centered residual norm r_tilde (Sec. 3.3)
    h_c = h_tap[:, 16:, :].float() - h_tap[:, 16:, :].float().mean(dim=(0, 1), keepdim=True)
    r_tilde = float(h_c.norm(dim=-1).median().item())

    # Baseline log-probs and raw logits on eval_tids
    eval_tids_t = torch.tensor(eval_tids, device=device, dtype=torch.long)
    base_logits = backbone.lm_head(h_list[-1][:, 16:, :]).float()  # (B, T-16, V)
    base_lp = F.log_softmax(base_logits, dim=-1).mean(dim=(0, 1))[eval_tids_t].cpu().numpy()
    base_z = base_logits.mean(dim=(0, 1))[eval_tids_t].cpu().numpy()

    def _run_from_tap(h_mod: torch.Tensor) -> torch.Tensor:
        h = h_mod
        for _ in range(tap + 1, backbone.total_ut_steps):
            h = backbone.run_pass(h, cos, sin, use_checkpoint=False)
        return backbone.lm_head(h[:, 16:, :]).float()

    delta_lps = []
    delta_rels = []
    for i in range(steer_vecs.shape[0]):
        v = steer_vecs[i].astype(np.float64)
        vn = np.linalg.norm(v)
        if vn < 1e-12:
            delta_lps.append(np.zeros(len(eval_tids)))
            delta_rels.append(0.0)
            continue
        delta = torch.tensor((v / vn) * (alpha * r_tilde), device=device, dtype=h_tap.dtype)
        h_mod = h_tap.clone()
        h_mod[:, 16:, :] = h_mod[:, 16:, :] + delta
        lg = _run_from_tap(h_mod)
        lp = F.log_softmax(lg, dim=-1).mean(dim=(0, 1))[eval_tids_t].cpu().numpy()
        z = lg.mean(dim=(0, 1))[eval_tids_t].cpu().numpy()
        dz = z - base_z
        ti = int(target_pos_in_eval[i])
        others = (dz.sum() - dz[ti]) / max(1, len(dz) - 1)
        delta_rels.append(float(dz[ti] - others))
        delta_lps.append(lp - base_lp)

    return {
        "r_tilde": r_tilde,
        "delta_rel_mean": float(np.mean(delta_rels)),
        "delta_rel_median": float(np.median(delta_rels)),
        "delta_rel_pos_rate": float(np.mean(np.array(delta_rels) > 0.0)),
        "delta_lps": np.array(delta_lps, dtype=np.float64),
    }


TRAIT_PAIRS: dict[str, tuple[list[str], list[str]]] = {
    "philosophical_vs_casual": (
        [
            "Consider the epistemological foundations of moral obligation: if a maxim cannot be universalized without contradiction, then rational agency requires rejecting it.",
            "From an Aristotelian perspective, eudaimonia is not a transient hedonic state but an activity of the soul in accordance with practical wisdom and virtue.",
            "The distinction between analytic and synthetic propositions raises a deeper metaphysical question about whether necessary truths depend solely on conceptual relations.",
            "In political philosophy, legitimacy rests not merely on de facto authority but on whether institutional norms can be justified to free and equal citizens.",
            "Utilitarian calculus faces the classic objection that aggregating welfare across distinct persons ignores the moral separateness of individuals.",
            "Phenomenological inquiry examines the intentional structure of consciousness before imposing causal or mechanistic assumptions from empirical science.",
        ],
        [
            "Hey, I grabbed a quick sandwich from the corner shop and then watched two episodes of that cooking show before taking a nap on the couch.",
            "Honestly I just tossed the groceries in the fridge, texted my buddy about weekend plans, and forgot where I put my car keys again.",
            "Look, the weather was super nice today so we walked down to the beach, bought some ice cream, and hung out until sunset.",
            "I tried fixing the squeaky kitchen cabinet with a screwdriver I found in the junk drawer, and somehow it still makes the exact same noise.",
            "Yesterday was pretty chill, I played a few rounds of cards with my sister, ordered pizza with extra cheese, and went to bed early.",
            "Wait until you see the funny cat video someone sent me this morning—it jumped straight into a cardboard box and slid across the floor.",
        ],
    ),
    "deductive_logic_vs_opinion": (
        [
            "Premise 1: Every mammal is warm-blooded. Premise 2: Every whale is a mammal. Therefore, by syllogistic transitivity, every whale is warm-blooded.",
            "Assume for contradiction that the square root of two is rational and written in lowest terms p/q; then both p and q must be even, contradicting coprimality.",
            "If P implies Q, and Q implies R, and not-R holds, then by modus tollens not-Q holds, and applying modus tollens again yields not-P.",
            "Given that all prime numbers greater than two are odd, the sum of any two primes greater than two is necessarily even and therefore composite.",
            "Case 1: n is even, so n(n+1) is divisible by 2. Case 2: n is odd, so n+1 is even and n(n+1) is divisible by 2. In all cases, n(n+1) is even.",
            "If a relation is reflexive, symmetric, and transitive on a set S, then its equivalence classes partition S into mutually disjoint nonempty subsets.",
        ],
        [
            "I kind of feel like the movie could have been a bit shorter, though honestly everyone I talked to seemed to enjoy the soundtrack a lot.",
            "In my personal opinion, autumn is probably the nicest season because the air feels crisp and sweaters are just more comfortable to wear.",
            "It seems to me that dark chocolate tastes way better with coffee than milk chocolate does, even though plenty of people would probably disagree.",
            "Maybe the restaurant changed chefs recently, because the soup tasted somewhat spicier than I remembered from last summer.",
            "I guess I would rather take the train than drive downtown, mostly because parking is annoying and you can just relax and look out the window.",
            "Honestly, blue paint looks much calmer in a bedroom than bright yellow, at least from what I have seen in friends' apartments.",
        ],
    ),
}


@torch.no_grad()
def extract_trait_vecs_ouro(backbone: OuroBackbone, hf_tok: Any, tap: int) -> dict[str, np.ndarray]:
    device = next(backbone.parameters()).device
    vecs = {}
    for name, (pos_texts, neg_texts) in TRAIT_PAIRS.items():
        def _mean_h(texts: list[str]) -> np.ndarray:
            hs = []
            for t in texts:
                ids = torch.tensor([hf_tok.encode(t, add_special_tokens=False)], device=device)
                h_list, _ = backbone.forward_passes(ids, n_passes=tap + 1)
                hs.append(h_list[tap][0, 4:, :].float().mean(dim=0).cpu().numpy())
            return np.mean(hs, axis=0)
        vecs[name] = _mean_h(pos_texts) - _mean_h(neg_texts)
    return vecs


@torch.no_grad()
def extract_trait_vecs_hf(hf_model: nn.Module, hf_tok: Any, ell: int) -> dict[str, np.ndarray]:
    device = next(hf_model.parameters()).device
    base = hf_model.model
    vecs = {}
    for name, (pos_texts, neg_texts) in TRAIT_PAIRS.items():
        def _mean_h(texts: list[str]) -> np.ndarray:
            hs = []
            for t in texts:
                ids = torch.tensor([hf_tok.encode(t, add_special_tokens=False)], device=device)
                h = base.embed_tokens(ids)
                pos_ids = torch.arange(ids.shape[1], device=device).unsqueeze(0)
                pos_emb = base.rotary_emb(h, pos_ids)
                T = ids.shape[1]
                mask = torch.triu(torch.full((1, 1, T, T), float("-inf"), device=device, dtype=h.dtype), diagonal=1)
                for i in range(ell):
                    out = base.layers[i](h, attention_mask=mask, position_ids=pos_ids, position_embeddings=pos_emb)
                    h = out[0] if isinstance(out, tuple) else out
                hs.append(h[0, 4:, :].float().mean(dim=0).cpu().numpy())
            return np.mean(hs, axis=0)
        vecs[name] = _mean_h(pos_texts) - _mean_h(neg_texts)
    return vecs


@torch.no_grad()
def eval_trait_steering_ouro(
    backbone: OuroBackbone,
    hf_tok: Any,
    tap: int,
    steer_vec: np.ndarray,
    trait_name: str,
    alpha: float = 0.35,
) -> float:
    """Measure log-prob shift on held-out positive minus negative continuations (scalar shift in nats)."""
    device = next(backbone.parameters()).device
    pos_eval = {
        "philosophical_vs_casual": "Therefore, moral justification requires examining whether the underlying principle holds universally across rational agents.",
        "deductive_logic_vs_opinion": "By logical necessity, if the premises hold and the inference rule is valid, the conclusion cannot be false.",
    }[trait_name]
    neg_eval = {
        "philosophical_vs_casual": "Anyway, we just grabbed some snacks from the store and watched funny clips on the couch all afternoon.",
        "deductive_logic_vs_opinion": "I guess I just sort of prefer the cozy vibe and the taste, though everybody has their own favorite.",
    }[trait_name]
    prefix = "To put it simply: "

    def _cont_logprob(cont: str, delta_vec: torch.Tensor | None) -> float:
        p_ids = hf_tok.encode(prefix, add_special_tokens=False)
        c_ids = hf_tok.encode(cont, add_special_tokens=False)
        ids = torch.tensor([p_ids + c_ids], device=device)
        cos, sin = backbone.get_rope(ids.shape[1], device, backbone.embed_tokens.weight.dtype)
        h_list, _ = backbone.forward_passes(ids, n_passes=tap + 1)
        h = h_list[tap].clone()
        if delta_vec is not None:
            r_med = float(h.float().norm(dim=-1).median().item())
            h = h + delta_vec * (alpha * r_med)
        for _ in range(tap + 1, backbone.total_ut_steps):
            h = backbone.run_pass(h, cos, sin, use_checkpoint=False)
        logits = backbone.lm_head(h).float()
        lp = F.log_softmax(logits[:, :-1, :], dim=-1)
        targets = ids[:, 1:]
        tok_lp = lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)[0]
        return float(tok_lp[len(p_ids) - 1 :].mean().item())

    v = steer_vec.astype(np.float64)
    vn = np.linalg.norm(v)
    delta_t = torch.tensor(v / max(vn, 1e-12), device=device, dtype=backbone.embed_tokens.weight.dtype)
    base_margin = _cont_logprob(pos_eval, None) - _cont_logprob(neg_eval, None)
    steer_margin = _cont_logprob(pos_eval, delta_t) - _cont_logprob(neg_eval, delta_t)
    return float(steer_margin - base_margin)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1 J-Space Diagnostics (1A & 1B)")
    p.add_argument("--probe", choices=["1a", "1b", "both"], default="both")
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/organos/runs/phase1_jspace"))
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/data"))
    p.add_argument("--step9-ckpt", type=Path, default=Path("/mnt/organos/runs/phase1_ckpts/step9/ckpt.pt"))
    p.add_argument("--g2-hybrid-st", type=Path, default=Path("/mnt/organos/runs/phase1_ckpts/gate2_110m_hybrid_s0/final.safetensors"))
    p.add_argument("--g2-flat-st", type=Path, default=Path("/mnt/organos/runs/phase1_ckpts/gate2_110m_flat_s0/final.safetensors"))
    p.add_argument("--tok-32k", type=Path, default=Path("/mnt/organos/repo/data_32k_20b/tokenizer_32k.json"))
    p.add_argument("--ouro-dir", type=Path, default=None)
    p.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--n-passages", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--vjp-chunk", type=int, default=64)
    p.add_argument("--proj-k", type=int, default=256, help="Exact top-K unembedding SVD projection for >=1B models (0 = full exact d)")
    p.add_argument("--reuse-ouro-j", action="store_true", help="Reuse saved ouro_J_tap*.npy if present")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "phase1_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary.update({
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_passages": args.n_passages,
        "seq_len": args.seq_len,
    })

    # Build shared English FineWeb + Philosophy text passages from local val bins
    fw_passages = decode_passages_from_val_bin(args.data_dir / "val.bin", args.data_dir / "tokenizer.json", n_passages=args.n_passages)
    phil_passages = decode_passages_from_val_bin(args.data_dir / "val_philosophy_ethics.bin", args.data_dir / "tokenizer.json", n_passages=args.n_passages)
    print(f"Loaded {len(fw_passages)} FineWeb and {len(phil_passages)} Philosophy shared text passages", flush=True)

    # ---------------- PROBE 1A ----------------
    if args.probe in ("1a", "both"):
        p1a: dict[str, Any] = {}
        tok_8k = Tokenizer.from_file(str(args.data_dir / "tokenizer.json"))
        tok_32k = Tokenizer.from_file(str(args.tok_32k))

        # 1A.1: Step 9 16.5M
        if args.step9_ckpt.exists():
            m16, _ = load_organos_pt(args.step9_ckpt, device)
            m16 = m16.to(dtype=torch.bfloat16)
            if m16.limbic is not None:
                m16.limbic.float()
            seqs_fw = tokenize_passages_organos(tok_8k, fw_passages, args.seq_len)
            batches_fw = [seqs_fw[i : i + args.batch_size] for i in range(0, len(seqs_fw), args.batch_size)]
            p1a["step9_16m_fineweb"] = run_organos_model_probe(
                "step9_16m_fw", m16, tok_8k, batches_fw, device, args.out_dir, vjp_chunk=args.vjp_chunk
            )
            del m16
            gc.collect()
            torch.cuda.empty_cache()

        # 1A.2: Gate 2 110M Hybrid & Flat (FineWeb + Philosophy)
        if args.g2_hybrid_st.exists() and args.g2_flat_st.exists():
            seqs_fw32 = tokenize_passages_organos(tok_32k, fw_passages, args.seq_len)
            batches_fw32 = [seqs_fw32[i : i + args.batch_size] for i in range(0, len(seqs_fw32), args.batch_size)]
            seqs_ph32 = tokenize_passages_organos(tok_32k, phil_passages, args.seq_len)
            batches_ph32 = [seqs_ph32[i : i + args.batch_size] for i in range(0, len(seqs_ph32), args.batch_size)]

            m110_h, _, meta_h = load_organos_jax_safetensors(args.g2_hybrid_st, device)
            p1a["g2_110m_hybrid_fw"] = run_organos_model_probe(
                "g2_110m_hybrid_fw", m110_h, tok_32k, batches_fw32, device, args.out_dir, vjp_chunk=args.vjp_chunk
            )
            p1a["g2_110m_hybrid_phil"] = run_organos_model_probe(
                "g2_110m_hybrid_phil", m110_h, tok_32k, batches_ph32, device, args.out_dir,
                do_theme_jlens=True, stages=("after_pass_3",), vjp_chunk=args.vjp_chunk
            )
            del m110_h
            gc.collect()
            torch.cuda.empty_cache()

            m110_f, _, meta_f = load_organos_jax_safetensors(args.g2_flat_st, device)
            p1a["g2_110m_flat_fw"] = run_organos_model_probe(
                "g2_110m_flat_fw", m110_f, tok_32k, batches_fw32, device, args.out_dir,
                do_theme_jlens=False, vjp_chunk=args.vjp_chunk
            )
            p1a["g2_110m_flat_phil"] = run_organos_model_probe(
                "g2_110m_flat_phil", m110_f, tok_32k, batches_ph32, device, args.out_dir,
                do_theme_jlens=False, stages=("after_pass_3",), vjp_chunk=args.vjp_chunk
            )
            del m110_f
            gc.collect()
            torch.cuda.empty_cache()

            # Cross-model CKA between Organos-110M hybrid and loop_flat-110M across loop passes
            words_32k = extract_single_token_words_tokenizers_lib(tok_32k)
            wlist = sorted(words_32k.keys())[:1500]
            tids = np.array([words_32k[w] for w in wlist], dtype=np.int64)
            Uh = np.load(args.out_dir / "g2_110m_hybrid_fw_U.npy")[tids]
            Uf = np.load(args.out_dir / "g2_110m_flat_fw_U.npy")[tids]
            Ku_h, Ku_f = cosine_kernel(Uh), cosine_kernel(Uf)
            cka_hf: dict[str, Any] = {
                "n_words": len(wlist),
                "static_unembed_cka": round(debiased_cka(Ku_h, Ku_f), 4),
            }
            for stg in ("x_prelude", "after_pass_1", "after_pass_2", "after_pass_3"):
                Jh = np.load(args.out_dir / f"g2_110m_hybrid_fw_J_{stg}.npy")
                Jf = np.load(args.out_dir / f"g2_110m_flat_fw_J_{stg}.npy")
                Sh = np.load(args.out_dir / f"g2_110m_hybrid_fw_Sigma_{stg}.npy")
                Sf = np.load(args.out_dir / f"g2_110m_flat_fw_Sigma_{stg}.npy")
                Vh = Uh @ Jh
                Vf = Uf @ Jf
                Sh_sqrt, _ = matrix_sqrt_invsqrt(Sh, eps=1e-3)
                Sf_sqrt, _ = matrix_sqrt_invsqrt(Sf, eps=1e-3)
                cka_hf[stg] = {
                    "K_J_cka": round(debiased_cka(cosine_kernel(Vh), cosine_kernel(Vf)), 4),
                    "K_S_cka": round(debiased_cka(cosine_kernel(Vh @ Sh_sqrt), cosine_kernel(Vf @ Sf_sqrt)), 4),
                }
            # Philosophy pass 3
            Jh_p = np.load(args.out_dir / "g2_110m_hybrid_phil_J_after_pass_3.npy")
            Jf_p = np.load(args.out_dir / "g2_110m_flat_phil_J_after_pass_3.npy")
            cka_hf["philosophy_after_pass_3_K_J_cka"] = round(
                debiased_cka(cosine_kernel(Uh @ Jh_p), cosine_kernel(Uf @ Jf_p)), 4
            )
            p1a["hybrid_vs_flat_110m_cka"] = cka_hf
            print(f"  [110M Hybrid vs Flat CKA]: {json.dumps(cka_hf)}", flush=True)

        summary["probe_1a"] = p1a
        (args.out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------- PROBE 1B ----------------
    if args.probe in ("1b", "both"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print("\n==================== PROBE 1B: OURO-1.4B + CROSS-MODEL THOUGHT-SWAP ====================", flush=True)
        # Resolve cached Ouro-1.4B snapshot
        ouro_dir = args.ouro_dir
        if ouro_dir is None:
            hub = Path("/mnt/organos/.hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots")
            snaps = sorted(hub.glob("*")) if hub.exists() else []
            if snaps:
                ouro_dir = snaps[0]
            else:
                from huggingface_hub import snapshot_download
                ouro_dir = Path(snapshot_download("ByteDance/Ouro-1.4B", ignore_patterns=["assets/*"]))
        print(f"  Using Ouro-1.4B from {ouro_dir}", flush=True)

        ouro_tok = AutoTokenizer.from_pretrained(str(ouro_dir), trust_remote_code=False)
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=False)
        ouro_words = extract_single_token_words_hf(ouro_tok)
        teacher_words = extract_single_token_words_hf(teacher_tok)
        shared_words = sorted(set(ouro_words.keys()) & set(teacher_words.keys()))
        print(f"  Shared single-token English words (Ouro x {args.teacher_model}): {len(shared_words)}", flush=True)
        # Cap at 3500 evenly spread words if huge, preserving stem-disjoint fit/test
        if len(shared_words) > 3500:
            rng_w = np.random.default_rng(0)
            shared_words = sorted(rng_w.choice(shared_words, size=3500, replace=False).tolist())
        fit_words, test_words = stem_disjoint_split(shared_words, n_test=120, seed=42)
        all_eval_words = fit_words + test_words
        print(f"  Stem-disjoint split: {len(fit_words)} fit words, {len(test_words)} held-out test words", flush=True)

        # Tokenize shared passages for Ouro and Teacher
        def _tok_hf(htok: Any, texts: list[str], seq_len: int) -> list[torch.Tensor]:
            seqs = []
            for t in texts:
                ids = htok.encode(t, add_special_tokens=False)
                if len(ids) >= seq_len:
                    seqs.append(ids[:seq_len])
            arr = torch.tensor(seqs, dtype=torch.long)
            return [arr[i : i + args.batch_size] for i in range(0, len(arr), args.batch_size)]

        ouro_batches = _tok_hf(ouro_tok, fw_passages, args.seq_len)
        teacher_batches = _tok_hf(teacher_tok, fw_passages, args.seq_len)

        # --- Step 1B.1: Load Ouro-1.4B, compute effective U, pass-boundary Jacobians, and trait vecs ---
        ouro = OuroBackbone.from_pretrained(ouro_dir, device=device, dtype=torch.bfloat16)
        g_ouro = ouro.norm.weight.detach().float().cpu().numpy()  # (d_ouro,)
        ouro_tids = np.array([ouro_words[w] for w in all_eval_words], dtype=np.int64)
        U_ouro_shared = (ouro.lm_head.weight.detach()[ouro_tids].float().cpu().numpy()) * g_ouro[None, :]  # (N_words, d_ouro)

        # Exact SVD basis of U_ouro_shared if proj_k > 0 (otherwise full identity)
        if args.proj_k > 0 and args.proj_k < ouro.hidden_size:
            _, s_u, Vt_u = np.linalg.svd(U_ouro_shared - U_ouro_shared.mean(0, keepdims=True), full_matrices=False)
            var_cap = float(np.sum(s_u[: args.proj_k] ** 2) / np.sum(s_u ** 2))
            P_ouro = torch.tensor(Vt_u[: args.proj_k], dtype=torch.float32)  # (K, d_ouro)
            print(f"  [Ouro] Using top-{args.proj_k} unembedding SVD basis (captures {var_cap*100:.2f}% variance of shared U)", flush=True)
        else:
            var_cap = 1.0
            P_ouro = None
            print(f"  [Ouro] Computing FULL exact {ouro.hidden_size}x{ouro.hidden_size} Jacobian", flush=True)

        cached_ouro_ok = all(
            (args.out_dir / f"ouro_J_tap{t}.npy").exists()
            and (args.out_dir / f"ouro_Sigma_tap{t}.npy").exists()
            for t in (0, 1, 2)
        )
        if cached_ouro_ok and args.reuse_ouro_j:
            print("  [Ouro] Reusing saved ouro_J_tap{0,1,2}.npy from disk!", flush=True)
            J_ouro_map = {t: np.load(args.out_dir / f"ouro_J_tap{t}.npy").astype(np.float64) for t in (0, 1, 2)}
            Sig_ouro_map = {t: np.load(args.out_dir / f"ouro_Sigma_tap{t}.npy").astype(np.float64) for t in (0, 1, 2)}
        else:
            J_ouro_map, Sig_ouro_map = ouro_compute_pass_jacobians(
                ouro, ouro_batches, taps=(0, 1, 2), basis_out=P_ouro, vjp_chunk=min(args.vjp_chunk, 32)
            )
        # Reconstruct J-lens vectors V_ouro[tap] = (U_ouro_shared @ P.T) @ J_proj  (exact in span(P))
        V_ouro_map: dict[int, np.ndarray] = {}
        ouro_specs: dict[str, Any] = {"u_svd_var_captured": round(var_cap, 4)}
        for tap in (0, 1, 2):
            Jt = J_ouro_map[tap]
            ouro_specs[f"tap_{tap}_to_3"] = spectral_summary(Jt)
            np.save(args.out_dir / f"ouro_J_tap{tap}.npy", Jt.astype(np.float32))
            np.save(args.out_dir / f"ouro_Sigma_tap{tap}.npy", Sig_ouro_map[tap].astype(np.float32))
            if P_ouro is not None:
                P_np = P_ouro.numpy()  # (K, d)
                V_ouro_map[tap] = (U_ouro_shared @ P_np.T) @ Jt  # (N_words, d)
            else:
                V_ouro_map[tap] = U_ouro_shared @ Jt

        # Extract Ouro's own trait vectors at tap=0 and tap=2
        ouro_traits_t0 = extract_trait_vecs_ouro(ouro, ouro_tok, tap=0)
        ouro_traits_t2 = extract_trait_vecs_ouro(ouro, ouro_tok, tap=2)

        # Also compare Organos-110M hybrid vs flat against Ouro-1.4B (if Probe 1A ran!)
        p1b: dict[str, Any] = {
            "teacher_model": args.teacher_model,
            "n_shared_words": len(all_eval_words),
            "n_fit_words": len(fit_words),
            "n_test_words": len(test_words),
            "ouro_pass_spectra": ouro_specs,
        }
        if (args.out_dir / "g2_110m_hybrid_fw_U.npy").exists():
            tok_32k = Tokenizer.from_file(str(args.tok_32k))
            w32 = extract_single_token_words_tokenizers_lib(tok_32k)
            common_110_ouro = sorted(set(w32.keys()) & set(all_eval_words))
            idx_ouro_c = [all_eval_words.index(w) for w in common_110_ouro]
            tids_32_c = np.array([w32[w] for w in common_110_ouro], dtype=np.int64)
            V_ouro_ref = V_ouro_map[2][idx_ouro_c]
            K_ouro_ref = cosine_kernel(V_ouro_ref)
            Sig_o_sqrt, _ = matrix_sqrt_invsqrt(Sig_ouro_map[2], eps=1e-3)
            KS_ouro_ref = cosine_kernel(V_ouro_ref @ Sig_o_sqrt)

            Uh_c = np.load(args.out_dir / "g2_110m_hybrid_fw_U.npy")[tids_32_c]
            Uf_c = np.load(args.out_dir / "g2_110m_flat_fw_U.npy")[tids_32_c]
            ref_cmp: dict[str, Any] = {
                "n_common_words": len(common_110_ouro),
                "static_unembed_hybrid_vs_ouro": round(debiased_cka(cosine_kernel(Uh_c), cosine_kernel(U_ouro_shared[idx_ouro_c])), 4),
                "static_unembed_flat_vs_ouro": round(debiased_cka(cosine_kernel(Uf_c), cosine_kernel(U_ouro_shared[idx_ouro_c])), 4),
                "shuffled_null": shuffled_cka_null(K_ouro_ref, cosine_kernel(Uh_c), n_perm=50),
            }
            for stg in ("x_prelude", "after_pass_1", "after_pass_2", "after_pass_3"):
                Jh = np.load(args.out_dir / f"g2_110m_hybrid_fw_J_{stg}.npy")
                Jf = np.load(args.out_dir / f"g2_110m_flat_fw_J_{stg}.npy")
                Sh_s, _ = matrix_sqrt_invsqrt(np.load(args.out_dir / f"g2_110m_hybrid_fw_Sigma_{stg}.npy"), eps=1e-3)
                Sf_s, _ = matrix_sqrt_invsqrt(np.load(args.out_dir / f"g2_110m_flat_fw_Sigma_{stg}.npy"), eps=1e-3)
                Vh = Uh_c @ Jh
                Vf = Uf_c @ Jf
                ref_cmp[stg] = {
                    "hybrid_K_J_vs_ouro": round(debiased_cka(cosine_kernel(Vh), K_ouro_ref), 4),
                    "flat_K_J_vs_ouro": round(debiased_cka(cosine_kernel(Vf), K_ouro_ref), 4),
                    "hybrid_K_S_vs_ouro": round(debiased_cka(cosine_kernel(Vh @ Sh_s), KS_ouro_ref), 4),
                    "flat_K_S_vs_ouro": round(debiased_cka(cosine_kernel(Vf @ Sf_s), KS_ouro_ref), 4),
                }
            # Philosophy pass 3
            Jh_p = np.load(args.out_dir / "g2_110m_hybrid_phil_J_after_pass_3.npy")
            Jf_p = np.load(args.out_dir / "g2_110m_flat_phil_J_after_pass_3.npy")
            ref_cmp["phil_after_pass_3_hybrid_vs_ouro"] = round(debiased_cka(cosine_kernel(Uh_c @ Jh_p), K_ouro_ref), 4)
            ref_cmp["phil_after_pass_3_flat_vs_ouro"] = round(debiased_cka(cosine_kernel(Uf_c @ Jf_p), K_ouro_ref), 4)
            p1b["organos_110m_vs_ouro_1_4b"] = ref_cmp
            print(f"  [110M vs Ouro-1.4B J-space CKA]: {json.dumps(ref_cmp)}", flush=True)

        # Free Ouro temporarily while computing teacher J-lens (fits comfortably in 14 GiB VRAM)
        ouro_cpu_tids = ouro_tids
        del ouro
        gc.collect()
        torch.cuda.empty_cache()

        # --- Step 1B.2: Load Teacher LM, compute its J-lens + trait vectors ---
        print(f"  Loading teacher model {args.teacher_model} in bf16 (eager attn, low_cpu_mem_usage)...", flush=True)
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_model,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
        ).to(device)
        teacher.eval()
        g_t = teacher.model.norm.weight.detach().float().cpu().numpy()
        t_tids = np.array([teacher_words[w] for w in all_eval_words], dtype=np.int64)
        U_t_shared = (teacher.lm_head.weight.detach()[t_tids].float().cpu().numpy()) * g_t[None, :]

        if args.proj_k > 0 and args.proj_k < teacher.config.hidden_size:
            _, s_ut, Vt_ut = np.linalg.svd(U_t_shared - U_t_shared.mean(0, keepdims=True), full_matrices=False)
            var_cap_t = float(np.sum(s_ut[: args.proj_k] ** 2) / np.sum(s_ut ** 2))
            P_t = torch.tensor(Vt_ut[: args.proj_k], dtype=torch.float32)
            print(f"  [Teacher] Using top-{args.proj_k} SVD basis ({var_cap_t*100:.2f}% variance)", flush=True)
        else:
            var_cap_t = 1.0
            P_t = None

        J_t, Sig_t, ell_t = hf_compute_layer_jacobian(
            teacher, teacher_batches, layer_frac=0.80, basis_out=P_t, vjp_chunk=min(args.vjp_chunk, 32)
        )
        np.save(args.out_dir / "teacher_J.npy", J_t.astype(np.float32))
        np.save(args.out_dir / "teacher_Sigma.npy", Sig_t.astype(np.float32))
        V_teacher = ((U_t_shared @ P_t.numpy().T) @ J_t) if P_t is not None else (U_t_shared @ J_t)
        teacher_traits = extract_trait_vecs_hf(teacher, teacher_tok, ell=ell_t)

        del teacher, J_t
        gc.collect()
        torch.cuda.empty_cache()

        # --- Step 1B.3: Observational J-space CKA (Teacher <-> Ouro-1.4B) ---
        K_t = cosine_kernel(V_teacher)
        Sig_t_sqrt, _ = matrix_sqrt_invsqrt(Sig_t, eps=1e-3)
        KS_t = cosine_kernel(V_teacher @ Sig_t_sqrt)
        cka_t_ouro: dict[str, Any] = {
            "teacher_layer": ell_t,
            "static_unembed_cka": round(debiased_cka(cosine_kernel(U_t_shared), cosine_kernel(U_ouro_shared)), 4),
            "shuffled_null": shuffled_cka_null(K_t, cosine_kernel(V_ouro_map[2]), n_perm=50),
        }
        for tap in (0, 1, 2):
            Ko = cosine_kernel(V_ouro_map[tap])
            Sig_o_s, _ = matrix_sqrt_invsqrt(Sig_ouro_map[tap], eps=1e-3)
            KSo = cosine_kernel(V_ouro_map[tap] @ Sig_o_s)
            cka_t_ouro[f"tap_{tap}"] = {
                "K_J_cka": round(debiased_cka(K_t, Ko), 4),
                "K_S_cka": round(debiased_cka(KS_t, KSo), 4),
            }
        p1b["teacher_vs_ouro_cka"] = cka_t_ouro
        print(f"  [{args.teacher_model} vs Ouro-1.4B CKA]: {json.dumps(cka_t_ouro)}", flush=True)
        del K_t, KS_t, Sig_t, Sig_t_sqrt
        gc.collect()

        # --- Step 1B.4: Fit Procrustes, Whiten-Rotate-Recolor, Ridge, Shuffled & Causal Steering on Ouro-1.4B ---
        ouro = OuroBackbone.from_pretrained(ouro_dir, device=device, dtype=torch.bfloat16)
        n_fit = len(fit_words)
        X_fit, X_test = V_teacher[:n_fit], V_teacher[n_fit:]

        # Held-out prompts for causal steering (16 passages of 128 tokens from Philosophy val!)
        phil_ouro_batches = _tok_hf(ouro_tok, phil_passages[:16], args.seq_len)
        prompt_ids = torch.cat(phil_ouro_batches[:2], dim=0)[:8]  # 8 held-out 128-tok prompts
        # Evaluate steering over 40 held-out test words (target + side effects across 500 non-target words)
        n_steer = min(40, len(test_words))
        eval_word_indices = np.concatenate([
            np.arange(n_fit, n_fit + n_steer),
            np.linspace(0, n_fit - 1, min(460, n_fit), dtype=np.int64),
        ])
        eval_tids = ouro_cpu_tids[eval_word_indices]
        target_pos = np.arange(n_steer, dtype=np.int64)

        transfer_results: dict[str, Any] = {}
        for tap in (0, 2):
            Y_fit, Y_test = V_ouro_map[tap][:n_fit], V_ouro_map[tap][n_fit:]
            R_proc, xm, ym = fit_procrustes(X_fit, Y_fit)
            M_wrr, _, _ = fit_whiten_rotate_recolor(X_fit, Y_fit, eps=1e-2)
            W_ridge, _, _, best_lam = fit_ridge(X_fit, Y_fit)
            rng_s = np.random.default_rng(123)
            perm = rng_s.permutation(n_fit)
            R_shuf, _, _ = fit_procrustes(X_fit, Y_fit[perm])

            X_ts = X_test[:n_steer] - xm
            Y_ts = Y_test[:n_steer] - ym
            vecs_own = Y_ts
            vecs_proc = X_ts @ R_proc.T
            vecs_wrr = X_ts @ M_wrr.T
            vecs_ridge = X_ts @ W_ridge.T
            vecs_shuf = X_ts @ R_shuf.T

            # Cosine alignment to Ouro's own held-out J-lens vectors
            def _mean_cos(A: np.ndarray, B: np.ndarray) -> float:
                An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
                Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
                return float(np.mean(np.sum(An * Bn, axis=1)))

            ev_own = ouro_steer_eval(ouro, prompt_ids, tap, vecs_own, eval_tids, target_pos, alpha=0.6)
            ev_proc = ouro_steer_eval(ouro, prompt_ids, tap, vecs_proc, eval_tids, target_pos, alpha=0.6)
            ev_wrr = ouro_steer_eval(ouro, prompt_ids, tap, vecs_wrr, eval_tids, target_pos, alpha=0.6)
            ev_ridge = ouro_steer_eval(ouro, prompt_ids, tap, vecs_ridge, eval_tids, target_pos, alpha=0.6)
            ev_shuf = ouro_steer_eval(ouro, prompt_ids, tap, vecs_shuf, eval_tids, target_pos, alpha=0.6)

            # Side-effect Spearman correlation vs own vector (Eq. 7, excluding target column!)
            own_dc = double_center(ev_own["delta_lps"])
            def _side_spearman(ev_other: dict[str, Any]) -> float:
                oth_dc = double_center(ev_other["delta_lps"])
                rhos = []
                for i in range(n_steer):
                    mask = np.ones(own_dc.shape[1], dtype=bool)
                    mask[i] = False
                    rhos.append(float(spearmanr(own_dc[i, mask], oth_dc[i, mask]).statistic))
                return float(np.mean(rhos))

            # Within-model J-lens prediction check on Ouro's own vectors
            pred_own = np.array([V_ouro_map[tap][eval_word_indices] @ (vecs_own[i] / (np.linalg.norm(vecs_own[i]) + 1e-12)) for i in range(n_steer)])
            pred_own_dc = double_center(pred_own)
            within_rhos = [float(spearmanr(pred_own_dc[i], own_dc[i]).statistic) for i in range(n_steer)]

            # Appendix N trait / thought-swap check using word-only rotation!
            ouro_traits = ouro_traits_t0 if tap == 0 else ouro_traits_t2
            trait_report: dict[str, Any] = {}
            for tname, tvec_src in teacher_traits.items():
                tvec_own = ouro_traits[tname]
                tvec_proc = tvec_src @ R_proc.T
                tvec_wrr = tvec_src @ M_wrr.T
                tvec_shuf = tvec_src @ R_shuf.T
                def _cos1(a: np.ndarray, b: np.ndarray) -> float:
                    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
                sh_own = eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_own, tname)
                sh_proc = eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_proc, tname)
                sh_wrr = eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_wrr, tname)
                sh_shuf = eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_shuf, tname)
                trait_report[tname] = {
                    "cos_proc_vs_own": round(_cos1(tvec_proc, tvec_own), 4),
                    "cos_wrr_vs_own": round(_cos1(tvec_wrr, tvec_own), 4),
                    "cos_shuf_vs_own": round(_cos1(tvec_shuf, tvec_own), 4),
                    "steer_margin_own_nats": round(sh_own, 4),
                    "steer_margin_proc_nats": round(sh_proc, 4),
                    "steer_margin_wrr_nats": round(sh_wrr, 4),
                    "steer_margin_shuf_nats": round(sh_shuf, 4),
                }

            tap_res = {
                "ridge_best_lambda": best_lam,
                "within_model_jlens_spearman": round(float(np.mean(within_rhos)), 4),
                "heldout_vec_cos": {
                    "procrustes": round(_mean_cos(vecs_proc, vecs_own), 4),
                    "whiten_rotate_recolor": round(_mean_cos(vecs_wrr, vecs_own), 4),
                    "ridge": round(_mean_cos(vecs_ridge, vecs_own), 4),
                    "shuffled": round(_mean_cos(vecs_shuf, vecs_own), 4),
                },
                "delta_rel_nats": {
                    "own": round(ev_own["delta_rel_mean"], 4),
                    "procrustes": round(ev_proc["delta_rel_mean"], 4),
                    "whiten_rotate_recolor": round(ev_wrr["delta_rel_mean"], 4),
                    "ridge": round(ev_ridge["delta_rel_mean"], 4),
                    "shuffled": round(ev_shuf["delta_rel_mean"], 4),
                },
                "side_effect_spearman_vs_own": {
                    "procrustes": round(_side_spearman(ev_proc), 4),
                    "whiten_rotate_recolor": round(_side_spearman(ev_wrr), 4),
                    "ridge": round(_side_spearman(ev_ridge), 4),
                    "shuffled": round(_side_spearman(ev_shuf), 4),
                },
                "trait_thought_swaps": trait_report,
            }
            transfer_results[f"tap_{tap}"] = tap_res
            print(f"  [Ouro tap={tap} Transfer]: {json.dumps(tap_res)}", flush=True)

        p1b["cross_model_transfer"] = transfer_results
        summary["probe_1b"] = p1b
        (args.out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2))

    print("\nDONE. Saved full results to", args.out_dir / "phase1_summary.json", flush=True)


if __name__ == "__main__":
    main()
