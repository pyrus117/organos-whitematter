#!/usr/bin/env python3
"""Verify corpus integrity before scaling runs: tokenizer SHA-256, vocab bounds, and alignment-free val overlap.

Hashes every `ngram`-token window in `val` (stride 1) and scans `train` at `stride` (default 32),
guaranteeing 100% detection of any verbatim duplicate >= `ngram + stride - 1` tokens (95 tokens by default),
regardless of alignment, with exact slice verification to eliminate hash false positives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_HASH_BASE = np.uint64(0x9E3779B97F4A7C15)
_HASH_MIX = np.uint64(0xBF58476D1CE4E5B9)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_windows(arr: np.ndarray, ngram: int, stride: int = 1) -> np.ndarray:
    """Vectorized 64-bit polynomial hash over sliding windows of length `ngram` taken every `stride` tokens."""
    if len(arr) < ngram:
        return np.empty(0, dtype=np.uint64)
    view = sliding_window_view(arr, ngram)[::stride]
    with np.errstate(over="ignore"):
        h = np.zeros(view.shape[0], dtype=np.uint64)
        for k in range(ngram):
            h = h * _HASH_BASE + view[:, k].astype(np.uint64) + _HASH_MIX
    return h


def check_disjoint(
    train_path: Path,
    val_path: Path,
    *,
    ngram: int = 64,
    stride: int = 32,
    vocab: int = 8192,
    dtype: str = "uint16",
    tokenizer_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, object]:
    np_dtype = np.uint16 if dtype == "uint16" else np.uint8
    train_mm = np.memmap(train_path, dtype=np_dtype, mode="r")
    val_arr = np.asarray(np.memmap(val_path, dtype=np_dtype, mode="r"))

    max_val = int(val_arr.max()) if len(val_arr) else -1
    max_train = -1
    for i in range(0, len(train_mm), 10_000_000):
        m = int(train_mm[i : i + 10_000_000].max())
        if m > max_train:
            max_train = m

    tok_sha = file_sha256(tokenizer_path) if tokenizer_path and tokenizer_path.exists() else None
    manifest_tok_sha = None
    if manifest_path and manifest_path.exists():
        meta = json.loads(manifest_path.read_text())
        manifest_tok_sha = meta.get("tokenizer_sha256")

    # Build sorted hash table over EVERY val ngram position (stride 1)
    val_hashes = _hash_windows(val_arr, ngram, stride=1)
    order = np.argsort(val_hashes)
    sorted_val_hashes = val_hashes[order]

    # Scan train in chunks with stride alignment preserved
    chunk_step = (10_000_000 // stride) * stride
    verified_hits = 0
    for start in range(0, max(0, len(train_mm) - ngram + 1), chunk_step):
        end = min(len(train_mm), start + chunk_step + ngram - 1)
        sub = np.asarray(train_mm[start:end])
        t_hashes = _hash_windows(sub, ngram, stride=stride)
        if t_hashes.size == 0:
            continue
        idx = np.searchsorted(sorted_val_hashes, t_hashes)
        in_bounds = idx < sorted_val_hashes.size
        cand = np.nonzero(in_bounds)[0]
        if cand.size == 0:
            continue
        matched = cand[sorted_val_hashes[idx[cand]] == t_hashes[cand]]
        for m_i in matched.tolist():
            t_pos = m_i * stride
            t_win = sub[t_pos : t_pos + ngram]
            h_val = t_hashes[m_i]
            j = int(idx[m_i])
            while j < sorted_val_hashes.size and sorted_val_hashes[j] == h_val:
                v_pos = int(order[j])
                if np.array_equal(t_win, val_arr[v_pos : v_pos + ngram]):
                    verified_hits += 1
                    break
                j += 1

    ok = (
        max_train < vocab
        and max_val < vocab
        and verified_hits == 0
        and (tok_sha is None or manifest_tok_sha is None or tok_sha == manifest_tok_sha)
    )
    return {
        "ok": ok,
        "train_tokens": int(len(train_mm)),
        "val_tokens": int(len(val_arr)),
        "max_train_id": max_train,
        "max_val_id": max_val,
        "vocab": vocab,
        "tokenizer_sha256": tok_sha,
        "manifest_tokenizer_sha256": manifest_tok_sha,
        "val_ngrams_indexed": int(val_hashes.size),
        "ngram": ngram,
        "train_stride": stride,
        "guaranteed_min_dup_len": ngram + stride - 1,
        "overlap_hits": verified_hits,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Alignment-free train/val overlap and tokenizer verifier.")
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", required=True, type=Path)
    p.add_argument("--tokenizer", type=Path, default=None)
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--ngram", type=int, default=64)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--dtype", choices=("uint16", "uint8"), default="uint16")
    args = p.parse_args()
    res = check_disjoint(
        args.train,
        args.val,
        ngram=args.ngram,
        stride=args.stride,
        vocab=args.vocab,
        dtype=args.dtype,
        tokenizer_path=args.tokenizer,
        manifest_path=args.manifest,
    )
    print(json.dumps(res, indent=2))
    if not res["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
