"""Zero-copy memmap dataset utilities for BPE tokens (uint16) and raw bytes (uint8)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


_DTYPES = {
    "uint16": np.uint16,
    "uint8": np.uint8,
}


def open_stream(path: str | Path, dtype: str = "uint16") -> np.memmap:
    """Open a flat binary token/byte stream without loading it into RAM."""
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {tuple(_DTYPES)}")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"data stream not found: {p}")
    return np.memmap(p, dtype=_DTYPES[dtype], mode="r")


def sample_batch(
    stream: np.memmap | np.ndarray,
    starts: np.ndarray,
    ctx: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice (B, ctx) input and target tensors at integer start offsets."""
    offsets = np.arange(ctx + 1, dtype=np.int64)[None, :]
    idx = starts[:, None].astype(np.int64) + offsets
    chunk = np.asarray(stream[idx], dtype=np.int64)
    x = torch.from_numpy(chunk[:, :-1])
    y = torch.from_numpy(chunk[:, 1:])
    if str(device) != "cpu":
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
    return x, y


class EpochWindowSampler:
    """Deterministic shuffled non-overlapping window sampler with O(1) stateless checkpoint resume.

    Each epoch `e` permutes all `n_windows = (stream_len - 1) // ctx` non-overlapping windows using
    `np.random.default_rng([seed, e])`, ensuring 100% unique corpus coverage per epoch and exact
    reproducibility across checkpoint resumes without storing permutations in `ckpt.pt`.
    """

    def __init__(self, stream_len: int, ctx: int, seed: int = 0):
        self.ctx = int(ctx)
        self.seed = int(seed)
        self.n_windows = (int(stream_len) - 1) // self.ctx
        if self.n_windows < 1:
            raise ValueError(f"stream too short ({stream_len}) for non-overlapping ctx {ctx}")
        self._cached_epoch: int = -1
        self._cached_perm: np.ndarray | None = None

    def _epoch_perm(self, epoch: int) -> np.ndarray:
        if self._cached_epoch != epoch or self._cached_perm is None:
            rng = np.random.default_rng([self.seed, int(epoch)])
            self._cached_perm = rng.permutation(self.n_windows).astype(np.int64) * self.ctx
            self._cached_epoch = epoch
        return self._cached_perm

    def slice_starts(self, global_window_idx: int, count: int) -> np.ndarray:
        """Return `count` window start offsets beginning at `global_window_idx`."""
        parts: list[np.ndarray] = []
        pos = int(global_window_idx)
        rem = int(count)
        while rem > 0:
            epoch = pos // self.n_windows
            offset = pos % self.n_windows
            perm = self._epoch_perm(epoch)
            take = min(rem, self.n_windows - offset)
            parts.append(perm[offset : offset + take])
            pos += take
            rem -= take
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


def eval_starts(stream_len: int, ctx: int, eval_tokens: int) -> np.ndarray:
    """Deterministic, non-overlapping validation window start offsets."""
    max_windows = (stream_len - 1) // ctx
    if max_windows < 1:
        raise ValueError(f"stream too short ({stream_len}) for ctx {ctx}")
    n_windows = min(max_windows, max(1, eval_tokens // ctx))
    return np.arange(n_windows, dtype=np.int64) * ctx


def bytes_per_token(
    val_stream: np.memmap | np.ndarray,
    tokenizer_path: str | Path | None,
    dtype: str = "uint16",
    sample_tokens: int | None = None,
    chunk_tokens: int = 200_000,
) -> float | None:
    """Compute exact average UTF-8 bytes per token on the evaluated validation slice."""
    if dtype == "uint8":
        return 1.0
    if tokenizer_path is None or not Path(tokenizer_path).exists():
        return None
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    n = len(val_stream) if sample_tokens is None else min(len(val_stream), int(sample_tokens))
    if n <= 0:
        return None
    total_bytes = 0
    for start in range(0, n, chunk_tokens):
        end = min(n, start + chunk_tokens)
        text = tok.decode(np.asarray(val_stream[start:end], dtype=np.int64).tolist(), skip_special_tokens=False)
        total_bytes += len(text.encode("utf-8"))
    return total_bytes / n


def nats_to_bpb(loss_nats: float, bpt: float | None) -> float | None:
    """Convert cross-entropy loss in nats/token into bits-per-byte."""
    if bpt is None or bpt <= 0.0:
        return None
    return (loss_nats / math.log(2.0)) / bpt


def decode_tokens_to_bytes_file(
    tokens_path: str | Path,
    tokenizer_path: str | Path,
    out_bytes_path: str | Path,
    chunk_tokens: int = 1_000_000,
) -> int:
    """Convert a uint16 BPE token stream back into a flat uint8 UTF-8 byte stream for H-Net."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_path))
    stream = open_stream(tokens_path, dtype="uint16")
    out_path = Path(out_bytes_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    with out_path.open("wb") as fh:
        for start in range(0, len(stream), chunk_tokens):
            ids = np.asarray(stream[start : start + chunk_tokens], dtype=np.int64).tolist()
            raw = tok.decode(ids, skip_special_tokens=False).encode("utf-8")
            fh.write(raw)
            total_bytes += len(raw)
    return total_bytes
