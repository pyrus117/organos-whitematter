"""PyTorch distributed (`torchrun` / DDP) helpers with zero-overhead single-process fallbacks."""
from __future__ import annotations

from dataclasses import dataclass
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass(frozen=True)
class DistContext:
    """Immutable distributed process-group context (defaults to single-process no-op)."""

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    distributed: bool = False
    backend: str | None = None

    @property
    def is_main(self) -> bool:
        """Return `True` iff this process is global rank 0."""
        return self.rank == 0


def init_dist(*, backend: str | None = None) -> DistContext:
    """Detect `torchrun` environment (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`) and initialize DDP if needed.

    - If `torch.distributed.is_initialized()`: reads `rank`, `world_size`, and `backend` from
      `torch.distributed` and `LOCAL_RANK` (defaulting to `rank`) from `os.environ`, returning
      `DistContext(rank=..., local_rank=..., world_size=..., distributed=(world_size > 1), backend=...)`.
    - Otherwise reads `WORLD_SIZE` (default `1`), `RANK` (default `0`), and `LOCAL_RANK` (default `0`)
      from `os.environ`. If `world_size <= 1`, returns `DistContext()` without initializing
      `torch.distributed`.
    - If `world_size > 1`: validates `0 <= rank < world_size` and `local_rank >= 0` (raising
      `ValueError` otherwise), selects `backend` (`"nccl"` when `torch.cuda.is_available()` else
      `"gloo"` if `backend is None`), sets CUDA device to `local_rank` when CUDA is available,
      calls `torch.distributed.init_process_group(backend=chosen_backend)`, and returns
      `DistContext(rank=rank, local_rank=local_rank, world_size=world_size, distributed=True, backend=chosen_backend)`.
    """
    if dist.is_initialized():
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        pg_backend = str(dist.get_backend())
        return DistContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            distributed=(world_size > 1),
            backend=pg_backend,
        )

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistContext()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not (0 <= rank < world_size):
        raise ValueError(f"RANK must satisfy 0 <= rank < world_size ({world_size}), got {rank}")
    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be >= 0, got {local_rank}")

    cuda_avail = torch.cuda.is_available()
    chosen_backend = backend if backend is not None else ("nccl" if cuda_avail else "gloo")
    if cuda_avail:
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=chosen_backend)
    return DistContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        distributed=True,
        backend=chosen_backend,
    )


def destroy_dist(ctx: DistContext) -> None:
    """Cleanly destroy the active process group if `ctx.distributed and torch.distributed.is_initialized()`."""
    if ctx.distributed and dist.is_initialized():
        dist.destroy_process_group()


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return `model.module` if `model` is a DDP wrapper (or exposes `.module`), else `model`."""
    inner = getattr(model, "module", None)
    if isinstance(inner, nn.Module):
        return inner
    return model


def validate_ddp_batch_size(batch_size: int, micro_batch_size: int, world_size: int) -> int:
    """Validate global batch divisibility for DDP and return `local_accum = batch_size // (world_size * micro_batch_size)`.

    Raises:
        ValueError: If `batch_size <= 0`, `micro_batch_size <= 0`, `world_size <= 0`, or
            `batch_size % (world_size * micro_batch_size) != 0`.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if micro_batch_size <= 0:
        raise ValueError(f"micro_batch_size must be > 0, got {micro_batch_size}")
    if world_size <= 0:
        raise ValueError(f"world_size must be > 0, got {world_size}")
    denom = world_size * micro_batch_size
    if batch_size % denom != 0:
        raise ValueError(
            f"batch_size ({batch_size}) must be divisible by world_size * micro_batch_size "
            f"({world_size} * {micro_batch_size} = {denom})"
        )
    return batch_size // denom


def shard_batch_for_rank(
    xb: np.ndarray,
    yb: np.ndarray,
    rank: int,
    world_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return this rank's contiguous disjoint slice `(xb[s0:s1], yb[s0:s1])` of a global batch.

    Raises:
        ValueError: If `len(xb) != len(yb)`, `world_size < 1`, `rank < 0`, `rank >= world_size`,
            or `len(xb) % world_size != 0`.
    """
    if len(xb) != len(yb):
        raise ValueError(f"xb and yb must have equal length, got {len(xb)} vs {len(yb)}")
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}")
    if len(xb) % world_size != 0:
        raise ValueError(f"batch length ({len(xb)}) must be divisible by world_size ({world_size})")
    chunk = len(xb) // world_size
    s0 = rank * chunk
    s1 = s0 + chunk
    return xb[s0:s1], yb[s0:s1]


def all_reduce_mean_dict(tensors: dict[str, torch.Tensor], ctx: DistContext) -> dict[str, torch.Tensor]:
    """All-reduce (mean) each tensor in `tensors` across ranks in sorted key order.

    When `not ctx.distributed`, returns a shallow dict with cloned tensor copies (no-op copy).
    """
    if not ctx.distributed or not dist.is_initialized():
        return {k: v.clone() for k, v in tensors.items()}
    out: dict[str, torch.Tensor] = {}
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().clone()
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        t = t / float(ctx.world_size)
        out[k] = t
    return out


def all_reduce_mean_scalar(value: float, device: torch.device, ctx: DistContext) -> float:
    """All-reduce (mean) a Python float scalar across ranks (no-op returning `float(value)` when not distributed)."""
    if not ctx.distributed or not dist.is_initialized():
        return float(value)
    t = torch.tensor(float(value), dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / float(ctx.world_size)).item())


def sync_barrier(ctx: DistContext) -> None:
    """Call `torch.distributed.barrier()` when `ctx.distributed and torch.distributed.is_initialized()`."""
    if ctx.distributed and dist.is_initialized():
        dist.barrier()
