"""Multi-shard streaming, pre-reserved disjoint long-doc pool, and unified 2K->8K->16K WSD staged trainer.

Implements Section 8 of `notes/wm1b_context_schedule_plan_2026-12-11.md` for Organos-WM 1B pretraining.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from organos_wm_torch.config import PRESETS, WMTorchTrainConfig, get_preset_config, validate_resume_cfg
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
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers, lr_schedule_wsd, set_optimizers_lr
from organos_wm_torch.train import DOMAINS, compute_kv_evict_frac, load_val_windows, run_eval_domains

_SCAN_CHUNK = 1 << 26  # tokens per EOT-scan chunk; bounds the temporary boolean mask


class MultiShardStream:
    """Read-only memmap reader over sorted `uint16` token shards (`shard_*.bin`) in a directory.

    Exposes global token length (`__len__`), per-shard metadata (`num_shards`, `shard_paths`,
    `shard_lengths`, `shard_offsets` where `shard_offsets[i]` is the starting global token offset
    of shard `i`, length == `num_shards`), and contiguous slice reads (`read_slice`) that may fall
    within a single shard or span arbitrarily many shard boundaries.
    """

    def __init__(self, data_dir: Path, pattern: str = "shard_*.bin") -> None:
        """Discover sorted uint16 shards matching `pattern` under `data_dir`.

        Raises:
            FileNotFoundError: If no matching shard files exist in `data_dir`.
            ValueError: If any matching shard is empty (0 bytes) or has an odd byte length.
        """
        data_dir = Path(data_dir)
        paths = sorted(data_dir.glob(pattern)) if data_dir.is_dir() else []
        if not paths:
            raise FileNotFoundError(f"No shards matching {pattern!r} found in {data_dir}")
        maps: list[np.memmap] = []
        for path in paths:
            nbytes = path.stat().st_size
            if nbytes == 0 or nbytes % 2 != 0:
                raise ValueError(f"Shard {path} must be a non-empty uint16 file, got {nbytes} bytes")
            maps.append(np.memmap(path, dtype=np.uint16, mode="r"))
        self._paths = paths
        self._maps = maps
        self._lengths = [int(m.shape[0]) for m in maps]
        self._offsets = [int(o) for o in np.concatenate([[0], np.cumsum(self._lengths)[:-1]])]
        self._total = int(sum(self._lengths))

    @property
    def num_shards(self) -> int:
        return len(self._paths)

    @property
    def shard_paths(self) -> list[Path]:
        return list(self._paths)

    @property
    def shard_lengths(self) -> list[int]:
        return list(self._lengths)

    @property
    def shard_offsets(self) -> list[int]:
        """Starting global token offset for each shard (`[0, len0, len0 + len1, ...]`, len == num_shards)."""
        return list(self._offsets)

    def __len__(self) -> int:
        return self._total

    def shard_array(self, shard_idx: int) -> np.memmap:
        """Return the raw read-only memmap of shard `shard_idx`."""
        return self._maps[shard_idx]

    def read_slice(self, start: int, length: int) -> np.ndarray:
        """Read `length` tokens starting at global index `start` as `np.ndarray` (`int64`, shape `(length,)`).

        Raises:
            ValueError | IndexError: If `start < 0`, `length < 0`, or `start + length > len(self)`.
        """
        start, length = int(start), int(length)
        if start < 0 or length < 0 or start + length > self._total:
            raise ValueError(f"Invalid slice start={start}, length={length} for stream of {self._total} tokens")
        out = np.empty(length, dtype=np.int64)
        pos = start
        end = start + length
        shard = int(np.searchsorted(self._offsets, pos, side="right")) - 1 if length else 0
        while pos < end:
            local = pos - self._offsets[shard]
            take = min(end - pos, self._lengths[shard] - local)
            out[pos - start : pos - start + take] = self._maps[shard][local : local + take]
            pos += take
            shard += 1
        return out


class ReservedLongDocPool:
    """Disjoint EOT-delimited document partitioner and multi-stage batch sampler over a `MultiShardStream`.

    Scans documents per shard (converting to global `[start, end)` intervals so documents never glue
    across shard boundaries), deterministically reserves qualifying documents (`length >= min_long_len`,
    shuffled via `np.random.default_rng(seed)`) until cumulative reserved tokens `>= reserve_tokens`
    (or all qualifying documents if fewer exist), and places all remaining documents into the strictly
    disjoint short pool.

    Attributes:
        long_starts: 1D `np.int64` array of global start offsets of reserved long documents.
        long_ends: 1D `np.int64` array of global exclusive end offsets of reserved long documents.
        long_lengths: 1D `np.int64` array of lengths of reserved long documents.
        short_starts: 1D `np.int64` array of global start offsets of non-reserved documents.
        short_ends: 1D `np.int64` array of global exclusive end offsets of non-reserved documents.
        short_lengths: 1D `np.int64` array of lengths of non-reserved documents.
    """

    long_starts: np.ndarray
    long_ends: np.ndarray
    long_lengths: np.ndarray
    short_starts: np.ndarray
    short_ends: np.ndarray
    short_lengths: np.ndarray

    def __init__(
        self,
        stream: MultiShardStream,
        *,
        eot_id: int = 0,
        min_long_len: int,
        reserve_tokens: int,
        seed: int = 0,
    ) -> None:
        if min_long_len < 1:
            raise ValueError(f"min_long_len must be >= 1, got {min_long_len}")
        if reserve_tokens < 0:
            raise ValueError(f"reserve_tokens must be >= 0, got {reserve_tokens}")
        self._stream = stream
        self._eot_id = int(eot_id)

        doc_starts: list[np.ndarray] = []
        doc_ends: list[np.ndarray] = []
        for shard_idx in range(stream.num_shards):
            arr = stream.shard_array(shard_idx)
            offset = stream.shard_offsets[shard_idx]
            eots = np.concatenate(
                [np.flatnonzero(arr[c : c + _SCAN_CHUNK] == self._eot_id) + c for c in range(0, len(arr), _SCAN_CHUNK)]
            ).astype(np.int64)
            starts = np.concatenate([[0], eots + 1]).astype(np.int64) + offset
            ends = np.concatenate([eots, [len(arr)]]).astype(np.int64) + offset
            doc_starts.append(starts)
            doc_ends.append(ends)
        starts = np.concatenate(doc_starts)
        ends = np.concatenate(doc_ends)
        nonempty = ends > starts
        starts, ends = starts[nonempty], ends[nonempty]
        lengths = ends - starts

        qualifying = np.flatnonzero(lengths >= int(min_long_len))
        order = np.random.default_rng(int(seed)).permutation(qualifying)
        n_take = 0
        if reserve_tokens > 0 and len(order) > 0:
            reached = np.flatnonzero(np.cumsum(lengths[order]) >= int(reserve_tokens))
            n_take = int(reached[0]) + 1 if len(reached) else len(order)
        is_long = np.zeros(len(starts), dtype=bool)
        is_long[order[:n_take]] = True

        self.long_starts, self.long_ends = starts[is_long], ends[is_long]
        self.short_starts, self.short_ends = starts[~is_long], ends[~is_long]
        self.long_lengths = self.long_ends - self.long_starts
        self.short_lengths = self.short_ends - self.short_starts
        self._short_cum = np.cumsum(self.short_lengths)

    def _sample_long_row(self, rng: np.random.Generator, need: int, eligible: np.ndarray) -> np.ndarray:
        d = int(eligible[int(rng.integers(0, len(eligible)))])
        slack = int(self.long_lengths[d]) - need
        s0 = int(self.long_starts[d]) + int(rng.integers(0, slack + 1))
        return self._stream.read_slice(s0, need)

    def _sample_short_row(self, rng: np.random.Generator, need: int) -> np.ndarray:
        n_docs = len(self.short_starts)
        # Uniform over short-pool token positions (matches train.py's sampler), not over documents.
        u = int(rng.integers(0, int(self._short_cum[-1])))
        d = int(np.searchsorted(self._short_cum, u, side="right"))
        length = int(self.short_lengths[d])
        offset = u - (int(self._short_cum[d]) - length)
        parts = [self._stream.read_slice(int(self.short_starts[d]) + offset, length - offset)]
        have = len(parts[0])
        while have < need:
            d = (d + 1) % n_docs
            parts.append(np.array([self._eot_id], dtype=np.int64))
            parts.append(self._stream.read_slice(int(self.short_starts[d]), int(self.short_lengths[d])))
            have += 1 + int(self.short_lengths[d])
        return np.concatenate(parts)[:need]

    def sample_stage_batch(
        self,
        *,
        step: int,
        batch_size: int,
        seq_len: int,
        seed: int,
        long_frac: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample deterministic `(x, y)` batch of shape `(batch_size, seq_len)` (`np.int64`).

        When `long_frac == 0.0`, rows are sampled strictly from `short` documents (packing consecutive
        short documents separated by `eot_id` when needed, never touching any reserved long document).
        When `long_frac > 0.0`, each row uses a reserved long document (`length >= seq_len + 1`) with
        probability `long_frac` and `short` documents with probability `1 - long_frac`.

        Raises:
            ValueError: If `long_frac < 0.0` or `long_frac > 1.0`, or if `long_frac > 0.0` and no
                reserved long document has `length >= seq_len + 1`, or if short documents are needed
                (`long_frac < 1.0`) and the short pool has `< seq_len + 1` total tokens.
        """
        if not 0.0 <= long_frac <= 1.0:
            raise ValueError(f"long_frac must be in [0, 1], got {long_frac}")
        need = int(seq_len) + 1
        eligible = np.flatnonzero(self.long_lengths >= need)
        if long_frac > 0.0 and len(eligible) == 0:
            raise ValueError(f"No reserved long document has length >= {need} (seq_len={seq_len})")
        if long_frac < 1.0 and int(self.short_lengths.sum()) < need:
            raise ValueError(f"Short pool holds {int(self.short_lengths.sum())} tokens, fewer than seq_len + 1 = {need}")

        rng = np.random.default_rng([int(seed), int(step), int(seq_len)])
        buf = np.empty((batch_size, need), dtype=np.int64)
        for i in range(batch_size):
            if rng.random() < long_frac:
                buf[i] = self._sample_long_row(rng, need, eligible)
            else:
                buf[i] = self._sample_short_row(rng, need)
        return buf[:, :-1], buf[:, 1:]


@dataclass(frozen=True)
class PretrainStage:
    """Single stage of a unified multi-stage pretraining schedule."""

    name: str
    seq_len: int
    tokens: int
    batch_size: int
    micro_batch_size: int
    rope_base: float
    long_frac: float = 0.0

    def __post_init__(self) -> None:
        for field in ("seq_len", "tokens", "batch_size", "micro_batch_size"):
            if getattr(self, field) <= 0:
                raise ValueError(f"PretrainStage {self.name!r}: {field} must be positive, got {getattr(self, field)}")
        if self.rope_base <= 0:
            raise ValueError(f"PretrainStage {self.name!r}: rope_base must be positive, got {self.rope_base}")
        if not 0.0 <= self.long_frac <= 1.0:
            raise ValueError(f"PretrainStage {self.name!r}: long_frac must be in [0, 1], got {self.long_frac}")
        if self.batch_size % self.micro_batch_size != 0:
            raise ValueError(
                f"PretrainStage {self.name!r}: micro_batch_size {self.micro_batch_size} must divide "
                f"batch_size {self.batch_size}"
            )

    @property
    def steps(self) -> int:
        return max(1, int(round(self.tokens / (self.batch_size * self.seq_len))))


def default_wm1b_stages(
    *,
    tokens_per_step: int = 524_288,
    micro_2k: int = 8,
    micro_8k: int = 2,
    micro_16k: int = 1,
) -> list[PretrainStage]:
    """Return the default 1B 2K -> 8K -> 16K pretraining schedule (`18.5B -> 1.0B -> 0.5B`).

    Raises:
        ValueError: If `tokens_per_step` is not a positive multiple of `16384` or micro-batch sizes
            do not evenly divide the corresponding stage batch sizes.
    """
    if tokens_per_step <= 0 or tokens_per_step % 16384 != 0:
        raise ValueError(f"tokens_per_step must be a positive multiple of 16384, got {tokens_per_step}")
    return [
        PretrainStage("stage1_2k", 2048, 18_500_000_000, tokens_per_step // 2048, micro_2k, 50_000.0, 0.0),
        PretrainStage("stage2_8k", 8192, 1_000_000_000, tokens_per_step // 8192, micro_8k, 2_000_000.0, 0.60),
        PretrainStage("stage3_16k", 16384, 500_000_000, tokens_per_step // 16384, micro_16k, 2_000_000.0, 0.60),
    ]


def _stage_resume_fingerprint(stages_data: Any) -> list[dict[str, Any]] | None:
    """Return math-affecting stage fields from serialized stage dicts, ignoring `micro_batch_size`."""
    if not isinstance(stages_data, list) or not all(isinstance(st, dict) for st in stages_data):
        return None
    return [{k: v for k, v in st.items() if k != "micro_batch_size"} for st in stages_data]


def _apply_stage_cfg(model: OrganosWMModel, stage: PretrainStage) -> None:
    """Point the model and every submodule sharing its cfg at the stage's `seq_len` / `rope_base`."""
    old = model.cfg
    new = replace(old, seq_len=stage.seq_len, rope_base=float(stage.rope_base))
    for module in model.modules():
        if getattr(module, "cfg", None) is old:
            module.cfg = new


def _save_atomic(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _clean_state_dict(model: OrganosWMModel) -> dict[str, torch.Tensor]:
    return {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}


def run_staged_pretrain(
    *,
    preset: str,
    data_dir: Path,
    out_dir: Path,
    stages: list[PretrainStage],
    peak_lr: float = 0.002,
    warmup_steps: int = 300,
    seed: int = 0,
    log_every: int = 100,
    ckpt_every: int = 500,
    compile_trunk: bool = False,
    resume: bool = True,
    cfg_overrides: dict[str, Any] | None = None,
    run_final_eval: bool = True,
    stop_after_step: int | None = None,
    dist_ctx: DistContext | None = None,
) -> dict[str, Any]:
    """Run unified multi-stage WSD pretraining across `stages` with rolling checkpoint auto-resume.

    - Uses a single continuous `lr_schedule_wsd` curve across all stages, with
      `decay_steps = sum(st.steps for st in stages[1:])` if `len(stages) > 1` else
      `max(1, total_steps - warmup_steps)`.
    - Switches `model.cfg = replace(model.cfg, seq_len=st.seq_len, rope_base=st.rope_base)` at every
      stage boundary and logs `"step"` (1-indexed global step), `"stage"`, `"seq_len"`, `"rope_base"`,
      `"evict_frac"`, `"lr"`, and `"train_loss"` into `"history"` entries.
    - Stage 1 uses `compute_kv_evict_frac(local_step, stages[0].steps, base_cfg)` and updates MoE
      biases for `local_step < int(round(0.80 * stages[0].steps))`; subsequent stages set both to `0.0`.
    - When `stop_after_step` (1-indexed global step) is set, saves `out_dir / f"latest_staged_{preset}.pt"`
      and returns cleanly after completing that global step without deleting the rolling checkpoint or
      writing the final checkpoint / results JSON.
    - On completion, saves `out_dir / f"final_staged_{preset}_bf16.pt"` and
      `out_dir / f"results_staged_{preset}.json"`, deletes `latest_staged_{preset}.pt`, and returns a
      results dict containing `"preset"`, `"stages"`, `"history"`, `"total_steps"`, `"skips"`,
      `"final_val"` (when `run_final_eval=True`), and `"cfg"`.
    """
    if not stages:
        raise ValueError("stages must be non-empty")
    if len({st.name for st in stages}) != len(stages):
        raise ValueError(f"stage names must be unique, got {[st.name for st in stages]}")
    if stop_after_step is not None and stop_after_step < 1:
        raise ValueError(f"stop_after_step must be >= 1, got {stop_after_step}")

    ctx = dist_ctx if dist_ctx is not None else DistContext()
    for st in stages:
        validate_ddp_batch_size(st.batch_size, st.micro_batch_size, ctx.world_size)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{ctx.local_rank}" if ctx.distributed else "cuda")
    else:
        device = torch.device("cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    base_cfg = get_preset_config(preset, **(cfg_overrides or {}))
    if ctx.is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    stream = MultiShardStream(data_dir)

    long_stages = [st for st in stages if st.long_frac > 0.0]
    pool = ReservedLongDocPool(
        stream,
        eot_id=base_cfg.eot_id,
        # Every reserved doc must fit the longest long stage, so no stage can run out of eligible docs mid-run.
        min_long_len=max((st.seq_len + 1 for st in long_stages), default=1),
        reserve_tokens=int(sum(st.long_frac * st.steps * st.batch_size * st.seq_len for st in long_stages)),
        seed=seed,
    )
    for st in long_stages:
        if not np.any(pool.long_lengths >= st.seq_len + 1):
            raise ValueError(f"Stage {st.name!r} needs reserved long documents of >= {st.seq_len + 1} tokens; none found")
    if any(st.long_frac < 1.0 for st in stages) and int(pool.short_lengths.sum()) < max(st.seq_len for st in stages) + 1:
        raise ValueError("Short document pool is too small for the configured stages")

    raw_model = OrganosWMModel(base_cfg).to(device)
    p_counts = raw_model.param_counts()
    stage_steps = [st.steps for st in stages]
    stage_starts = [int(x) for x in np.concatenate([[0], np.cumsum(stage_steps)[:-1]])]
    total_steps = int(sum(stage_steps))
    stage1_steps = stage_steps[0]
    moe_freeze_step = int(round(0.80 * stage1_steps))
    decay_steps = int(sum(stage_steps[1:])) if len(stages) > 1 else max(1, total_steps - warmup_steps)
    tcfg = WMTorchTrainConfig(seed=seed, peak_lr=peak_lr, warmup_steps=warmup_steps, total_steps=total_steps,
                              log_every=log_every, ckpt_every=ckpt_every)
    opts = build_optimizers(raw_model, tcfg)
    stage_plan = [asdict(st) for st in stages]

    start_step = 0
    skips = 0
    history: list[dict[str, Any]] = []
    ckpt_path = out_dir / f"latest_staged_{preset}.pt"
    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        validate_resume_cfg(ck["cfg"], base_cfg)
        if _stage_resume_fingerprint(ck.get("stages")) != _stage_resume_fingerprint(stage_plan) or ck.get("seed") != seed:
            raise ValueError(f"Cannot resume from {ckpt_path}: stage plan or seed differs from the checkpoint")
        raw_model.load_state_dict({k.replace("._orig_mod.", "."): v for k, v in ck["model"].items()})
        for opt, st_dict in zip(opts, ck["opts"], strict=True):
            opt.load_state_dict(st_dict)
        start_step = int(ck["step"])
        skips = int(ck.get("skips", 0))
        history = list(ck.get("history", []))
        if ctx.is_main:
            print(f"[{preset}] RESUMED from {ckpt_path} at step {start_step}/{total_steps}", flush=True)

    if compile_trunk and device.type == "cuda":
        if ctx.is_main:
            print(f"[{preset}] Compiling TrunkBlocks (dynamic=True for multi-stage seq_len)...", flush=True)
        for blocks in (raw_model.prelude, raw_model.mid, raw_model.loop):
            for i in range(len(blocks)):
                blocks[i] = torch.compile(blocks[i], dynamic=True)

    if ctx.distributed:
        ddp_kwargs: dict[str, Any] = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [ctx.local_rank]
            ddp_kwargs["output_device"] = ctx.local_rank
        train_model: torch.nn.Module = DDP(raw_model, **ddp_kwargs)
    else:
        train_model = raw_model

    def save_rolling(step_done: int) -> None:
        _save_atomic(
            {
                "step": step_done,
                "preset": preset,
                "seed": seed,
                "stages": stage_plan,
                "cfg": raw_model.cfg.to_dict(),
                "model": _clean_state_dict(raw_model),
                "opts": [o.state_dict() for o in opts],
                "skips": skips,
                "history": history,
            },
            ckpt_path,
        )
        print(f"[{preset}] Saved rolling checkpoint -> {ckpt_path} (step {step_done})", flush=True)

    def results_stages() -> dict[str, dict[str, Any]]:
        return {st.name: {**asdict(st), "steps": st.steps} for st in stages}

    if stop_after_step is not None and stop_after_step <= start_step:
        raise ValueError(f"stop_after_step={stop_after_step} is not after the resumed step {start_step}")

    stage_idx = -1
    stage = stages[0]
    last_diags: dict[str, Any] = {}
    t_train0 = time.perf_counter()
    eval_pause = 0.0

    for g in range(start_step, total_steps):
        g_stage_idx = max(i for i in range(len(stages)) if stage_starts[i] <= g)
        if g_stage_idx != stage_idx:
            stage_idx = g_stage_idx
            stage = stages[stage_idx]
            _apply_stage_cfg(raw_model, stage)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if ctx.is_main:
                print(f"[{preset}] STAGE {stage.name}: T={stage.seq_len} rope_base={stage.rope_base:g} "
                      f"bs={stage.batch_size}(micro={stage.micro_batch_size}x{ctx.world_size}r) steps={stage.steps}", flush=True)
        local = g - stage_starts[stage_idx]
        accum = validate_ddp_batch_size(stage.batch_size, stage.micro_batch_size, ctx.world_size)
        toks_per_step = stage.batch_size * stage.seq_len

        # Per-step reseed: the step's randomness depends only on (seed, g), so a resumed run reproduces it exactly.
        step_seed = (seed * 1_000_003 + g) % (2**63 - 1)
        torch.manual_seed(step_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(step_seed)

        train_model.train()
        lr = lr_schedule_wsd(g, total_steps, warmup_steps, decay_steps, peak_lr, min_lr_ratio=0.0)
        set_optimizers_lr(opts, lr)
        evict_frac = compute_kv_evict_frac(local, stage1_steps, base_cfg) if stage_idx == 0 else 0.0
        moe_scale = 1.0 if (stage_idx == 0 and local < moe_freeze_step) else 0.0

        for opt in opts:
            opt.zero_grad(set_to_none=True)
        xb, yb = pool.sample_stage_batch(
            step=g, batch_size=stage.batch_size, seq_len=stage.seq_len, seed=seed, long_frac=stage.long_frac
        )
        xb_local, yb_local = shard_batch_for_rank(xb, yb, ctx.rank, ctx.world_size)
        step_loss = 0.0
        sat_sum = 0.0
        loads_acc: dict[str, torch.Tensor] = {}
        for m in range(accum):
            sl = slice(m * stage.micro_batch_size, (m + 1) * stage.micro_batch_size)
            x_m = torch.from_numpy(xb_local[sl]).to(device, non_blocking=True)
            y_m = torch.from_numpy(yb_local[sl]).to(device, non_blocking=True)
            sync_ctx = train_model.no_sync() if (ctx.distributed and m < accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                loss_m, _, d_m = train_model(x_m, y_m, kv_evict_frac_active=evict_frac)
                (loss_m / float(accum)).backward()
            step_loss += float(loss_m.item()) / float(accum)
            sat_sum += float(d_m["logit_sat_gt15"].item()) / float(accum)
            for i in range(raw_model.cfg.n_wide_cortex):
                k = f"wide_loads_l{i}"
                if k in d_m:
                    contrib = d_m[k].detach() / float(accum)
                    loads_acc[k] = loads_acc[k] + contrib if k in loads_acc else contrib
            last_diags = d_m

        step_loss = all_reduce_mean_scalar(step_loss, device, ctx)
        sat_sum = all_reduce_mean_scalar(sat_sum, device, ctx)
        loads_acc = all_reduce_mean_dict(loads_acc, ctx)

        gnorm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.grad_clip).item())
        if math.isfinite(gnorm) and math.isfinite(step_loss):
            for opt in opts:
                opt.step()
            raw_model.post_step_constraints_()
            raw_model.update_moe_biases_(loads_acc, bias_lr_scale=moe_scale)
        else:
            skips += 1

        step_done = g + 1
        if ctx.is_main and (step_done % log_every == 0 or step_done == total_steps):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t_train0 - eval_pause
            tok_seen = sum(st.steps * st.batch_size * st.seq_len for st in stages[:stage_idx]) + (local + 1) * toks_per_step
            layer_loads = [loads_acc[f"wide_loads_l{i}"] for i in range(raw_model.cfg.n_wide_cortex) if f"wide_loads_l{i}" in loads_acc]
            if not layer_loads:
                layer_loads = [torch.ones(1, device=device)]
            min_rel = min(float(ld.min() * ld.numel()) for ld in layer_loads)
            msg = (
                f"[{preset}] step {step_done:5d}/{total_steps} [{stage.name} T={stage.seq_len}] ({tok_seen/1e6:6.1f}M tok) "
                f"loss={step_loss:.4f} lr={lr:.5f} gnorm={gnorm:.2f} ev={evict_frac:.2f} moe_min={min_rel:.2f}x"
            )
            if "limbic_kappa" in last_diags:
                msg += f" kap={float(last_diags['limbic_kappa']):.3f}"
            print(msg, flush=True)
            history.append({
                "step": int(step_done),
                "stage": stage.name,
                "seq_len": int(stage.seq_len),
                "rope_base": float(stage.rope_base),
                "tokens": int(tok_seen),
                "train_loss": step_loss,
                "lr": lr,
                "gnorm": gnorm,
                "evict_frac": evict_frac,
                "sat_pct": sat_sum * 100.0,
                "moe_min_load_rel": min_rel,
                "elapsed_sec": elapsed,
                **({"lif_kappa": float(last_diags["limbic_kappa"])} if "limbic_kappa" in last_diags else {}),
            })

        stopping = stop_after_step is not None and step_done == stop_after_step and step_done < total_steps
        periodic = ckpt_every > 0 and step_done % ckpt_every == 0 and step_done < total_steps
        if ctx.is_main and (stopping or periodic):
            te0 = time.perf_counter()
            save_rolling(step_done)
            eval_pause += time.perf_counter() - te0
        if stopping:
            sync_barrier(ctx)
            if not ctx.is_main:
                return {}
            return {
                "preset": preset,
                "stages": results_stages(),
                "history": history,
                "total_steps": total_steps,
                "skips": skips,
                "cfg": raw_model.cfg.to_dict(),
                "stopped_after_step": step_done,
            }

    if not ctx.is_main:
        sync_barrier(ctx)
        return {}

    train_wall_sec = time.perf_counter() - t_train0 - eval_pause
    res: dict[str, Any] = {
        "preset": preset,
        "cfg": raw_model.cfg.to_dict(),
        "params": p_counts,
        "stages": results_stages(),
        "total_steps": total_steps,
        "train_wall_sec": train_wall_sec,
        "skips": skips,
        "history": history,
    }
    if run_final_eval:
        eval_bs = max(1, min(2, stage.micro_batch_size))
        val_sets = {
            dom: load_val_windows(data_dir / f"val_{dom}.bin", eval_bs, raw_model.cfg.seq_len, 4)
            for dom in DOMAINS
            if (data_dir / f"val_{dom}.bin").exists()
        }
        if not val_sets:
            raise ValueError(f"run_final_eval=True but no val_<domain>.bin files found in {data_dir}")
        res["final_val"] = run_eval_domains(raw_model, val_sets, device)
        print(f"[{preset}] FINAL VAL: {res['final_val']}", flush=True)

    final_ckpt = out_dir / f"final_staged_{preset}_bf16.pt"
    torch.save(
        {
            "preset": preset,
            "cfg": raw_model.cfg.to_dict(),
            "model_bf16": {
                k: (v.bfloat16().cpu() if v.is_floating_point() else v.cpu()) for k, v in _clean_state_dict(raw_model).items()
            },
        },
        final_ckpt,
    )
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[{preset}] Saved final bf16 checkpoint -> {final_ckpt}", flush=True)

    out_file = out_dir / f"results_staged_{preset}.json"
    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[{preset}] Saved -> {out_file}", flush=True)
    sync_barrier(ctx)
    return res



def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for unified multi-stage pretraining."""
    ap = argparse.ArgumentParser(description="Organos-WM unified 2K -> 8K -> 16K WSD staged pretraining")
    ap.add_argument("--preset", default="organos_wm_1b", choices=list(PRESETS))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokens-per-step", type=int, default=524_288)
    ap.add_argument("--micro-2k", type=int, default=8)
    ap.add_argument("--micro-8k", type=int, default=2)
    ap.add_argument("--micro-16k", type=int, default=1)
    ap.add_argument("--peak-lr", type=float, default=0.002)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--compile-trunk", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--skip-final-eval", action="store_true")
    args = ap.parse_args(argv)

    try:
        stages = default_wm1b_stages(
            tokens_per_step=args.tokens_per_step,
            micro_2k=args.micro_2k,
            micro_8k=args.micro_8k,
            micro_16k=args.micro_16k,
        )
    except ValueError as exc:
        ap.error(str(exc))

    dist_ctx = init_dist()
    try:
        run_staged_pretrain(
            preset=args.preset,
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            stages=stages,
            peak_lr=args.peak_lr,
            warmup_steps=args.warmup_steps,
            seed=args.seed,
            log_every=args.log_every,
            ckpt_every=args.ckpt_every,
            compile_trunk=args.compile_trunk,
            resume=not args.no_resume,
            run_final_eval=not args.skip_final_eval,
            dist_ctx=dist_ctx,
        )
    finally:
        destroy_dist(dist_ctx)


if __name__ == "__main__":
    main()
