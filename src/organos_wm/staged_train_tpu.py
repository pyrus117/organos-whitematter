"""Pure-JAX Multi-Shard 2K -> 8K -> 16K WSD Staged TPU Pretraining Runner for Organos-WM.

Zero PyTorch dependency — designed for single-chip Google Colab TPU v6e-1 (32 GB HBM, 918 TFLOPs BF16)
with Google Drive-safe atomic rolling checkpoints, cached EOT document index, and exact cross-stage auto-resume.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from organos_wm.config import ARM_PRESETS, WMConfig, WMTrainConfig, get_arm_config, validate_resume_cfg
from organos_wm.model import compute_loss_and_diags, count_params, init_model, update_moe_biases
from organos_wm.optim import WMOptimizerState, init_optimizer_state, optimizer_step
from organos_wm.train_tpu import DOMAINS, load_val_windows, run_eval_domains

_SCAN_CHUNK = 1 << 26  # tokens per EOT-scan chunk; bounds temporary boolean mask RAM


class MultiShardStream:
    """Read-only memmap reader over sorted `uint16` token shards (`shard_*.bin`) in a directory."""

    def __init__(self, data_dir: Path, pattern: str = "shard_*.bin", *, max_shards: int | None = None) -> None:
        data_dir = Path(data_dir)
        paths = sorted(data_dir.glob(pattern)) if data_dir.is_dir() else []
        if max_shards is not None:
            if max_shards < 1:
                raise ValueError(f"max_shards must be >= 1, got {max_shards}")
            paths = paths[: int(max_shards)]
        if not paths:
            raise FileNotFoundError(f"No shards matching {pattern!r} found in {data_dir}")
        maps: list[np.memmap] = []
        sizes: list[int] = []
        for path in paths:
            nbytes = path.stat().st_size
            if nbytes == 0 or nbytes % 2 != 0:
                raise ValueError(f"Shard {path} must be a non-empty uint16 file, got {nbytes} bytes")
            maps.append(np.memmap(path, dtype=np.uint16, mode="r"))
            sizes.append(int(nbytes))
        self._data_dir = data_dir
        self._paths = paths
        self._sizes = sizes
        self._maps = maps
        self._lengths = [int(m.shape[0]) for m in maps]
        self._offsets = [int(o) for o in np.concatenate([[0], np.cumsum(self._lengths)[:-1]])]
        self._total = int(sum(self._lengths))

    @property
    def data_dir(self) -> Path:
        return self._data_dir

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
        return list(self._offsets)

    def fingerprint(self) -> str:
        """Stable short hash of shard filenames and byte sizes for EOT index cache validation."""
        h = hashlib.sha256()
        for p, sz in zip(self._paths, self._sizes, strict=True):
            h.update(f"{p.name}:{sz}\n".encode("utf-8"))
        return h.hexdigest()[:16]

    def __len__(self) -> int:
        return self._total

    def shard_array(self, shard_idx: int) -> np.memmap:
        return self._maps[shard_idx]

    def read_slice(self, start: int, length: int) -> np.ndarray:
        start, length = int(start), int(length)
        if start < 0 or length < 0 or start + length > self._total:
            raise ValueError(f"Invalid slice start={start}, length={length} for stream of {self._total} tokens")
        out = np.empty(length, dtype=np.int32)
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
    """Disjoint EOT-delimited document partitioner and multi-stage batch sampler over `MultiShardStream`."""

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
        index_cache_dir: Path | None = None,
    ) -> None:
        if min_long_len < 1:
            raise ValueError(f"min_long_len must be >= 1, got {min_long_len}")
        if reserve_tokens < 0:
            raise ValueError(f"reserve_tokens must be >= 0, got {reserve_tokens}")
        self._stream = stream
        self._eot_id = int(eot_id)

        starts, ends = self._load_or_scan_docs(stream, self._eot_id, index_cache_dir)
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
        del starts, ends, lengths, qualifying, order, is_long
        self.long_lengths = self.long_ends - self.long_starts
        self.short_lengths = self.short_ends - self.short_starts
        self._short_cum = np.cumsum(self.short_lengths)

    @staticmethod
    def _load_or_scan_docs(
        stream: MultiShardStream,
        eot_id: int,
        index_cache_dir: Path | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        cache_path: Path | None = None
        if index_cache_dir is not None:
            index_cache_dir = Path(index_cache_dir)
            index_cache_dir.mkdir(parents=True, exist_ok=True)
            cache_path = index_cache_dir / f"doc_index_eot{eot_id}_{stream.fingerprint()}.npz"
            if cache_path.exists():
                with np.load(cache_path) as data:
                    return np.asarray(data["starts"], dtype=np.int64), np.asarray(data["ends"], dtype=np.int64)

        doc_starts: list[np.ndarray] = []
        doc_ends: list[np.ndarray] = []
        for shard_idx in range(stream.num_shards):
            arr = stream.shard_array(shard_idx)
            offset = stream.shard_offsets[shard_idx]
            eots = np.concatenate(
                [np.flatnonzero(arr[c : c + _SCAN_CHUNK] == eot_id) + c for c in range(0, len(arr), _SCAN_CHUNK)]
            ).astype(np.int64)
            s = np.concatenate([[0], eots + 1]).astype(np.int64) + offset
            e = np.concatenate([eots, [len(arr)]]).astype(np.int64) + offset
            keep = e > s
            doc_starts.append(s[keep])
            doc_ends.append(e[keep])
        starts = np.concatenate(doc_starts)
        ends = np.concatenate(doc_ends)
        del doc_starts, doc_ends

        if cache_path is not None:
            tmp = cache_path.with_name(cache_path.name + ".tmp.npz")
            np.savez(tmp, starts=starts, ends=ends)
            os.replace(tmp, cache_path)
        return starts, ends

    def _sample_long_row(self, rng: np.random.Generator, need: int, eligible: np.ndarray) -> np.ndarray:
        d = int(eligible[int(rng.integers(0, len(eligible)))])
        slack = int(self.long_lengths[d]) - need
        s0 = int(self.long_starts[d]) + int(rng.integers(0, slack + 1))
        return self._stream.read_slice(s0, need)

    def _sample_short_row(self, rng: np.random.Generator, need: int) -> np.ndarray:
        n_docs = len(self.short_starts)
        u = int(rng.integers(0, int(self._short_cum[-1])))
        d = int(np.searchsorted(self._short_cum, u, side="right"))
        length = int(self.short_lengths[d])
        offset = u - (int(self._short_cum[d]) - length)
        parts = [self._stream.read_slice(int(self.short_starts[d]) + offset, length - offset)]
        have = len(parts[0])
        while have < need:
            d = (d + 1) % n_docs
            parts.append(np.array([self._eot_id], dtype=np.int32))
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
        if not 0.0 <= long_frac <= 1.0:
            raise ValueError(f"long_frac must be in [0, 1], got {long_frac}")
        need = int(seq_len) + 1
        eligible = np.flatnonzero(self.long_lengths >= need)
        if long_frac > 0.0 and len(eligible) == 0:
            raise ValueError(f"No reserved long document has length >= {need} (seq_len={seq_len})")
        if long_frac < 1.0 and int(self.short_lengths.sum()) < need:
            raise ValueError(f"Short pool holds {int(self.short_lengths.sum())} tokens, fewer than seq_len + 1 = {need}")

        rng = np.random.default_rng([int(seed), int(step), int(seq_len)])
        buf = np.empty((batch_size, need), dtype=np.int32)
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


def default_wm50m_stages(
    *,
    tokens_per_step: int = 131_072,
    micro_2k: int = 32,
    micro_8k: int = 8,
    micro_16k: int = 4,
    stage1_tokens: int = 18_500_000_000,
    stage2_tokens: int = 1_000_000_000,
    stage3_tokens: int = 500_000_000,
) -> list[PretrainStage]:
    """Default 50M Colab TPU v6e-1 2K -> 8K -> 16K pretraining schedule (`18.5B -> 1.0B -> 0.5B`)."""
    if tokens_per_step <= 0 or tokens_per_step % 16384 != 0:
        raise ValueError(f"tokens_per_step must be a positive multiple of 16384, got {tokens_per_step}")
    return [
        PretrainStage("stage1_2k", 2048, stage1_tokens, tokens_per_step // 2048, micro_2k, 50_000.0, 0.0),
        PretrainStage("stage2_8k", 8192, stage2_tokens, tokens_per_step // 8192, micro_8k, 2_000_000.0, 0.60),
        PretrainStage("stage3_16k", 16384, stage3_tokens, tokens_per_step // 16384, micro_16k, 2_000_000.0, 0.60),
    ]


def _lr_schedule_wsd_py(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    peak_lr: float,
    min_lr_ratio: float = 0.0,
) -> float:
    """Pure-Python WSD LR matching `organos_wm.optim.lr_schedule_wsd` (avoids eager host->TPU micro-ops)."""
    w = max(0, int(warmup_steps))
    tot = max(w + 1, int(total_steps))
    dec = max(1, min(int(decay_steps), tot - w))
    decay_start = tot - dec
    if w > 0 and step < w:
        return float(peak_lr) * (float(step + 1) / float(w))
    if step < decay_start:
        return float(peak_lr)
    prog = min(1.0, max(0.0, float(step - decay_start) / float(dec)))
    min_lr = float(peak_lr) * float(min_lr_ratio)
    return float(peak_lr) + (min_lr - float(peak_lr)) * prog


def compute_kv_evict_frac(step: int, total_steps: int, cfg: WMConfig) -> float:
    """Anneal synthetic mid-sequence KV-eviction training from `kv_evict_train_frac` to 0 over final cooldown."""
    base = float(cfg.kv_evict_train_frac)
    if base <= 0.0:
        return 0.0
    start_step = int(round(float(cfg.kv_evict_anneal_start) * total_steps))
    if step < start_step:
        return base
    rem = max(1, total_steps - start_step)
    prog = min(1.0, max(0.0, float(step - start_step) / float(rem)))
    return base * (1.0 - prog)


def sample_evict_row_mask(batch_size: int, evict_frac: float, *, seed: int, step: int) -> np.ndarray:
    """Unbiased, microbatch-invariant per-sequence eviction mask `(batch_size,)` (exact anneal to 0)."""
    mask = np.zeros((batch_size,), dtype=np.bool_)
    if evict_frac <= 0.0:
        return mask
    rng = np.random.default_rng([int(seed), int(step), 0xE71C7])
    expected = float(batch_size) * float(evict_frac)
    n_base = int(math.floor(expected))
    rem = expected - float(n_base)
    n_evict = min(batch_size, n_base + (1 if rng.random() < rem else 0))
    if n_evict > 0:
        idx = rng.choice(batch_size, size=n_evict, replace=False)
        mask[idx] = True
    return mask


def _stage_resume_fingerprint(stages_data: Any) -> list[dict[str, Any]] | None:
    """Return math-affecting stage fields from serialized stage dicts, ignoring `micro_batch_size`."""
    if not isinstance(stages_data, list) or not all(isinstance(st, dict) for st in stages_data):
        return None
    return [{k: v for k, v in st.items() if k != "micro_batch_size"} for st in stages_data]


def _tree_to_numpy(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda a: np.asarray(a), tree)


def _tree_to_bf16_u16(tree: Any) -> Any:
    """Portable BF16 serialization as raw uint16 bit-patterns (readable in JAX & PyTorch without ml_dtypes)."""
    def _conv(a: Any) -> np.ndarray:
        arr = jnp.asarray(a)
        if jnp.issubdtype(arr.dtype, jnp.floating):
            return np.asarray(arr.astype(jnp.bfloat16).view(jnp.uint16), dtype=np.uint16)
        return np.asarray(arr)

    return jax.tree_util.tree_map(_conv, tree)


def _tree_to_jax(tree: Any) -> Any:
    return jax.tree_util.tree_map(lambda a: jnp.asarray(a), tree)


def _validate_tree_shapes(loaded: Any, reference: Any, label: str) -> None:
    loaded_leaves, loaded_def = jax.tree_util.tree_flatten(loaded)
    ref_leaves, ref_def = jax.tree_util.tree_flatten(reference)
    if loaded_def != ref_def:
        raise ValueError(f"Checkpoint {label} pytree structure mismatch")
    for idx, (a, b) in enumerate(zip(loaded_leaves, ref_leaves, strict=True)):
        if tuple(np.asarray(a).shape) != tuple(b.shape):
            raise ValueError(
                f"Checkpoint {label} leaf {idx} shape mismatch: {tuple(np.asarray(a).shape)} != {tuple(b.shape)}"
            )


def _save_atomic_pickle(obj: dict[str, Any], path: Path, *, backup_path: Path | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    if backup_path is not None and path.exists():
        os.replace(path, backup_path)
    os.replace(tmp, path)


def _load_rolling_pickle(ckpt_path: Path, prev_path: Path) -> tuple[dict[str, Any], Path] | None:
    """Load rolling checkpoint, falling back to `.prev.pkl` if `latest` is missing or corrupted."""
    for idx, cand in enumerate((ckpt_path, prev_path)):
        if not cand.exists():
            continue
        try:
            with open(cand, "rb") as f:
                return pickle.load(f), cand
        except (EOFError, pickle.UnpicklingError, OSError, ValueError) as exc:
            if idx == 0 and prev_path.exists():
                print(f"[resume] WARNING: {cand} unreadable ({exc}); falling back to {prev_path}", flush=True)
                continue
            raise
    return None


def _make_stage_train_step(stage_cfg: WMConfig, tcfg: WMTrainConfig, accum: int):
    """Build a JIT-compiled training step for one stage's `(seq_len, rope_base, accum)`."""

    @jax.jit
    def _train_step(
        params: dict[str, Any],
        aux_state: dict[str, jax.Array],
        opt_state: WMOptimizerState,
        skip_acc: jax.Array,
        x: jax.Array,
        y: jax.Array,
        evict_mask: jax.Array,
        lr: jax.Array,
        moe_scale: jax.Array,
    ):
        def _loss_fn(p, a, xb, yb, em):
            return compute_loss_and_diags(
                p, a, xb, yb, stage_cfg,
                include_aux_loop_loss=True,
                kv_evict_row_mask=em,
            )

        if accum == 1:
            (_, (_, diags)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params, aux_state, x, y, evict_mask)
            loss_out = diags["main_loss"]
        else:
            b, t = x.shape
            mb = b // accum
            xm = x.reshape((accum, mb, t))
            ym = y.reshape((accum, mb, t))
            em_m = evict_mask.reshape((accum, mb))
            vg = jax.value_and_grad(_loss_fn, has_aux=True)

            def _micro_body(carry, triple):
                g_acc, l_acc, sat_acc, loads_acc = carry
                x_i, y_i, e_i = triple
                (_, (_, d_i)), g_i = vg(params, aux_state, x_i, y_i, e_i)
                g_acc = jax.tree_util.tree_map(lambda a, b_: a + b_ / float(accum), g_acc, g_i)
                l_acc = l_acc + d_i["main_loss"] / float(accum)
                sat_acc = sat_acc + d_i["logit_sat_gt15"] / float(accum)
                new_loads = {k: loads_acc[k] + d_i[k] / float(accum) for k in loads_acc}
                return (g_acc, l_acc, sat_acc, new_loads), d_i

            init_g = jax.tree_util.tree_map(jnp.zeros_like, params)
            init_loads = {
                f"wide_loads_l{i}": jnp.zeros((stage_cfg.wide_n_experts,), dtype=jnp.float32)
                for i in range(stage_cfg.n_wide_cortex)
                if stage_cfg.wide_mode == "moe"
            }
            (grads, loss_out, sat_out, loads_out), d_seq = jax.lax.scan(
                _micro_body,
                (init_g, jnp.asarray(0.0, dtype=jnp.float32), jnp.asarray(0.0, dtype=jnp.float32), init_loads),
                (xm, ym, em_m),
            )
            diags = jax.tree_util.tree_map(lambda a: a[-1], d_seq)
            diags["main_loss"] = loss_out
            diags["logit_sat_gt15"] = sat_out
            for k, v in loads_out.items():
                diags[k] = v

        cand_params, cand_opt_state, gnorm, grad_finite = optimizer_step(params, grads, opt_state, lr, tcfg)
        step_ok = grad_finite & jnp.isfinite(loss_out)
        new_params = jax.tree_util.tree_map(lambda c, o: jnp.where(step_ok, c, o), cand_params, params)
        new_opt_state = jax.tree_util.tree_map(lambda c, o: jnp.where(step_ok, c, o), cand_opt_state, opt_state)
        new_aux = update_moe_biases(aux_state, diags, stage_cfg, bias_lr_scale=moe_scale, step_ok=step_ok)
        new_skip_acc = skip_acc + jnp.where(step_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32))
        return new_params, new_aux, new_opt_state, new_skip_acc, loss_out, gnorm, step_ok, diags

    return _train_step


def run_staged_pretrain_tpu(
    *,
    arm: str,
    data_dir: Path,
    out_dir: Path,
    stages: list[PretrainStage],
    peak_lr: float = 0.004,
    warmup_steps: int = 300,
    seed: int = 0,
    log_every: int = 100,
    ckpt_every: int = 2500,
    eval_batches_per_domain: int = 16,
    eval_batch_size: int | None = None,
    max_shards: int | None = None,
    index_cache_dir: Path | None = None,
    resume: bool = True,
    cfg_overrides: dict[str, Any] | None = None,
    run_final_eval: bool = True,
    stop_after_step: int | None = None,
) -> dict[str, Any]:
    """Run unified multi-stage WSD pretraining in Pure JAX with atomic Drive-safe rolling resume."""
    if not stages:
        raise ValueError("stages must be non-empty")
    if len({st.name for st in stages}) != len(stages):
        raise ValueError(f"stage names must be unique, got {[st.name for st in stages]}")
    if stop_after_step is not None and stop_after_step < 1:
        raise ValueError(f"stop_after_step must be >= 1, got {stop_after_step}")

    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    if str(out_dir).startswith("/content/drive/") and not (
        os.path.ismount("/content/drive") or Path("/content/drive/MyDrive").is_dir()
    ):
        raise RuntimeError(
            f"out_dir={out_dir} is under /content/drive/ but Google Drive is not mounted! "
            "Mount Drive first so checkpoints are not lost on ephemeral local disk."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(data_dir).startswith("/content/drive/"):
        print(
            f"[{arm}] WARNING: data_dir={data_dir} is on Google Drive FUSE. For full TPU v6e-1 speed, "
            "stage shards to local SSD (/content/data_32k_20b) so random memmap seeks do not stall the TPU.",
            flush=True,
        )

    base_cfg = get_arm_config(arm, **(cfg_overrides or {}))
    stream = MultiShardStream(data_dir, max_shards=max_shards)

    long_stages = [st for st in stages if st.long_frac > 0.0]
    cache_dir = index_cache_dir if index_cache_dir is not None else out_dir
    pool = ReservedLongDocPool(
        stream,
        eot_id=base_cfg.eot_id,
        min_long_len=max((st.seq_len + 1 for st in long_stages), default=1),
        reserve_tokens=int(sum(st.long_frac * st.steps * st.batch_size * st.seq_len for st in long_stages)),
        seed=seed,
        index_cache_dir=cache_dir,
    )
    for st in long_stages:
        if not np.any(pool.long_lengths >= st.seq_len + 1):
            raise ValueError(f"Stage {st.name!r} needs reserved long documents of >= {st.seq_len + 1} tokens; none found")
    if any(st.long_frac < 1.0 for st in stages) and int(pool.short_lengths.sum()) < max(st.seq_len for st in stages) + 1:
        raise ValueError("Short document pool is too small for the configured stages")

    stage_steps = [st.steps for st in stages]
    stage_starts = [int(x) for x in np.concatenate([[0], np.cumsum(stage_steps)[:-1]])]
    total_steps = int(sum(stage_steps))
    stage1_steps = stage_steps[0]
    moe_freeze_step = int(round(0.80 * stage1_steps))
    decay_steps = int(sum(stage_steps[1:])) if len(stages) > 1 else max(1, total_steps - warmup_steps)
    tcfg = WMTrainConfig(
        seed=seed,
        batch_size=stages[0].batch_size,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        fixed_steps=total_steps,
        log_every=log_every,
        eval_batches_per_domain=eval_batches_per_domain,
    )
    stage_plan = [asdict(st) for st in stages]

    params, aux_state = init_model(jax.random.PRNGKey(seed), base_cfg)
    opt_state = init_optimizer_state(params, tcfg)
    p_counts = count_params(params)

    start_step = 0
    skips = 0
    history: list[dict[str, Any]] = []
    ckpt_path = out_dir / f"latest_staged_{arm}.pkl"
    prev_ckpt_path = out_dir / f"latest_staged_{arm}.prev.pkl"
    loaded_ck = _load_rolling_pickle(ckpt_path, prev_ckpt_path) if resume else None
    if loaded_ck is not None:
        ck, loaded_from = loaded_ck
        validate_resume_cfg(ck["cfg"], base_cfg)
        if _stage_resume_fingerprint(ck.get("stages")) != _stage_resume_fingerprint(stage_plan) or ck.get("seed") != seed:
            raise ValueError(f"Cannot resume from {loaded_from}: stage plan or seed differs from the checkpoint")
        _validate_tree_shapes(ck["params"], params, "params")
        _validate_tree_shapes(ck["aux_state"], aux_state, "aux_state")
        _validate_tree_shapes(ck["opt_state"]["muon_buf"], opt_state.muon_buf, "opt_state.muon_buf")
        _validate_tree_shapes(ck["opt_state"]["adam_m"], opt_state.adam_m, "opt_state.adam_m")
        _validate_tree_shapes(ck["opt_state"]["adam_v"], opt_state.adam_v, "opt_state.adam_v")
        params = _tree_to_jax(ck["params"])
        aux_state = _tree_to_jax(ck["aux_state"])
        opt_state = WMOptimizerState(
            step=jnp.asarray(ck["opt_state"]["step"], dtype=jnp.int32),
            muon_buf=_tree_to_jax(ck["opt_state"]["muon_buf"]),
            adam_m=_tree_to_jax(ck["opt_state"]["adam_m"]),
            adam_v=_tree_to_jax(ck["opt_state"]["adam_v"]),
        )
        start_step = int(ck["step"])
        skips = int(ck.get("skips", 0))
        history = list(ck.get("history", []))
        print(f"[{arm}] RESUMED from {loaded_from} at step {start_step}/{total_steps}", flush=True)

    if stop_after_step is not None and stop_after_step <= start_step:
        raise ValueError(f"stop_after_step={stop_after_step} is not after the resumed step {start_step}")

    init_stage = stages[-1] if start_step >= total_steps else stages[max(i for i in range(len(stages)) if stage_starts[i] <= start_step)]
    active_cfg = replace(base_cfg, seq_len=init_stage.seq_len, rope_base=float(init_stage.rope_base))

    ckpt_pause_sec = 0.0

    def save_rolling(step_done: int) -> None:
        nonlocal ckpt_pause_sec
        t_ck0 = time.perf_counter()
        _save_atomic_pickle(
            {
                "step": step_done,
                "arm": arm,
                "seed": seed,
                "stages": stage_plan,
                "cfg": active_cfg.to_dict(),
                "params": _tree_to_numpy(params),
                "aux_state": _tree_to_numpy(aux_state),
                "opt_state": {
                    "step": int(np.asarray(opt_state.step)),
                    "muon_buf": _tree_to_numpy(opt_state.muon_buf),
                    "adam_m": _tree_to_numpy(opt_state.adam_m),
                    "adam_v": _tree_to_numpy(opt_state.adam_v),
                },
                "skips": skips,
                "history": history,
            },
            ckpt_path,
            backup_path=prev_ckpt_path,
        )
        dt = time.perf_counter() - t_ck0
        ckpt_pause_sec += dt
        print(f"[{arm}] Saved rolling checkpoint -> {ckpt_path} (step {step_done}, {dt:.1f}s)", flush=True)

    def results_stages() -> dict[str, dict[str, Any]]:
        return {st.name: {**asdict(st), "steps": st.steps} for st in stages}

    print(
        f"[{arm}] Staged TPU pretrain: params={p_counts['total']/1e6:.2f}M | devices={jax.devices()} | "
        f"shards={stream.num_shards} ({len(stream)/1e9:.2f}B tok) | total_steps={total_steps}",
        flush=True,
    )

    stage_idx = -1
    stage = stages[0]
    train_step_fn = None
    t_train0 = time.perf_counter()
    tokens_since_start = 0
    skip_acc = jnp.asarray(0, dtype=jnp.int32)

    def _flush_skips() -> int:
        nonlocal skips, skip_acc
        skips += int(np.asarray(skip_acc))
        skip_acc = jnp.asarray(0, dtype=jnp.int32)
        return skips

    for g in range(start_step, total_steps):
        g_stage_idx = max(i for i in range(len(stages)) if stage_starts[i] <= g)
        if g_stage_idx != stage_idx:
            if stage_idx != -1:
                jax.clear_caches()
            stage_idx = g_stage_idx
            stage = stages[stage_idx]
            active_cfg = replace(base_cfg, seq_len=stage.seq_len, rope_base=float(stage.rope_base))
            accum = stage.batch_size // stage.micro_batch_size
            train_step_fn = _make_stage_train_step(active_cfg, tcfg, accum)
            print(
                f"[{arm}] STAGE {stage.name}: T={stage.seq_len} rope_base={stage.rope_base:g} "
                f"bs={stage.batch_size}(micro={stage.micro_batch_size}, accum={accum}) steps={stage.steps}",
                flush=True,
            )

        local = g - stage_starts[stage_idx]
        lr_val = _lr_schedule_wsd_py(g, total_steps, warmup_steps, decay_steps, peak_lr, min_lr_ratio=0.0)
        evict_frac = compute_kv_evict_frac(local, stage1_steps, base_cfg) if stage_idx == 0 else 0.0
        moe_scale = 1.0 if (stage_idx == 0 and local < moe_freeze_step) else 0.0

        xb, yb = pool.sample_stage_batch(
            step=g, batch_size=stage.batch_size, seq_len=stage.seq_len, seed=seed, long_frac=stage.long_frac
        )
        evict_mask = sample_evict_row_mask(stage.batch_size, evict_frac, seed=seed, step=g)
        params, aux_state, opt_state, skip_acc, loss, gnorm, _step_ok, diags = train_step_fn(
            params, aux_state, opt_state, skip_acc,
            jnp.asarray(xb), jnp.asarray(yb), jnp.asarray(evict_mask),
            jnp.asarray(lr_val, dtype=jnp.float32), jnp.asarray(moe_scale, dtype=jnp.float32),
        )
        tokens_since_start += stage.batch_size * stage.seq_len

        step_done = g + 1
        stopping = stop_after_step is not None and step_done == stop_after_step and step_done < total_steps
        if step_done % log_every == 0 or step_done == total_steps or stopping:
            jax.block_until_ready(loss)
            _flush_skips()
            elapsed = max(1e-6, time.perf_counter() - t_train0 - ckpt_pause_sec)
            tok_s = tokens_since_start / elapsed
            sat_pct = float(diags.get("logit_sat_gt15", 0.0)) * 100.0
            layer_mins = [
                float(np.asarray(diags[f"wide_loads_l{i}"]).min() * len(diags[f"wide_loads_l{i}"]))
                for i in range(active_cfg.n_wide_cortex)
                if f"wide_loads_l{i}" in diags
            ]
            moe_min = min(layer_mins) if layer_mins else 1.0
            rec: dict[str, Any] = {
                "step": step_done,
                "stage": stage.name,
                "seq_len": stage.seq_len,
                "rope_base": float(stage.rope_base),
                "evict_frac": float(evict_frac),
                "train_loss": float(loss),
                "lr": float(lr_val),
                "gnorm": float(gnorm),
                "sat_pct": sat_pct,
                "moe_min_load_rel": moe_min,
                "tok_per_sec": tok_s,
                "elapsed_sec": elapsed,
            }
            msg = (
                f"[{arm}|{stage.name}] step {step_done:6d}/{total_steps} loss={float(loss):.4f} "
                f"lr={float(lr_val):.5f} evict={evict_frac:.3f} gnorm={float(gnorm):.2f} "
                f"sat={sat_pct:.2f}% moe_min={moe_min:.2f}x tok/s={tok_s/1e3:.1f}k"
            )
            if "limbic_kappa" in diags:
                kap = float(diags["limbic_kappa"])
                rec["lif_kappa"] = kap
                msg += f" kap={kap:.2f}"
            print(msg, flush=True)
            history.append(rec)

        if stopping:
            _flush_skips()
            save_rolling(step_done)
            return {
                "arm": arm,
                "stopped_early": True,
                "step": step_done,
                "total_steps": total_steps,
                "skips": skips,
                "stages": results_stages(),
                "history": history,
                "cfg": active_cfg.to_dict(),
            }
        if step_done < total_steps and ckpt_every > 0 and step_done % ckpt_every == 0:
            _flush_skips()
            save_rolling(step_done)

    _flush_skips()

    # Save portable final BF16 checkpoint BEFORE running final eval (protects trained weights against eval OOM!)
    final_ckpt = out_dir / f"final_staged_{arm}_bf16.pkl"
    _save_atomic_pickle(
        {
            "arm": arm,
            "step": total_steps,
            "seed": seed,
            "stages": stage_plan,
            "cfg": active_cfg.to_dict(),
            "params_dtype": "bf16_u16",
            "params": _tree_to_bf16_u16(params),
            "aux_state": _tree_to_numpy(aux_state),
        },
        final_ckpt,
    )
    print(f"[{arm}] Saved final BF16 checkpoint -> {final_ckpt}", flush=True)

    final_val: dict[str, float] | None = None
    if run_final_eval:
        eval_bs = int(eval_batch_size) if eval_batch_size is not None else stages[-1].micro_batch_size
        eval_seq = stages[-1].seq_len
        val_sets = {
            dom: load_val_windows(data_dir / f"val_{dom}.bin", eval_bs, eval_seq, eval_batches_per_domain)
            for dom in DOMAINS
            if (data_dir / f"val_{dom}.bin").exists()
        }
        if val_sets:
            eval_step_static = jax.jit(
                lambda p, a, x, y, ds: compute_loss_and_diags(p, a, x, y, active_cfg, disable_limbic_slow=ds)[0],
                static_argnums=(4,),
            )
            final_val = run_eval_domains(
                lambda p, a, x, y, ds: (eval_step_static(p, a, x, y, ds), {}),
                params, aux_state, val_sets, disable_limbic_slow=False,
            )
            print(f"[{arm}] FINAL 5-DOMAIN VAL (T={eval_seq}): {final_val}", flush=True)

    results: dict[str, Any] = {
        "arm": arm,
        "params": p_counts,
        "stages": results_stages(),
        "history": history,
        "total_steps": total_steps,
        "skips": skips,
        "final_val": final_val,
        "cfg": active_cfg.to_dict(),
        "final_ckpt": str(final_ckpt),
    }
    res_path = out_dir / f"results_staged_{arm}.json"
    res_tmp = res_path.with_name(res_path.name + ".tmp")
    res_tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    os.replace(res_tmp, res_path)
    if ckpt_path.exists():
        ckpt_path.unlink()
    if prev_ckpt_path.exists():
        prev_ckpt_path.unlink()
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pure-JAX multi-shard 2K -> 8K -> 16K WSD staged TPU trainer.")
    ap.add_argument("--arm", type=str, default="organos_wm_50m", choices=tuple(ARM_PRESETS))
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokens-per-step", type=int, default=131_072)
    ap.add_argument("--micro-2k", type=int, default=32)
    ap.add_argument("--micro-8k", type=int, default=8)
    ap.add_argument("--micro-16k", type=int, default=4)
    ap.add_argument("--stage1-tokens", type=int, default=18_500_000_000)
    ap.add_argument("--stage2-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--stage3-tokens", type=int, default=500_000_000)
    ap.add_argument("--peak-lr", type=float, default=0.004)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=None)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-final-eval", action="store_true")
    ap.add_argument("--stop-after-step", type=int, default=None)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    stages = default_wm50m_stages(
        tokens_per_step=args.tokens_per_step,
        micro_2k=args.micro_2k,
        micro_8k=args.micro_8k,
        micro_16k=args.micro_16k,
        stage1_tokens=args.stage1_tokens,
        stage2_tokens=args.stage2_tokens,
        stage3_tokens=args.stage3_tokens,
    )
    run_staged_pretrain_tpu(
        arm=args.arm,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        stages=stages,
        peak_lr=args.peak_lr,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        log_every=args.log_every,
        ckpt_every=args.ckpt_every,
        eval_batches_per_domain=args.eval_batches,
        eval_batch_size=args.eval_batch_size,
        max_shards=args.max_shards,
        resume=not args.no_resume,
        run_final_eval=not args.no_final_eval,
        stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
