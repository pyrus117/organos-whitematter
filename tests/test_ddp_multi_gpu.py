"""Acceptance tests for story `ddp-multi-gpu` (STORIES.md).

Criterion 1: `src/organos_wm_torch/dist.py` (`DistContext`, `init_dist`, `destroy_dist`,
    `unwrap_model`, `validate_ddp_batch_size`, `shard_batch_for_rank`, `all_reduce_mean_dict`,
    `all_reduce_mean_scalar`, `sync_barrier`) detects `torchrun` env, manages `nccl`/`gloo`
    process groups cleanly, and provides zero-overhead single-process no-op fallbacks.
Criterion 2: `OrganosWMModel.forward`, `train.run_preset`, and `staged_train.run_staged_pretrain`
    support multi-rank DDP with disjoint rank batch sharding, `DDP` + `no_sync()` gradient
    accumulation, all-reduced `wide_loads_l{i}` before `update_moe_biases_` (keeping `moe_bias`
    bit-identical across ranks), and rank-0-only logs/checkpoints/evals/result JSONs.
Criterion 3: 2-rank CPU `gloo` multiprocessing parity tests compare `world_size=1` against
    `world_size=2` on identical global batch size, seed, and tiny `ff_wm` model
    (`kv_evict_train_frac=0.0`) for BOTH `train.run_preset` and `staged_train.run_staged_pretrain`,
    verifying (a) identical weights & bit-identical `moe_bias` across ranks after every step,
    (b) tight float32 parity with single-rank updates, and (c) rank-0-only file writes.
Criterion 4: `train.py` (`run_preset` / `main`) and `staged_train.py` (`run_staged_pretrain` /
    `main`) fail fast with a clear `ValueError` when `batch_size` is not divisible by
    `world_size * micro_batch_size`.
"""
from __future__ import annotations

import contextlib
from dataclasses import FrozenInstanceError
import io
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from organos_wm_torch import staged_train, train as train_mod
from organos_wm_torch.config import WMTorchTrainConfig, get_preset_config
from organos_wm_torch.dist import (
    DistContext,
    all_reduce_mean_dict,
    all_reduce_mean_scalar,
    destroy_dist,
    init_dist,
    shard_batch_for_rank,
    sync_barrier,
    unwrap_model,
    validate_ddp_batch_size,
)
from organos_wm_torch.long_context import load_weights_from_final_bf16
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.staged_train import PretrainStage, run_staged_pretrain
from organos_wm_torch.train import DOMAINS

BATCH_DIV_ERR_RE = r"(?i)batch_size|divisible|micro_batch_size"

TINY_FF_OVERRIDES: dict[str, Any] = dict(
    vocab_size=64,
    eot_id=0,
    seq_len=16,
    d_model=32,
    n_head=4,
    n_kv_head=2,
    head_dim=8,
    n_local_prelude=1,
    local_window=4,
    n_global_mid=1,
    n_loop_layers=1,
    n_loop_passes=2,
    trunk_ffn_dim=64,
    bigram_buckets=32,
    bigram_dim=16,
    limbic_n_fast=16,
    limbic_n_slow=32,
    limbic_lat_rank=8,
    limbic_theme_dim=16,
    limbic_query_rank=8,
    wm_num_channels=4,
    n_wide_cortex=2,
    wide_n_experts=5,  # prime -> target 0.2 never hits dyadic k/2^n -> guaranteed non-zero moe_bias update
    wide_top_k=2,
    wide_expert_dim=16,
    wide_shared_dim=32,
    moe_bias_lr=0.005,  # matches WMTorchConfig default; avoids tiny-router sign-step overshoot/cancellation
    moe_chunk_tokens=16,
    ce_chunk_tokens=16,
    kv_evict_train_frac=0.0,  # deterministic forward across single-rank vs 2-rank DDP
    compute_dtype="float32",
    grad_checkpoint=False,
)


# --------------------------------------------------------------------------- Helpers & shared fixtures


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_cpu_rank_env(rank: int, world_size: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["LOCAL_RANK"] = str(rank)
    torch.cuda.is_available = lambda: False  # CPU-only gloo isolation on GPU hosts
    torch.set_num_threads(1)


def _clear_torchrun_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)


def _write_doc_bin(
    path: Path,
    *,
    vocab_size: int = 64,
    doc_len: int = 48,
    n_docs: int = 32,
    seed: int = 7,
) -> None:
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    for _ in range(n_docs):
        parts.append(rng.integers(1, vocab_size, size=doc_len, dtype=np.uint16))
        parts.append(np.array([0], dtype=np.uint16))
    np.concatenate(parts).tofile(path)


def _build_tiny_train_data_dir(base_dir: Path, *, seed: int = 11) -> Path:
    data_dir = base_dir / "data_train"
    data_dir.mkdir(parents=True, exist_ok=True)
    _write_doc_bin(data_dir / "shard_0000.bin", doc_len=48, n_docs=40, seed=seed)
    _write_doc_bin(data_dir / "val_fineweb.bin", doc_len=48, n_docs=16, seed=seed + 1)
    return data_dir


def _build_tiny_staged_data_dir(base_dir: Path, *, seed: int = 23) -> Path:
    data_dir = base_dir / "data_staged"
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for s_idx in range(2):
        parts: list[np.ndarray] = []
        for _ in range(14):
            parts.append(rng.integers(1, 64, size=14, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        for _ in range(4):
            parts.append(rng.integers(1, 64, size=40, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        np.concatenate(parts).tofile(data_dir / f"shard_{s_idx:04d}.bin")
    for d_idx, dom in enumerate(DOMAINS[:2]):
        _write_doc_bin(data_dir / f"val_{dom}.bin", doc_len=40, n_docs=16, seed=seed + 100 + d_idx)
    return data_dir


def _list_files_recursive(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(p for p in path.rglob("*") if p.is_file())


def _install_step_observers(capture: dict[str, Any]):
    """Attach non-mocking pass-through observers on OrganosWMModel to capture per-step training state."""
    orig_forward = OrganosWMModel.forward
    orig_compute = OrganosWMModel.compute_loss_and_diags
    orig_post_step = OrganosWMModel.post_step_constraints_
    orig_update_moe = OrganosWMModel.update_moe_biases_

    cur_step_x: list[torch.Tensor] = []
    cur_step_y: list[torch.Tensor] = []
    cur_step_local_loads: list[dict[str, torch.Tensor]] = []
    model_ref: list[OrganosWMModel] = []

    capture["train_forward_calls"] = 0
    capture["eval_compute_calls"] = 0
    capture["step_inputs"] = []
    capture["step_local_loads"] = []
    capture["step_reduced_loads"] = {}
    capture["step_params"] = []
    capture["step_moe_biases"] = []
    capture["step_cfgs"] = []

    def _obs_forward(self: OrganosWMModel, x: torch.Tensor, y: torch.Tensor, **kwargs: Any):
        if self.training:
            capture["train_forward_calls"] += 1
        return orig_forward(self, x, y, **kwargs)

    def _obs_compute(self: OrganosWMModel, x: torch.Tensor, y: torch.Tensor, **kwargs: Any):
        out = orig_compute(self, x, y, **kwargs)
        if self.training:
            cur_step_x.append(x.detach().cpu().clone())
            cur_step_y.append(y.detach().cpu().clone())
            diags = out[2]
            cur_step_local_loads.append({
                f"wide_loads_l{i}": diags[f"wide_loads_l{i}"].detach().cpu().clone()
                for i in range(self.cfg.n_wide_cortex)
                if f"wide_loads_l{i}" in diags
            })
        else:
            capture["eval_compute_calls"] += 1
        return out

    def _obs_post_step(self: OrganosWMModel) -> None:
        orig_post_step(self)
        if not model_ref:
            model_ref.append(self)
        # If a previous step completed, its final moe_bias is what we see right before this step's update.
        if capture["step_params"]:
            capture["step_moe_biases"].append([blk.moe_bias.detach().cpu().clone() for blk in self.wide])

        capture["step_inputs"].append((torch.cat(cur_step_x, dim=0), torch.cat(cur_step_y, dim=0)))
        local_mean: dict[str, torch.Tensor] = {}
        if cur_step_local_loads:
            for k in cur_step_local_loads[0]:
                local_mean[k] = torch.stack([d[k] for d in cur_step_local_loads], dim=0).mean(dim=0)
        capture["step_local_loads"].append(local_mean)
        cur_step_x.clear()
        cur_step_y.clear()
        cur_step_local_loads.clear()

        capture["step_params"].append({name: p.detach().cpu().clone() for name, p in self.named_parameters()})
        capture["step_cfgs"].append((int(self.cfg.seq_len), float(self.cfg.rope_base)))

    def _obs_update_moe(self: OrganosWMModel, diags: dict[str, Any], bias_lr_scale: float = 1.0) -> None:
        step_idx = len(capture["step_params"]) - 1
        orig_update_moe(self, diags, bias_lr_scale=bias_lr_scale)
        if step_idx >= 0 and bias_lr_scale > 0.0:
            capture["step_reduced_loads"][step_idx] = {
                f"wide_loads_l{i}": diags[f"wide_loads_l{i}"].detach().cpu().clone()
                for i in range(self.cfg.n_wide_cortex)
                if f"wide_loads_l{i}" in diags
            }

    OrganosWMModel.forward = _obs_forward  # type: ignore[assignment]
    OrganosWMModel.compute_loss_and_diags = _obs_compute  # type: ignore[assignment]
    OrganosWMModel.post_step_constraints_ = _obs_post_step  # type: ignore[assignment]
    OrganosWMModel.update_moe_biases_ = _obs_update_moe  # type: ignore[assignment]

    def _finalize_and_restore() -> None:
        if model_ref and len(capture["step_moe_biases"]) < len(capture["step_params"]):
            capture["step_moe_biases"].append([blk.moe_bias.detach().cpu().clone() for blk in model_ref[0].wide])
        OrganosWMModel.forward = orig_forward  # type: ignore[assignment]
        OrganosWMModel.compute_loss_and_diags = orig_compute  # type: ignore[assignment]
        OrganosWMModel.post_step_constraints_ = orig_post_step  # type: ignore[assignment]
        OrganosWMModel.update_moe_biases_ = orig_update_moe  # type: ignore[assignment]

    return _finalize_and_restore


# --------------------------------------------------------------------------- Multiprocessing workers (module-level for spawn)


def _worker_init_reentry_destroy(rank: int, port: int, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    try:
        ctx = init_dist()
        assert ctx == DistContext(rank=rank, local_rank=rank, world_size=2, distributed=True, backend="gloo"), ctx
        assert ctx.is_main is (rank == 0)
        assert dist.is_initialized()

        # Re-entry with LOCAL_RANK unset -> must NOT re-init and must default local_rank to rank.
        os.environ.pop("LOCAL_RANK", None)
        ctx_default_lr = init_dist()
        assert ctx_default_lr == DistContext(rank=rank, local_rank=rank, world_size=2, distributed=True, backend="gloo")

        # Re-entry with distinct LOCAL_RANK=0 on all ranks (multi-node single-GPU-per-node layout).
        os.environ["LOCAL_RANK"] = "0"
        ctx_custom_lr = init_dist()
        assert ctx_custom_lr == DistContext(rank=rank, local_rank=0, world_size=2, distributed=True, backend="gloo")

        # Non-distributed context must NOT destroy an active process group.
        destroy_dist(DistContext())
        assert dist.is_initialized(), "destroy_dist(DistContext()) must be a no-op when ctx.distributed is False"

        # Destroying active distributed context tears down cleanly and is idempotent.
        destroy_dist(ctx)
        assert not dist.is_initialized(), "destroy_dist(ctx) did not destroy active process group"
        destroy_dist(ctx)
        assert not dist.is_initialized()

        (Path(result_dir) / f"ok_rank{rank}.txt").write_text("ok", encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_single_rank_already_initialized_and_unwrap(rank: int, port: int, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 1, port)
    try:
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
        os.environ.pop("LOCAL_RANK", None)
        ctx = init_dist()
        assert ctx == DistContext(rank=0, local_rank=0, world_size=1, distributed=False, backend="gloo"), ctx
        assert ctx.is_main is True

        inner = nn.Linear(4, 4)
        ddp_wrapped = DDP(inner)
        assert unwrap_model(ddp_wrapped) is inner
        assert unwrap_model(inner) is inner

        # Because ctx.distributed is False (world_size == 1), destroy_dist(ctx) leaves the caller's group alone.
        destroy_dist(ctx)
        assert dist.is_initialized()

        (Path(result_dir) / "ok_single.txt").write_text("ok", encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_collectives_and_barrier(rank: int, port: int, sync_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    try:
        ctx = init_dist(backend="gloo")
        assert ctx.distributed and ctx.world_size == 2

        # Intentionally pass opposite key insertion orders across ranks -> sorted-key all-reduce must match!
        t_a_r0 = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0], dtype=torch.float32)
        t_a_r1 = torch.tensor([3.0, 1.0, 9.0, 5.0, 11.0], dtype=torch.float32)
        t_z_r0 = torch.tensor([[2.0, 4.0], [6.0, 8.0]], dtype=torch.float32)
        t_z_r1 = torch.tensor([[10.0, 0.0], [-2.0, 4.0]], dtype=torch.float32)
        if rank == 0:
            inp = {"z": t_z_r0.clone(), "a": t_a_r0.clone()}
        else:
            inp = {"a": t_a_r1.clone(), "z": t_z_r1.clone()}

        out = all_reduce_mean_dict(inp, ctx)
        assert list(out.keys()) == ["a", "z"] or set(out.keys()) == {"a", "z"}
        assert torch.allclose(out["a"], 0.5 * (t_a_r0 + t_a_r1), atol=1e-6)
        assert torch.allclose(out["z"], 0.5 * (t_z_r0 + t_z_r1), atol=1e-6)

        # Empty dict must not hang.
        assert all_reduce_mean_dict({}, ctx) == {}

        # Scalar mean across ranks (positive & signed).
        s1 = all_reduce_mean_scalar(1.25 if rank == 0 else 3.75, torch.device("cpu"), ctx)
        assert isinstance(s1, float) and math.isclose(s1, 2.5, abs_tol=1e-6), s1
        s2 = all_reduce_mean_scalar(-2.0 if rank == 0 else 5.0, torch.device("cpu"), ctx)
        assert isinstance(s2, float) and math.isclose(s2, 1.5, abs_tol=1e-6), s2

        # Two-phase barrier marker handshake.
        sdir = Path(sync_dir)
        f0 = sdir / "phase0_r0.flag"
        f1 = sdir / "phase1_r1.flag"
        if rank == 0:
            f0.write_text("ready0", encoding="utf-8")
        sync_barrier(ctx)
        if rank == 1:
            assert f0.exists() and f0.read_text(encoding="utf-8") == "ready0"
            f1.write_text("ready1", encoding="utf-8")
        sync_barrier(ctx)
        if rank == 0:
            assert f1.exists() and f1.read_text(encoding="utf-8") == "ready1"

        destroy_dist(ctx)
        assert not dist.is_initialized()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_ddp_forward_no_sync(rank: int, port: int, xb_path: str, yb_path: str, snap_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    try:
        dist.init_process_group(backend="gloo", rank=rank, world_size=2)
        cfg = get_preset_config("organos_wm_1b", **TINY_FF_OVERRIDES)
        torch.manual_seed(77)
        raw = OrganosWMModel(cfg).train()
        ddp_model = DDP(raw)

        xb = torch.load(xb_path, weights_only=True)
        yb = torch.load(yb_path, weights_only=True)
        # Global batch 4, micro_batch 1 -> 2 microbatches per rank: rank 0 takes [0:2], rank 1 takes [2:4].
        x_local = xb[rank * 2 : (rank + 1) * 2]
        y_local = yb[rank * 2 : (rank + 1) * 2]

        ddp_model.zero_grad(set_to_none=True)

        # Microbatch 0 under no_sync(): gradients stay local and MUST NOT be all-reduced yet.
        with ddp_model.no_sync():
            loss0, _, _ = ddp_model(x_local[0:1], y_local[0:1], kv_evict_frac_active=0.0)
            (loss0 / 2.0).backward()
        grads_after_m0 = {n: p.grad.detach().cpu().clone() for n, p in raw.named_parameters() if p.grad is not None}

        # Microbatch 1 outside no_sync(): DDP all-reduces averaged gradients across ranks.
        loss1, _, _ = ddp_model(x_local[1:2], y_local[1:2], kv_evict_frac_active=0.0)
        (loss1 / 2.0).backward()
        grads_after_m1 = {n: p.grad.detach().cpu().clone() for n, p in raw.named_parameters() if p.grad is not None}

        torch.save({"m0": grads_after_m0, "m1": grads_after_m1}, Path(snap_dir) / f"grads_r{rank}.pt")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_train_run_preset_ddp(
    rank: int,
    port: int,
    data_dir: str,
    out_dir_r0: str,
    out_dir_r1: str,
    snap_dir: str,
) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    capture: dict[str, Any] = {}
    restore = _install_step_observers(capture)
    try:
        ctx = init_dist(backend="gloo")
        tcfg = WMTorchTrainConfig(
            seed=13,
            batch_size=4,
            micro_batch_size=1,
            peak_lr=0.002,
            warmup_steps=1,
            total_steps=3,
            midpoint_eval_step=2,
            log_every=1,
            ckpt_every=2,
            eval_batches_per_domain=1,
            eval_batch_size=2,
        )
        rank_out_dir = Path(out_dir_r0 if rank == 0 else out_dir_r1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = train_mod.run_preset(
                "organos_wm_1b",
                Path(data_dir),
                rank_out_dir,
                tcfg,
                cfg_overrides=TINY_FF_OVERRIDES,
                resume=False,
                dist_ctx=ctx,
            )
        # External dist_ctx ownership: run_preset must NOT destroy the caller's process group!
        pg_still_alive = dist.is_initialized()
        restore()
        capture["stdout"] = buf.getvalue()
        capture["res"] = res
        capture["pg_still_alive"] = pg_still_alive
        torch.save(capture, Path(snap_dir) / f"train_ddp_r{rank}.pt")
        destroy_dist(ctx)
    finally:
        restore()
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_staged_pretrain_ddp(
    rank: int,
    port: int,
    data_dir: str,
    out_dir_r0: str,
    out_dir_r1: str,
    snap_dir: str,
) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    capture: dict[str, Any] = {}
    restore = _install_step_observers(capture)
    try:
        ctx = init_dist(backend="gloo")
        stages = [
            PretrainStage("stage1_8", seq_len=8, tokens=64, batch_size=4, micro_batch_size=1, rope_base=50000.0, long_frac=0.0),
            PretrainStage("stage2_16", seq_len=16, tokens=32, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),
        ]
        rank_out_dir = Path(out_dir_r0 if rank == 0 else out_dir_r1)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = run_staged_pretrain(
                preset="organos_wm_1b",
                data_dir=Path(data_dir),
                out_dir=rank_out_dir,
                stages=stages,
                peak_lr=0.002,
                warmup_steps=1,
                seed=19,
                log_every=1,
                ckpt_every=1,
                compile_trunk=False,
                resume=False,
                cfg_overrides=TINY_FF_OVERRIDES,
                run_final_eval=True,
                dist_ctx=ctx,
            )
        pg_still_alive = dist.is_initialized()
        restore()
        capture["stdout"] = buf.getvalue()
        capture["res"] = res
        capture["pg_still_alive"] = pg_still_alive
        torch.save(capture, Path(snap_dir) / f"staged_ddp_r{rank}.pt")
        destroy_dist(ctx)
    finally:
        restore()
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_train_run_preset_bad_batch(rank: int, port: int, data_dir: str, out_dir: str, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    try:
        ctx = init_dist(backend="gloo")
        for batch_size, micro_batch_size in ((2, 2), (6, 2)):
            tcfg = WMTorchTrainConfig(
                seed=0,
                batch_size=batch_size,
                micro_batch_size=micro_batch_size,
                total_steps=1,
                midpoint_eval_step=0,
                log_every=1,
                ckpt_every=0,
                eval_batches_per_domain=1,
                eval_batch_size=2,
            )
            try:
                train_mod.run_preset(
                    "organos_wm_1b",
                    Path(data_dir),
                    Path(out_dir) / f"r{rank}_bs{batch_size}",
                    tcfg,
                    cfg_overrides=TINY_FF_OVERRIDES,
                    resume=False,
                    dist_ctx=ctx,
                )
            except ValueError as exc:
                assert re.search(BATCH_DIV_ERR_RE, str(exc)), f"Unclear ValueError: {exc!r}"
            else:
                raise AssertionError(
                    f"rank {rank}: run_preset did not raise ValueError for bs={batch_size}, micro={micro_batch_size}, ws=2"
                )
        assert dist.is_initialized(), "External dist_ctx must remain initialized after run_preset ValueError"
        destroy_dist(ctx)
        (Path(result_dir) / f"ok_r{rank}.txt").write_text("ok", encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_staged_pretrain_bad_stage_batch(rank: int, port: int, data_dir: str, out_dir: str, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    orig_compute = OrganosWMModel.compute_loss_and_diags
    forward_calls = [0]

    def _tripwire(self: OrganosWMModel, *args: Any, **kwargs: Any):
        forward_calls[0] += 1
        return orig_compute(self, *args, **kwargs)

    OrganosWMModel.compute_loss_and_diags = _tripwire  # type: ignore[assignment]
    try:
        ctx = init_dist(backend="gloo")
        # Stage 1 is valid for world_size=2 (4 % 2 == 0), while Stage 2 is valid for single-rank (2 % 2 == 0)
        # yet INVALID for world_size=2 (2 % 4 != 0) -> must fail fast BEFORE running Stage 1!
        stages = [
            PretrainStage("stage1_8", seq_len=8, tokens=32, batch_size=4, micro_batch_size=1, rope_base=50000.0, long_frac=0.0),
            PretrainStage("stage2_16", seq_len=16, tokens=32, batch_size=2, micro_batch_size=2, rope_base=2_000_000.0, long_frac=0.60),
        ]
        try:
            run_staged_pretrain(
                preset="organos_wm_1b",
                data_dir=Path(data_dir),
                out_dir=Path(out_dir) / f"r{rank}",
                stages=stages,
                seed=0,
                log_every=1,
                ckpt_every=0,
                resume=False,
                cfg_overrides=TINY_FF_OVERRIDES,
                run_final_eval=False,
                dist_ctx=ctx,
            )
        except ValueError as exc:
            assert re.search(BATCH_DIV_ERR_RE, str(exc)), f"Unclear ValueError: {exc!r}"
        else:
            raise AssertionError(f"rank {rank}: run_staged_pretrain did not raise ValueError for bad Stage 2 DDP batch_size")

        assert forward_calls[0] == 0, f"Stage 1 executed {forward_calls[0]} forwards instead of failing fast!"
        assert dist.is_initialized(), "External dist_ctx must remain initialized after run_staged_pretrain ValueError"
        destroy_dist(ctx)
        (Path(result_dir) / f"ok_r{rank}.txt").write_text("ok", encoding="utf-8")
    finally:
        OrganosWMModel.compute_loss_and_diags = orig_compute  # type: ignore[assignment]
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_train_main_bad_batch(rank: int, port: int, data_dir: str, out_dir: str, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    orig_init = OrganosWMModel.__init__

    def _no_model_alloc(self: OrganosWMModel, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Fail-fast violated: OrganosWMModel instantiated before DDP batch_size validation!")

    OrganosWMModel.__init__ = _no_model_alloc  # type: ignore[assignment]
    try:
        sys.argv = [
            "train.py",
            "--data-dir", data_dir,
            "--out-dir", out_dir,
            "--presets", "ff_250m_16exp",
            "--total-steps", "1",
            "--batch-size", "4",
            "--micro-batch-size", "4",  # 4 % 4 == 0, yet 4 % (2 * 4) != 0!
        ]
        try:
            train_mod.main()
        except ValueError as exc:
            assert re.search(BATCH_DIV_ERR_RE, str(exc)), f"Unclear ValueError: {exc!r}"
        else:
            raise AssertionError(f"rank {rank}: train.main() did not raise ValueError on bs=4, micro=4, ws=2")

        assert not dist.is_initialized(), "train.main() must destroy dist_ctx cleanly in finally on error"
        (Path(result_dir) / f"ok_r{rank}.txt").write_text("ok", encoding="utf-8")
    finally:
        OrganosWMModel.__init__ = orig_init  # type: ignore[assignment]
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_staged_main_bad_batch(rank: int, port: int, data_dir: str, out_dir: str, result_dir: str) -> None:
    _setup_cpu_rank_env(rank, 2, port)
    orig_init = OrganosWMModel.__init__

    def _no_model_alloc(self: OrganosWMModel, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Fail-fast violated: OrganosWMModel instantiated before DDP batch_size validation!")

    OrganosWMModel.__init__ = _no_model_alloc  # type: ignore[assignment]
    try:
        # tokens_per_step=32768 -> stage3_16k has batch_size=2; micro_16k=2 passes single-rank PretrainStage
        # yet fails DDP divisibility 2 % (2 * 2) != 0!
        argv = [
            "--preset", "organos_wm_1b",
            "--data-dir", data_dir,
            "--out-dir", out_dir,
            "--tokens-per-step", "32768",
            "--micro-2k", "4",
            "--micro-8k", "2",
            "--micro-16k", "2",
            "--no-resume",
            "--skip-final-eval",
        ]
        try:
            staged_train.main(argv)
        except ValueError as exc:
            assert re.search(BATCH_DIV_ERR_RE, str(exc)), f"Unclear ValueError: {exc!r}"
        else:
            raise AssertionError(f"rank {rank}: staged_train.main() did not raise ValueError on stage3 bs=2, micro=2, ws=2")

        assert not dist.is_initialized(), "staged_train.main() must destroy dist_ctx cleanly in finally on error"
        (Path(result_dir) / f"ok_r{rank}.txt").write_text("ok", encoding="utf-8")
    finally:
        OrganosWMModel.__init__ = orig_init  # type: ignore[assignment]
        if dist.is_initialized():
            dist.destroy_process_group()


# --------------------------------------------------------------------------- Criterion 1: dist.py helpers & lifecycle


def test_dist_context_defaults_is_main_and_immutability() -> None:
    """Criterion 1: `DistContext` defaults to single-process rank-0 main, computes `is_main`, and is frozen."""
    default_ctx = DistContext()
    assert default_ctx.rank == 0
    assert default_ctx.local_rank == 0
    assert default_ctx.world_size == 1
    assert default_ctx.distributed is False
    assert default_ctx.backend is None
    assert default_ctx.is_main is True

    r0 = DistContext(rank=0, local_rank=0, world_size=2, distributed=True, backend="gloo")
    r1 = DistContext(rank=1, local_rank=1, world_size=2, distributed=True, backend="gloo")
    r3 = DistContext(rank=3, local_rank=0, world_size=4, distributed=True, backend="nccl")
    assert r0.is_main is True
    assert r1.is_main is False
    assert r3.is_main is False

    with pytest.raises((FrozenInstanceError, AttributeError)):
        default_ctx.rank = 1  # type: ignore[misc]


def test_init_dist_single_process_noop_when_env_unset_or_world_size_le_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Criterion 1: unset torchrun env or `WORLD_SIZE <= 1` returns single-process no-op without initializing pg."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    ctx_unset = init_dist()
    assert ctx_unset == DistContext(rank=0, local_rank=0, world_size=1, distributed=False, backend=None)
    assert ctx_unset.is_main is True
    assert not dist.is_initialized()

    for ws_str in ("1", "0"):
        monkeypatch.setenv("WORLD_SIZE", ws_str)
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("LOCAL_RANK", "0")
        ctx = init_dist(backend="gloo")
        assert ctx == DistContext(rank=0, local_rank=0, world_size=1, distributed=False, backend=None)
        assert ctx.is_main is True
        assert not dist.is_initialized()

    # No-op cleanup & barrier when uninitialized.
    destroy_dist(ctx_unset)
    sync_barrier(ctx_unset)
    sync_barrier(DistContext(rank=0, local_rank=0, world_size=2, distributed=True, backend="gloo"))
    assert not dist.is_initialized()


@pytest.mark.parametrize(
    "world_size, rank, local_rank",
    [
        ("2", "-1", "0"),
        ("2", "2", "0"),   # boundary: rank == world_size
        ("2", "5", "0"),
        ("2", "0", "-1"),
        ("4", "4", "0"),
        ("4", "1", "-2"),
    ],
)
def test_init_dist_rejects_invalid_rank_or_local_rank_when_world_size_gt_one(
    monkeypatch: pytest.MonkeyPatch,
    world_size: str,
    rank: str,
    local_rank: str,
) -> None:
    """Criterion 1: `init_dist` validates `0 <= rank < world_size` and `local_rank >= 0` when `world_size > 1`."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("WORLD_SIZE", world_size)
    monkeypatch.setenv("RANK", rank)
    monkeypatch.setenv("LOCAL_RANK", local_rank)

    with pytest.raises(ValueError):
        init_dist()
    assert not dist.is_initialized()


def test_init_dist_selects_nccl_and_sets_cuda_device_when_cuda_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Criterion 1: auto-selects `nccl` and sets CUDA device to `local_rank` on CUDA/ROCm, honoring explicit backend."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    device_calls: list[int] = []
    pg_calls: list[dict[str, Any]] = []

    def _fake_set_device(dev: int | torch.device) -> None:
        device_calls.append(int(dev.index) if isinstance(dev, torch.device) else int(dev))

    def _fake_init_pg(backend: str | None = None, *args: Any, **kwargs: Any) -> None:
        pg_calls.append({"backend": backend, "args": args, "kwargs": kwargs})

    monkeypatch.setattr(torch.cuda, "set_device", _fake_set_device)
    monkeypatch.setattr(dist, "init_process_group", _fake_init_pg)

    ctx = init_dist()
    assert ctx == DistContext(rank=1, local_rank=1, world_size=2, distributed=True, backend="nccl")
    assert ctx.is_main is False
    assert device_calls == [1]
    assert len(pg_calls) == 1 and pg_calls[0].get("backend") == "nccl"

    # Explicit backend override must be honored even when CUDA is available.
    pg_calls.clear()
    ctx_gloo = init_dist(backend="gloo")
    assert ctx_gloo == DistContext(rank=1, local_rank=1, world_size=2, distributed=True, backend="gloo")
    assert len(pg_calls) == 1 and pg_calls[0].get("backend") == "gloo"


def test_init_dist_reentry_and_destroy_dist_two_rank_gloo_lifecycle(tmp_path: Path) -> None:
    """Criterion 1: real 2-rank CPU `gloo` init, already-initialized re-entry, and idempotent `destroy_dist`."""
    port = _find_free_port()
    mp.spawn(_worker_init_reentry_destroy, args=(port, str(tmp_path)), nprocs=2, join=True)
    assert (tmp_path / "ok_rank0.txt").read_text(encoding="utf-8") == "ok"
    assert (tmp_path / "ok_rank1.txt").read_text(encoding="utf-8") == "ok"


def test_init_dist_already_initialized_single_rank_and_unwrap_real_ddp(tmp_path: Path) -> None:
    """Criterion 1: already-initialized 1-rank pg sets `distributed=False`, and `unwrap_model` unwraps plain/wrapper/DDP."""
    plain = nn.Linear(4, 4)
    assert unwrap_model(plain) is plain

    class _ModuleWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.module = inner

    wrapped = _ModuleWrapper(plain)
    assert unwrap_model(wrapped) is plain

    port = _find_free_port()
    mp.spawn(_worker_single_rank_already_initialized_and_unwrap, args=(port, str(tmp_path)), nprocs=1, join=True)
    assert (tmp_path / "ok_single.txt").read_text(encoding="utf-8") == "ok"


@pytest.mark.parametrize(
    "batch_size, micro_batch_size, world_size, expected_accum",
    [
        (1, 1, 1, 1),
        (16, 2, 1, 8),
        (16, 2, 2, 4),
        (16, 2, 8, 1),
        (256, 8, 4, 8),
        (32, 1, 8, 4),
    ],
)
def test_validate_ddp_batch_size_returns_local_accum_for_valid_inputs(
    batch_size: int,
    micro_batch_size: int,
    world_size: int,
    expected_accum: int,
) -> None:
    """Criterion 1/4: `validate_ddp_batch_size` returns exact `batch_size // (world_size * micro_batch_size)`."""
    got = validate_ddp_batch_size(batch_size, micro_batch_size, world_size)
    assert isinstance(got, int) and got == expected_accum


@pytest.mark.parametrize(
    "batch_size, micro_batch_size, world_size",
    [
        (0, 1, 1),
        (-4, 2, 1),
        (4, 0, 1),
        (4, -2, 1),
        (4, 2, 0),
        (4, 2, -2),
        (3, 2, 1),   # single-rank indivisible
        (1, 2, 1),   # micro > batch
        (2, 2, 2),   # divides micro, but < world_size * micro
        (6, 2, 2),   # divides micro and > world_size * micro, but 6 % 4 != 0
        (12, 2, 4),  # 12 % 8 != 0
        (7, 1, 2),   # odd global batch on 2 ranks
    ],
)
def test_validate_ddp_batch_size_rejects_nonpositive_and_indivisible_inputs(
    batch_size: int,
    micro_batch_size: int,
    world_size: int,
) -> None:
    """Criterion 1/4: `validate_ddp_batch_size` raises clear `ValueError` on non-positive or indivisible configs."""
    with pytest.raises(ValueError, match=r"(?i)batch_size|micro_batch_size|world_size|divisible"):
        validate_ddp_batch_size(batch_size, micro_batch_size, world_size)


def test_shard_batch_for_rank_disjoint_contiguous_slices_and_error_paths() -> None:
    """Criterion 1/2: `shard_batch_for_rank` partitions deterministically into disjoint contiguous slices and validates args."""
    xb = np.arange(12 * 5, dtype=np.int64).reshape(12, 5)
    yb = xb + 1

    # Single-rank returns exact full batch.
    x0_1, y0_1 = shard_batch_for_rank(xb, yb, rank=0, world_size=1)
    assert np.array_equal(x0_1, xb) and np.array_equal(y0_1, yb)

    # 2-rank & 4-rank partition cleanly into disjoint contiguous slices reconstructing the exact global batch.
    for ws in (2, 4):
        chunk = len(xb) // ws
        x_parts, y_parts = [], []
        for r in range(ws):
            xr, yr = shard_batch_for_rank(xb, yb, rank=r, world_size=ws)
            assert xr.shape == (chunk, 5) and yr.shape == (chunk, 5)
            assert xr.dtype == np.int64 and yr.dtype == np.int64
            assert np.array_equal(xr, xb[r * chunk : (r + 1) * chunk])
            assert np.array_equal(yr, yb[r * chunk : (r + 1) * chunk])
            x_parts.append(xr)
            y_parts.append(yr)
        assert np.array_equal(np.concatenate(x_parts, axis=0), xb)
        assert np.array_equal(np.concatenate(y_parts, axis=0), yb)

    # Invalid arguments must raise ValueError.
    bad_cases = [
        (xb[:4], yb[:2], 0, 2),  # length mismatch
        (xb[:4], yb[:4], 0, 0),  # world_size < 1
        (xb[:4], yb[:4], 0, -1), # negative world_size
        (xb[:4], yb[:4], -1, 2), # negative rank
        (xb[:4], yb[:4], 2, 2),  # rank == world_size
        (xb[:4], yb[:4], 1, 1),  # rank >= world_size
        (xb[:3], yb[:3], 0, 2),  # len % world_size != 0
        (xb[:2], yb[:2], 0, 4),  # len < world_size
    ]
    for bx, by, r, ws in bad_cases:
        with pytest.raises(ValueError):
            shard_batch_for_rank(bx, by, rank=r, world_size=ws)


def test_all_reduce_helpers_and_barrier_single_process_and_two_rank_gloo(tmp_path: Path) -> None:
    """Criterion 1: `all_reduce_mean_dict`, `all_reduce_mean_scalar`, and `sync_barrier` work in single-process and 2-rank gloo."""
    # Single-process no-op behavior (including defensive copy on dict tensors).
    ctx1 = DistContext()
    orig_a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)
    orig_b = torch.tensor([4.0, 5.0], dtype=torch.float32)
    inp = {"b": orig_b, "a": orig_a}
    out = all_reduce_mean_dict(inp, ctx1)
    assert out is not inp
    assert set(out.keys()) == {"a", "b"}
    assert torch.equal(out["a"], orig_a) and torch.equal(out["b"], orig_b)
    out["a"].add_(99.0)
    assert torch.equal(orig_a, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)), "Single-process no-op must copy tensors"
    assert all_reduce_mean_dict({}, ctx1) == {}

    assert all_reduce_mean_scalar(3.25, torch.device("cpu"), ctx1) == pytest.approx(3.25)
    assert all_reduce_mean_scalar(-1.5, torch.device("cpu"), ctx1) == pytest.approx(-1.5)

    # Real 2-rank CPU gloo collectives & barrier handshake.
    port = _find_free_port()
    mp.spawn(_worker_collectives_and_barrier, args=(port, str(tmp_path)), nprocs=2, join=True)


# --------------------------------------------------------------------------- Criterion 2: OrganosWMModel.forward & DDP no_sync


def test_organos_wm_model_forward_delegates_to_compute_loss_and_diags() -> None:
    """Criterion 2: `OrganosWMModel.forward(x, y, **kwargs)` delegates identically to `compute_loss_and_diags`."""
    cfg = get_preset_config("organos_wm_1b", **TINY_FF_OVERRIDES)
    torch.manual_seed(31)
    model = OrganosWMModel(cfg).eval()
    x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    y = torch.roll(x, shifts=-1, dims=1)

    with torch.no_grad():
        loss_f, u_f, diags_f = model(x, y, kv_evict_frac_active=0.0)
        loss_c, u_c, diags_c = model.compute_loss_and_diags(x, y, kv_evict_frac_active=0.0)

    assert torch.equal(loss_f, loss_c)
    assert u_f is not None and u_c is not None and torch.equal(u_f, u_c)
    assert set(diags_f.keys()) == set(diags_c.keys())
    for key in diags_c:
        vf, vc = diags_f[key], diags_c[key]
        if isinstance(vc, torch.Tensor):
            assert torch.equal(vf, vc), f"Mismatch in diag {key!r}"
        else:
            assert vf == vc, f"Mismatch in diag {key!r}"

    # Kwarg forwarding check (disable_limbic_slow=True matches compute_loss_and_diags).
    with torch.no_grad():
        loss_ns_f, _, _ = model(x, y, disable_limbic_slow=True)
        loss_ns_c, _, _ = model.compute_loss_and_diags(x, y, disable_limbic_slow=True)
    assert torch.equal(loss_ns_f, loss_ns_c)


def test_ddp_forward_and_no_sync_microbatch_gradients_match_single_rank(tmp_path: Path) -> None:
    """Criterion 2: `DDP(OrganosWMModel)` defers all-reduce under `no_sync()` and averages grads to match single-rank."""
    cfg = get_preset_config("organos_wm_1b", **TINY_FF_OVERRIDES)
    torch.manual_seed(88)
    xb = torch.randint(1, cfg.vocab_size, (4, cfg.seq_len))
    yb = torch.roll(xb, shifts=-1, dims=1)
    xb_path = tmp_path / "xb.pt"
    yb_path = tmp_path / "yb.pt"
    torch.save(xb, xb_path)
    torch.save(yb, yb_path)

    # Single-rank reference accumulating all 4 microbatches.
    torch.manual_seed(77)
    ref = OrganosWMModel(cfg).train()
    ref.zero_grad(set_to_none=True)
    for m in range(4):
        loss_m, _, _ = ref.compute_loss_and_diags(xb[m : m + 1], yb[m : m + 1], kv_evict_frac_active=0.0)
        (loss_m / 4.0).backward()
    ref_grads = {n: p.grad.detach().cpu().clone() for n, p in ref.named_parameters() if p.grad is not None}

    # 2-rank DDP with 2 microbatches/rank (m=0 under no_sync, m=1 synced).
    port = _find_free_port()
    mp.spawn(
        _worker_ddp_forward_no_sync,
        args=(port, str(xb_path), str(yb_path), str(tmp_path)),
        nprocs=2,
        join=True,
    )
    g0 = torch.load(tmp_path / "grads_r0.pt", weights_only=True)
    g1 = torch.load(tmp_path / "grads_r1.pt", weights_only=True)

    assert set(g0["m1"].keys()) == set(ref_grads.keys())
    assert set(g1["m1"].keys()) == set(ref_grads.keys())

    # After m=0 (under no_sync), ranks hold distinct local gradients (no premature all-reduce).
    m0_diffs = [float((g0["m0"][k] - g1["m0"][k]).abs().max().item()) for k in g0["m0"]]
    assert max(m0_diffs) > 1e-4, "no_sync() failed to defer gradient all-reduce on intermediate microbatch"

    # After m=1 (synced), both ranks hold identical gradients matching single-rank reference.
    for name, g_ref in ref_grads.items():
        assert torch.allclose(g0["m1"][name], g1["m1"][name], atol=1e-6, rtol=1e-6), f"Rank grad mismatch on {name}"
        assert torch.allclose(g0["m1"][name], g_ref, atol=1e-5, rtol=1e-4), f"DDP vs single-rank grad mismatch on {name}"


# --------------------------------------------------------------------------- Criteria 2 & 3: 2-rank DDP E2E parity


def test_train_run_preset_two_rank_ddp_matches_single_rank_and_writes_only_on_rank0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criteria 2 & 3: 2-rank CPU `gloo` `train.run_preset` matches single-rank updates, keeps weights & `moe_bias` identical across ranks every step, and writes only on rank 0."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _build_tiny_train_data_dir(tmp_path, seed=41)

    tcfg = WMTorchTrainConfig(
        seed=13,
        batch_size=4,
        micro_batch_size=1,
        peak_lr=0.002,
        warmup_steps=1,
        total_steps=3,
        midpoint_eval_step=2,
        log_every=1,
        ckpt_every=2,
        eval_batches_per_domain=1,
        eval_batch_size=2,
    )

    # 1. Single-rank baseline (`world_size=1`, `dist_ctx=None` -> zero-overhead single-process path).
    out_single = tmp_path / "out_single"
    cap_single: dict[str, Any] = {}
    restore_single = _install_step_observers(cap_single)
    try:
        res_single = train_mod.run_preset(
            "organos_wm_1b",
            data_dir,
            out_single,
            tcfg,
            cfg_overrides=TINY_FF_OVERRIDES,
            resume=False,
        )
    finally:
        restore_single()
    assert not dist.is_initialized(), "Single-process run_preset must not initialize torch.distributed"

    # 2. 2-rank CPU `gloo` DDP run with separate per-rank out_dirs to strictly prove rank 1 writes zero files.
    out_r0 = tmp_path / "out_ddp_r0"
    out_r1 = tmp_path / "out_ddp_r1"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_train_run_preset_ddp,
        args=(port, str(data_dir), str(out_r0), str(out_r1), str(snap_dir)),
        nprocs=2,
        join=True,
    )
    cap_r0 = torch.load(snap_dir / "train_ddp_r0.pt", weights_only=False)
    cap_r1 = torch.load(snap_dir / "train_ddp_r1.pt", weights_only=False)

    # External dist_ctx ownership preserved on both ranks.
    assert cap_r0["pg_still_alive"] is True and cap_r1["pg_still_alive"] is True

    # DDP forward invoked on every local microbatch (3 steps * 2 local microbatches = 6).
    assert cap_r0["train_forward_calls"] == 6 and cap_r1["train_forward_calls"] == 6
    assert len(cap_single["step_params"]) == 3
    assert len(cap_r0["step_params"]) == 3 and len(cap_r1["step_params"]) == 3
    assert len(cap_r0["step_moe_biases"]) == 3 and len(cap_r1["step_moe_biases"]) == 3

    # Verify per-step disjoint batch sharding, synced wide_loads, rank-to-rank identity, and single-rank parity.
    assert {0, 1}.issubset(cap_r0["step_reduced_loads"]) and {0, 1}.issubset(cap_r1["step_reduced_loads"])
    saw_local_load_diff = False
    for step_idx in range(3):
        x_s, y_s = cap_single["step_inputs"][step_idx]
        x_0, y_0 = cap_r0["step_inputs"][step_idx]
        x_1, y_1 = cap_r1["step_inputs"][step_idx]
        assert x_0.shape == (2, 16) and x_1.shape == (2, 16)
        assert not torch.equal(x_0, x_1), f"Step {step_idx}: ranks consumed identical slices instead of disjoint halves!"
        assert torch.equal(torch.cat([x_0, x_1], dim=0), x_s), f"Step {step_idx}: rank slices do not partition global x"
        assert torch.equal(torch.cat([y_0, y_1], dim=0), y_s), f"Step {step_idx}: rank slices do not partition global y"

        # On active MoE steps (0, 1 < moe_freeze_step=2), wide_loads must be all-reduced before update_moe_biases_.
        if step_idx in cap_r0["step_reduced_loads"]:
            for layer_i in range(2):
                lk = f"wide_loads_l{layer_i}"
                loc0 = cap_r0["step_local_loads"][step_idx][lk]
                loc1 = cap_r1["step_local_loads"][step_idx][lk]
                red0 = cap_r0["step_reduced_loads"][step_idx][lk]
                red1 = cap_r1["step_reduced_loads"][step_idx][lk]
                ref_ld = cap_single["step_reduced_loads"][step_idx][lk]
                if not torch.allclose(loc0, loc1, atol=1e-6):
                    saw_local_load_diff = True
                assert torch.allclose(red0, red1, atol=1e-6), f"Step {step_idx} {lk} not synced across ranks"
                assert torch.allclose(red0, 0.5 * (loc0 + loc1), atol=1e-6), f"Step {step_idx} {lk} != mean of rank loads"
                assert torch.allclose(red0, ref_ld, atol=1e-5), f"Step {step_idx} {lk} != single-rank global load"

        # (a) Both ranks have bit-identical moe_bias buffers and identical weights after EVERY step.
        for layer_i in range(2):
            b0 = cap_r0["step_moe_biases"][step_idx][layer_i]
            b1 = cap_r1["step_moe_biases"][step_idx][layer_i]
            bs = cap_single["step_moe_biases"][step_idx][layer_i]
            assert torch.equal(b0, b1), f"Step {step_idx} layer {layer_i}: moe_bias diverged between ranks!"
            assert torch.allclose(b0, bs, atol=1e-6), f"Step {step_idx} layer {layer_i}: DDP moe_bias != single-rank!"
            if step_idx == 0:
                assert float(b0.abs().max().item()) > 0.0, f"Step 0 layer {layer_i}: moe_bias never moved off zero!"
            elif step_idx in cap_r0["step_reduced_loads"]:
                prev_b0 = cap_r0["step_moe_biases"][step_idx - 1][layer_i]
                assert not torch.equal(b0, prev_b0), (
                    f"Step {step_idx} layer {layer_i}: moe_bias did not change on active MoE step!"
                )
            else:
                prev_b0 = cap_r0["step_moe_biases"][step_idx - 1][layer_i]
                assert torch.equal(b0, prev_b0), (
                    f"Step {step_idx} layer {layer_i}: moe_bias changed after MoE bias freeze!"
                )

        p0 = cap_r0["step_params"][step_idx]
        p1 = cap_r1["step_params"][step_idx]
        ps = cap_single["step_params"][step_idx]
        assert set(p0.keys()) == set(p1.keys()) == set(ps.keys())
        for name in ps:
            assert torch.allclose(p0[name], p1[name], atol=1e-6, rtol=1e-6), f"Step {step_idx} weight {name} diverged across ranks"
            # (b) 2-rank DDP matches single-rank parameter updates within tight float32 tolerance.
            assert torch.allclose(p0[name], ps[name], atol=5e-4, rtol=1e-3), (
                f"Step {step_idx} weight {name} drifted vs single-rank: "
                f"max_abs={float((p0[name] - ps[name]).abs().max().item()):.6g}"
            )

    assert saw_local_load_diff, "Test fixture must exercise distinct per-rank wide_loads so all-reduce is non-trivial"

    # (b) Logged global train_loss and final_val match single-rank closely.
    res_r0 = cap_r0["res"]
    res_r1 = cap_r1["res"]
    assert len(res_r0["history"]) == 3
    for step_idx in range(3):
        assert float(res_r0["history"][step_idx]["train_loss"]) == pytest.approx(
            float(res_single["history"][step_idx]["train_loss"]), abs=1e-3
        )
    assert float(res_r0["final_val"]["mean_5dom"]) == pytest.approx(
        float(res_single["final_val"]["mean_5dom"]), abs=1e-3
    )

    # (c) Only rank 0 writes checkpoints/results, runs evals, and emits logs; rank 1 returns {}.
    assert res_r1 == {}, f"Non-main rank must return {{}}, got keys={list(res_r1)}"
    assert _list_files_recursive(out_r1) == [], f"Rank 1 wrote unexpected files: {_list_files_recursive(out_r1)}"
    assert cap_r0["eval_compute_calls"] > 0 and cap_r1["eval_compute_calls"] == 0
    assert cap_r0["stdout"].strip() != "" and cap_r1["stdout"].strip() == ""

    final_ckpt_r0 = out_r0 / "final_organos_wm_1b_bf16.pt"
    results_json_r0 = out_r0 / "results_organos_wm_1b.json"
    assert final_ckpt_r0.exists() and results_json_r0.exists()
    assert not (out_r0 / "latest_organos_wm_1b.pt").exists()
    saved_json = json.loads(results_json_r0.read_text(encoding="utf-8"))
    assert saved_json["preset"] == "organos_wm_1b" and len(saved_json["history"]) == 3

    # Final checkpoint has clean unwrapped keys (no 'module.' prefix) and matches single-rank weights.
    ddp_cfg, ddp_sd = load_weights_from_final_bf16(final_ckpt_r0, torch.device("cpu"))
    ref_cfg, ref_sd = load_weights_from_final_bf16(out_single / "final_organos_wm_1b_bf16.pt", torch.device("cpu"))
    assert ddp_cfg == ref_cfg
    assert not any(k.startswith("module.") for k in ddp_sd), "DDP 'module.' prefix leaked into saved checkpoint!"
    assert set(ddp_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.allclose(ddp_sd[k].float(), ref_sd[k].float(), atol=2e-3, rtol=2e-3), f"Final bf16 drift on {k}"


def test_staged_pretrain_two_rank_ddp_matches_single_rank_and_writes_only_on_rank0(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criteria 2 & 3: 2-rank CPU `gloo` `run_staged_pretrain` matches single-rank across stage boundary (8->16, 50k->2M RoPE), syncs weights & `moe_bias`, and writes only on rank 0."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _build_tiny_staged_data_dir(tmp_path, seed=53)

    stages = [
        PretrainStage("stage1_8", seq_len=8, tokens=64, batch_size=4, micro_batch_size=1, rope_base=50000.0, long_frac=0.0),
        PretrainStage("stage2_16", seq_len=16, tokens=32, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),
    ]

    # 1. Single-rank baseline (`world_size=1`, `dist_ctx=None`).
    out_single = tmp_path / "out_single"
    cap_single: dict[str, Any] = {}
    restore_single = _install_step_observers(cap_single)
    try:
        res_single = run_staged_pretrain(
            preset="organos_wm_1b",
            data_dir=data_dir,
            out_dir=out_single,
            stages=stages,
            peak_lr=0.002,
            warmup_steps=1,
            seed=19,
            log_every=1,
            ckpt_every=1,
            compile_trunk=False,
            resume=False,
            cfg_overrides=TINY_FF_OVERRIDES,
            run_final_eval=True,
        )
    finally:
        restore_single()
    assert not dist.is_initialized(), "Single-process run_staged_pretrain must not initialize torch.distributed"

    # 2. 2-rank CPU `gloo` DDP run with separate per-rank out_dirs (ckpt_every=1 proves rank 1 skips rolling ckpts too!).
    out_r0 = tmp_path / "out_ddp_r0"
    out_r1 = tmp_path / "out_ddp_r1"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_staged_pretrain_ddp,
        args=(port, str(data_dir), str(out_r0), str(out_r1), str(snap_dir)),
        nprocs=2,
        join=True,
    )
    cap_r0 = torch.load(snap_dir / "staged_ddp_r0.pt", weights_only=False)
    cap_r1 = torch.load(snap_dir / "staged_ddp_r1.pt", weights_only=False)

    assert cap_r0["pg_still_alive"] is True and cap_r1["pg_still_alive"] is True
    # Stage 1: 2 steps * 2 local microbatches + Stage 2: 1 step * 1 local microbatch = 5 forwards per rank.
    assert cap_r0["train_forward_calls"] == 5 and cap_r1["train_forward_calls"] == 5
    assert cap_r0["step_cfgs"] == [(8, 50000.0), (8, 50000.0), (16, 2_000_000.0)]
    assert cap_r1["step_cfgs"] == [(8, 50000.0), (8, 50000.0), (16, 2_000_000.0)]

    assert {0, 1}.issubset(cap_r0["step_reduced_loads"]) and {0, 1}.issubset(cap_r1["step_reduced_loads"])
    saw_local_load_diff = False
    for step_idx in range(3):
        x_s, y_s = cap_single["step_inputs"][step_idx]
        x_0, y_0 = cap_r0["step_inputs"][step_idx]
        x_1, y_1 = cap_r1["step_inputs"][step_idx]
        want_local_bs = 2 if step_idx < 2 else 1
        want_seq = 8 if step_idx < 2 else 16
        assert x_0.shape == (want_local_bs, want_seq) and x_1.shape == (want_local_bs, want_seq)
        assert not torch.equal(x_0, x_1), f"Step {step_idx}: ranks consumed identical slices!"
        assert torch.equal(torch.cat([x_0, x_1], dim=0), x_s)
        assert torch.equal(torch.cat([y_0, y_1], dim=0), y_s)

        if step_idx in cap_r0["step_reduced_loads"]:
            for layer_i in range(2):
                lk = f"wide_loads_l{layer_i}"
                loc0 = cap_r0["step_local_loads"][step_idx][lk]
                loc1 = cap_r1["step_local_loads"][step_idx][lk]
                red0 = cap_r0["step_reduced_loads"][step_idx][lk]
                red1 = cap_r1["step_reduced_loads"][step_idx][lk]
                ref_ld = cap_single["step_reduced_loads"][step_idx][lk]
                if not torch.allclose(loc0, loc1, atol=1e-6):
                    saw_local_load_diff = True
                assert torch.allclose(red0, red1, atol=1e-6)
                assert torch.allclose(red0, 0.5 * (loc0 + loc1), atol=1e-6)
                assert torch.allclose(red0, ref_ld, atol=1e-5)

        for layer_i in range(2):
            b0 = cap_r0["step_moe_biases"][step_idx][layer_i]
            b1 = cap_r1["step_moe_biases"][step_idx][layer_i]
            bs = cap_single["step_moe_biases"][step_idx][layer_i]
            assert torch.equal(b0, b1), f"Step {step_idx} layer {layer_i}: moe_bias diverged across ranks!"
            assert torch.allclose(b0, bs, atol=1e-6), f"Step {step_idx} layer {layer_i}: DDP moe_bias != single-rank!"
            if step_idx == 0:
                assert float(b0.abs().max().item()) > 0.0, f"Step 0 layer {layer_i}: moe_bias never moved off zero!"
            elif step_idx in cap_r0["step_reduced_loads"]:
                prev_b0 = cap_r0["step_moe_biases"][step_idx - 1][layer_i]
                assert not torch.equal(b0, prev_b0), (
                    f"Step {step_idx} layer {layer_i}: moe_bias did not change on active MoE step!"
                )
            else:
                prev_b0 = cap_r0["step_moe_biases"][step_idx - 1][layer_i]
                assert torch.equal(b0, prev_b0), (
                    f"Step {step_idx} layer {layer_i}: moe_bias changed after MoE bias freeze!"
                )

        p0 = cap_r0["step_params"][step_idx]
        p1 = cap_r1["step_params"][step_idx]
        ps = cap_single["step_params"][step_idx]
        for name in ps:
            assert torch.allclose(p0[name], p1[name], atol=1e-6, rtol=1e-6), f"Step {step_idx} {name} diverged across ranks"
            assert torch.allclose(p0[name], ps[name], atol=5e-4, rtol=1e-3), (
                f"Step {step_idx} {name} drifted vs single-rank: "
                f"max_abs={float((p0[name] - ps[name]).abs().max().item()):.6g}"
            )

    assert saw_local_load_diff, "Test fixture must produce distinct per-rank wide_loads so all-reduce is non-trivial"

    res_r0 = cap_r0["res"]
    res_r1 = cap_r1["res"]
    assert len(res_r0["history"]) == 3
    for step_idx in range(3):
        assert float(res_r0["history"][step_idx]["train_loss"]) == pytest.approx(
            float(res_single["history"][step_idx]["train_loss"]), abs=1e-3
        )
    assert float(res_r0["final_val"]["mean_5dom"]) == pytest.approx(
        float(res_single["final_val"]["mean_5dom"]), abs=1e-3
    )

    # Only rank 0 writes files, runs final evals, and logs; rank 1 returns {}.
    assert res_r1 == {}, f"Non-main rank must return {{}}, got keys={list(res_r1)}"
    assert _list_files_recursive(out_r1) == [], f"Rank 1 wrote unexpected files: {_list_files_recursive(out_r1)}"
    assert cap_r0["eval_compute_calls"] > 0 and cap_r1["eval_compute_calls"] == 0
    assert cap_r0["stdout"].strip() != "" and cap_r1["stdout"].strip() == ""

    final_ckpt_r0 = out_r0 / "final_staged_organos_wm_1b_bf16.pt"
    results_json_r0 = out_r0 / "results_staged_organos_wm_1b.json"
    assert final_ckpt_r0.exists() and results_json_r0.exists()
    assert not (out_r0 / "latest_staged_organos_wm_1b.pt").exists()
    saved_json = json.loads(results_json_r0.read_text(encoding="utf-8"))
    assert saved_json["total_steps"] == 3 and saved_json["cfg"]["seq_len"] == 16
    assert saved_json["cfg"]["rope_base"] == pytest.approx(2_000_000.0)

    ddp_cfg, ddp_sd = load_weights_from_final_bf16(final_ckpt_r0, torch.device("cpu"))
    ref_cfg, ref_sd = load_weights_from_final_bf16(out_single / "final_staged_organos_wm_1b_bf16.pt", torch.device("cpu"))
    assert ddp_cfg == ref_cfg
    assert not any(k.startswith("module.") for k in ddp_sd), "DDP 'module.' prefix leaked into saved staged checkpoint!"
    assert set(ddp_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.allclose(ddp_sd[k].float(), ref_sd[k].float(), atol=2e-3, rtol=2e-3), f"Final staged bf16 drift on {k}"


# --------------------------------------------------------------------------- Criterion 4: Fail-fast ValueError guards


def test_train_run_preset_fails_fast_with_value_error_on_indivisible_batch_size(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 4: `train.run_preset` raises `ValueError` (not `AssertionError`) when `batch_size % (world_size * micro_batch_size) != 0`."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _build_tiny_train_data_dir(tmp_path, seed=61)

    # Single-rank indivisible batch_size=3, micro_batch_size=2 -> ValueError (NOT AssertionError).
    out_single = tmp_path / "out_single_bad"
    tcfg_bad = WMTorchTrainConfig(
        seed=0,
        batch_size=3,
        micro_batch_size=2,
        total_steps=1,
        midpoint_eval_step=0,
        log_every=1,
        ckpt_every=0,
        eval_batches_per_domain=1,
        eval_batch_size=2,
    )
    with pytest.raises(ValueError, match=BATCH_DIV_ERR_RE):
        train_mod.run_preset(
            "organos_wm_1b",
            data_dir,
            out_single,
            tcfg_bad,
            cfg_overrides=TINY_FF_OVERRIDES,
            resume=False,
        )
    assert _list_files_recursive(out_single) == []

    # 2-rank DDP indivisible batch_size=(2, 2) and (6, 2) -> both ranks raise ValueError cleanly.
    out_ddp = tmp_path / "out_ddp_bad"
    res_dir = tmp_path / "res_train_bad"
    res_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_train_run_preset_bad_batch,
        args=(port, str(data_dir), str(out_ddp), str(res_dir)),
        nprocs=2,
        join=True,
    )
    assert (res_dir / "ok_r0.txt").read_text(encoding="utf-8") == "ok"
    assert (res_dir / "ok_r1.txt").read_text(encoding="utf-8") == "ok"
    assert _list_files_recursive(out_ddp) == []


def test_staged_pretrain_fails_fast_with_value_error_on_indivisible_stage_batch_size(tmp_path: Path) -> None:
    """Criterion 4: `run_staged_pretrain` validates ALL stages up front and raises `ValueError` before running Stage 1."""
    data_dir = _build_tiny_staged_data_dir(tmp_path, seed=67)
    out_ddp = tmp_path / "out_staged_bad"
    res_dir = tmp_path / "res_staged_bad"
    res_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_staged_pretrain_bad_stage_batch,
        args=(port, str(data_dir), str(out_ddp), str(res_dir)),
        nprocs=2,
        join=True,
    )
    assert (res_dir / "ok_r0.txt").read_text(encoding="utf-8") == "ok"
    assert (res_dir / "ok_r1.txt").read_text(encoding="utf-8") == "ok"
    assert _list_files_recursive(out_ddp) == []


def test_train_main_fails_fast_with_value_error_and_destroys_dist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 4: `train.main()` fails fast with `ValueError` before model allocation (1-rank & 2-rank) and cleans up pg."""
    _clear_torchrun_env(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _build_tiny_train_data_dir(tmp_path, seed=71)

    # Single-rank CLI fail-fast before model allocation.
    def _no_model_alloc(self: OrganosWMModel, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("Fail-fast violated: OrganosWMModel instantiated before batch_size validation!")

    monkeypatch.setattr(OrganosWMModel, "__init__", _no_model_alloc)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--data-dir", str(data_dir),
            "--out-dir", str(tmp_path / "out_cli_1r"),
            "--presets", "ff_250m_16exp",
            "--total-steps", "1",
            "--batch-size", "3",
            "--micro-batch-size", "2",
        ],
    )
    with pytest.raises(ValueError, match=BATCH_DIV_ERR_RE):
        train_mod.main()

    # 2-rank DDP CLI fail-fast + clean destroy_dist in finally.
    res_dir = tmp_path / "res_train_main"
    res_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_train_main_bad_batch,
        args=(port, str(data_dir), str(tmp_path / "out_cli_2r"), str(res_dir)),
        nprocs=2,
        join=True,
    )
    assert (res_dir / "ok_r0.txt").read_text(encoding="utf-8") == "ok"
    assert (res_dir / "ok_r1.txt").read_text(encoding="utf-8") == "ok"


def test_staged_main_fails_fast_with_value_error_and_destroys_dist(tmp_path: Path) -> None:
    """Criterion 4: `staged_train.main()` fails fast with `ValueError` before model allocation under 2-rank DDP and cleans up pg."""
    data_dir = _build_tiny_staged_data_dir(tmp_path, seed=73)
    res_dir = tmp_path / "res_staged_main"
    res_dir.mkdir()
    port = _find_free_port()
    mp.spawn(
        _worker_staged_main_bad_batch,
        args=(port, str(data_dir), str(tmp_path / "out_staged_cli_2r"), str(res_dir)),
        nprocs=2,
        join=True,
    )
    assert (res_dir / "ok_r0.txt").read_text(encoding="utf-8") == "ok"
    assert (res_dir / "ok_r1.txt").read_text(encoding="utf-8") == "ok"
