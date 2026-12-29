"""Tests for Pure-JAX multi-shard 2K -> 8K -> 16K WSD staged TPU trainer & Colab launcher."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

from organos_wm.config import WMConfig, get_arm_config, validate_resume_cfg
from organos_wm.model import update_moe_biases
from organos_wm.optim import lr_schedule_wsd as jax_lr_schedule_wsd
from organos_wm.staged_train_tpu import (
    MultiShardStream,
    PretrainStage,
    ReservedLongDocPool,
    build_arg_parser,
    compute_kv_evict_frac,
    default_wm50m_stages,
    run_staged_pretrain_tpu,
    sample_evict_row_mask,
)
from organos_wm_torch.optim import lr_schedule_wsd as torch_lr_schedule_wsd


def _write_synthetic_corpus(data_dir: Path, vocab_size: int = 128) -> None:
    """Create 2 uint16 shards with both short docs (<30) and long docs (>=80) + val_fineweb.bin."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def _make_shard(n_short: int, n_long: int) -> np.ndarray:
        parts = []
        for _ in range(n_short):
            doc = rng.integers(1, vocab_size, size=int(rng.integers(12, 28)), dtype=np.uint16)
            parts.append(doc)
            parts.append(np.array([0], dtype=np.uint16))
        for _ in range(n_long):
            doc = rng.integers(1, vocab_size, size=int(rng.integers(80, 110)), dtype=np.uint16)
            parts.append(doc)
            parts.append(np.array([0], dtype=np.uint16))
        return np.concatenate(parts)

    _make_shard(40, 12).tofile(data_dir / "shard_0000.bin")
    _make_shard(40, 12).tofile(data_dir / "shard_0001.bin")
    val_arr = rng.integers(1, vocab_size, size=512, dtype=np.uint16)
    val_arr.tofile(data_dir / "val_fineweb.bin")


def _tiny_50m_overrides() -> dict:
    return {
        "vocab_size": 128,
        "seq_len": 16,
        "d_model": 32,
        "n_head": 2,
        "n_kv_head": 1,
        "head_dim": 16,
        "n_local_prelude": 1,
        "local_window": 8,
        "n_global_mid": 1,
        "n_loop_layers": 1,
        "n_loop_passes": 2,
        "trunk_ffn_dim": 64,
        "wm_num_channels": 3,
        "bigram_buckets": 64,
        "bigram_dim": 16,
        "limbic_n_fast": 16,
        "limbic_n_slow": 32,
        "limbic_lat_rank": 8,
        "limbic_theme_dim": 16,
        "limbic_query_rank": 8,
        "n_wide_cortex": 2,
        "wide_n_experts": 4,
        "wide_top_k": 2,
        "wide_expert_dim": 32,
        "wide_shared_dim": 32,
        "compute_dtype": "float32",
        "ce_chunk_tokens": 32,
    }


def test_staged_train_tpu_has_zero_torch_imports() -> None:
    src = Path("src/organos_wm/staged_train_tpu.py").read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "from torch" not in src


def test_jax_lr_schedule_wsd_matches_torch_exactly() -> None:
    for step in (0, 1, 5, 9, 10, 50, 79, 80, 90, 99, 100):
        j_val = float(jax_lr_schedule_wsd(step, 100, 10, 20, 0.004, min_lr_ratio=0.1))
        t_val = float(torch_lr_schedule_wsd(step, 100, 10, 20, 0.004, min_lr_ratio=0.1))
        assert math.isclose(j_val, t_val, rel_tol=1e-6, abs_tol=1e-7)


def test_default_wm50m_stages_spec() -> None:
    stages = default_wm50m_stages()
    assert [s.name for s in stages] == ["stage1_2k", "stage2_8k", "stage3_16k"]
    assert [s.seq_len for s in stages] == [2048, 8192, 16384]
    assert [s.batch_size for s in stages] == [64, 16, 8]
    assert [s.micro_batch_size for s in stages] == [32, 8, 4]
    assert [s.rope_base for s in stages] == [50_000.0, 2_000_000.0, 2_000_000.0]
    assert [s.long_frac for s in stages] == [0.0, 0.60, 0.60]
    assert [s.tokens for s in stages] == [18_500_000_000, 1_000_000_000, 500_000_000]
    with pytest.raises(ValueError):
        default_wm50m_stages(tokens_per_step=10000)


def test_update_moe_biases_nan_safe_even_when_frozen() -> None:
    import jax.numpy as jnp

    cfg = get_arm_config("organos_wm_50m")
    aux = {f"wide_moe_bias_l{i}": jnp.zeros((cfg.wide_n_experts,), dtype=jnp.float32) for i in range(cfg.n_wide_cortex)}
    bad_loads = {f"wide_loads_l{i}": jnp.full((cfg.wide_n_experts,), jnp.nan, dtype=jnp.float32) for i in range(cfg.n_wide_cortex)}
    # Even with bias_lr_scale=0.0 (frozen in Stages 2-3), 0.0 * NaN must never poison aux_state
    out_frozen = update_moe_biases(aux, bad_loads, cfg, bias_lr_scale=0.0, step_ok=True)
    out_skipped = update_moe_biases(aux, bad_loads, cfg, bias_lr_scale=1.0, step_ok=False)
    for i in range(cfg.n_wide_cortex):
        assert bool(jnp.all(jnp.isfinite(out_frozen[f"wide_moe_bias_l{i}"])))
        assert bool(jnp.all(jnp.isfinite(out_skipped[f"wide_moe_bias_l{i}"])))


def test_sample_evict_row_mask_unbiased_and_zero_at_zero() -> None:
    assert not sample_evict_row_mask(64, 0.0, seed=0, step=0).any()
    counts = [int(sample_evict_row_mask(8, 0.01, seed=0, step=s).sum()) for s in range(500)]
    assert 0 in counts
    assert abs(np.mean(counts) / 8.0 - 0.01) < 0.01


def test_doc_index_cache_reuses_npz(tmp_path: Path) -> None:
    _write_synthetic_corpus(tmp_path / "data")
    cache_dir = tmp_path / "cache"
    stream = MultiShardStream(tmp_path / "data")
    p1 = ReservedLongDocPool(stream, eot_id=0, min_long_len=65, reserve_tokens=500, seed=3, index_cache_dir=cache_dir)
    cache_files = list(cache_dir.glob("doc_index_eot0_*.npz"))
    assert len(cache_files) == 1
    p2 = ReservedLongDocPool(stream, eot_id=0, min_long_len=65, reserve_tokens=500, seed=3, index_cache_dir=cache_dir)
    assert np.array_equal(p1.long_starts, p2.long_starts)
    assert np.array_equal(p1.short_starts, p2.short_starts)


def test_multishard_stream_and_reserved_pool_disjointness(tmp_path: Path) -> None:
    _write_synthetic_corpus(tmp_path)
    stream = MultiShardStream(tmp_path)
    assert stream.num_shards == 2
    assert len(stream) == sum(stream.shard_lengths)

    # Cross-boundary slice read
    b0 = stream.shard_lengths[0]
    sl = stream.read_slice(b0 - 4, 8)
    assert sl.shape == (8,)
    assert np.array_equal(sl[:4], stream.shard_array(0)[-4:].astype(np.int32))
    assert np.array_equal(sl[4:], stream.shard_array(1)[:4].astype(np.int32))

    pool = ReservedLongDocPool(stream, eot_id=0, min_long_len=65, reserve_tokens=500, seed=7)
    assert len(pool.long_starts) > 0
    assert len(pool.short_starts) > 0
    long_set = set(zip(pool.long_starts.tolist(), pool.long_ends.tolist()))
    short_set = set(zip(pool.short_starts.tolist(), pool.short_ends.tolist()))
    assert long_set.isdisjoint(short_set)

    x1, y1 = pool.sample_stage_batch(step=0, batch_size=4, seq_len=16, seed=7, long_frac=0.0)
    x2, y2 = pool.sample_stage_batch(step=0, batch_size=4, seq_len=16, seed=7, long_frac=0.0)
    assert x1.shape == (4, 16) and y1.shape == (4, 16)
    assert np.array_equal(x1, x2) and np.array_equal(y1, y2)


def test_validate_resume_cfg_guards_semantic_fields() -> None:
    cfg_smooth = get_arm_config("organos_wm_50m")
    cfg_clamp = WMConfig(**{**cfg_smooth.to_dict(), "limbic_kappa_bound": "clamp"})
    validate_resume_cfg(cfg_smooth.to_dict(), cfg_smooth)
    with pytest.raises(ValueError, match="limbic_kappa_bound"):
        validate_resume_cfg(cfg_clamp.to_dict(), cfg_smooth)


def test_jax_staged_pretrain_3stage_interrupt_resume_and_microbatch_change(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    _write_synthetic_corpus(data_dir)

    stages = [
        PretrainStage("stage1_16", seq_len=16, tokens=2 * 4 * 16, batch_size=4, micro_batch_size=4, rope_base=50_000.0, long_frac=0.0),
        PretrainStage("stage2_32", seq_len=32, tokens=2 * 2 * 32, batch_size=2, micro_batch_size=2, rope_base=2_000_000.0, long_frac=0.6),
        PretrainStage("stage3_64", seq_len=64, tokens=1 * 2 * 64, batch_size=2, micro_batch_size=2, rope_base=2_000_000.0, long_frac=0.6),
    ]
    overrides = _tiny_50m_overrides()

    # Part 1: Run 3 of 5 steps (interrupt mid-Stage-2)
    res_part1 = run_staged_pretrain_tpu(
        arm="organos_wm_50m",
        data_dir=data_dir,
        out_dir=out_dir,
        stages=stages,
        peak_lr=0.002,
        warmup_steps=1,
        seed=0,
        log_every=1,
        ckpt_every=2,
        eval_batches_per_domain=1,
        cfg_overrides=overrides,
        stop_after_step=3,
    )
    assert res_part1["stopped_early"] is True
    assert res_part1["step"] == 3
    ckpt = out_dir / "latest_staged_organos_wm_50m.pkl"
    assert ckpt.exists()

    # Semantic mismatch must be rejected on resume
    with pytest.raises(ValueError, match="limbic_kappa_bound"):
        run_staged_pretrain_tpu(
            arm="organos_wm_50m",
            data_dir=data_dir,
            out_dir=out_dir,
            stages=stages,
            peak_lr=0.002,
            warmup_steps=1,
            seed=0,
            cfg_overrides={**overrides, "limbic_kappa_bound": "clamp"},
        )

    # Changing micro_batch_size (accum 1 -> 2) on Stage 2/3 must resume cleanly!
    stages_resumed = [
        stages[0],
        PretrainStage("stage2_32", seq_len=32, tokens=2 * 2 * 32, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.6),
        PretrainStage("stage3_64", seq_len=64, tokens=1 * 2 * 64, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.6),
    ]
    res_final = run_staged_pretrain_tpu(
        arm="organos_wm_50m",
        data_dir=data_dir,
        out_dir=out_dir,
        stages=stages_resumed,
        peak_lr=0.002,
        warmup_steps=1,
        seed=0,
        log_every=1,
        ckpt_every=10,
        eval_batches_per_domain=1,
        cfg_overrides=overrides,
    )
    assert res_final["total_steps"] == 5
    assert res_final["skips"] == 0
    assert len(res_final["history"]) == 5
    assert [h["rope_base"] for h in res_final["history"]] == [50_000.0, 50_000.0, 2_000_000.0, 2_000_000.0, 2_000_000.0]
    assert all(math.isfinite(h["train_loss"]) for h in res_final["history"])
    assert all("lif_kappa" in h and "moe_min_load_rel" in h for h in res_final["history"])
    assert res_final["final_val"] is not None and math.isfinite(res_final["final_val"]["mean_5dom"])
    assert not ckpt.exists()

    final_ckpt = out_dir / "final_staged_organos_wm_50m_bf16.pkl"
    res_json = out_dir / "results_staged_organos_wm_50m.json"
    assert final_ckpt.exists() and res_json.exists()
    loaded_json = json.loads(res_json.read_text(encoding="utf-8"))
    assert loaded_json["total_steps"] == 5
    with open(final_ckpt, "rb") as f:
        final_ck = pickle.load(f)
    assert final_ck["step"] == 5
    assert final_ck["cfg"]["rope_base"] == 2_000_000.0
    assert final_ck["params_dtype"] == "bf16_u16"
    assert final_ck["params"]["embed"].dtype == np.uint16


def test_cli_and_colab_launcher_parsers() -> None:
    args = build_arg_parser().parse_args(["--arm", "organos_wm_50m", "--data-dir", "/tmp/d", "--out-dir", "/tmp/o"])
    assert args.arm == "organos_wm_50m"
    assert args.tokens_per_step == 131_072

    spec = importlib.util.spec_from_file_location("run_wm50m_colab", Path("scripts/run_wm50m_colab.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cargs_smoke = mod.build_arg_parser().parse_args(["--smoke", "--arm", "organos_wm_50m"])
    cargs_prod = mod.build_arg_parser().parse_args(["--arm", "organos_wm_50m"])
    assert cargs_smoke.smoke is True
    assert mod.resolve_out_dir(cargs_smoke) != mod.resolve_out_dir(cargs_prod)


def test_rolling_checkpoint_prev_backup_fallback_and_drive_mount_guard(tmp_path: Path) -> None:
    from organos_wm.staged_train_tpu import _load_rolling_pickle, _save_atomic_pickle

    latest = tmp_path / "latest_staged_test.pkl"
    prev = tmp_path / "latest_staged_test.prev.pkl"
    _save_atomic_pickle({"step": 1}, latest, backup_path=prev)
    _save_atomic_pickle({"step": 2}, latest, backup_path=prev)
    assert latest.exists() and prev.exists()
    # Corrupt latest -> must fall back cleanly to prev (step 1)
    latest.write_bytes(b"corrupted-drive-sync")
    loaded = _load_rolling_pickle(latest, prev)
    assert loaded is not None
    ck, src = loaded
    assert ck["step"] == 1 and src == prev

    # Unmounted /content/drive/... out_dir must fail fast on local machine
    stages = default_wm50m_stages(stage1_tokens=131_072, stage2_tokens=131_072, stage3_tokens=131_072)
    with pytest.raises(RuntimeError, match="Google Drive is not mounted"):
        run_staged_pretrain_tpu(
            arm="organos_wm_50m",
            data_dir=tmp_path,
            out_dir=Path("/content/drive/MyDrive/organos/unmounted_test"),
            stages=stages,
        )
