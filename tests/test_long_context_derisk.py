"""Unit tests for Organos-WM long-context (2K -> 8K -> 16K) de-risk trainer & eval suite."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from organos_wm_torch.config import WMTorchConfig
from organos_wm_torch.long_context import (
    ContextStage,
    LongDocPool,
    eval_cyclic_parity_at_lengths,
    eval_limbic_criticality_at_lengths,
    eval_per_position_long_gain,
    load_weights_from_final_bf16,
    run_derisk_arm,
)
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import lr_schedule_wsd


def _tiny_cfg(**overrides) -> WMTorchConfig:
    base = dict(
        vocab_size=256,
        eot_id=0,
        seq_len=32,
        d_model=64,
        n_head=4,
        n_kv_head=2,
        head_dim=16,
        n_local_prelude=1,
        local_window=16,
        n_global_mid=1,
        n_loop_layers=1,
        n_loop_passes=2,
        trunk_ffn_dim=128,
        rope_base=50000.0,
        use_bigram_hash=True,
        bigram_buckets=256,
        bigram_dim=32,
        use_limbic=True,
        limbic_tap="post_loop",
        limbic_mode="gated_lif",
        limbic_n_fast=32,
        limbic_n_slow=64,
        limbic_lat_rank=16,
        limbic_theme_dim=32,
        limbic_query_rank=16,
        kv_mode="cyclic_wm",
        wm_num_channels=4,
        wm_cyclic_groups=4,
        n_wide_cortex=2,
        wide_mode="moe",
        wide_n_experts=8,
        wide_top_k=2,
        wide_expert_dim=32,
        wide_shared_dim=64,
        compute_dtype="float32",
        ce_chunk_tokens=64,
        grad_checkpoint=False,
    )
    base.update(overrides)
    return WMTorchConfig(**base)


def test_lr_schedule_wsd_shape() -> None:
    # Warmup (0..9), stable (10..59), linear decay (60..99)
    assert abs(lr_schedule_wsd(0, 100, 10, 40, 1.0) - 0.1) < 1e-6
    assert abs(lr_schedule_wsd(9, 100, 10, 40, 1.0) - 1.0) < 1e-6
    assert abs(lr_schedule_wsd(30, 100, 10, 40, 1.0) - 1.0) < 1e-6
    assert abs(lr_schedule_wsd(60, 100, 10, 40, 1.0) - 1.0) < 1e-6
    assert abs(lr_schedule_wsd(80, 100, 10, 40, 1.0) - 0.5) < 1e-6
    assert abs(lr_schedule_wsd(100, 100, 10, 40, 1.0) - 0.0) < 1e-6


def test_long_doc_pool_60_40_sampling() -> None:
    rng = np.random.default_rng(0)
    # Build stream with 3 long docs (len 200 each) and 20 short docs (len 20 each)
    parts = []
    for _ in range(3):
        parts.append(rng.integers(1, 200, size=200, dtype=np.uint16))
        parts.append(np.array([0], dtype=np.uint16))
    for _ in range(20):
        parts.append(rng.integers(1, 200, size=20, dtype=np.uint16))
        parts.append(np.array([0], dtype=np.uint16))
    stream = np.concatenate(parts)

    pool = LongDocPool(stream, eot_id=0)
    ls, le = pool.docs_at_least(65)
    assert len(ls) == 3

    # With long_frac=1.0, no EOT token (0) should appear inside any sampled 64-token window
    x, y = pool.sample_mixed_batch(step=0, batch_size=8, seq_len=64, seed=7, long_frac=1.0)
    assert x.shape == (8, 64) and y.shape == (8, 64)
    assert np.all(x != 0) and np.all(y != 0)
    assert np.array_equal(x[:, 1:], y[:, :-1])


def test_long_context_evals_and_two_stage_continuation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg)

    # Save a final_*_bf16.pt checkpoint matching train.py format
    init_ckpt = tmp_path / "final_tiny_bf16.pt"
    torch.save(
        {
            "preset": "tiny",
            "cfg": cfg.to_dict(),
            "model_bf16": {k: (v.bfloat16().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()},
        },
        init_ckpt,
    )

    loaded_cfg, loaded_sd = load_weights_from_final_bf16(init_ckpt, torch.device("cpu"))
    assert loaded_cfg.rope_base == 50000.0
    assert set(loaded_sd.keys()) == set(model.state_dict().keys())

    # Build synthetic shard + val bins with docs >= 130 tokens
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(1)
    docs = []
    for _ in range(12):
        docs.append(rng.integers(1, 250, size=140, dtype=np.uint16))
        docs.append(np.array([0], dtype=np.uint16))
    blob = np.concatenate(docs)
    blob.tofile(data_dir / "shard_0000.bin")
    for dom in ("fineweb", "philosophy", "code", "math", "books"):
        blob.tofile(data_dir / f"val_{dom}.bin")

    # Unit test the eval helpers directly at tiny lengths
    gain = eval_per_position_long_gain(model, data_dir, torch.device("cpu"), full_len=64, short_len=16, max_docs_per_dom=2)
    assert gain["n_docs"] == 4
    assert len(gain["full_4k_buckets"]) == 4

    par = eval_cyclic_parity_at_lengths(model, data_dir, torch.device("cpu"), lengths=(16, 32))
    assert "T_16" in par and "T_32" in par

    crit = eval_limbic_criticality_at_lengths(model, data_dir, torch.device("cpu"), lengths=(16, 32), n_docs=2)
    assert "T_16" in crit and "T_32" in crit and "lif_kappa" in crit["params"]

    # Test two-stage bench_only with rope_base override
    stages = [
        ContextStage("stage1", seq_len=32, tokens=128, batch_size=2, micro_batch_size=1),
        ContextStage("stage2", seq_len=64, tokens=256, batch_size=2, micro_batch_size=1),
    ]
    out_dir = tmp_path / "out"
    bres = run_derisk_arm(
        init_ckpt=init_ckpt,
        data_dir=data_dir,
        out_dir=out_dir,
        arm_name="tiny_rope2m",
        rope_base=2_000_000.0,
        stages=stages,
        bench_only=True,
    )
    assert "stage1" in bres["stages"] and "stage2" in bres["stages"]
    assert bres["rope_base"] == 2_000_000.0
