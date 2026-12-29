"""Acceptance tests for the `ff_250m_16exp` preset (story `ff-250m-16exp` in STORIES.md)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from organos_wm_torch import train as train_mod
from organos_wm_torch.config import PRESETS, WMTorchConfig, get_preset_config
from organos_wm_torch.model import OrganosWMModel

PRESET = "ff_250m_16exp"

# Criterion 1 of the story, field for field.
SPEC_FIELDS = [
    ("kv_mode", "ff_wm"),
    ("wm_num_channels", 7),
    ("use_limbic", True),
    ("limbic_tap", "post_loop"),
    ("limbic_mode", "gated_lif"),
    ("wide_mode", "moe"),
    ("wide_n_experts", 16),
    ("wide_top_k", 2),
    ("wide_expert_dim", 1280),
    ("wide_shared_dim", 1536),
    ("wide_use_wm_kv", True),
    ("kv_evict_train_frac", 0.12),
    ("kv_evict_anneal_start", 0.75),
]

# Only widths, vocabulary and context shrink for CPU. Depth, WhiteMatter channel count, Limbic flags, Wide MoE
# expert count / top-k, KV-eviction fractions and grad checkpointing are left as the preset sets them.
TINY_SCALE = dict(
    vocab_size=64,
    eot_id=0,
    seq_len=16,
    d_model=32,
    n_head=4,
    n_kv_head=2,
    head_dim=8,
    local_window=4,
    trunk_ffn_dim=64,
    bigram_buckets=32,
    bigram_dim=16,
    limbic_n_fast=16,
    limbic_n_slow=32,
    limbic_lat_rank=8,
    limbic_theme_dim=16,
    limbic_query_rank=8,
    wide_expert_dim=16,
    wide_shared_dim=32,
    moe_chunk_tokens=16,
    ce_chunk_tokens=16,
    compute_dtype="float32",
)

# `param_counts()` groups that hold kv_mode-specific weights, plus the two aggregates that include them.
KV_MODE_SPECIFIC_COUNTS = {"wm_pool", "dummy_emb", "total", "non_embed"}


def _preset_cfg(**overrides) -> WMTorchConfig:
    assert PRESET in PRESETS, f"PRESETS has no {PRESET!r} entry"
    return get_preset_config(PRESET, **overrides)


def _tiny_cfg() -> WMTorchConfig:
    return _preset_cfg(**TINY_SCALE)


def _tokens(cfg: WMTorchConfig, batch: int) -> torch.Tensor:
    x = torch.randint(1, cfg.vocab_size, (batch, cfg.seq_len))
    x[0, 7] = cfg.eot_id
    return x


def _differing_fields(got: WMTorchConfig, want: WMTorchConfig) -> dict[str, tuple[object, object]]:
    got_d, want_d = got.to_dict(), want.to_dict()
    return {k: (got_d[k], want_d[k]) for k in want_d if got_d[k] != want_d[k]}


@pytest.mark.parametrize("field, expected", SPEC_FIELDS)
def test_preset_resolves_spec_field(field: str, expected: object):
    actual = getattr(_preset_cfg(), field)
    assert type(actual) is type(expected) and actual == expected, f"{PRESET}.{field} = {actual!r}, spec says {expected!r}"


def test_preset_mirrors_ff_250m_64exp_except_wide_moe_shape():
    """Story assumption: same as `ff_250m_64exp` apart from the coarse 16x1280 (top-2) Wide Cortex MoE."""
    want = replace(get_preset_config("ff_250m_64exp"), wide_n_experts=16, wide_top_k=2, wide_expert_dim=1280)
    assert _differing_fields(_preset_cfg(), want) == {}


def test_preset_differs_from_apex_250m_16exp_only_in_kv_mode():
    """Criterion 2: identical trunk/limbic/wide geometry to `apex_250m_16exp`; only ff_wm vs cyclic_wm differs."""
    want = replace(get_preset_config("apex_250m_16exp"), kv_mode="ff_wm")
    assert _differing_fields(_preset_cfg(), want) == {}


def test_full_size_param_counts_match_apex_250m_16exp_outside_whitematter_weights():
    """Criterion 2: every parameter group except the kv_mode-specific WhiteMatter weights has the apex count."""
    cfg = _preset_cfg()
    with torch.device("meta"):
        ff_counts = OrganosWMModel(cfg).param_counts()
        apex_counts = OrganosWMModel(get_preset_config("apex_250m_16exp")).param_counts()
    ff_shared = {k: v for k, v in ff_counts.items() if k not in KV_MODE_SPECIFIC_COUNTS}
    apex_shared = {k: v for k, v in apex_counts.items() if k not in KV_MODE_SPECIFIC_COUNTS}
    assert {"prelude", "mid", "loop", "limbic", "wide"} <= set(apex_shared)
    assert ff_shared == apex_shared


def test_tiny_model_backward_gives_finite_gradient_on_every_trainable_parameter():
    torch.manual_seed(11)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg).train()
    # 9 rows * kv_evict_train_frac 0.12 >= 1, so the synthetic KV-eviction cut is active on at least one row.
    x = _tokens(cfg, batch=9)
    y = torch.roll(x, shifts=-1, dims=1)

    loss, _, _ = model.compute_loss_and_diags(x, y, kv_evict_frac_active=cfg.kv_evict_train_frac)
    assert loss.ndim == 0 and bool(torch.isfinite(loss)), f"loss={loss}"
    loss.backward()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert [n for n, p in trainable if p.grad is None] == []
    assert [n for n, p in trainable if not bool(torch.isfinite(p.grad).all())] == []
    assert sum(float(p.grad.abs().sum()) for _, p in trainable) > 0.0


def test_tiny_model_forward_hidden_is_identical_across_repeated_eval_calls():
    torch.manual_seed(12)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg).eval()
    x = _tokens(cfg, batch=2)

    with torch.no_grad():
        h1, u1, _ = model.forward_hidden(x)
        h2, u2, _ = model.forward_hidden(x)
    assert h1.shape == (2, cfg.seq_len, cfg.d_model)
    assert bool(torch.isfinite(h1).all())
    assert torch.equal(h1, h2)
    assert torch.equal(u1, u2)


def test_tiny_model_forward_hidden_has_zero_cyclic_pass_drift():
    """Single-pass feedforward: the training pass count and 6 cyclic passes give bit-identical hidden states."""
    torch.manual_seed(13)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg).eval()
    x = _tokens(cfg, batch=2)

    with torch.no_grad():
        h_train, _, _ = model.forward_hidden(
            x, n_nograd_passes_override=cfg.wm_nograd_passes, n_grad_passes_override=cfg.wm_grad_passes
        )
        h_six, _, _ = model.forward_hidden(x, n_nograd_passes_override=6, n_grad_passes_override=0)
    assert float((h_train - h_six).abs().max().item()) == 0.0


def test_run_ar_parity_check_reports_skipped_for_tiny_model(tmp_path: Path):
    torch.manual_seed(14)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg)
    val_file = tmp_path / "val_fineweb.bin"
    np.random.default_rng(14).integers(1, cfg.vocab_size, size=4 * cfg.seq_len + 1, dtype=np.uint16).tofile(val_file)

    out = train_mod.run_ar_parity_check(model, val_file, torch.device("cpu"), seq_len=cfg.seq_len, batch_size=2)
    assert out == {"skipped": 1.0}


def test_train_cli_runs_bench_for_ff_250m_16exp_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`train.py --presets ff_250m_16exp --bench-only` parses and runs; the real `run_preset` is only shrunk to CPU size."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.random.default_rng(15).integers(1, TINY_SCALE["vocab_size"], size=4096, dtype=np.uint16).tofile(data_dir / "shard_0000.bin")

    real_run_preset = train_mod.run_preset
    results: list[dict] = []

    def _run_preset_at_tiny_scale(preset, *args, **kwargs):
        kwargs["cfg_overrides"] = {**(kwargs.get("cfg_overrides") or {}), **TINY_SCALE}
        results.append(real_run_preset(preset, *args, **kwargs))
        return results[-1]

    monkeypatch.setattr(train_mod, "run_preset", _run_preset_at_tiny_scale)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--data-dir", str(data_dir),
            "--out-dir", str(tmp_path / "out"),
            "--presets", PRESET,
            "--bench-only",
            "--batch-size", "2",
            "--micro-batch-size", "1",
        ],
    )

    try:
        train_mod.main()
    except SystemExit as exc:
        pytest.fail(f"train.py CLI rejected --presets {PRESET} (exit code {exc.code})")

    assert [r["preset"] for r in results] == [PRESET]
    assert results[0]["nan_free"] is True
