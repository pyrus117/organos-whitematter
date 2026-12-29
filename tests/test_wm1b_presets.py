"""Acceptance tests for the Option A 1B preset (`organos_wm_1b`) and matched 100%-KV control (`control_wm_1b`).

Story `wm1b-presets` in STORIES.md:
- Criterion 1: `organos_wm_1b` preset fields, meta-device parameter count (~988.7M in 980M..1000M),
  `n_total_effective == 16`, and `kv_bytes_per_token(2) == 7168` (7.0 KiB/tok, 56.25% KV cut vs standard).
- Criterion 2: `control_wm_1b` preset fields matching trunk & Wide Cortex MoE dimensions with standard KV,
  no Limbic, no WM KV for Wide Cortex, zero synthetic KV eviction, and `kv_bytes_per_token(2) == 16384`
  (16.0 KiB/tok, exact 16/7 KV ratio vs `organos_wm_1b`).
- Criterion 3: tiny scaled-down CPU model preserving `organos_wm_1b`'s exact structural flags runs
  `compute_loss_and_diags` forward + backward with finite gradients on every trainable parameter and
  preserves strict EOT document isolation.
- Criterion 4: `train.py` CLI accepts `--presets organos_wm_1b control_wm_1b` without error.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from organos_wm_torch import train as train_mod
from organos_wm_torch.config import PRESETS, WMTorchConfig, get_preset_config
from organos_wm_torch.limbic import limbic_state_dim
from organos_wm_torch.model import OrganosWMModel

ORGANOS_PRESET = "organos_wm_1b"
CONTROL_PRESET = "control_wm_1b"

# Criterion 1 of the story, field for field.
ORGANOS_WM_1B_SPEC_FIELDS: list[tuple[str, object]] = [
    ("d_model", 1536),
    ("n_head", 24),
    ("n_kv_head", 4),
    ("head_dim", 64),
    ("n_local_prelude", 2),
    ("local_window", 256),
    ("n_global_mid", 4),
    ("n_loop_layers", 2),
    ("n_loop_passes", 4),
    ("trunk_ffn_dim", 4608),
    ("kv_mode", "ff_wm"),
    ("wm_num_channels", 7),
    ("use_limbic", True),
    ("limbic_tap", "post_loop"),
    ("limbic_mode", "gated_lif"),
    ("limbic_n_fast", 512),
    ("limbic_n_slow", 1024),
    ("limbic_lat_rank", 128),
    ("limbic_theme_dim", 512),
    ("limbic_query_rank", 128),
    ("n_wide_cortex", 2),
    ("wide_mode", "moe"),
    ("wide_n_experts", 24),
    ("wide_top_k", 2),
    ("wide_expert_dim", 2816),
    ("wide_shared_dim", 3072),
    ("wide_use_wm_kv", True),
    ("rope_base", 50000.0),
    ("kv_evict_train_frac", 0.12),
    ("kv_evict_anneal_start", 0.75),
]

# Criterion 2 shared trunk & Wide Cortex MoE dimensions.
CONTROL_SHARED_SPEC_FIELDS: list[tuple[str, object]] = [
    ("d_model", 1536),
    ("n_head", 24),
    ("n_kv_head", 4),
    ("head_dim", 64),
    ("n_local_prelude", 2),
    ("n_global_mid", 4),
    ("n_loop_layers", 2),
    ("n_loop_passes", 4),
    ("trunk_ffn_dim", 4608),
    ("n_wide_cortex", 2),
    ("wide_mode", "moe"),
    ("wide_n_experts", 24),
    ("wide_top_k", 2),
    ("wide_expert_dim", 2816),
    ("wide_shared_dim", 3072),
    ("rope_base", 50000.0),
]

# Criterion 2 control-specific overrides relative to `organos_wm_1b`.
CONTROL_DIFF_SPEC_FIELDS: list[tuple[str, object]] = [
    ("kv_mode", "standard"),
    ("use_limbic", False),
    ("wide_use_wm_kv", False),
    ("kv_evict_train_frac", 0.0),
]

CONTROL_WM_1B_SPEC_FIELDS: list[tuple[str, object]] = [
    *CONTROL_SHARED_SPEC_FIELDS,
    *CONTROL_DIFF_SPEC_FIELDS,
]

# Only widths, vocabulary and context shrink for CPU (`d_model <= 64`, `seq_len <= 64`, `vocab_size <= 256`).
# Depth, WhiteMatter channel count, Limbic flags, Wide MoE expert count (24) / top-k (2),
# KV-eviction fractions and grad checkpointing stay as the preset sets them.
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


def _preset_cfg(name: str, **overrides) -> WMTorchConfig:
    assert name in PRESETS, f"PRESETS has no {name!r} entry"
    return get_preset_config(name, **overrides)


def _tiny_cfg(name: str, **extra) -> WMTorchConfig:
    return _preset_cfg(name, **{**TINY_SCALE, **extra})


def _tokens(cfg: WMTorchConfig, batch: int) -> torch.Tensor:
    x = torch.randint(1, cfg.vocab_size, (batch, cfg.seq_len))
    x[0, 7] = cfg.eot_id
    return x


def _wake_zero_init_pathways(model: OrganosWMModel, *, wake_wm_routers: bool = False) -> None:
    """Move zero-initialised gates/routers off zero so every pathway carries live signal and gradients."""
    with torch.no_grad():
        if model.cfg.use_bigram_hash:
            model.bigram_gate.fill_(0.35)
        if model.cfg.use_limbic:
            for blk in model.wide:
                blk.theme_gate.fill_(0.35)
                if model.cfg.wide_mode == "moe":
                    blk.moe_limbic_gate_w.normal_(0, 0.05)
        if wake_wm_routers and model.wm_pool is not None:
            model.wm_pool.router_k_w.normal_(0, 0.05)
            model.wm_pool.router_v_w.normal_(0, 0.05)


# --------------------------------------------------------------------------- criterion 1: organos_wm_1b


@pytest.mark.parametrize("field, expected", ORGANOS_WM_1B_SPEC_FIELDS)
def test_organos_wm_1b_resolves_spec_field(field: str, expected: object):
    actual = getattr(_preset_cfg(ORGANOS_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"{ORGANOS_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


def test_organos_wm_1b_meta_param_count_and_effective_depth():
    """Criterion 1: meta-device total is in 980M..1000M (~988.7M), effective depth is 16, and ff_wm/limbic modules exist."""
    cfg = _preset_cfg(ORGANOS_PRESET)
    assert cfg.n_total_effective == 16
    with torch.device("meta"):
        counts = OrganosWMModel(cfg).param_counts()
    assert 980_000_000 <= counts["total"] <= 1_000_000_000, f"{ORGANOS_PRESET} total={counts['total']:,} ({counts})"
    assert {"embed", "head", "prelude", "mid", "loop", "wm_pool", "limbic", "wide"} <= set(counts)
    assert "dummy_emb" not in counts


def test_organos_wm_1b_bf16_kv_bytes_and_56_25_percent_cut():
    """Criterion 1: bf16 KV footprint is 7168 B/tok (7.0 KiB/tok), a 56.25% cut vs standard KV."""
    cfg = _preset_cfg(ORGANOS_PRESET)
    assert cfg.kv_bytes_per_token(2) == 7168
    standard_kv = replace(cfg, kv_mode="standard")
    assert 1.0 - cfg.kv_bytes_per_token(2) / standard_kv.kv_bytes_per_token(2) == 0.5625


# --------------------------------------------------------------------------- criterion 2: control_wm_1b


@pytest.mark.parametrize("field, expected", CONTROL_WM_1B_SPEC_FIELDS)
def test_control_wm_1b_resolves_spec_field(field: str, expected: object):
    actual = getattr(_preset_cfg(CONTROL_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"{CONTROL_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


def test_control_wm_1b_matches_organos_wm_1b_trunk_and_wide_dimensions():
    """Criterion 2: control matches organos_wm_1b on every trunk & Wide MoE dimension and omits Limbic/WM pool."""
    org_cfg = _preset_cfg(ORGANOS_PRESET)
    ctrl_cfg = _preset_cfg(CONTROL_PRESET)
    assert ctrl_cfg.n_total_effective == org_cfg.n_total_effective == 16
    mismatched = {
        field: (getattr(ctrl_cfg, field), getattr(org_cfg, field))
        for field, _ in CONTROL_SHARED_SPEC_FIELDS
        if getattr(ctrl_cfg, field) != getattr(org_cfg, field)
    }
    assert mismatched == {}, f"{CONTROL_PRESET} differs from {ORGANOS_PRESET} on shared dims: {mismatched}"

    with torch.device("meta"):
        org_counts = OrganosWMModel(org_cfg).param_counts()
        ctrl_counts = OrganosWMModel(ctrl_cfg).param_counts()
    assert "limbic" not in ctrl_counts
    assert "wm_pool" not in ctrl_counts
    assert "dummy_emb" not in ctrl_counts
    assert ctrl_counts["embed"] == org_counts["embed"]
    assert ctrl_counts["head"] == org_counts["head"]


def test_control_wm_1b_bf16_kv_bytes_is_exact_16_over_7_of_organos_wm_1b():
    """Criterion 2: control uses 16384 B/tok (16.0 KiB/tok) in bf16, exact 16/7 = 2.286x KV vs organos_wm_1b."""
    org_kv = _preset_cfg(ORGANOS_PRESET).kv_bytes_per_token(2)
    ctrl_kv = _preset_cfg(CONTROL_PRESET).kv_bytes_per_token(2)
    assert ctrl_kv == 16384
    assert ctrl_kv * 7 == org_kv * 16, f"ctrl_kv={ctrl_kv}, org_kv={org_kv}, ratio={ctrl_kv / org_kv:.6f}"
    assert ctrl_kv / org_kv == pytest.approx(16.0 / 7.0, rel=1e-12)


# --------------------------------------------------------------------------- criterion 3: tiny CPU model


def test_tiny_organos_wm_1b_forward_backward_gives_finite_gradients_on_all_trainable_params():
    """Criterion 3: scaled-down organos_wm_1b runs compute_loss_and_diags forward+backward with finite grads on all params."""
    torch.manual_seed(101)
    cfg = _tiny_cfg(ORGANOS_PRESET)
    assert (
        cfg.kv_mode == "ff_wm"
        and cfg.wide_n_experts == 24
        and cfg.wide_top_k == 2
        and cfg.wide_use_wm_kv is True
        and cfg.use_limbic is True
        and cfg.limbic_tap == "post_loop"
        and cfg.limbic_mode == "gated_lif"
    )
    model = OrganosWMModel(cfg).train()
    _wake_zero_init_pathways(model, wake_wm_routers=False)

    # 9 rows * kv_evict_train_frac 0.12 >= 1 so synthetic KV eviction fires on at least one row.
    batch = 9
    x = _tokens(cfg, batch=batch)
    y = torch.roll(x, shifts=-1, dims=1)

    loss, u_last, diags = model.compute_loss_and_diags(x, y, kv_evict_frac_active=cfg.kv_evict_train_frac)
    assert loss.ndim == 0 and bool(torch.isfinite(loss)), f"loss={loss}"
    assert u_last is not None and tuple(u_last.shape) == (batch, limbic_state_dim(cfg))
    assert bool(torch.isfinite(u_last).all())
    for i in range(cfg.n_wide_cortex):
        loads = diags[f"wide_loads_l{i}"]
        assert tuple(loads.shape) == (24,)
        assert bool(torch.isfinite(loads).all()) and float(loads.min()) >= 0.0
        assert float(loads.sum()) == pytest.approx(1.0, abs=1e-5)

    loss.backward()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert trainable
    assert [n for n, p in trainable if p.grad is None] == []
    assert [n for n, p in trainable if not bool(torch.isfinite(p.grad).all())] == []

    # Confirm non-zero gradient flow into every major organ, not just the output head.
    for prefix in ("limbic.", "wm_pool.", "wide."):
        group_grad = sum(float(p.grad.abs().sum()) for n, p in trainable if n.startswith(prefix))
        assert group_grad > 0.0, f"zero gradient norm in {prefix!r} parameter group"
    assert model.loop_gain.grad is not None and float(model.loop_gain.grad.abs().sum()) > 0.0


def test_tiny_organos_wm_1b_preserves_strict_eot_document_isolation():
    """Criterion 3: changing earlier document tokens before EOT produces zero post-EOT diff in hidden states and Limbic state."""
    torch.manual_seed(102)
    cfg = _tiny_cfg(ORGANOS_PRESET)
    model = OrganosWMModel(cfg).eval()
    _wake_zero_init_pathways(model, wake_wm_routers=True)

    # eot_pos=6 is unaligned with the 8-token MoE chunk boundary (moe_chunk_tokens=16, batch=2),
    # exercising both intra-chunk (pos 7) and cross-chunk / beyond-local-window (pos 8..15) post-EOT isolation.
    eot_pos = 6
    x_no_eot_1 = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    x_no_eot_2 = x_no_eot_1.clone()
    x_no_eot_2[:, :eot_pos] = ((x_no_eot_1[:, :eot_pos] + 7) % (cfg.vocab_size - 2)) + 1

    # Positive control: without EOT, mutating earlier tokens changes later hidden states and carried Limbic state.
    with torch.no_grad():
        h_no1, u_no1, _ = model.forward_hidden(x_no_eot_1)
        h_no2, u_no2, _ = model.forward_hidden(x_no_eot_2)
    assert float((h_no1[:, eot_pos + 1 :, :] - h_no2[:, eot_pos + 1 :, :]).abs().max().item()) > 1e-4
    assert u_no1 is not None and u_no2 is not None
    assert float((u_no1 - u_no2).abs().max().item()) > 1e-4

    # With EOT at eot_pos, mutating doc-1 tokens changes doc-1 states but leaves doc-2 and final Limbic state isolated.
    x_e1 = x_no_eot_1.clone()
    x_e1[:, eot_pos] = cfg.eot_id
    x_e2 = x_no_eot_2.clone()
    x_e2[:, eot_pos] = cfg.eot_id
    with torch.no_grad():
        he1, ue1, _ = model.forward_hidden(x_e1)
        he2, ue2, _ = model.forward_hidden(x_e2)

    assert float((he1[:, :eot_pos, :] - he2[:, :eot_pos, :]).abs().max().item()) > 1e-4
    post_eot_diff = float((he1[:, eot_pos + 1 :, :] - he2[:, eot_pos + 1 :, :]).abs().max().item())
    assert post_eot_diff < 1e-5, f"post-EOT hidden state leaked across EOT: max_diff={post_eot_diff}"
    assert ue1 is not None and ue2 is not None
    limbic_diff = float((ue1 - ue2).abs().max().item())
    assert limbic_diff < 1e-5, f"Limbic carried state leaked across EOT: max_diff={limbic_diff}"


# --------------------------------------------------------------------------- criterion 4: train.py CLI


def test_train_cli_accepts_organos_wm_1b_and_control_wm_1b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Criterion 4: `train.py --presets organos_wm_1b control_wm_1b --bench-only` parses and runs cleanly."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.random.default_rng(103).integers(1, TINY_SCALE["vocab_size"], size=4096, dtype=np.uint16).tofile(
        data_dir / "shard_0000.bin"
    )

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
            "--presets", ORGANOS_PRESET, CONTROL_PRESET,
            "--bench-only",
            "--batch-size", "2",
            "--micro-batch-size", "1",
        ],
    )

    try:
        train_mod.main()
    except SystemExit as exc:
        pytest.fail(f"train.py CLI rejected --presets {ORGANOS_PRESET} {CONTROL_PRESET} (exit code {exc.code})")

    assert [r["preset"] for r in results] == [ORGANOS_PRESET, CONTROL_PRESET]
    assert results[0]["nan_free"] is True
    assert results[1]["nan_free"] is True
    assert "limbic" in results[0]["params"] and "wm_pool" in results[0]["params"]
    assert "limbic" not in results[1]["params"] and "wm_pool" not in results[1]["params"]
