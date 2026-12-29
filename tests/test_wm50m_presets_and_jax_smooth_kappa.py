"""Acceptance tests for story `wm50m-presets-and-jax-smooth-kappa` (STORIES.md).

Criterion 1: `PRESETS["organos_wm_50m"]` (PyTorch) and `ARM_PRESETS["organos_wm_50m"]` (JAX)
    define the exact Option-A ~50M scale-down, plus matched `control_wm_50m` in both.
Criterion 2: `WMConfig` adds `limbic_kappa_bound: str = "clamp"` (validated against
    `"clamp"` / `"smooth"`, raising `ValueError` otherwise), `kv_evict_anneal_start: float = 0.75`,
    and `kv_bytes_per_token(dtype_bytes: int = 1) -> int` matching `WMTorchConfig.kv_bytes_per_token`.
    Under both PyTorch (meta device) and JAX (`jax.eval_shape(init_model, ...)`),
    `organos_wm_50m` has ~49.19M total params (`48M..51M`), `n_total_effective == 16`, and
    `kv_bytes_per_token(2) == 3584` (`56.25%` KV cut vs `control_wm_50m`'s `8192` B/tok).
Criterion 3: `src/organos_wm/limbic.py` adds `effective_lif_kappa(raw_kappa, bound="clamp")`,
    raises `_LOG_ONE_MINUS_MIN` to `math.log(1.0 - 0.9999)` so `limbic_beta_max=0.9998` is not
    clipped, initializes `lif_kappa` to `logit((3.5 - 1.0) / 11.0)` when `limbic_kappa_bound == "smooth"`
    (effective `3.5` within `1e-4`, `"clamp"` keeps `3.5`), uses `effective_lif_kappa` in
    `limbic_forward` (passing `limbic_kappa_bound` from `cfg` in `src/organos_wm/model.py`), and
    emits `"limbic_kappa"` in `aux` (and `diags` in `model.py`) when `limbic_mode == "gated_lif"`.
Criterion 4: Tiny CPU JAX forward + backward with `organos_wm_50m`'s exact structural flags
    produces finite gradients on all trainable parameters including non-zero gradient on
    `lif_kappa` even when raw `lif_kappa` is pushed large (e.g. `10.0`, `12.5`, `-12.5`), and
    preserves strict EOT document isolation; `train.py` (PyTorch) CLI accepts
    `--presets organos_wm_50m control_wm_50m`.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from organos_wm.config import ARM_PRESETS, WMConfig, get_arm_config
from organos_wm.limbic import (
    current_beta,
    effective_lif_kappa,
    init_limbic_params,
    limbic_forward,
    limbic_state_dim as jax_limbic_state_dim,
)
from organos_wm.model import (
    compute_loss_and_diags,
    count_params,
    forward_hidden,
    forward_hidden_autoregressive_exact,
    init_model,
)
from organos_wm_torch import train as torch_train_mod
from organos_wm_torch.config import PRESETS, WMTorchConfig, get_preset_config
from organos_wm_torch.model import OrganosWMModel

ORGANOS_PRESET = "organos_wm_50m"
CONTROL_PRESET = "control_wm_50m"

KAPPA_MIN = 1.0
KAPPA_MAX = 12.0
KAPPA_SPAN = KAPPA_MAX - KAPPA_MIN
INIT_EFF_KAPPA = 3.5
SMOOTH_INIT_RAW = math.log((INIT_EFF_KAPPA - KAPPA_MIN) / (KAPPA_MAX - INIT_EFF_KAPPA))

# Criterion 1: exact Option-A ~50M scale-down, field for field.
ORGANOS_WM_50M_SPEC_FIELDS: list[tuple[str, object]] = [
    ("seq_len", 2048),
    ("d_model", 256),
    ("n_head", 4),
    ("n_kv_head", 2),
    ("head_dim", 64),
    ("n_local_prelude", 2),
    ("local_window", 256),
    ("n_global_mid", 4),
    ("n_loop_layers", 2),
    ("n_loop_passes", 4),
    ("trunk_ffn_dim", 768),
    ("kv_mode", "ff_wm"),
    ("wm_num_channels", 7),
    ("use_bigram_hash", True),
    ("bigram_buckets", 16384),
    ("bigram_dim", 64),
    ("use_limbic", True),
    ("limbic_tap", "post_loop"),
    ("limbic_mode", "gated_lif"),
    ("limbic_kappa_bound", "smooth"),
    ("limbic_n_fast", 128),
    ("limbic_n_slow", 256),
    ("limbic_lat_rank", 32),
    ("limbic_theme_dim", 128),
    ("limbic_query_rank", 32),
    ("limbic_beta_min", 0.80),
    ("limbic_beta_max", 0.9998),
    ("n_wide_cortex", 2),
    ("wide_mode", "moe"),
    ("wide_n_experts", 24),
    ("wide_top_k", 2),
    ("wide_expert_dim", 640),
    ("wide_shared_dim", 512),
    ("wide_use_wm_kv", True),
    ("rope_base", 50000.0),
    ("moe_bias_lr", 0.005),
    ("kv_evict_train_frac", 0.12),
    ("kv_evict_anneal_start", 0.75),
]

# Criterion 1: shared trunk & Wide MoE dimensions for matched control_wm_50m.
CONTROL_SHARED_SPEC_FIELDS: list[tuple[str, object]] = [
    ("seq_len", 2048),
    ("d_model", 256),
    ("n_head", 4),
    ("n_kv_head", 2),
    ("head_dim", 64),
    ("n_local_prelude", 2),
    ("local_window", 256),
    ("n_global_mid", 4),
    ("n_loop_layers", 2),
    ("n_loop_passes", 4),
    ("trunk_ffn_dim", 768),
    ("use_bigram_hash", True),
    ("bigram_buckets", 16384),
    ("bigram_dim", 64),
    ("n_wide_cortex", 2),
    ("wide_mode", "moe"),
    ("wide_n_experts", 24),
    ("wide_top_k", 2),
    ("wide_expert_dim", 640),
    ("wide_shared_dim", 512),
    ("rope_base", 50000.0),
    ("moe_bias_lr", 0.005),
]

CONTROL_DIFF_SPEC_FIELDS: list[tuple[str, object]] = [
    ("kv_mode", "standard"),
    ("use_limbic", False),
    ("wide_use_wm_kv", False),
    ("kv_evict_train_frac", 0.0),
]

CONTROL_WM_50M_SPEC_FIELDS: list[tuple[str, object]] = [
    *CONTROL_SHARED_SPEC_FIELDS,
    *CONTROL_DIFF_SPEC_FIELDS,
]

# Width/vocab/context scale-down preserving ALL organos_wm_50m structural flags
# (2 prelude + 4 mid + 2x4 loop + 2 wide = 16 eff layers, ff_wm k=7, post_loop gated_lif smooth, 24x top-2 MoE).
TINY_JAX_STRUCTURAL_SCALE = dict(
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
    ce_chunk_tokens=16,
    compute_dtype="float32",
)

# Ultra-tiny JAX geometry for fast multi-mode limbic_kappa_bound propagation tests.
ULTRA_TINY_JAX = dict(
    vocab_size=64,
    eot_id=0,
    seq_len=8,
    d_model=16,
    n_head=2,
    n_kv_head=1,
    head_dim=8,
    n_local_prelude=1,
    local_window=4,
    n_global_mid=1,
    n_loop_layers=1,
    n_loop_passes=1,
    trunk_ffn_dim=32,
    bigram_buckets=16,
    bigram_dim=8,
    limbic_n_fast=8,
    limbic_n_slow=16,
    limbic_lat_rank=4,
    limbic_theme_dim=8,
    limbic_query_rank=4,
    wm_num_channels=2,
    wm_cyclic_groups=2,
    wm_nograd_passes=1,
    wm_grad_passes=1,
    n_wide_cortex=1,
    wide_mode="moe",
    wide_n_experts=4,
    wide_top_k=2,
    wide_expert_dim=16,
    wide_shared_dim=16,
    ce_chunk_tokens=8,
    compute_dtype="float32",
)

TINY_TORCH_SCALE = dict(
    **TINY_JAX_STRUCTURAL_SCALE,
    moe_chunk_tokens=16,
    grad_checkpoint=False,
)


def _smooth_ref(raw: float) -> float:
    return KAPPA_MIN + KAPPA_SPAN / (1.0 + math.exp(-raw))


def _smooth_grad_ref(raw: float) -> float:
    s = 1.0 / (1.0 + math.exp(-raw))
    return KAPPA_SPAN * s * (1.0 - s)


def _require_wmconfig_field(field: str) -> None:
    assert hasattr(WMConfig(), field), f"WMConfig has no {field!r} field"


def _torch_preset_cfg(name: str, **overrides) -> WMTorchConfig:
    assert name in PRESETS, f"PRESETS has no {name!r} entry"
    return get_preset_config(name, **overrides)


def _jax_preset_cfg(name: str, **overrides) -> WMConfig:
    assert name in ARM_PRESETS, f"ARM_PRESETS has no {name!r} entry"
    return get_arm_config(name, **overrides)


def _ultra_tiny_jax_cfg(**overrides) -> WMConfig:
    if "limbic_kappa_bound" in overrides:
        _require_wmconfig_field("limbic_kappa_bound")
    if "kv_evict_anneal_start" in overrides:
        _require_wmconfig_field("kv_evict_anneal_start")
    return WMConfig(**{**ULTRA_TINY_JAX, **overrides})


def _wake_jax_zero_init_pathways(
    params: dict,
    cfg: WMConfig,
    *,
    key: jax.Array,
    wake_wm_routers: bool = False,
) -> dict:
    """Move zero-initialized gates/routers off zero so every organ carries live signal & gradients."""
    k1, k2, k3 = jax.random.split(key, 3)
    out = jax.tree_util.tree_map(lambda a: a, params)
    if cfg.use_bigram_hash:
        out["bigram_gate"] = jnp.array([0.35], dtype=jnp.float32)
    if cfg.use_limbic:
        if cfg.limbic_tap == "prelude":
            for blk in out["mid"].values():
                if "theme_gate" in blk:
                    blk["theme_gate"] = jnp.array([0.35], dtype=jnp.float32)
            for blk in out["loop"].values():
                if "theme_gate" in blk:
                    blk["theme_gate"] = jnp.array([0.35], dtype=jnp.float32)
        for i, blk in enumerate(out["wide"].values()):
            blk["theme_gate"] = jnp.array([0.35], dtype=jnp.float32)
            if cfg.wide_mode == "moe" and "moe_limbic_gate_w" in blk:
                blk["moe_limbic_gate_w"] = (
                    jax.random.normal(
                        jax.random.fold_in(k1, i),
                        blk["moe_limbic_gate_w"].shape,
                        dtype=jnp.float32,
                    )
                    * 0.05
                )
    if wake_wm_routers and "wm_pool" in out:
        out["wm_pool"]["router_k_w"] = (
            jax.random.normal(k2, out["wm_pool"]["router_k_w"].shape, dtype=jnp.float32) * 0.05
        )
        out["wm_pool"]["router_v_w"] = (
            jax.random.normal(k3, out["wm_pool"]["router_v_w"].shape, dtype=jnp.float32) * 0.05
        )
    return out


# --------------------------------------------------------------------------- Criterion 1: 50M presets (PyTorch + JAX)


@pytest.mark.parametrize("field, expected", ORGANOS_WM_50M_SPEC_FIELDS)
def test_organos_wm_50m_torch_preset_resolves_spec_field(field: str, expected: object):
    """Criterion 1: PRESETS['organos_wm_50m'] resolves every Option-A 50M field with exact value and type."""
    actual = getattr(_torch_preset_cfg(ORGANOS_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"PyTorch {ORGANOS_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


@pytest.mark.parametrize("field, expected", ORGANOS_WM_50M_SPEC_FIELDS)
def test_organos_wm_50m_jax_preset_resolves_spec_field(field: str, expected: object):
    """Criterion 1: ARM_PRESETS['organos_wm_50m'] resolves every Option-A 50M field with exact value and type."""
    actual = getattr(_jax_preset_cfg(ORGANOS_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"JAX {ORGANOS_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


@pytest.mark.parametrize("field, expected", CONTROL_WM_50M_SPEC_FIELDS)
def test_control_wm_50m_torch_preset_resolves_spec_field(field: str, expected: object):
    """Criterion 1: PRESETS['control_wm_50m'] resolves matched trunk/Wide MoE dims and standard-KV overrides."""
    actual = getattr(_torch_preset_cfg(CONTROL_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"PyTorch {CONTROL_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


@pytest.mark.parametrize("field, expected", CONTROL_WM_50M_SPEC_FIELDS)
def test_control_wm_50m_jax_preset_resolves_spec_field(field: str, expected: object):
    """Criterion 1: ARM_PRESETS['control_wm_50m'] resolves matched trunk/Wide MoE dims and standard-KV overrides."""
    actual = getattr(_jax_preset_cfg(CONTROL_PRESET), field)
    assert type(actual) is type(expected) and actual == expected, (
        f"JAX {CONTROL_PRESET}.{field} = {actual!r}, spec says {expected!r}"
    )


def test_control_wm_50m_matches_organos_wm_50m_shared_dims_across_torch_and_jax():
    """Criterion 1: control_wm_50m matches organos_wm_50m on shared dims & omits Limbic/WM pool in PyTorch and JAX."""
    org_pt = _torch_preset_cfg(ORGANOS_PRESET)
    ctrl_pt = _torch_preset_cfg(CONTROL_PRESET)
    org_jx = _jax_preset_cfg(ORGANOS_PRESET)
    ctrl_jx = _jax_preset_cfg(CONTROL_PRESET)

    assert org_pt.n_total_effective == ctrl_pt.n_total_effective == 16
    assert org_jx.n_total_effective == ctrl_jx.n_total_effective == 16

    for field, _ in CONTROL_SHARED_SPEC_FIELDS:
        vals = (getattr(org_pt, field), getattr(ctrl_pt, field), getattr(org_jx, field), getattr(ctrl_jx, field))
        assert len(set(vals)) == 1, f"Shared field {field!r} diverged across presets/backends: {vals}"

    with torch.device("meta"):
        org_pt_counts = OrganosWMModel(org_pt).param_counts()
        ctrl_pt_counts = OrganosWMModel(ctrl_pt).param_counts()

    org_jx_shape, _ = jax.eval_shape(init_model, jax.random.PRNGKey(0), org_jx)
    ctrl_jx_shape, _ = jax.eval_shape(init_model, jax.random.PRNGKey(0), ctrl_jx)
    org_jx_counts = count_params(org_jx_shape)
    ctrl_jx_counts = count_params(ctrl_jx_shape)

    for label, counts in (("torch", ctrl_pt_counts), ("jax", ctrl_jx_counts)):
        assert "limbic" not in counts, f"{label} control_wm_50m unexpectedly has limbic"
        assert "wm_pool" not in counts, f"{label} control_wm_50m unexpectedly has wm_pool"
        assert "dummy_emb" not in counts, f"{label} control_wm_50m unexpectedly has dummy_emb"

    for group in ("embed", "head", "bigram_table", "bigram_proj"):
        assert ctrl_pt_counts[group] == org_pt_counts[group] == ctrl_jx_counts[group] == org_jx_counts[group], group
    assert ctrl_pt_counts["total"] == ctrl_jx_counts["total"]


# --------------------------------------------------------------------------- Criterion 2: WMConfig, param counts & KV


def test_wmconfig_defaults_limbic_kappa_bound_and_kv_evict_anneal_start():
    """Criterion 2: WMConfig defaults limbic_kappa_bound='clamp' and kv_evict_anneal_start=0.75; legacy arms inherit."""
    _require_wmconfig_field("limbic_kappa_bound")
    _require_wmconfig_field("kv_evict_anneal_start")

    cfg = WMConfig()
    assert type(cfg.limbic_kappa_bound) is str and cfg.limbic_kappa_bound == "clamp"
    assert type(cfg.kv_evict_anneal_start) is float and cfg.kv_evict_anneal_start == 0.75

    for legacy_arm in ("control", "arm_a", "r3_ff_critical_lif", "r3b_apex_cyclic_lif"):
        arm_cfg = get_arm_config(legacy_arm)
        assert arm_cfg.limbic_kappa_bound == "clamp", legacy_arm
        assert arm_cfg.kv_evict_anneal_start == 0.75, legacy_arm


@pytest.mark.parametrize("bad_bound", ["", "CLAMP", "Smooth", "softplus", "tanh", "invalid"])
def test_wmconfig_rejects_unknown_limbic_kappa_bound(bad_bound: str):
    """Criterion 2: WMConfig rejects any limbic_kappa_bound outside ('clamp', 'smooth') with ValueError."""
    _require_wmconfig_field("limbic_kappa_bound")
    with pytest.raises(ValueError):
        WMConfig(limbic_kappa_bound=bad_bound)
    with pytest.raises(ValueError):
        get_arm_config("r3_ff_critical_lif", limbic_kappa_bound=bad_bound)


@pytest.mark.parametrize(
    "kv_mode, wide_use_wm_kv, expected_n_stored",
    [
        ("standard", False, 16),
        ("standard", True, 16),
        ("ff_wm", True, 7),
        ("ff_wm", False, 9),
        ("cyclic_wm", True, 7),
        ("cyclic_wm", False, 9),
    ],
)
def test_wmconfig_kv_bytes_per_token_matches_torch_across_modes(
    kv_mode: str, wide_use_wm_kv: bool, expected_n_stored: int
):
    """Criterion 2: WMConfig.kv_bytes_per_token matches WMTorchConfig.kv_bytes_per_token and exact formula."""
    dims = dict(
        d_model=256,
        n_head=4,
        n_kv_head=2,
        head_dim=64,
        n_local_prelude=2,
        n_global_mid=4,
        n_loop_layers=2,
        n_loop_passes=4,
        n_wide_cortex=2,
        wm_num_channels=7,
        kv_mode=kv_mode,
        wide_use_wm_kv=wide_use_wm_kv,
    )
    jax_cfg = WMConfig(**dims)
    torch_cfg = WMTorchConfig(**dims)

    # Default dtype_bytes=1 (FP8) and explicit dtype_bytes=2 (BF16).
    expected_fp8 = 2 * expected_n_stored * 2 * 64 * 1
    expected_bf16 = 2 * expected_n_stored * 2 * 64 * 2

    assert jax_cfg.kv_bytes_per_token() == expected_fp8 == torch_cfg.kv_bytes_per_token()
    assert jax_cfg.kv_bytes_per_token(1) == expected_fp8 == torch_cfg.kv_bytes_per_token(1)
    assert jax_cfg.kv_bytes_per_token(2) == expected_bf16 == torch_cfg.kv_bytes_per_token(2)


def test_organos_wm_50m_param_counts_and_effective_depth_in_torch_meta_and_jax_eval_shape():
    """Criterion 2: organos_wm_50m has ~49.19M total params (48M..51M) and n_total_effective==16 in PyTorch & JAX."""
    org_pt = _torch_preset_cfg(ORGANOS_PRESET)
    org_jx = _jax_preset_cfg(ORGANOS_PRESET)

    assert org_pt.n_total_effective == 16
    assert org_jx.n_total_effective == 16

    with torch.device("meta"):
        pt_counts = OrganosWMModel(org_pt).param_counts()

    params_shape, _ = jax.eval_shape(init_model, jax.random.PRNGKey(0), org_jx)
    jx_counts = count_params(params_shape)

    assert 48_000_000 <= pt_counts["total"] <= 51_000_000, f"PyTorch total={pt_counts['total']:,} ({pt_counts})"
    assert 48_000_000 <= jx_counts["total"] <= 51_000_000, f"JAX total={jx_counts['total']:,} ({jx_counts})"
    assert pt_counts["total"] == jx_counts["total"], f"PyTorch={pt_counts['total']:,} vs JAX={jx_counts['total']:,}"

    required_groups = {"embed", "head", "prelude", "mid", "loop", "wm_pool", "limbic", "wide"}
    assert required_groups <= set(pt_counts)
    assert required_groups <= set(jx_counts)
    assert "dummy_emb" not in pt_counts and "dummy_emb" not in jx_counts


def test_organos_wm_50m_and_control_wm_50m_kv_bytes_and_56_25_percent_cut():
    """Criterion 2: bf16 KV is 3584 B/tok (56.25% cut vs control's 8192 B/tok, exact 16/7 ratio) in PyTorch & JAX."""
    pairs = [
        ("torch", _torch_preset_cfg(ORGANOS_PRESET), _torch_preset_cfg(CONTROL_PRESET)),
        ("jax", _jax_preset_cfg(ORGANOS_PRESET), _jax_preset_cfg(CONTROL_PRESET)),
    ]
    for backend, org_cfg, ctrl_cfg in pairs:
        org_kv_bf16 = org_cfg.kv_bytes_per_token(2)
        ctrl_kv_bf16 = ctrl_cfg.kv_bytes_per_token(2)
        assert org_kv_bf16 == 3584, f"{backend} org_kv_bf16={org_kv_bf16}"
        assert ctrl_kv_bf16 == 8192, f"{backend} ctrl_kv_bf16={ctrl_kv_bf16}"
        assert org_cfg.kv_bytes_per_token() == 1792, f"{backend} fp8 default mismatch"
        assert ctrl_cfg.kv_bytes_per_token() == 4096, f"{backend} fp8 default mismatch"
        assert 1.0 - org_kv_bf16 / ctrl_kv_bf16 == 0.5625
        assert ctrl_kv_bf16 * 7 == org_kv_bf16 * 16


# --------------------------------------------------------------------------- Criterion 3: JAX smooth lif_kappa & beta_max


@pytest.mark.parametrize("bad_bound", ["", "CLAMP", "Smooth", "softplus", "invalid"])
def test_jax_effective_lif_kappa_rejects_unknown_bound(bad_bound: str):
    """Criterion 3: JAX effective_lif_kappa raises ValueError on unknown bound strings."""
    with pytest.raises(ValueError):
        effective_lif_kappa(jnp.asarray(3.5, dtype=jnp.float32), bound=bad_bound)


def test_jax_effective_lif_kappa_clamp_mode_values_boundaries_and_grads():
    """Criterion 3: 'clamp' (and default) hard-clips to [1.0, 12.0] in fp32 with unit interior & zero exterior grad."""
    cases = [
        (-5.0, 1.0),
        (0.5, 1.0),
        (1.0, 1.0),
        (3.5, 3.5),
        (7.1, 7.1),
        (12.0, 12.0),
        (12.5, 12.0),
        (50.0, 12.0),
    ]
    for raw_val, expected in cases:
        arr = jnp.asarray(raw_val, dtype=jnp.float32)
        out_default = effective_lif_kappa(arr)
        out_clamp = effective_lif_kappa(arr, bound="clamp")
        assert out_default.dtype == jnp.float32 and out_clamp.dtype == jnp.float32
        assert float(out_default) == pytest.approx(expected, abs=1e-6), raw_val
        assert float(out_clamp) == pytest.approx(expected, abs=1e-6), raw_val

    out_bf16 = effective_lif_kappa(jnp.asarray(7.0, dtype=jnp.bfloat16), bound="clamp")
    assert out_bf16.dtype == jnp.float32 and float(out_bf16) == pytest.approx(7.0, abs=1e-5)

    grad_fn = jax.grad(lambda r: effective_lif_kappa(r, bound="clamp"))
    for raw_val, want_grad in ((3.5, 1.0), (0.5, 0.0), (12.5, 0.0)):
        g = grad_fn(jnp.asarray(raw_val, dtype=jnp.float32))
        assert float(g) == pytest.approx(want_grad, abs=1e-6), raw_val


def test_jax_effective_lif_kappa_smooth_mode_bijection_values_and_strict_bounds():
    """Criterion 3: 'smooth' implements 1 + 11 * sigmoid(raw) strictly inside (1.0, 12.0) and strictly monotone."""
    exact_cases = [
        (SMOOTH_INIT_RAW, INIT_EFF_KAPPA),
        (0.0, 6.5),
        (2.0, _smooth_ref(2.0)),
        (-2.0, _smooth_ref(-2.0)),
    ]
    for raw_val, expected in exact_cases:
        out = effective_lif_kappa(jnp.asarray(raw_val, dtype=jnp.float32), bound="smooth")
        assert out.dtype == jnp.float32
        assert float(out) == pytest.approx(expected, abs=1e-5), raw_val

    out_bf16 = effective_lif_kappa(jnp.asarray(6.0, dtype=jnp.bfloat16), bound="smooth")
    assert out_bf16.dtype == jnp.float32
    assert float(out_bf16) == pytest.approx(_smooth_ref(6.0), abs=1e-4)

    grid = [-12.0, -5.0, SMOOTH_INIT_RAW, 0.0, 2.0, 5.0, 10.0, 12.0, 14.0]
    vals = [float(effective_lif_kappa(jnp.asarray(x, dtype=jnp.float32), bound="smooth")) for x in grid]
    for x, v in zip(grid, vals):
        assert KAPPA_MIN < v < KAPPA_MAX, f"raw={x} mapped to {v}, not strictly inside (1.0, 12.0)"
    for i in range(len(vals) - 1):
        assert vals[i] < vals[i + 1], f"not strictly increasing between {grid[i]} and {grid[i+1]}: {vals[i]} vs {vals[i+1]}"

    vg = jax.value_and_grad(lambda r: effective_lif_kappa(r, bound="smooth"))
    for extreme in (-100.0, 100.0):
        eff, grad = vg(jnp.asarray(extreme, dtype=jnp.float32))
        assert bool(jnp.isfinite(eff)) and KAPPA_MIN <= float(eff) <= KAPPA_MAX
        assert bool(jnp.isfinite(grad))


@pytest.mark.parametrize("raw_val", [-12.5, -6.0, SMOOTH_INIT_RAW, 0.0, 6.0, 10.0, 12.5, 14.0])
def test_jax_effective_lif_kappa_smooth_mode_has_nonzero_finite_gradient_for_large_raw(raw_val: float):
    """Criterion 3: smooth bound retains strictly positive finite gradient well past legacy clamp walls."""
    eff, grad = jax.value_and_grad(lambda r: effective_lif_kappa(r, bound="smooth"))(
        jnp.asarray(raw_val, dtype=jnp.float32)
    )
    assert KAPPA_MIN < float(eff) < KAPPA_MAX, f"eff={float(eff)} at raw={raw_val}"
    assert bool(jnp.isfinite(grad)) and float(grad) > 0.0, f"vanished/non-finite grad={float(grad)} at raw={raw_val}"
    rel_tol = 1e-3 if abs(raw_val) <= 6.0 else 0.1
    assert float(grad) == pytest.approx(_smooth_grad_ref(raw_val), rel=rel_tol, abs=1e-7)


def test_jax_limbic_beta_max_09998_not_clipped_in_current_beta_and_forward():
    """Criterion 3: raising _LOG_ONE_MINUS_MIN to log(1 - 0.9999) keeps beta_max=0.9998 unclipped and caps at 0.9999."""
    # Exact boundary checks via observable current_beta.
    assert float(current_beta(jnp.asarray(math.log(1.0 - 0.9998), dtype=jnp.float32))) == pytest.approx(0.9998, abs=1e-5)
    assert float(current_beta(jnp.asarray(math.log(1.0 - 0.9999), dtype=jnp.float32))) == pytest.approx(0.9999, abs=1e-5)
    assert float(current_beta(jnp.asarray(math.log(1.0 - 0.99999), dtype=jnp.float32))) == pytest.approx(0.9999, abs=1e-5)
    assert float(current_beta(jnp.asarray(math.log(1.0 - 0.05), dtype=jnp.float32))) == pytest.approx(0.05, abs=1e-5)
    assert float(current_beta(jnp.asarray(math.log(1.0 - 0.01), dtype=jnp.float32))) == pytest.approx(0.05, abs=1e-5)

    # End-to-end through init_limbic_params + limbic_forward with limbic_beta_max=0.9998.
    cfg = _ultra_tiny_jax_cfg(limbic_mode="gated_lif", limbic_beta_min=0.80, limbic_beta_max=0.9998)
    lp = init_limbic_params(jax.random.PRNGKey(10), cfg)
    x = jax.random.normal(jax.random.PRNGKey(11), (2, cfg.seq_len, cfg.d_model), dtype=jnp.float32)
    _, _, aux = limbic_forward(x, lp, compute_dtype=jnp.float32)
    assert float(aux["limbic_beta_max"]) == pytest.approx(0.9998, abs=1e-5)
    assert float(aux["limbic_beta_min"]) == pytest.approx(0.80, abs=1e-5)

    # Also confirm dynamic gated_lif scan ell_t itself does not clip 0.9998 down to 0.9995.
    cfg_const = _ultra_tiny_jax_cfg(limbic_mode="gated_lif", limbic_beta_min=0.9998, limbic_beta_max=0.9998)
    lp_const = init_limbic_params(jax.random.PRNGKey(12), cfg_const)
    x0 = jax.random.normal(jax.random.PRNGKey(13), (1, 1, cfg_const.d_model), dtype=jnp.float32)
    x_impulse = jnp.concatenate([x0, jnp.zeros_like(x0)], axis=1)
    _, u_t0, _ = limbic_forward(x0, lp_const, compute_dtype=jnp.float32)
    _, u_t1, _ = limbic_forward(x_impulse, lp_const, compute_dtype=jnp.float32)
    ns = cfg_const.limbic_n_slow
    u1_t0 = u_t0[0, :ns]
    u1_t1 = u_t1[0, :ns]
    idx = int(jnp.argmax(jnp.abs(u1_t0)))
    assert abs(float(u1_t0[idx])) > 1e-4
    assert float(u1_t1[idx] / u1_t0[idx]) == pytest.approx(0.9998, abs=1e-5)


def test_jax_init_limbic_params_initializes_lif_kappa_to_effective_3_5_in_both_modes():
    """Criterion 3: smooth initializes lif_kappa to logit((3.5-1)/11) (eff==3.5 within 1e-4); clamp keeps legacy 3.5."""
    cfg_clamp = _ultra_tiny_jax_cfg(limbic_mode="gated_lif", limbic_kappa_bound="clamp")
    cfg_smooth = _ultra_tiny_jax_cfg(limbic_mode="gated_lif", limbic_kappa_bound="smooth")
    cfg_linear = _ultra_tiny_jax_cfg(limbic_mode="linear", limbic_kappa_bound="smooth")

    lp_clamp = init_limbic_params(jax.random.PRNGKey(20), cfg_clamp)
    lp_smooth = init_limbic_params(jax.random.PRNGKey(20), cfg_smooth)
    lp_linear = init_limbic_params(jax.random.PRNGKey(20), cfg_linear)

    assert float(lp_clamp["lif_kappa"]) == pytest.approx(INIT_EFF_KAPPA, abs=1e-6)
    assert float(effective_lif_kappa(lp_clamp["lif_kappa"], "clamp")) == pytest.approx(INIT_EFF_KAPPA, abs=1e-6)

    assert float(lp_smooth["lif_kappa"]) == pytest.approx(SMOOTH_INIT_RAW, abs=1e-5)
    assert float(effective_lif_kappa(lp_smooth["lif_kappa"], "smooth")) == pytest.approx(INIT_EFF_KAPPA, abs=1e-4)

    assert "lif_kappa" not in lp_linear


@pytest.mark.parametrize(
    "bound, raw_val, expected_eff",
    [
        ("clamp", 3.5, 3.5),
        ("clamp", 0.2, 1.0),
        ("clamp", 15.0, 12.0),
        ("smooth", SMOOTH_INIT_RAW, INIT_EFF_KAPPA),
        ("smooth", 0.0, 6.5),
        ("smooth", 2.0, _smooth_ref(2.0)),
        ("smooth", 10.0, _smooth_ref(10.0)),
    ],
)
def test_jax_limbic_forward_emits_effective_limbic_kappa_matching_helper(
    bound: str, raw_val: float, expected_eff: float
):
    """Criterion 3: limbic_forward emits scalar aux['limbic_kappa'] matching effective_lif_kappa in both modes."""
    cfg = _ultra_tiny_jax_cfg(limbic_mode="gated_lif")
    lp = init_limbic_params(jax.random.PRNGKey(21), cfg)
    lp["lif_kappa"] = jnp.asarray(raw_val, dtype=jnp.float32)

    x = jax.random.normal(jax.random.PRNGKey(22), (2, cfg.seq_len, cfg.d_model), dtype=jnp.float32)
    _, _, aux = limbic_forward(x, lp, limbic_kappa_bound=bound, compute_dtype=jnp.float32)

    assert "limbic_kappa" in aux, f"aux missing 'limbic_kappa' for bound={bound!r}"
    assert aux["limbic_kappa"].ndim == 0
    helper_val = float(effective_lif_kappa(lp["lif_kappa"], bound))
    assert helper_val == pytest.approx(expected_eff, abs=1e-5)
    assert float(aux["limbic_kappa"]) == pytest.approx(helper_val, abs=1e-5)


def test_jax_limbic_forward_rejects_unknown_limbic_kappa_bound():
    """Criterion 3: limbic_forward delegates to effective_lif_kappa and rejects invalid bound strings."""
    cfg = _ultra_tiny_jax_cfg(limbic_mode="gated_lif")
    lp = init_limbic_params(jax.random.PRNGKey(23), cfg)
    x = jax.random.normal(jax.random.PRNGKey(24), (2, cfg.seq_len, cfg.d_model), dtype=jnp.float32)
    with pytest.raises(ValueError):
        limbic_forward(x, lp, limbic_kappa_bound="invalid", compute_dtype=jnp.float32)


def test_jax_limbic_forward_smooth_matches_clamp_at_equal_kappa_and_retains_grad_past_wall():
    """Criterion 3: limbic_forward uses effective_lif_kappa at runtime and preserves nonzero grad past clamp walls."""
    cfg = _ultra_tiny_jax_cfg(limbic_mode="gated_lif")
    base_lp = init_limbic_params(jax.random.PRNGKey(25), cfg)
    x = jax.random.normal(jax.random.PRNGKey(26), (2, cfg.seq_len, cfg.d_model), dtype=jnp.float32)
    u_init = jax.random.normal(jax.random.PRNGKey(27), (2, jax_limbic_state_dim(cfg)), dtype=jnp.float32)

    # target_kappa=7.5 -> smooth raw = logit(6.5/11) ~ +0.3677 (would hard-clamp to 1.0 if bound were ignored!).
    target_kappa = 7.5
    raw_smooth = math.log((target_kappa - KAPPA_MIN) / (KAPPA_MAX - target_kappa))
    lp_c = {**base_lp, "lif_kappa": jnp.asarray(target_kappa, dtype=jnp.float32)}
    lp_s = {**base_lp, "lif_kappa": jnp.asarray(raw_smooth, dtype=jnp.float32)}
    lp_1 = {**base_lp, "lif_kappa": jnp.asarray(1.0, dtype=jnp.float32)}

    th_c, u_c, aux_c = limbic_forward(
        x, lp_c, u_init=u_init, return_traces=True, limbic_kappa_bound="clamp", compute_dtype=jnp.float32
    )
    th_s, u_s, aux_s = limbic_forward(
        x, lp_s, u_init=u_init, return_traces=True, limbic_kappa_bound="smooth", compute_dtype=jnp.float32
    )
    th_1, _, aux_1 = limbic_forward(
        x, lp_1, u_init=u_init, return_traces=True, limbic_kappa_bound="clamp", compute_dtype=jnp.float32
    )

    # Positive control: kappa=7.5 vs kappa=1.0 produces a clear difference.
    assert float(jnp.max(jnp.abs(th_c - th_1))) > 1e-2
    assert float(jnp.max(jnp.abs(aux_c["_trace_p_fire"] - aux_1["_trace_p_fire"]))) > 1e-2

    # Equivalence oracle: smooth(raw_smooth) matches clamp(7.5) tightly everywhere.
    assert float(jnp.max(jnp.abs(th_s - th_c))) < 1e-5
    assert float(jnp.max(jnp.abs(u_s - u_c))) < 1e-5
    assert float(jnp.max(jnp.abs(aux_s["_trace_p_fire"] - aux_c["_trace_p_fire"]))) < 1e-5
    assert "limbic_kappa" in aux_s and float(aux_s["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)
    assert "limbic_kappa" in aux_c and float(aux_c["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)

    # Gradient past clamp walls: clamp gives 0.0, smooth gives finite non-zero gradient.
    def _loss_for_bound(raw_k: jax.Array, bound: str) -> jax.Array:
        lp = {**base_lp, "lif_kappa": raw_k}
        th, _, _ = limbic_forward(x, lp, limbic_kappa_bound=bound, compute_dtype=jnp.float32)
        return jnp.mean(jnp.square(th))

    for raw_past_wall in (-12.5, 12.5):
        r = jnp.asarray(raw_past_wall, dtype=jnp.float32)
        g_clamp = jax.grad(lambda rk: _loss_for_bound(rk, "clamp"))(r)
        g_smooth = jax.grad(lambda rk: _loss_for_bound(rk, "smooth"))(r)
        assert float(g_clamp) == 0.0
        assert bool(jnp.isfinite(g_smooth)) and abs(float(g_smooth)) > 0.0


@pytest.mark.parametrize(
    "kv_mode, limbic_tap, wm_limbic_refresh",
    [
        ("ff_wm", "post_loop", "pass"),
        ("standard", "prelude", "pass"),
        ("cyclic_wm", "post_loop", "pass"),
        ("cyclic_wm", "prelude", "group"),
        ("cyclic_wm", "prelude", "pass"),
    ],
)
def test_jax_model_propagates_limbic_kappa_bound_and_emits_limbic_kappa_in_diags(
    kv_mode: str, limbic_tap: str, wm_limbic_refresh: str
):
    """Criterion 3: model.py passes cfg.limbic_kappa_bound to every limbic_forward call and emits diags['limbic_kappa']."""
    common = dict(
        kv_mode=kv_mode,
        limbic_tap=limbic_tap,
        limbic_mode="gated_lif",
        wm_limbic_refresh=wm_limbic_refresh,
        wide_use_wm_kv=(kv_mode != "standard"),
    )
    cfg_c = _ultra_tiny_jax_cfg(**common, limbic_kappa_bound="clamp")
    cfg_s = _ultra_tiny_jax_cfg(**common, limbic_kappa_bound="smooth")

    base_params, aux_state = init_model(jax.random.PRNGKey(30), cfg_c)
    base_params = _wake_jax_zero_init_pathways(base_params, cfg_c, key=jax.random.PRNGKey(31), wake_wm_routers=True)
    x = jax.random.randint(jax.random.PRNGKey(32), (2, cfg_c.seq_len), 1, cfg_c.vocab_size)

    target_kappa = 7.5
    raw_smooth = math.log((target_kappa - KAPPA_MIN) / (KAPPA_MAX - target_kappa))

    def _with_kappa(val: float) -> dict:
        p = jax.tree_util.tree_map(lambda a: a, base_params)
        p["limbic"]["lif_kappa"] = jnp.asarray(val, dtype=jnp.float32)
        return p

    p_c = _with_kappa(target_kappa)
    p_s = _with_kappa(raw_smooth)
    p_1 = _with_kappa(1.0)

    h_c, _, diags_c = forward_hidden(x, p_c, aux_state, cfg_c)
    h_s, _, diags_s = forward_hidden(x, p_s, aux_state, cfg_s)
    h_1, _, _ = forward_hidden(x, p_1, aux_state, cfg_c)

    # Positive control: kappa=7.5 vs kappa=1.0 changes final hidden states noticeably.
    assert float(jnp.max(jnp.abs(h_c - h_1))) > 1e-3
    # Equivalence oracle: smooth(raw_smooth) matches clamp(7.5) and reports diags['limbic_kappa']==7.5.
    assert float(jnp.max(jnp.abs(h_s - h_c))) < 5e-5
    assert "limbic_kappa" in diags_c and float(diags_c["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)
    assert "limbic_kappa" in diags_s and float(diags_s["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)

    # Also verify cyclic_wm exact autoregressive path passes limbic_kappa_bound cleanly (both prelude & post_loop).
    if kv_mode == "cyclic_wm" and (limbic_tap == "post_loop" or wm_limbic_refresh == "group"):
        h_ar_c = forward_hidden_autoregressive_exact(x, p_c, aux_state, cfg_c)
        h_ar_s = forward_hidden_autoregressive_exact(x, p_s, aux_state, cfg_s)
        h_ar_1 = forward_hidden_autoregressive_exact(x, p_1, aux_state, cfg_c)
        assert float(jnp.max(jnp.abs(h_ar_c - h_ar_1))) > 1e-3
        assert float(jnp.max(jnp.abs(h_ar_s - h_ar_c))) < 5e-5


@pytest.mark.parametrize("bound", ["clamp", "smooth"])
def test_jax_linear_and_no_limbic_models_omit_limbic_kappa_from_aux_and_diags(bound: str):
    """Criterion 3: non-gated_lif models ('linear' limbic or use_limbic=False) omit 'limbic_kappa' from aux/diags."""
    cfg_lin = _ultra_tiny_jax_cfg(
        kv_mode="ff_wm", limbic_tap="post_loop", limbic_mode="linear", limbic_kappa_bound=bound
    )
    p_lin, aux_lin = init_model(jax.random.PRNGKey(35), cfg_lin)
    x_emb = jax.random.normal(jax.random.PRNGKey(36), (2, cfg_lin.seq_len, cfg_lin.d_model), dtype=jnp.float32)
    th, u_last, l_aux = limbic_forward(x_emb, p_lin["limbic"], limbic_kappa_bound=bound, compute_dtype=jnp.float32)
    assert bool(jnp.all(jnp.isfinite(th))) and bool(jnp.all(jnp.isfinite(u_last)))
    assert "limbic_kappa" not in l_aux

    x_tok = jax.random.randint(jax.random.PRNGKey(37), (2, cfg_lin.seq_len), 1, cfg_lin.vocab_size)
    h_lin, _, d_lin = forward_hidden(x_tok, p_lin, aux_lin, cfg_lin)
    assert bool(jnp.all(jnp.isfinite(h_lin))) and "limbic_kappa" not in d_lin

    cfg_none = _ultra_tiny_jax_cfg(kv_mode="standard", use_limbic=False, wide_use_wm_kv=False, limbic_kappa_bound=bound)
    p_none, aux_none = init_model(jax.random.PRNGKey(38), cfg_none)
    h_none, u_none, d_none = forward_hidden(x_tok, p_none, aux_none, cfg_none)
    assert u_none is None and bool(jnp.all(jnp.isfinite(h_none))) and "limbic_kappa" not in d_none


# --------------------------------------------------------------------------- Criterion 4: tiny JAX 50M & PyTorch CLI


@pytest.mark.parametrize("raw_kappa_override", [None, 10.0, 12.5, -12.5])
def test_tiny_jax_organos_wm_50m_forward_backward_finite_grads_and_nonzero_kappa_grad(
    raw_kappa_override: float | None,
):
    """Criterion 4: tiny CPU JAX organos_wm_50m forward+backward gives finite grads & nonzero lif_kappa grad at large raw."""
    cfg = _jax_preset_cfg(ORGANOS_PRESET, **TINY_JAX_STRUCTURAL_SCALE)
    assert (
        cfg.kv_mode == "ff_wm"
        and cfg.wm_num_channels == 7
        and cfg.n_total_effective == 16
        and cfg.use_limbic is True
        and cfg.limbic_tap == "post_loop"
        and cfg.limbic_mode == "gated_lif"
        and cfg.limbic_kappa_bound == "smooth"
        and cfg.wide_mode == "moe"
        and cfg.wide_n_experts == 24
        and cfg.wide_top_k == 2
        and cfg.wide_use_wm_kv is True
    )

    params, aux_state = init_model(jax.random.PRNGKey(101), cfg)
    params = _wake_jax_zero_init_pathways(params, cfg, key=jax.random.PRNGKey(102), wake_wm_routers=False)
    if raw_kappa_override is not None:
        params["limbic"]["lif_kappa"] = jnp.asarray(raw_kappa_override, dtype=jnp.float32)

    batch = 2
    x = jax.random.randint(jax.random.PRNGKey(103), (batch, cfg.seq_len), 1, cfg.vocab_size)
    x = x.at[0, 7].set(cfg.eot_id)
    y = jnp.roll(x, shift=-1, axis=1)

    (loss, (u_last, diags)), grads = jax.value_and_grad(
        lambda p: compute_loss_and_diags(p, aux_state, x, y, cfg, apply_train_kv_evict=True),
        has_aux=True,
    )(params)

    assert loss.ndim == 0 and bool(jnp.isfinite(loss)), f"loss={loss}"
    assert u_last is not None and tuple(u_last.shape) == (batch, jax_limbic_state_dim(cfg))
    assert bool(jnp.all(jnp.isfinite(u_last)))

    for i in range(cfg.n_wide_cortex):
        loads = diags[f"wide_loads_l{i}"]
        assert tuple(loads.shape) == (24,)
        assert bool(jnp.all(jnp.isfinite(loads))) and float(jnp.min(loads)) >= 0.0
        assert float(jnp.sum(loads)) == pytest.approx(1.0, abs=1e-5)

    expected_kap = float(effective_lif_kappa(params["limbic"]["lif_kappa"], "smooth"))
    assert KAPPA_MIN < expected_kap < KAPPA_MAX
    assert "limbic_kappa" in diags
    assert float(diags["limbic_kappa"]) == pytest.approx(expected_kap, abs=1e-5)

    # Every trainable parameter leaf must have finite gradient.
    non_finite_paths = [
        ".".join(str(k) for k in path)
        for path, leaf in jax.tree_util.tree_leaves_with_path(grads)
        if not bool(jnp.all(jnp.isfinite(leaf)))
    ]
    assert non_finite_paths == [], f"non-finite gradients in leaves: {non_finite_paths}"

    # Non-zero gradient flow into every major organ, and specifically into lif_kappa.
    for top in ("embed", "head", "loop_gain", "limbic", "wm_pool", "wide"):
        group_norm = sum(float(jnp.sum(jnp.abs(g))) for g in jax.tree_util.tree_leaves(grads[top]))
        assert group_norm > 0.0, f"zero gradient norm in {top!r} parameter group"

    g_kappa = grads["limbic"]["lif_kappa"]
    assert bool(jnp.isfinite(g_kappa)) and abs(float(g_kappa)) > 0.0, (
        f"lif_kappa gradient vanished at raw_kappa_override={raw_kappa_override}: grad={float(g_kappa)}"
    )

    # Past hard-clamp walls (+/-12.5), verify legacy 'clamp' control has exact 0.0 grad while 'smooth' stayed live.
    if raw_kappa_override is not None and (raw_kappa_override < KAPPA_MIN or raw_kappa_override > KAPPA_MAX):
        cfg_clamp = replace(cfg, limbic_kappa_bound="clamp")
        (_, _), grads_clamp = jax.value_and_grad(
            lambda p: compute_loss_and_diags(p, aux_state, x, y, cfg_clamp, apply_train_kv_evict=True),
            has_aux=True,
        )(params)
        assert float(grads_clamp["limbic"]["lif_kappa"]) == 0.0


def test_tiny_jax_organos_wm_50m_preserves_strict_eot_document_isolation():
    """Criterion 4: changing doc-1 tokens before EOT produces zero post-EOT diff in hidden states and Limbic state."""
    cfg = _jax_preset_cfg(ORGANOS_PRESET, **TINY_JAX_STRUCTURAL_SCALE)
    params, aux_state = init_model(jax.random.PRNGKey(110), cfg)
    params = _wake_jax_zero_init_pathways(params, cfg, key=jax.random.PRNGKey(111), wake_wm_routers=True)

    eot_pos = 6
    x_no_eot_1 = jax.random.randint(jax.random.PRNGKey(112), (2, cfg.seq_len), 1, cfg.vocab_size)
    x_no_eot_2 = x_no_eot_1.at[:, :eot_pos].set(((x_no_eot_1[:, :eot_pos] + 7) % (cfg.vocab_size - 2)) + 1)

    # Positive control: without EOT, mutating earlier tokens changes later hidden states and final Limbic state.
    h_no1, u_no1, _ = forward_hidden(x_no_eot_1, params, aux_state, cfg)
    h_no2, u_no2, _ = forward_hidden(x_no_eot_2, params, aux_state, cfg)
    assert float(jnp.max(jnp.abs(h_no1[:, eot_pos + 1 :, :] - h_no2[:, eot_pos + 1 :, :]))) > 1e-4
    assert u_no1 is not None and u_no2 is not None
    assert float(jnp.max(jnp.abs(u_no1 - u_no2))) > 1e-4

    # With EOT at eot_pos, mutating doc-1 changes doc-1 states while keeping doc-2 and final Limbic state isolated.
    x_e1 = x_no_eot_1.at[:, eot_pos].set(cfg.eot_id)
    x_e2 = x_no_eot_2.at[:, eot_pos].set(cfg.eot_id)
    he1, ue1, _ = forward_hidden(x_e1, params, aux_state, cfg)
    he2, ue2, _ = forward_hidden(x_e2, params, aux_state, cfg)

    assert float(jnp.max(jnp.abs(he1[:, :eot_pos, :] - he2[:, :eot_pos, :]))) > 1e-4
    post_eot_diff = float(jnp.max(jnp.abs(he1[:, eot_pos + 1 :, :] - he2[:, eot_pos + 1 :, :])))
    assert post_eot_diff < 1e-5, f"post-EOT hidden state leaked across EOT: max_diff={post_eot_diff}"
    assert ue1 is not None and ue2 is not None
    limbic_diff = float(jnp.max(jnp.abs(ue1 - ue2)))
    assert limbic_diff < 1e-5, f"Limbic carried state leaked across EOT: max_diff={limbic_diff}"


def test_torch_train_cli_accepts_organos_wm_50m_and_control_wm_50m(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Criterion 4: PyTorch train.py CLI accepts `--presets organos_wm_50m control_wm_50m` and runs cleanly."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.random.default_rng(120).integers(1, TINY_TORCH_SCALE["vocab_size"], size=4096, dtype=np.uint16).tofile(
        data_dir / "shard_0000.bin"
    )

    real_run_preset = torch_train_mod.run_preset
    results: list[dict] = []

    def _run_preset_at_tiny_scale(preset, *args, **kwargs):
        kwargs["cfg_overrides"] = {**(kwargs.get("cfg_overrides") or {}), **TINY_TORCH_SCALE}
        results.append(real_run_preset(preset, *args, **kwargs))
        return results[-1]

    monkeypatch.setattr(torch_train_mod, "run_preset", _run_preset_at_tiny_scale)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(tmp_path / "out"),
            "--presets",
            ORGANOS_PRESET,
            CONTROL_PRESET,
            "--bench-only",
            "--batch-size",
            "2",
            "--micro-batch-size",
            "1",
        ],
    )

    try:
        torch_train_mod.main()
    except SystemExit as exc:
        pytest.fail(f"train.py CLI rejected --presets {ORGANOS_PRESET} {CONTROL_PRESET} (exit code {exc.code})")

    assert [r["preset"] for r in results] == [ORGANOS_PRESET, CONTROL_PRESET]
    assert results[0]["nan_free"] is True
    assert results[1]["nan_free"] is True
    assert "limbic" in results[0]["params"] and "wm_pool" in results[0]["params"]
    assert "limbic" not in results[1]["params"] and "wm_pool" not in results[1]["params"]
