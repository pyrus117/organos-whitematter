"""Guard & contract tests for story `fix-resume-cfg-mismatch` (STORIES.md).

Fault class guarded:
    Resuming a checkpoint under an active `WMTorchConfig` whose semantic parameter-interpretation
    fields differ from `ck["cfg"]` saved in the checkpoint silently changes what loaded parameter
    tensors mean (first instance: `limbic_kappa_bound` clamp <-> smooth silently turning raw
    `lif_kappa=3.5` into `11.678` or clamping raw `-1.224` to `1.0`).

Criterion 1:
    `validate_resume_cfg(saved_cfg, active_cfg)` and `train.run_preset(..., resume=True)` validate
    every semantic field in `SEMANTIC_RESUME_FIELDS` (defaulting keys omitted by legacy `ck["cfg"]`
    dicts to `WMTorchConfig`'s dataclass default) and raise `ValueError` naming every mismatched
    field before loading weights.
Criterion 2:
    Resuming when all semantic fields match — including legacy checkpoints omitting newer semantic
    keys such as `limbic_kappa_bound` resumed under the default (`"clamp"`), and allowed runtime
    overrides (`seq_len`, `rope_base`, `kv_evict_train_frac`, `kv_evict_anneal_start`,
    `moe_bias_lr`, `moe_chunk_tokens`, `moe_cap_factor`, `ce_chunk_tokens`, `grad_checkpoint`,
    `compute_dtype`, `wm_nograd_passes`, `wm_grad_passes`) — succeeds cleanly.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from organos_wm_torch import train as train_mod
from organos_wm_torch.config import (
    SEMANTIC_RESUME_FIELDS,
    WMTorchConfig,
    WMTorchTrainConfig,
    get_preset_config,
    validate_resume_cfg,
)
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers

KAPPA_MIN = 1.0
KAPPA_MAX = 12.0
KAPPA_SPAN = KAPPA_MAX - KAPPA_MIN
INIT_EFF_KAPPA = 3.5
SMOOTH_INIT_RAW = math.log((INIT_EFF_KAPPA - KAPPA_MIN) / (KAPPA_MAX - INIT_EFF_KAPPA))

# Independently derived from STORIES.md (`fix-resume-cfg-mismatch` Criterion 1 & settled contract).
EXPECTED_SEMANTIC_FIELDS: tuple[str, ...] = (
    "limbic_kappa_bound",
    "limbic_mode",
    "limbic_tap",
    "kv_mode",
    "attn_mode",
    "wide_mode",
    "wide_use_wm_kv",
    "diffusion_mode",
    "use_limbic",
    "use_bigram_hash",
    "use_interoception",
    "logit_softcap",
    "qk_gain_max",
)

# Each semantic field paired with its WMTorchConfig default and a distinct valid value.
SEMANTIC_FIELD_MISMATCH_CASES: list[tuple[str, Any, Any]] = [
    ("limbic_kappa_bound", "clamp", "smooth"),
    ("limbic_kappa_bound", "smooth", "clamp"),
    ("limbic_mode", "gated_lif", "linear"),
    ("limbic_tap", "post_loop", "prelude"),
    ("kv_mode", "cyclic_wm", "ff_wm"),
    ("kv_mode", "ff_wm", "standard"),
    ("attn_mode", "gqa", "msa2_shared_kv"),
    ("wide_mode", "moe", "dense_wide"),
    ("wide_mode", "moe", "uniform"),
    ("wide_use_wm_kv", True, False),
    ("diffusion_mode", "none", "block_mdlm"),
    ("use_limbic", True, False),
    ("use_bigram_hash", True, False),
    ("use_interoception", False, True),
    ("logit_softcap", 30.0, 15.0),
    ("logit_softcap", 30.0, 0.0),
    ("qk_gain_max", 4.0, 8.0),
]

# One non-default valid value per semantic field (for legacy missing-key defaulting tests).
SEMANTIC_NON_DEFAULT_VALUE: dict[str, Any] = {
    "limbic_kappa_bound": "smooth",
    "limbic_mode": "linear",
    "limbic_tap": "prelude",
    "kv_mode": "ff_wm",
    "attn_mode": "msa2_shared_kv",
    "wide_mode": "dense_wide",
    "wide_use_wm_kv": False,
    "diffusion_mode": "block_mdlm",
    "use_limbic": False,
    "use_bigram_hash": False,
    "use_interoception": True,
    "logit_softcap": 15.0,
    "qk_gain_max": 8.0,
}

# Allowed runtime overrides from the settled contract (must NOT raise on resume).
ALLOWED_RUNTIME_OVERRIDES: dict[str, Any] = {
    "seq_len": 8192,
    "rope_base": 2000000.0,
    "kv_evict_train_frac": 0.0,
    "kv_evict_anneal_start": 0.5,
    "moe_bias_lr": 0.0,
    "moe_chunk_tokens": 4096,
    "moe_cap_factor": 1.5,
    "ce_chunk_tokens": 512,
    "grad_checkpoint": False,
    "compute_dtype": "float32",
    "wm_nograd_passes": 2,
    "wm_grad_passes": 2,
}

TINY_SCALE: dict[str, Any] = dict(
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
    wm_cyclic_groups=4,
    n_wide_cortex=2,
    wide_n_experts=4,
    wide_top_k=2,
    wide_expert_dim=16,
    wide_shared_dim=32,
    moe_chunk_tokens=16,
    ce_chunk_tokens=16,
    compute_dtype="float32",
    grad_checkpoint=False,
)


def _smooth_ref(raw: float) -> float:
    return KAPPA_MIN + KAPPA_SPAN / (1.0 + math.exp(-raw))


def _make_doc_corpus(path: Path, *, vocab_size: int = 64, doc_len: int = 64, n_docs: int = 24, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    for _ in range(n_docs):
        parts.append(rng.integers(1, vocab_size, size=doc_len, dtype=np.uint16))
        parts.append(np.array([0], dtype=np.uint16))
    np.concatenate(parts).tofile(path)


def _make_tiny_data_dir(tmp_path: Path, *, seed: int = 7) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    _make_doc_corpus(data_dir / "shard_0000.bin", doc_len=64, n_docs=40, seed=seed)
    _make_doc_corpus(data_dir / "val_fineweb.bin", doc_len=64, n_docs=16, seed=seed + 1)
    return data_dir


def _tiny_train_cfg(*, total_steps: int = 2, batch_size: int = 2, micro_batch_size: int = 2, seed: int = 0) -> WMTorchTrainConfig:
    return WMTorchTrainConfig(
        seed=seed,
        batch_size=batch_size,
        micro_batch_size=micro_batch_size,
        peak_lr=0.002,
        warmup_steps=1,
        total_steps=total_steps,
        midpoint_eval_step=0,
        log_every=1,
        ckpt_every=0,
        eval_batches_per_domain=1,
        eval_batch_size=2,
    )


def _save_rolling_ckpt(
    out_dir: Path,
    preset: str,
    cfg: WMTorchConfig,
    tcfg: WMTorchTrainConfig,
    *,
    step: int = 1,
    raw_lif_kappa: float | None = None,
    drop_cfg_keys: tuple[str, ...] = (),
    seed: int = 101,
) -> Path:
    """Write a rolling checkpoint with the exact schema of `train.py` (lines 764-775)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = OrganosWMModel(cfg)
    if raw_lif_kappa is not None and model.limbic is not None and hasattr(model.limbic, "lif_kappa"):
        with torch.no_grad():
            model.limbic.lif_kappa.fill_(raw_lif_kappa)
    opts = build_optimizers(model, tcfg)
    cfg_dict = cfg.to_dict()
    for key in drop_cfg_keys:
        cfg_dict.pop(key, None)
    history = [{"step": step, "lr": tcfg.peak_lr}] if step > 0 else []
    ckpt_path = out_dir / f"latest_{preset}.pt"
    torch.save(
        {
            "step": step,
            "preset": preset,
            "cfg": cfg_dict,
            "model": model.state_dict(),
            "opts": [o.state_dict() for o in opts],
            "skips": 0,
            "mid_eval": None,
            "history": history,
        },
        ckpt_path,
    )
    return ckpt_path


# --------------------------------------------------------------------------- Part 1: validate_resume_cfg contract


def test_semantic_resume_fields_contract_and_validator_enforces_listed_fields():
    """Criterion 1: SEMANTIC_RESUME_FIELDS lists all 13 required fields, no runtime fields, and is enforced."""
    assert isinstance(SEMANTIC_RESUME_FIELDS, tuple)
    assert set(EXPECTED_SEMANTIC_FIELDS).issubset(SEMANTIC_RESUME_FIELDS)
    assert set(ALLOWED_RUNTIME_OVERRIDES).isdisjoint(SEMANTIC_RESUME_FIELDS)
    defaults = WMTorchConfig()
    for field_name in SEMANTIC_RESUME_FIELDS:
        assert hasattr(defaults, field_name), f"SEMANTIC_RESUME_FIELDS entry {field_name!r} is not on WMTorchConfig"

    saved = WMTorchConfig(limbic_kappa_bound="clamp")
    active = WMTorchConfig(limbic_kappa_bound="smooth")
    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(saved.to_dict(), active)
    assert "limbic_kappa_bound" in str(exc_info.value)


@pytest.mark.parametrize("saved_as_dict", [True, False], ids=["dict", "dataclass"])
@pytest.mark.parametrize(
    "field_name, saved_val, active_val",
    SEMANTIC_FIELD_MISMATCH_CASES,
    ids=[f"{f}:{s}->{a}" for f, s, a in SEMANTIC_FIELD_MISMATCH_CASES],
)
def test_validate_resume_cfg_rejects_each_semantic_field_mismatch(
    field_name: str,
    saved_val: Any,
    active_val: Any,
    saved_as_dict: bool,
):
    """Criterion 1: mismatch on any single semantic field raises ValueError naming that field (and no unrelated ones)."""
    base = WMTorchConfig()
    saved_cfg = replace(base, **{field_name: saved_val})
    active_cfg = replace(base, **{field_name: active_val})
    saved_arg: dict[str, Any] | WMTorchConfig = saved_cfg.to_dict() if saved_as_dict else saved_cfg

    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(saved_arg, active_cfg)

    msg = str(exc_info.value)
    assert field_name in msg, f"ValueError message did not name mismatched field {field_name!r}: {msg!r}"
    for other in EXPECTED_SEMANTIC_FIELDS:
        if other != field_name:
            assert other not in msg, f"ValueError message falsely named matching field {other!r}: {msg!r}"


@pytest.mark.parametrize("saved_as_dict", [True, False], ids=["dict", "dataclass"])
def test_validate_resume_cfg_reports_every_mismatched_field_together(saved_as_dict: bool):
    """Criterion 1: multiple semantic mismatches are ALL named in a single ValueError (not fail-fast on first)."""
    mismatches = {
        "limbic_kappa_bound": "smooth",
        "kv_mode": "ff_wm",
        "logit_softcap": 15.0,
        "use_interoception": True,
    }
    saved_cfg = WMTorchConfig()
    active_cfg = replace(saved_cfg, **mismatches)
    saved_arg: dict[str, Any] | WMTorchConfig = saved_cfg.to_dict() if saved_as_dict else saved_cfg

    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(saved_arg, active_cfg)

    msg = str(exc_info.value)
    for field_name in mismatches:
        assert field_name in msg, f"Missing mismatched field {field_name!r} in ValueError: {msg!r}"
    for other in EXPECTED_SEMANTIC_FIELDS:
        if other not in mismatches:
            assert other not in msg, f"Falsely named matching field {other!r} in ValueError: {msg!r}"


@pytest.mark.parametrize("saved_as_dict", [True, False], ids=["dict", "dataclass"])
@pytest.mark.parametrize("preset", ["ff_250m_16exp", "organos_wm_1b", "control_wm_1b", "msa2_ff_wm_85m"])
def test_validate_resume_cfg_accepts_matching_presets(preset: str, saved_as_dict: bool):
    """Criterion 2: identical semantic configs across presets validate cleanly."""
    cfg = get_preset_config(preset)
    saved_arg: dict[str, Any] | WMTorchConfig = cfg.to_dict() if saved_as_dict else cfg
    assert validate_resume_cfg(saved_arg, cfg) is None


@pytest.mark.parametrize("saved_as_dict", [True, False], ids=["dict", "dataclass"])
@pytest.mark.parametrize(
    "field_name, override_val",
    list(ALLOWED_RUNTIME_OVERRIDES.items()),
    ids=list(ALLOWED_RUNTIME_OVERRIDES.keys()),
)
def test_validate_resume_cfg_allows_each_runtime_override_individually(
    field_name: str,
    override_val: Any,
    saved_as_dict: bool,
):
    """Criterion 2: each allowed runtime field may differ between saved_cfg and active_cfg without error."""
    saved_cfg = WMTorchConfig()
    assert getattr(saved_cfg, field_name) != override_val, f"test fixture must actually change {field_name}"
    active_cfg = replace(saved_cfg, **{field_name: override_val})
    saved_arg: dict[str, Any] | WMTorchConfig = saved_cfg.to_dict() if saved_as_dict else saved_cfg

    assert validate_resume_cfg(saved_arg, active_cfg) is None


@pytest.mark.parametrize("saved_as_dict", [True, False], ids=["dict", "dataclass"])
def test_validate_resume_cfg_allows_all_runtime_overrides_simultaneously(saved_as_dict: bool):
    """Criterion 2: changing every allowed runtime field at once succeeds when semantic fields match."""
    saved_cfg = get_preset_config("organos_wm_1b")
    active_cfg = replace(saved_cfg, **ALLOWED_RUNTIME_OVERRIDES)
    saved_arg: dict[str, Any] | WMTorchConfig = saved_cfg.to_dict() if saved_as_dict else saved_cfg

    assert validate_resume_cfg(saved_arg, active_cfg) is None


def test_validate_resume_cfg_rejects_semantic_mismatch_alongside_allowed_runtime_overrides():
    """Criteria 1 & 2: when both allowed runtime overrides and semantic mismatches occur, only semantic fields are named."""
    saved_cfg = WMTorchConfig()
    active_cfg = replace(
        saved_cfg,
        **ALLOWED_RUNTIME_OVERRIDES,
        limbic_kappa_bound="smooth",
        qk_gain_max=8.0,
    )

    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(saved_cfg.to_dict(), active_cfg)

    msg = str(exc_info.value)
    assert "limbic_kappa_bound" in msg and "qk_gain_max" in msg
    for runtime_field in ALLOWED_RUNTIME_OVERRIDES:
        assert runtime_field not in msg, f"Allowed runtime field {runtime_field!r} wrongly reported in {msg!r}"
    for semantic_field in EXPECTED_SEMANTIC_FIELDS:
        if semantic_field not in ("limbic_kappa_bound", "qk_gain_max"):
            assert semantic_field not in msg, f"Matching semantic field {semantic_field!r} wrongly reported in {msg!r}"


def test_validate_resume_cfg_legacy_missing_limbic_kappa_bound_defaults_to_clamp():
    """Criteria 1 & 2: legacy dict omitting limbic_kappa_bound matches 'clamp' and rejects 'smooth'."""
    legacy_dict = get_preset_config("ff_250m_16exp").to_dict()
    legacy_dict.pop("limbic_kappa_bound")

    active_clamp = get_preset_config("ff_250m_16exp", limbic_kappa_bound="clamp")
    assert validate_resume_cfg(legacy_dict, active_clamp) is None

    active_smooth = get_preset_config("ff_250m_16exp", limbic_kappa_bound="smooth")
    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(legacy_dict, active_smooth)
    msg = str(exc_info.value)
    assert "limbic_kappa_bound" in msg
    for other in EXPECTED_SEMANTIC_FIELDS:
        if other != "limbic_kappa_bound":
            assert other not in msg


@pytest.mark.parametrize("field_name", EXPECTED_SEMANTIC_FIELDS)
def test_validate_resume_cfg_legacy_missing_any_semantic_key_uses_dataclass_default(field_name: str):
    """Criteria 1 & 2: omitting ANY semantic key in saved_cfg defaults to WMTorchConfig's dataclass default."""
    defaults = WMTorchConfig()
    legacy_dict = defaults.to_dict()
    legacy_dict.pop(field_name)

    # Active config matches dataclass default -> passes.
    assert validate_resume_cfg(legacy_dict, defaults) is None

    # Active config diverges from dataclass default -> raises ValueError naming that field.
    non_default = SEMANTIC_NON_DEFAULT_VALUE[field_name]
    assert getattr(defaults, field_name) != non_default
    active_non_default = replace(defaults, **{field_name: non_default})
    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg(legacy_dict, active_non_default)
    msg = str(exc_info.value)
    assert field_name in msg
    for other in EXPECTED_SEMANTIC_FIELDS:
        if other != field_name:
            assert other not in msg


def test_validate_resume_cfg_empty_legacy_dict_defaults_all_semantic_fields():
    """Criteria 1 & 2: completely empty legacy saved_cfg dict matches default WMTorchConfig and names only non-defaults."""
    assert validate_resume_cfg({}, WMTorchConfig()) is None

    active = WMTorchConfig(limbic_kappa_bound="smooth", use_interoception=True, logit_softcap=15.0)
    with pytest.raises(ValueError) as exc_info:
        validate_resume_cfg({}, active)
    msg = str(exc_info.value)
    for expected_mismatch in ("limbic_kappa_bound", "use_interoception", "logit_softcap"):
        assert expected_mismatch in msg
    for other in EXPECTED_SEMANTIC_FIELDS:
        if other not in ("limbic_kappa_bound", "use_interoception", "logit_softcap"):
            assert other not in msg


def test_validate_resume_cfg_numeric_semantic_fields_int_float_equivalence_and_delta():
    """Criterion 1 & 2 boundary: int/float equal values (30 vs 30.0) match; small numeric diffs reject."""
    active = WMTorchConfig(logit_softcap=30.0, qk_gain_max=4.0)
    saved_int = active.to_dict()
    saved_int["logit_softcap"] = 30
    saved_int["qk_gain_max"] = 4
    assert validate_resume_cfg(saved_int, active) is None

    saved_diff_cap = active.to_dict()
    saved_diff_cap["logit_softcap"] = 30.5
    with pytest.raises(ValueError) as exc_cap:
        validate_resume_cfg(saved_diff_cap, active)
    assert "logit_softcap" in str(exc_cap.value) and "qk_gain_max" not in str(exc_cap.value)

    saved_diff_qk = active.to_dict()
    saved_diff_qk["qk_gain_max"] = 4.25
    with pytest.raises(ValueError) as exc_qk:
        validate_resume_cfg(saved_diff_qk, active)
    assert "qk_gain_max" in str(exc_qk.value) and "logit_softcap" not in str(exc_qk.value)


# --------------------------------------------------------------------------- Part 2: end-to-end train.run_preset guards


@pytest.mark.parametrize(
    "saved_bound, active_bound, raw_kappa",
    [
        ("clamp", "smooth", 3.5),
        ("smooth", "clamp", SMOOTH_INIT_RAW),
    ],
    ids=["clamp_to_smooth", "smooth_to_clamp"],
)
def test_run_preset_resume_rejects_limbic_kappa_bound_mismatch(
    saved_bound: str,
    active_bound: str,
    raw_kappa: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 1 (guard): run_preset(resume=True) rejects clamp<->smooth mismatch with ValueError and preserves ckpt."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=60)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=60)

    saved_cfg = get_preset_config("ff_250m_16exp", **{**TINY_SCALE, "limbic_kappa_bound": saved_bound})
    ckpt_path = _save_rolling_ckpt(
        out_dir, "ff_250m_16exp", saved_cfg, tcfg, step=1, raw_lif_kappa=raw_kappa, seed=60
    )

    with pytest.raises(ValueError) as exc_info:
        train_mod.run_preset(
            "ff_250m_16exp",
            data_dir,
            out_dir,
            tcfg,
            cfg_overrides={**TINY_SCALE, "limbic_kappa_bound": active_bound},
            resume=True,
        )

    assert "limbic_kappa_bound" in str(exc_info.value)
    assert ckpt_path.exists(), "rolling checkpoint should remain intact when resume validation fails"
    assert not (out_dir / "final_ff_250m_16exp_bf16.pt").exists()
    assert not (out_dir / "results_ff_250m_16exp.json").exists()


def test_run_preset_resume_rejects_legacy_checkpoint_missing_kappa_bound_under_smooth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 1 (guard): pre-Story-2 checkpoint omitting limbic_kappa_bound fails resume under organos_wm_1b ('smooth')."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=61)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=61)

    legacy_cfg = get_preset_config("organos_wm_1b", **{**TINY_SCALE, "limbic_kappa_bound": "clamp"})
    ckpt_path = _save_rolling_ckpt(
        out_dir,
        "organos_wm_1b",
        legacy_cfg,
        tcfg,
        step=1,
        raw_lif_kappa=3.5,
        drop_cfg_keys=("limbic_kappa_bound",),
        seed=61,
    )

    with pytest.raises(ValueError) as exc_info:
        train_mod.run_preset(
            "organos_wm_1b",
            data_dir,
            out_dir,
            tcfg,
            cfg_overrides=TINY_SCALE,
            resume=True,
        )

    assert "limbic_kappa_bound" in str(exc_info.value)
    assert ckpt_path.exists()
    assert not (out_dir / "final_organos_wm_1b_bf16.pt").exists()
    assert not (out_dir / "results_organos_wm_1b.json").exists()


@pytest.mark.parametrize(
    "field_name, saved_extra, active_extra",
    [
        ("logit_softcap", {"logit_softcap": 30.0}, {"logit_softcap": 15.0}),
        ("qk_gain_max", {"qk_gain_max": 4.0}, {"qk_gain_max": 8.0}),
        ("limbic_tap", {"limbic_tap": "post_loop"}, {"limbic_tap": "prelude"}),
        ("limbic_mode", {"limbic_mode": "gated_lif"}, {"limbic_mode": "linear"}),
        ("kv_mode", {"kv_mode": "cyclic_wm"}, {"kv_mode": "ff_wm"}),
    ],
    ids=["logit_softcap", "qk_gain_max", "limbic_tap", "limbic_mode", "kv_mode"],
)
def test_run_preset_resume_rejects_other_semantic_mismatches_before_weight_load(
    field_name: str,
    saved_extra: dict[str, Any],
    active_extra: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 1 (guard): run_preset validates the full semantic fault class BEFORE load_state_dict."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=62)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=62)

    saved_cfg = get_preset_config("ff_250m_16exp", **{**TINY_SCALE, **saved_extra})
    ckpt_path = _save_rolling_ckpt(out_dir, "ff_250m_16exp", saved_cfg, tcfg, step=1, seed=62)

    with pytest.raises(ValueError) as exc_info:
        train_mod.run_preset(
            "ff_250m_16exp",
            data_dir,
            out_dir,
            tcfg,
            cfg_overrides={**TINY_SCALE, **active_extra},
            resume=True,
        )

    assert field_name in str(exc_info.value)
    assert ckpt_path.exists()
    assert not (out_dir / "final_ff_250m_16exp_bf16.pt").exists()
    assert not (out_dir / "results_ff_250m_16exp.json").exists()


def test_run_preset_resume_reports_multiple_semantic_mismatches_in_one_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 1 (guard): run_preset(resume=True) reports every mismatched semantic field in one ValueError."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=63)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=63)

    saved_cfg = get_preset_config(
        "ff_250m_16exp",
        **{**TINY_SCALE, "limbic_kappa_bound": "clamp", "logit_softcap": 30.0, "qk_gain_max": 4.0},
    )
    ckpt_path = _save_rolling_ckpt(out_dir, "ff_250m_16exp", saved_cfg, tcfg, step=1, seed=63)

    with pytest.raises(ValueError) as exc_info:
        train_mod.run_preset(
            "ff_250m_16exp",
            data_dir,
            out_dir,
            tcfg,
            cfg_overrides={**TINY_SCALE, "limbic_kappa_bound": "smooth", "logit_softcap": 15.0, "qk_gain_max": 8.0},
            resume=True,
        )

    msg = str(exc_info.value)
    for field_name in ("limbic_kappa_bound", "logit_softcap", "qk_gain_max"):
        assert field_name in msg, f"Expected {field_name!r} in ValueError: {msg!r}"
    assert ckpt_path.exists()
    assert not (out_dir / "final_ff_250m_16exp_bf16.pt").exists()


# --------------------------------------------------------------------------- Part 3: end-to-end Criterion 2 characterization


@pytest.mark.parametrize(
    "preset, bound, raw_kappa, expected_eff_kappa",
    [
        ("ff_250m_16exp", "clamp", 7.1, 7.1),
        ("organos_wm_1b", "smooth", 2.0, _smooth_ref(2.0)),
    ],
    ids=["matching_clamp", "matching_smooth"],
)
def test_run_preset_resume_succeeds_when_semantic_cfg_matches(
    preset: str,
    bound: str,
    raw_kappa: float,
    expected_eff_kappa: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 2: matching clamp->clamp and smooth->smooth resumes load weights cleanly and continue from saved step."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=70)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=70)

    overrides = {**TINY_SCALE, "limbic_kappa_bound": bound}
    cfg = get_preset_config(preset, **overrides)
    ckpt_path = _save_rolling_ckpt(out_dir, preset, cfg, tcfg, step=1, raw_lif_kappa=raw_kappa, seed=70)

    res = train_mod.run_preset(
        preset,
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides=overrides,
        resume=True,
    )

    assert len(res["history"]) == 2
    assert res["history"][0]["step"] == 1
    assert res["history"][1]["step"] == 2
    assert res["history"][1]["lif_kappa"] == pytest.approx(expected_eff_kappa, abs=1e-4)
    assert not ckpt_path.exists()
    assert (out_dir / f"final_{preset}_bf16.pt").exists()


def test_run_preset_resume_succeeds_for_legacy_checkpoint_missing_kappa_bound_under_clamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 2: pre-Story-2 checkpoint omitting limbic_kappa_bound resumes cleanly under default 'clamp'."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=71)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=71)

    legacy_cfg = get_preset_config("ff_250m_16exp", **TINY_SCALE)
    assert legacy_cfg.limbic_kappa_bound == "clamp"
    ckpt_path = _save_rolling_ckpt(
        out_dir,
        "ff_250m_16exp",
        legacy_cfg,
        tcfg,
        step=1,
        raw_lif_kappa=7.1,
        drop_cfg_keys=("limbic_kappa_bound",),
        seed=71,
    )

    res = train_mod.run_preset(
        "ff_250m_16exp",
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides=TINY_SCALE,
        resume=True,
    )

    assert len(res["history"]) == 2
    assert res["history"][1]["step"] == 2
    assert res["history"][1]["lif_kappa"] == pytest.approx(7.1, abs=1e-4)
    assert not ckpt_path.exists()
    assert (out_dir / "final_ff_250m_16exp_bf16.pt").exists()


def test_run_preset_resume_succeeds_with_allowed_runtime_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Criterion 2: changing allowed runtime fields on resume succeeds and uses the active runtime settings."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=72)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=2, seed=72)

    saved_overrides = {
        **TINY_SCALE,
        "seq_len": 16,
        "rope_base": 10000.0,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 16,
        "moe_cap_factor": 1.35,
        "ce_chunk_tokens": 16,
        "grad_checkpoint": False,
    }
    active_overrides = {
        **TINY_SCALE,
        "seq_len": 32,
        "rope_base": 50000.0,
        "kv_evict_train_frac": 0.0,
        "kv_evict_anneal_start": 0.5,
        "moe_bias_lr": 0.002,
        "moe_chunk_tokens": 32,
        "moe_cap_factor": 1.5,
        "ce_chunk_tokens": 32,
        "grad_checkpoint": True,
    }

    saved_cfg = get_preset_config("ff_250m_16exp", **saved_overrides)
    ckpt_path = _save_rolling_ckpt(
        out_dir, "ff_250m_16exp", saved_cfg, tcfg, step=1, raw_lif_kappa=6.25, seed=72
    )

    res = train_mod.run_preset(
        "ff_250m_16exp",
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides=active_overrides,
        resume=True,
    )

    assert len(res["history"]) == 2
    assert res["history"][1]["step"] == 2
    assert res["history"][1]["lif_kappa"] == pytest.approx(6.25, abs=1e-4)
    assert res["cfg"]["seq_len"] == 32
    assert res["cfg"]["rope_base"] == 50000.0
    assert res["cfg"]["kv_evict_train_frac"] == 0.0
    assert res["cfg"]["kv_evict_anneal_start"] == 0.5
    assert res["cfg"]["moe_bias_lr"] == 0.002
    assert res["cfg"]["moe_chunk_tokens"] == 32
    assert res["cfg"]["moe_cap_factor"] == 1.5
    assert res["cfg"]["ce_chunk_tokens"] == 32
    assert res["cfg"]["grad_checkpoint"] is True
    assert not ckpt_path.exists()
    assert (out_dir / "final_ff_250m_16exp_bf16.pt").exists()


def test_run_preset_with_resume_false_ignores_mismatched_rolling_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Boundary: resume=False starts fresh and does not fail on a stale mismatched latest_*.pt on disk."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _make_tiny_data_dir(tmp_path, seed=73)
    out_dir = tmp_path / "out"
    tcfg = _tiny_train_cfg(total_steps=1, seed=73)

    stale_cfg = get_preset_config("ff_250m_16exp", **{**TINY_SCALE, "limbic_kappa_bound": "clamp"})
    _save_rolling_ckpt(out_dir, "ff_250m_16exp", stale_cfg, tcfg, step=1, raw_lif_kappa=9.5, seed=73)

    res = train_mod.run_preset(
        "ff_250m_16exp",
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides={**TINY_SCALE, "limbic_kappa_bound": "smooth"},
        resume=False,
    )

    assert len(res["history"]) == 1
    assert res["history"][0]["step"] == 1
    assert res["cfg"]["limbic_kappa_bound"] == "smooth"
    assert res["history"][0]["lif_kappa"] == pytest.approx(INIT_EFF_KAPPA, abs=1e-4)
