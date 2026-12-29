"""Acceptance & guard tests for story `lif-kappa-smooth-and-moe-min` (STORIES.md).

Criterion 1: `WMTorchConfig.limbic_kappa_bound` ("clamp" default, "smooth" differentiable bijection
    into (1.0, 12.0) initialized to effective 3.5 within 1e-4, ValueError on unknown values,
    `PRESETS["organos_wm_1b"]` sets "smooth", backward compatibility with legacy checkpoints).
Criterion 2: Shared `effective_lif_kappa(raw_kappa, bound="clamp")` in `organos_wm_torch.limbic`
    used identically by `CriticalGatedLIFLimbic.forward`, `theme_from_carried_state`,
    `train.run_criticality_probe`, and `long_context.eval_limbic_criticality_at_lengths`, plus
    `"limbic_kappa"` emitted in `aux` for `limbic_mode == "gated_lif"` (omitted for `"linear"`).
Criterion 3: `train.py` step logging and `history` compute `moe_min` / `moe_min_load_rel` as the
    minimum relative expert load across ALL `wide_loads_l0..l{n_wide_cortex-1}` layers, and emit
    `kap=<val>` in the log line and `"lif_kappa"` in `history` whenever `"limbic_kappa"` is present
    in `last_diags`.
Criterion 4: Guard/characterization test ensuring `OrganosWMModel.update_moe_biases_` leaves every
    `moe_bias` buffer detached (`requires_grad=False`, `grad_fn is None`) even when given
    non-detached load tensors requiring grad.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from organos_wm_torch import train as train_mod
from organos_wm_torch.config import PRESETS, WMTorchConfig, WMTorchTrainConfig, get_preset_config
from organos_wm_torch.limbic import CriticalGatedLIFLimbic, effective_lif_kappa, limbic_state_dim
from organos_wm_torch.long_context import eval_limbic_criticality_at_lengths, load_weights_from_final_bf16
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers

KAPPA_MIN = 1.0
KAPPA_MAX = 12.0
KAPPA_SPAN = KAPPA_MAX - KAPPA_MIN
INIT_EFF_KAPPA = 3.5
SMOOTH_INIT_RAW = math.log((INIT_EFF_KAPPA - KAPPA_MIN) / (KAPPA_MAX - INIT_EFF_KAPPA))

TINY_SCALE = dict(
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


def _require_kappa_bound_field() -> None:
    assert hasattr(WMTorchConfig(), "limbic_kappa_bound"), "WMTorchConfig has no limbic_kappa_bound field"


def _smooth_ref(raw: float) -> float:
    return KAPPA_MIN + KAPPA_SPAN / (1.0 + math.exp(-raw))


def _smooth_grad_ref(raw: float) -> float:
    s = 1.0 / (1.0 + math.exp(-raw))
    return KAPPA_SPAN * s * (1.0 - s)


def _tiny_cfg(preset: str = "ff_250m_16exp", **overrides) -> WMTorchConfig:
    if "limbic_kappa_bound" in overrides:
        _require_kappa_bound_field()
    return get_preset_config(preset, **{**TINY_SCALE, **overrides})


def _make_doc_corpus(path: Path, *, vocab_size: int = 64, doc_len: int = 48, n_docs: int = 24, seed: int = 7) -> None:
    """Write EOT-delimited synthetic uint16 documents long enough for both val windows and criticality probes."""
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
    _make_doc_corpus(data_dir / "val_fineweb.bin", doc_len=48, n_docs=16, seed=seed + 1)
    return data_dir


def _tiny_train_cfg(*, total_steps: int = 1, batch_size: int = 2, micro_batch_size: int = 1, seed: int = 0) -> WMTorchTrainConfig:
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


def _save_step0_resume_ckpt(
    out_dir: Path,
    preset: str,
    cfg: WMTorchConfig,
    model: OrganosWMModel,
    tcfg: WMTorchTrainConfig,
) -> Path:
    """Write a step-0 rolling checkpoint so `run_preset(..., resume=True)` starts from controlled model state."""
    out_dir.mkdir(parents=True, exist_ok=True)
    opts = build_optimizers(model, tcfg)
    ckpt_path = out_dir / f"latest_{preset}.pt"
    torch.save(
        {
            "step": 0,
            "preset": preset,
            "cfg": cfg.to_dict(),
            "model": model.state_dict(),
            "opts": [o.state_dict() for o in opts],
            "skips": 0,
            "mid_eval": None,
            "history": [],
        },
        ckpt_path,
    )
    return ckpt_path


def _extract_step_log_lines(stdout: str, preset: str) -> list[str]:
    prefix = f"[{preset}] step "
    return [line.strip() for line in stdout.splitlines() if prefix in line]


# --------------------------------------------------------------------------- Criterion 1: config, bounds & init


def test_config_defaults_limbic_kappa_bound_to_clamp():
    """Criterion 1: WMTorchConfig defaults limbic_kappa_bound to 'clamp' and legacy presets inherit 'clamp'."""
    _require_kappa_bound_field()
    cfg = WMTorchConfig()
    assert type(cfg.limbic_kappa_bound) is str and cfg.limbic_kappa_bound == "clamp"
    for legacy_preset in ("apex_250m_16exp", "ff_250m_16exp", "apex_250m_64exp"):
        assert get_preset_config(legacy_preset).limbic_kappa_bound == "clamp", legacy_preset


def test_organos_wm_1b_preset_sets_smooth_limbic_kappa_bound():
    """Criterion 1: PRESETS['organos_wm_1b'] explicitly sets limbic_kappa_bound='smooth'."""
    assert PRESETS["organos_wm_1b"].get("limbic_kappa_bound") == "smooth"
    _require_kappa_bound_field()
    cfg = get_preset_config("organos_wm_1b")
    assert cfg.limbic_kappa_bound == "smooth"


@pytest.mark.parametrize("bad_bound", ["", "CLAMP", "Smooth", "softplus", "tanh", "invalid"])
def test_config_rejects_unknown_limbic_kappa_bound(bad_bound: str):
    """Criterion 1: WMTorchConfig rejects unknown limbic_kappa_bound values with ValueError."""
    _require_kappa_bound_field()
    with pytest.raises(ValueError):
        WMTorchConfig(limbic_kappa_bound=bad_bound)
    with pytest.raises(ValueError):
        get_preset_config("organos_wm_1b", limbic_kappa_bound=bad_bound)


@pytest.mark.parametrize("bad_bound", ["", "CLAMP", "Smooth", "softplus", "invalid"])
def test_effective_lif_kappa_rejects_unknown_bound(bad_bound: str):
    """Criterion 1: effective_lif_kappa rejects unknown bound values with ValueError."""
    with pytest.raises(ValueError):
        effective_lif_kappa(torch.tensor(3.5, dtype=torch.float32), bound=bad_bound)


def test_effective_lif_kappa_clamp_mode_values_boundaries_and_grads():
    """Criterion 1: 'clamp' (and default arg) hard-clamps to [1.0, 12.0] in fp32 with zero grad outside bounds."""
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
        t = torch.tensor(raw_val, dtype=torch.float32)
        out_default = effective_lif_kappa(t)
        out_clamp = effective_lif_kappa(t, bound="clamp")
        assert out_default.dtype == torch.float32 and out_clamp.dtype == torch.float32
        assert float(out_default.item()) == pytest.approx(expected, abs=1e-6), raw_val
        assert float(out_clamp.item()) == pytest.approx(expected, abs=1e-6), raw_val

    # Low-precision bf16 input must be promoted to fp32 cleanly.
    out_bf16 = effective_lif_kappa(torch.tensor(7.0, dtype=torch.bfloat16), bound="clamp")
    assert out_bf16.dtype == torch.float32 and float(out_bf16.item()) == pytest.approx(7.0, abs=1e-5)

    # Interior has unit gradient; outside [1.0, 12.0] has zero gradient (legacy hard-clamp behavior).
    for raw_val, want_grad in ((3.5, 1.0), (0.5, 0.0), (12.5, 0.0)):
        r = torch.tensor(raw_val, dtype=torch.float32, requires_grad=True)
        effective_lif_kappa(r, bound="clamp").backward()
        assert r.grad is not None and float(r.grad.item()) == pytest.approx(want_grad, abs=1e-6), raw_val


def test_effective_lif_kappa_smooth_mode_bijection_values_and_strict_bounds():
    """Criterion 1: 'smooth' implements 1 + 11 * sigmoid(raw) strictly inside (1.0, 12.0) and strictly monotone."""
    exact_cases = [
        (SMOOTH_INIT_RAW, INIT_EFF_KAPPA),
        (0.0, 6.5),
        (2.0, _smooth_ref(2.0)),
        (-2.0, _smooth_ref(-2.0)),
    ]
    for raw_val, expected in exact_cases:
        out = effective_lif_kappa(torch.tensor(raw_val, dtype=torch.float32), bound="smooth")
        assert out.dtype == torch.float32
        assert float(out.item()) == pytest.approx(expected, abs=1e-5), raw_val

    # bf16 input must compute in fp32 (not saturate prematurely in bf16).
    out_bf16 = effective_lif_kappa(torch.tensor(6.0, dtype=torch.bfloat16), bound="smooth")
    assert out_bf16.dtype == torch.float32
    assert float(out_bf16.item()) == pytest.approx(_smooth_ref(6.0), abs=1e-4)

    # Strictly increasing bijection strictly inside (1.0, 12.0) across wide range.
    grid = [-12.0, -5.0, SMOOTH_INIT_RAW, 0.0, 2.0, 5.0, 12.0, 14.0]
    vals = [float(effective_lif_kappa(torch.tensor(x, dtype=torch.float32), bound="smooth").item()) for x in grid]
    for x, v in zip(grid, vals):
        assert KAPPA_MIN < v < KAPPA_MAX, f"raw={x} mapped to {v}, not strictly inside (1.0, 12.0)"
    for i in range(len(vals) - 1):
        assert vals[i] < vals[i + 1], f"not strictly increasing between {grid[i]} and {grid[i+1]}: {vals[i]} vs {vals[i+1]}"

    # Extreme magnitudes remain finite and bounded within [1.0, 12.0].
    for extreme in (-100.0, 100.0):
        r = torch.tensor(extreme, dtype=torch.float32, requires_grad=True)
        eff = effective_lif_kappa(r, bound="smooth")
        eff.backward()
        assert bool(torch.isfinite(eff)) and KAPPA_MIN <= float(eff.item()) <= KAPPA_MAX
        assert r.grad is not None and bool(torch.isfinite(r.grad))


@pytest.mark.parametrize("raw_val", [-12.5, -6.0, SMOOTH_INIT_RAW, 0.0, 6.0, 12.5, 14.0])
def test_effective_lif_kappa_smooth_mode_has_nonzero_finite_gradient_for_large_raw(raw_val: float):
    """Criterion 1: smooth bound preserves strictly positive finite gradient even well past legacy clamp walls."""
    raw = torch.tensor(raw_val, dtype=torch.float32, requires_grad=True)
    eff = effective_lif_kappa(raw, bound="smooth")
    eff.backward()

    assert KAPPA_MIN < float(eff.item()) < KAPPA_MAX, f"eff={eff.item()} at raw={raw_val}"
    assert raw.grad is not None and bool(torch.isfinite(raw.grad))
    assert float(raw.grad.item()) > 0.0, f"vanished gradient at raw={raw_val}"
    # Float32 `1 - sigmoid(x)` loses ~7 bits near x=12.5..14.0 (eps_f32 / exp(-x) ~ 0.01..0.07).
    rel_tol = 1e-3 if abs(raw_val) <= 6.0 else 0.1
    assert float(raw.grad.item()) == pytest.approx(_smooth_grad_ref(raw_val), rel=rel_tol, abs=1e-7)


def test_limbic_init_sets_effective_kappa_to_3_5_in_both_modes():
    """Criterion 1: clamp keeps raw 3.5 init; smooth inits raw logit(2.5/11) so effective kappa equals 3.5 within 1e-4."""
    torch.manual_seed(11)
    lim_clamp = CriticalGatedLIFLimbic(_tiny_cfg(limbic_kappa_bound="clamp"))
    lim_smooth = CriticalGatedLIFLimbic(_tiny_cfg(limbic_kappa_bound="smooth"))

    assert float(lim_clamp.lif_kappa.item()) == pytest.approx(INIT_EFF_KAPPA, abs=1e-6)
    assert float(effective_lif_kappa(lim_clamp.lif_kappa, "clamp").item()) == pytest.approx(INIT_EFF_KAPPA, abs=1e-6)

    assert float(lim_smooth.lif_kappa.item()) == pytest.approx(SMOOTH_INIT_RAW, abs=1e-5)
    assert float(effective_lif_kappa(lim_smooth.lif_kappa, "smooth").item()) == pytest.approx(INIT_EFF_KAPPA, abs=1e-4)


@pytest.mark.parametrize("raw_past_wall", [-12.5, 12.5])
def test_smooth_limbic_forward_backward_preserves_nonzero_kappa_grad_past_clamp_wall(raw_past_wall: float):
    """Criterion 1: through full CriticalGatedLIFLimbic forward+backward, smooth retains nonzero grad past clamp wall."""
    torch.manual_seed(12)
    cfg_clamp = _tiny_cfg(limbic_kappa_bound="clamp")
    cfg_smooth = _tiny_cfg(limbic_kappa_bound="smooth")
    lim_clamp = CriticalGatedLIFLimbic(cfg_clamp)
    lim_smooth = CriticalGatedLIFLimbic(cfg_smooth)
    lim_smooth.load_state_dict(lim_clamp.state_dict())

    with torch.no_grad():
        lim_clamp.lif_kappa.fill_(raw_past_wall)
        lim_smooth.lif_kappa.fill_(raw_past_wall)

    x = torch.randn(2, cfg_clamp.seq_len, cfg_clamp.d_model)
    th_c, _, _ = lim_clamp(x)
    th_c.pow(2).mean().backward()

    th_s, _, _ = lim_smooth(x)
    th_s.pow(2).mean().backward()

    assert lim_clamp.lif_kappa.grad is not None and float(lim_clamp.lif_kappa.grad.item()) == 0.0
    assert lim_smooth.lif_kappa.grad is not None and bool(torch.isfinite(lim_smooth.lif_kappa.grad))
    assert abs(float(lim_smooth.lif_kappa.grad.item())) > 0.0


def test_legacy_checkpoint_without_limbic_kappa_bound_loads_in_clamp_mode(tmp_path: Path):
    """Criterion 1: old final_*_bf16.pt checkpoints lacking limbic_kappa_bound default to 'clamp' with unchanged kappa."""
    torch.manual_seed(13)
    cfg = _tiny_cfg()
    model = OrganosWMModel(cfg)
    with torch.no_grad():
        model.limbic.lif_kappa.fill_(7.10)

    legacy_cfg_dict = cfg.to_dict()
    legacy_cfg_dict.pop("limbic_kappa_bound", None)
    ckpt_path = tmp_path / "final_legacy_bf16.pt"
    torch.save(
        {
            "preset": "legacy",
            "cfg": legacy_cfg_dict,
            "model_bf16": {k: (v.bfloat16().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    loaded_cfg, loaded_sd = load_weights_from_final_bf16(ckpt_path, torch.device("cpu"))
    assert hasattr(loaded_cfg, "limbic_kappa_bound")
    assert loaded_cfg.limbic_kappa_bound == "clamp"

    reloaded = OrganosWMModel(loaded_cfg).eval()
    reloaded.load_state_dict(loaded_sd, strict=True)
    x = torch.randint(1, loaded_cfg.vocab_size, (2, loaded_cfg.seq_len))
    with torch.no_grad():
        _, _, diags = reloaded.forward_hidden(x)

    expected_bf16_val = float(torch.tensor(7.10, dtype=torch.bfloat16).float().item())
    assert "limbic_kappa" in diags
    assert float(diags["limbic_kappa"]) == pytest.approx(expected_bf16_val, abs=1e-5)


# --------------------------------------------------------------------------- Criterion 2: shared helper & aux


def test_gated_lif_forward_default_config_emits_detached_limbic_kappa_in_aux():
    """Criterion 2: CriticalGatedLIFLimbic.forward emits detached effective 'limbic_kappa' in aux for gated_lif."""
    torch.manual_seed(20)
    cfg = _tiny_cfg()
    lim = CriticalGatedLIFLimbic(cfg)
    with torch.no_grad():
        lim.lif_kappa.fill_(7.25)

    x = torch.randn(2, cfg.seq_len, cfg.d_model)
    _, _, aux = lim(x)

    assert "limbic_kappa" in aux
    val = aux["limbic_kappa"]
    if isinstance(val, torch.Tensor):
        assert val.ndim == 0 and val.requires_grad is False
    assert float(val) == pytest.approx(7.25, abs=1e-5)


@pytest.mark.parametrize(
    "bound, raw_val, expected_eff",
    [
        ("clamp", 3.5, 3.5),
        ("clamp", 0.2, 1.0),
        ("clamp", 15.0, 12.0),
        ("smooth", SMOOTH_INIT_RAW, INIT_EFF_KAPPA),
        ("smooth", 0.0, 6.5),
        ("smooth", 2.0, _smooth_ref(2.0)),
    ],
)
def test_limbic_forward_emits_effective_kappa_matching_helper(bound: str, raw_val: float, expected_eff: float):
    """Criterion 2: aux['limbic_kappa'] equals effective_lif_kappa(lif_kappa, bound) in both modes."""
    torch.manual_seed(21)
    cfg = _tiny_cfg(limbic_kappa_bound=bound)
    lim = CriticalGatedLIFLimbic(cfg)
    with torch.no_grad():
        lim.lif_kappa.fill_(raw_val)

    x = torch.randn(2, cfg.seq_len, cfg.d_model)
    _, _, aux = lim(x)

    assert "limbic_kappa" in aux
    val = aux["limbic_kappa"]
    if isinstance(val, torch.Tensor):
        assert val.ndim == 0 and val.requires_grad is False
    helper_val = float(effective_lif_kappa(lim.lif_kappa, bound).item())
    assert helper_val == pytest.approx(expected_eff, abs=1e-5)
    assert float(val) == pytest.approx(helper_val, abs=1e-5)


@pytest.mark.parametrize("bound", ["clamp", "smooth"])
def test_limbic_linear_mode_omits_limbic_kappa_from_aux(bound: str):
    """Criterion 2: linear limbic mode (non-gated_lif) runs cleanly and does NOT emit 'limbic_kappa'."""
    torch.manual_seed(22)
    extra = {"limbic_mode": "linear"}
    if bound != "clamp":
        extra["limbic_kappa_bound"] = bound
    cfg = _tiny_cfg(**extra)
    lim = CriticalGatedLIFLimbic(cfg)

    x = torch.randn(2, cfg.seq_len, cfg.d_model)
    theme, u_last, aux = lim(x)

    assert bool(torch.isfinite(theme).all()) and bool(torch.isfinite(u_last).all())
    assert "limbic_kappa" not in aux


def test_limbic_forward_and_carried_state_use_matching_runtime_kappa_across_modes():
    """Criterion 2: forward and theme_from_carried_state produce identical outputs for equal effective kappa in clamp vs smooth."""
    torch.manual_seed(23)
    target_kappa = 7.5
    raw_smooth = math.log((target_kappa - KAPPA_MIN) / (KAPPA_MAX - target_kappa))  # ~+0.3677 (would hard-clamp to 1.0!)

    cfg_clamp = _tiny_cfg(limbic_kappa_bound="clamp")
    cfg_smooth = _tiny_cfg(limbic_kappa_bound="smooth")
    lim_clamp = CriticalGatedLIFLimbic(cfg_clamp).eval()
    lim_smooth = CriticalGatedLIFLimbic(cfg_smooth).eval()
    lim_buggy_k1 = CriticalGatedLIFLimbic(cfg_clamp).eval()

    base_sd = lim_clamp.state_dict()
    lim_smooth.load_state_dict(base_sd)
    lim_buggy_k1.load_state_dict(base_sd)

    with torch.no_grad():
        lim_clamp.lif_kappa.fill_(target_kappa)
        lim_smooth.lif_kappa.fill_(raw_smooth)
        lim_buggy_k1.lif_kappa.fill_(1.0)

    x = torch.randn(2, cfg_clamp.seq_len, cfg_clamp.d_model)
    u_init = torch.randn(2, limbic_state_dim(cfg_clamp))

    with torch.no_grad():
        th_c, u_c, aux_c = lim_clamp(x, u_init=u_init, return_traces=True)
        th_s, u_s, aux_s = lim_smooth(x, u_init=u_init, return_traces=True)
        th_1, _, aux_1 = lim_buggy_k1(x, u_init=u_init, return_traces=True)

        prior_c = lim_clamp.theme_from_carried_state(u_init, torch.float32)
        prior_s = lim_smooth.theme_from_carried_state(u_init, torch.float32)
        prior_1 = lim_buggy_k1.theme_from_carried_state(u_init, torch.float32)

    # Positive control: kappa=7.5 vs kappa=1.0 produces a large difference in both forward and theme_from_carried_state.
    assert float((th_c - th_1).abs().max().item()) > 1e-2
    assert float((aux_c["_trace_p_fire"] - aux_1["_trace_p_fire"]).abs().max().item()) > 1e-2
    assert float((prior_c - prior_1).abs().max().item()) > 1e-2

    # Strong equivalence oracle: smooth with raw=logit((7.5-1)/11) matches clamp with raw=7.5 bit-closely everywhere.
    assert float((th_s - th_c).abs().max().item()) < 1e-5
    assert float((u_s - u_c).abs().max().item()) < 1e-5
    assert float((aux_s["_trace_p_fire"] - aux_c["_trace_p_fire"]).abs().max().item()) < 1e-5
    assert float((prior_s - prior_c).abs().max().item()) < 1e-5
    assert float(aux_s["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)
    assert float(aux_c["limbic_kappa"]) == pytest.approx(target_kappa, abs=1e-5)


@pytest.mark.parametrize(
    "bound, raw_val, expected_eff",
    [
        ("clamp", 7.1, 7.1),
        ("clamp", 20.0, 12.0),
        ("smooth", math.log((7.5 - KAPPA_MIN) / (KAPPA_MAX - 7.5)), 7.5),
        ("smooth", 2.0, _smooth_ref(2.0)),
    ],
)
def test_criticality_probes_in_train_and_long_context_match_effective_lif_kappa(
    bound: str, raw_val: float, expected_eff: float, tmp_path: Path
):
    """Criterion 2: train.run_criticality_probe, long_context.eval_limbic_criticality_at_lengths, and runtime aux agree."""
    torch.manual_seed(24)
    cfg = _tiny_cfg(limbic_kappa_bound=bound)
    model = OrganosWMModel(cfg).eval()
    with torch.no_grad():
        model.limbic.lif_kappa.fill_(raw_val)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _make_doc_corpus(data_dir / "val_philosophy.bin", vocab_size=cfg.vocab_size, doc_len=48, n_docs=8, seed=24)

    x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    with torch.no_grad():
        _, _, diags = model.forward_hidden(x)
    train_probe = train_mod.run_criticality_probe(model, data_dir, torch.device("cpu"), n_docs=2)
    lc_probe = eval_limbic_criticality_at_lengths(model, data_dir, torch.device("cpu"), lengths=(cfg.seq_len,), n_docs=2)

    helper_kap = float(effective_lif_kappa(model.limbic.lif_kappa, bound).item())
    assert helper_kap == pytest.approx(expected_eff, abs=1e-5)
    assert "limbic_kappa" in diags
    assert float(diags["limbic_kappa"]) == pytest.approx(helper_kap, abs=1e-5)
    assert train_probe["lif_params"]["kappa"] == pytest.approx(helper_kap, abs=1e-4)
    assert lc_probe["params"]["lif_kappa"] == pytest.approx(helper_kap, abs=1e-4)
    assert train_probe["lif_params"]["kappa"] == pytest.approx(lc_probe["params"]["lif_kappa"], abs=1e-4)


# --------------------------------------------------------------------------- Criterion 3: train.py moe_min & kap logging


@pytest.mark.parametrize("starved_layer", [0, 1, 2, 3])
def test_train_moe_min_uses_minimum_across_all_wide_layers_not_only_l0(
    starved_layer: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Criterion 3: moe_min / moe_min_load_rel is the min relative expert load across all wide_loads_l0..l{N-1}."""
    data_dir = _make_tiny_data_dir(tmp_path, seed=30 + starved_layer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Inject exact per-microbatch load distributions while running the real model forward/backward.
    # For `accum=2`: starved layer averages [0.45, 0.25, 0.25, 0.05] and [0.35, 0.25, 0.25, 0.15]
    # -> [0.40, 0.25, 0.25, 0.10], so exact relative min load is 0.10 * 4 = 0.40 (other layers = 1.00).
    orig_compute = OrganosWMModel.compute_loss_and_diags
    mb_calls = 0

    def _wrapped_compute(self: OrganosWMModel, *args, **kwargs):
        nonlocal mb_calls
        loss, u_last, diags = orig_compute(self, *args, **kwargs)
        if self.training:
            dev = loss.device
            for i in range(self.cfg.n_wide_cortex):
                if i == starved_layer:
                    vec = [0.45, 0.25, 0.25, 0.05] if (mb_calls % 2 == 0) else [0.35, 0.25, 0.25, 0.15]
                else:
                    vec = [0.25, 0.25, 0.25, 0.25]
                diags[f"wide_loads_l{i}"] = torch.tensor(vec, device=dev, dtype=torch.float32)
            mb_calls += 1
        return loss, u_last, diags

    monkeypatch.setattr(OrganosWMModel, "compute_loss_and_diags", _wrapped_compute)

    tcfg = _tiny_train_cfg(total_steps=1, batch_size=2, micro_batch_size=1, seed=30)
    res = train_mod.run_preset(
        "ff_250m_16exp",
        data_dir,
        tmp_path / "out",
        tcfg,
        cfg_overrides={**TINY_SCALE, "n_wide_cortex": 4, "wide_n_experts": 4, "wide_top_k": 2},
        resume=False,
    )
    out = capsys.readouterr().out
    step_lines = _extract_step_log_lines(out, "ff_250m_16exp")
    assert len(step_lines) == 1 and len(res["history"]) == 1

    assert res["history"][0]["moe_min_load_rel"] == pytest.approx(0.40, abs=1e-5)
    m = re.search(r"\bmoe_min=([0-9]+(?:\.[0-9]+)?)x\b", step_lines[0])
    assert m is not None, f"step log line missing moe_min=<val>x: {step_lines[0]!r}"
    assert float(m.group(1)) == pytest.approx(0.40, abs=0.01)


def test_train_unmocked_moe_min_detects_starved_last_wide_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Criterion 3: end-to-end unmocked run_preset catches expert starvation occurring only in wide layer l3."""
    data_dir = _make_tiny_data_dir(tmp_path, seed=35)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    overrides = {**TINY_SCALE, "n_wide_cortex": 4, "wide_n_experts": 4, "wide_top_k": 2}
    cfg = get_preset_config("ff_250m_16exp", **overrides)
    tcfg = _tiny_train_cfg(total_steps=1, batch_size=4, micro_batch_size=4, seed=35)

    torch.manual_seed(35)
    model = OrganosWMModel(cfg)
    with torch.no_grad():
        # Force ONLY wide[3] to starve experts 2 and 3 (min_rel=0.0), while wide[0] remains balanced.
        model.wide[3].moe_bias.copy_(torch.tensor([4.0, 4.0, -4.0, -4.0], dtype=torch.float32))

    # Fixture precondition: verify on step 0's exact batch that l0 is balanced (>0.25x) while l3 is starved (0.0x).
    stream = np.memmap(data_dir / "shard_0000.bin", dtype=np.uint16, mode="r")
    xb, yb = train_mod.sample_train_batch(stream, step=0, batch_size=tcfg.batch_size, seq_len=cfg.seq_len, seed=tcfg.seed)
    with torch.no_grad():
        _, _, check_diags = model.eval().compute_loss_and_diags(torch.from_numpy(xb), torch.from_numpy(yb))
    l0_rel = float(check_diags["wide_loads_l0"].min().item() * cfg.wide_n_experts)
    l3_rel = float(check_diags["wide_loads_l3"].min().item() * cfg.wide_n_experts)
    assert l0_rel > 0.25 and l3_rel == 0.0, f"precondition failed: l0_rel={l0_rel}, l3_rel={l3_rel}"

    out_dir = tmp_path / "out"
    _save_step0_resume_ckpt(out_dir, "ff_250m_16exp", cfg, model, tcfg)
    res = train_mod.run_preset(
        "ff_250m_16exp",
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides=overrides,
        resume=True,
    )
    out = capsys.readouterr().out
    step_lines = _extract_step_log_lines(out, "ff_250m_16exp")
    assert len(step_lines) == 1 and len(res["history"]) == 1

    assert res["history"][0]["moe_min_load_rel"] == pytest.approx(0.0, abs=1e-6)
    m = re.search(r"\bmoe_min=([0-9]+(?:\.[0-9]+)?)x\b", step_lines[0])
    assert m is not None and float(m.group(1)) == pytest.approx(0.0, abs=0.01)


@pytest.mark.parametrize(
    "case_id, preset, bound_override, raw_kappa_init, expected_step1_kap",
    [
        ("clamp_shifted", "ff_250m_16exp", None, 7.1, 7.1),
        ("organos_wm_1b_smooth_init", "organos_wm_1b", None, None, INIT_EFF_KAPPA),
        ("smooth_shifted", "ff_250m_16exp", "smooth", 2.0, _smooth_ref(2.0)),
    ],
)
def test_train_logs_kap_and_records_lif_kappa_in_history_for_gated_lif(
    case_id: str,
    preset: str,
    bound_override: str | None,
    raw_kappa_init: float | None,
    expected_step1_kap: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Criterion 3: run_preset logs kap=<val> and writes float history['lif_kappa'] whenever limbic_kappa is present."""
    if bound_override is not None:
        _require_kappa_bound_field()
    if preset == "organos_wm_1b":
        assert PRESETS["organos_wm_1b"].get("limbic_kappa_bound") == "smooth"
        _require_kappa_bound_field()

    data_dir = _make_tiny_data_dir(tmp_path, seed=40)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    overrides = dict(TINY_SCALE)
    if bound_override is not None:
        overrides["limbic_kappa_bound"] = bound_override

    tcfg = _tiny_train_cfg(total_steps=2, batch_size=2, micro_batch_size=1, seed=40)
    out_dir = tmp_path / "out"
    resume = False
    if raw_kappa_init is not None:
        cfg = get_preset_config(preset, **overrides)
        torch.manual_seed(40)
        model = OrganosWMModel(cfg)
        with torch.no_grad():
            model.limbic.lif_kappa.fill_(raw_kappa_init)
        _save_step0_resume_ckpt(out_dir, preset, cfg, model, tcfg)
        resume = True

    res = train_mod.run_preset(
        preset,
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides=overrides,
        resume=resume,
    )
    out = capsys.readouterr().out
    step_lines = _extract_step_log_lines(out, preset)
    assert len(step_lines) == 2 and len(res["history"]) == 2

    # Step 1 records the exact pre-step-0 effective kappa from last_diags['limbic_kappa'].
    rec0 = res["history"][0]
    assert "lif_kappa" in rec0, f"{case_id}: history[0] missing 'lif_kappa': {rec0}"
    assert isinstance(rec0["lif_kappa"], float)
    assert rec0["lif_kappa"] == pytest.approx(expected_step1_kap, abs=1e-4)

    for idx, (line, rec) in enumerate(zip(step_lines, res["history"])):
        assert "lif_kappa" in rec and isinstance(rec["lif_kappa"], float)
        assert KAPPA_MIN <= rec["lif_kappa"] <= KAPPA_MAX
        m = re.search(r"\bkap=([-+]?[0-9]+(?:\.[0-9]+)?)\b", line)
        assert m is not None, f"{case_id} step {idx + 1} log missing kap=<val>: {line!r}"
        assert float(m.group(1)) == pytest.approx(rec["lif_kappa"], abs=0.015), line

    # Confirm serialized JSON on disk also contains lif_kappa cleanly.
    saved = json.loads((out_dir / f"results_{preset}.json").read_text(encoding="utf-8"))
    assert len(saved["history"]) == 2
    assert saved["history"][0]["lif_kappa"] == pytest.approx(expected_step1_kap, abs=1e-4)


@pytest.mark.parametrize(
    "preset, extra_overrides, expect_limbic_rms",
    [
        ("control_wm_1b", {}, False),
        ("ff_250m_16exp", {"limbic_mode": "linear"}, True),
    ],
)
def test_train_omits_kap_and_lif_kappa_when_limbic_kappa_absent(
    preset: str,
    extra_overrides: dict,
    expect_limbic_rms: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Criterion 3: when limbic_kappa is not in last_diags (no limbic or linear limbic), omit kap= and history['lif_kappa']."""
    data_dir = _make_tiny_data_dir(tmp_path, seed=45)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    tcfg = _tiny_train_cfg(total_steps=1, batch_size=2, micro_batch_size=1, seed=45)
    res = train_mod.run_preset(
        preset,
        data_dir,
        tmp_path / "out",
        tcfg,
        cfg_overrides={**TINY_SCALE, **extra_overrides},
        resume=False,
    )
    out = capsys.readouterr().out
    step_lines = _extract_step_log_lines(out, preset)
    assert len(step_lines) == 1 and len(res["history"]) == 1

    assert "kap=" not in step_lines[0], f"unexpected kap= in log line: {step_lines[0]!r}"
    assert "lif_kappa" not in res["history"][0], f"unexpected 'lif_kappa' in history: {res['history'][0]}"
    if expect_limbic_rms:
        assert "lim_f=" in step_lines[0] and "lim_s=" in step_lines[0]


# --------------------------------------------------------------------------- Criterion 4: detached moe_bias guard


def test_update_moe_biases_keeps_all_buffers_detached_with_grad_requiring_loads():
    """Criterion 4 (guard): update_moe_biases_ leaves every moe_bias detached even with non-detached grad-requiring loads."""
    torch.manual_seed(50)
    cfg = _tiny_cfg(n_wide_cortex=4, wide_n_experts=8, wide_top_k=2)
    model = OrganosWMModel(cfg).train()
    n_exp = cfg.wide_n_experts
    uniform = 1.0 / n_exp  # 1/8 is exact in fp32

    for step_idx in (1, 2):
        diags = {}
        for i in range(cfg.n_wide_cortex):
            vec = [uniform] * n_exp
            vec[i] = uniform + 0.25  # overloaded expert
            vec[i + 4] = 0.0  # starved expert
            leaf = torch.tensor(vec, dtype=torch.float32, requires_grad=True)
            non_leaf = leaf * 1.0  # non-detached tensor with live grad_fn
            assert non_leaf.requires_grad is True and non_leaf.grad_fn is not None
            diags[f"wide_loads_l{i}"] = non_leaf

        model.update_moe_biases_(diags, bias_lr_scale=1.0)

        for i, blk in enumerate(model.wide):
            assert blk.moe_bias.requires_grad is False, f"step {step_idx} wide[{i}].moe_bias requires_grad=True"
            assert blk.moe_bias.grad_fn is None, f"step {step_idx} wide[{i}].moe_bias acquired grad_fn={blk.moe_bias.grad_fn}"
            want = torch.zeros(n_exp, dtype=torch.float32)
            want[i] = -step_idx * cfg.moe_bias_lr
            want[i + 4] = step_idx * cfg.moe_bias_lr
            assert torch.allclose(blk.moe_bias, want, atol=1e-7), f"wide[{i}].moe_bias={blk.moe_bias.tolist()}"

    # Subsequent forward + backward must succeed with finite gradients after repeated bias updates.
    x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    y = torch.roll(x, shifts=-1, dims=1)
    loss, _, _ = model.compute_loss_and_diags(x, y)
    loss.backward()
    assert bool(torch.isfinite(loss))
    for blk in model.wide:
        assert blk.moe_bias.requires_grad is False and blk.moe_bias.grad_fn is None


def test_update_moe_biases_clamped_and_frozen_boundaries_stay_detached():
    """Criterion 4 (guard): clamping at +/-4.0 and bias_lr_scale=0.0 both preserve detached moe_bias buffers."""
    torch.manual_seed(51)
    cfg = _tiny_cfg(n_wide_cortex=2, wide_n_experts=4, wide_top_k=2)
    model = OrganosWMModel(cfg)
    with torch.no_grad():
        model.wide[0].moe_bias.copy_(torch.tensor([3.999, -3.999, 0.0, 0.0]))
        model.wide[1].moe_bias.copy_(torch.tensor([3.999, -3.999, 0.0, 0.0]))

    raw = torch.tensor([0.0, 0.75, 0.25, 0.0], dtype=torch.float32, requires_grad=True)
    diags = {f"wide_loads_l{i}": raw * 1.0 for i in range(cfg.n_wide_cortex)}

    # Active update hitting +/-4.0 clamp boundaries.
    model.update_moe_biases_(diags, bias_lr_scale=1.0)
    for i, blk in enumerate(model.wide):
        assert blk.moe_bias.requires_grad is False and blk.moe_bias.grad_fn is None
        assert float(blk.moe_bias[0].item()) == pytest.approx(4.0, abs=1e-7)
        assert float(blk.moe_bias[1].item()) == pytest.approx(-4.0, abs=1e-7)

    # Frozen schedule (bias_lr_scale=0.0) leaves biases untouched and detached.
    before = [blk.moe_bias.clone() for blk in model.wide]
    model.update_moe_biases_(diags, bias_lr_scale=0.0)
    for i, blk in enumerate(model.wide):
        assert blk.moe_bias.requires_grad is False and blk.moe_bias.grad_fn is None
        assert torch.equal(blk.moe_bias, before[i])
