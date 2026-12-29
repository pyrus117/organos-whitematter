"""Acceptance tests for story `mid2-w4-loop-wake` (STORIES.md): Wide Cortex stacks deeper than 2 layers.

Criterion 1: WhiteMatter KV routing for any `n_wide_cortex >= 1`.
Criterion 2: the `apex_250m_16exp_mid2_w4` preset.
Criterion 3: a tiny mid2/w4 model trains and matches exact autoregressive execution.
Criterion 4: `train.py` diagnostics with 4 Wide layers.
"""
from __future__ import annotations

from dataclasses import replace
import functools
import inspect
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from organos_wm_torch import train as train_mod
from organos_wm_torch.config import PRESETS, WMTorchConfig, WMTorchTrainConfig, get_preset_config
from organos_wm_torch.model import OrganosWMModel

PRESET = "apex_250m_16exp_mid2_w4"

# Criterion 2 of the story, field for field.
SPEC_FIELDS = [
    ("n_global_mid", 2),
    ("n_wide_cortex", 4),
    ("n_loop_layers", 2),
    ("n_loop_passes", 4),
    ("wm_num_channels", 7),
    ("kv_mode", "cyclic_wm"),
    ("use_limbic", True),
    ("limbic_tap", "post_loop"),
    ("limbic_mode", "gated_lif"),
    ("wide_mode", "moe"),
    ("wide_n_experts", 16),
    ("wide_top_k", 2),
    ("wide_expert_dim", 1280),
    ("wide_shared_dim", 1536),
    ("wide_use_wm_kv", True),
]

# Only widths, vocabulary and context shrink for CPU. Depth, WhiteMatter channel count, Limbic flags and Wide MoE
# expert count / top-k stay as the 250M presets set them.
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

BLOCK_DIFFUSION = dict(kv_mode="ff_wm", diffusion_mode="block_mdlm", diffusion_block_size=4, local_window=6)

OWN_KV = "own"


def _preset_cfg(**overrides) -> WMTorchConfig:
    assert PRESET in PRESETS, f"PRESETS has no {PRESET!r} entry"
    return get_preset_config(PRESET, **overrides)


def _mid2_cfg(n_wide_cortex: int = 4, **overrides) -> WMTorchConfig:
    """Tiny `n_global_mid=2` model on the existing `apex_250m_16exp` preset: the model criteria do not need the new preset."""
    return get_preset_config(
        "apex_250m_16exp", **{**TINY_SCALE, "n_global_mid": 2, "n_wide_cortex": n_wide_cortex, **overrides}
    )


def _tokens(cfg: WMTorchConfig, batch: int) -> torch.Tensor:
    x = torch.randint(1, cfg.vocab_size, (batch, cfg.seq_len))
    x[0, 7] = cfg.eot_id
    return x


def _differing_fields(got: WMTorchConfig, want: WMTorchConfig) -> dict[str, tuple[object, object]]:
    got_d, want_d = got.to_dict(), want.to_dict()
    return {k: (got_d[k], want_d[k]) for k in want_d if got_d[k] != want_d[k]}


def _wake_limbic_into_wide(model: OrganosWMModel) -> None:
    """Move the zero-initialised Limbic gates off zero so the theme reaches every Wide layer."""
    with torch.no_grad():
        for blk in model.wide:
            blk.theme_gate.fill_(0.3)
            blk.moe_limbic_gate_w.normal_(0, 0.05)


def _wake_wm_routers(model: OrganosWMModel) -> None:
    """Make WhiteMatter mixing context-dependent.

    Only for bit-exact comparisons: random signed mixing of this 12-source trunk amplifies fp32 rounding noise from
    token to token, so two exact execution orders of the same model drift apart by O(1) within 16 tokens.
    """
    with torch.no_grad():
        model.wm_pool.router_k_w.normal_(0, 0.05)
        model.wm_pool.router_v_w.normal_(0, 0.05)


def _tag_wm_channels(model: OrganosWMModel) -> None:
    """Mark every WhiteMatter channel so the KV a Wide layer receives names the channel it came from.

    Channel `c` gets key gain `c + 1`: keys are RMS-normalised before the gain and RoPE keeps the norm, so every key
    vector of channel `c` has RMS `c + 1`. Its value projection keeps only flat KV coordinate `c`.
    """
    pool = model.wm_pool
    with torch.no_grad():
        for ch in range(model.cfg.wm_num_channels):
            pool.k_norm_weight[ch].fill_(float(ch + 1))
            keep = pool.v_proj[ch][:, ch].clone()
            pool.v_proj[ch].zero_()
            pool.v_proj[ch][:, ch] = keep


def _spy_wide_kv(model: OrganosWMModel) -> dict[int, set]:
    """Per Wide layer, the source of the attention KV on every call: `OWN_KV` or `(key channels, value channels)`."""
    seen: dict[int, set] = {i: set() for i in range(len(model.wide))}
    for i, blk in enumerate(model.wide):
        sig = inspect.signature(blk.forward)

        def _record(_module, args, kwargs, _i=i, _sig=sig) -> None:
            kv = _sig.bind(*args, **kwargs).arguments.get("kv_override")
            if kv is None:
                seen[_i].add(OWN_KV)
                return
            k, v = kv
            k_rms = k.float().pow(2).mean(dim=-1).sqrt()
            k_rms = k_rms[k_rms > 0]  # exact-AR leaves the cache slots it did not write yet at zero
            key_channels = tuple(sorted({round(r - 1.0, 3) for r in k_rms.tolist()}))
            v_flat = v.float().transpose(1, 2).flatten(2)
            value_channels = tuple(torch.nonzero(v_flat.abs().amax(dim=(0, 1)) > 0).flatten().tolist())
            seen[_i].add((key_channels, value_channels))

        blk.register_forward_pre_hook(_record, with_kwargs=True)
    return seen


def _run_forward_hidden(model: OrganosWMModel, x: torch.Tensor) -> None:
    model.forward_hidden(x)


def _run_autoregressive_exact(model: OrganosWMModel, x: torch.Tensor) -> None:
    model.forward_hidden_autoregressive_exact(x)


def _run_block_diffusion(model: OrganosWMModel, x: torch.Tensor) -> None:
    mask_bool, t_per_tok = model.sample_block_diffusion_noise(x, fixed_t=0.5)
    model.forward_hidden_block_diffusion(x, mask_bool, t_per_tok)


def _run_block_diffusion_cached_exact(model: OrganosWMModel, x: torch.Tensor) -> None:
    mask_bool, t_per_tok = model.sample_block_diffusion_noise(x, fixed_t=0.5)
    model.forward_block_diffusion_cached_exact(x, mask_bool, t_per_tok)


# Every entry point that hands WhiteMatter KV to the Wide Cortex. Interoception adds a second Wide pass per cyclic
# pass (`forward_hidden`) and per token (exact AR).
WM_FED_ENTRY_POINTS = {
    "forward_hidden-cyclic_wm": (dict(kv_mode="cyclic_wm"), _run_forward_hidden),
    "forward_hidden-ff_wm": (dict(kv_mode="ff_wm"), _run_forward_hidden),
    "forward_hidden-cyclic_wm-interoception": (dict(kv_mode="cyclic_wm", use_interoception=True), _run_forward_hidden),
    "autoregressive_exact-cyclic_wm": (dict(kv_mode="cyclic_wm"), _run_autoregressive_exact),
    "autoregressive_exact-cyclic_wm-interoception": (
        dict(kv_mode="cyclic_wm", use_interoception=True),
        _run_autoregressive_exact,
    ),
    "block_diffusion-ff_wm": (BLOCK_DIFFUSION, _run_block_diffusion),
    "block_diffusion_cached_exact-ff_wm": (BLOCK_DIFFUSION, _run_block_diffusion_cached_exact),
}

# (wm_num_channels, n_wide_cortex, WM channel of each Wide layer). Criterion 1: layer i reads max(0, k_ch - n_wide + i).
WIDE_CHANNEL_CASES = [
    pytest.param(7, 4, [3, 4, 5, 6], id="k7-w4-preset"),
    pytest.param(7, 1, [6], id="k7-w1-single-layer"),
    pytest.param(7, 2, [5, 6], id="k7-w2-legacy"),
    pytest.param(4, 4, [0, 1, 2, 3], id="k4-w4-every-channel"),
    pytest.param(3, 4, [0, 0, 1, 2], id="k3-w4-one-layer-clamped"),
    pytest.param(1, 3, [0, 0, 0], id="k1-w3-all-clamped"),
]


# --------------------------------------------------------------------------- criterion 2: preset


@pytest.mark.parametrize("field, expected", SPEC_FIELDS)
def test_preset_resolves_spec_field(field: str, expected: object):
    actual = getattr(_preset_cfg(), field)
    assert type(actual) is type(expected) and actual == expected, f"{PRESET}.{field} = {actual!r}, spec says {expected!r}"


def test_preset_keeps_sixteen_effective_layers():
    assert _preset_cfg().n_total_effective == 16


def test_preset_cuts_kv_cache_by_56_25_percent_against_standard_kv():
    cfg = _preset_cfg()
    standard_kv = replace(cfg, kv_mode="standard")
    assert 1.0 - cfg.kv_bytes_per_token() / standard_kv.kv_bytes_per_token() == 0.5625


def test_preset_differs_from_apex_250m_16exp_only_in_mid_and_wide_depth():
    """Story assumption: 2 mid layers of `apex_250m_16exp` move to 2 more Wide MoE layers; nothing else changes."""
    want = replace(get_preset_config("apex_250m_16exp"), n_global_mid=2, n_wide_cortex=4)
    assert _differing_fields(_preset_cfg(), want) == {}


# --------------------------------------------------------------------------- criterion 1: WM KV routing


@pytest.mark.parametrize("k_ch, n_wide_cortex, want_channels", WIDE_CHANNEL_CASES)
@pytest.mark.parametrize("entry_point", list(WM_FED_ENTRY_POINTS))
def test_wide_layer_reads_its_whitematter_channel(entry_point: str, k_ch: int, n_wide_cortex: int, want_channels: list[int]):
    torch.manual_seed(31)
    overrides, run = WM_FED_ENTRY_POINTS[entry_point]
    cfg = _mid2_cfg(n_wide_cortex=n_wide_cortex, wm_num_channels=k_ch, **overrides)
    model = OrganosWMModel(cfg).eval()
    _tag_wm_channels(model)
    seen = _spy_wide_kv(model)

    with torch.no_grad():
        run(model, _tokens(cfg, batch=2))

    assert seen == {i: {((ch,), (ch,))} for i, ch in enumerate(want_channels)}


def test_two_wide_layers_read_last_two_projected_ff_channels_when_loop_passes_are_cut():
    """Characterisation: with fewer loop passes `ff_wm` projects fewer channels; 2 Wide layers read the last two of them."""
    torch.manual_seed(35)
    cfg = _mid2_cfg(n_wide_cortex=2, kv_mode="ff_wm")
    model = OrganosWMModel(cfg).eval()
    _tag_wm_channels(model)
    seen = _spy_wide_kv(model)

    with torch.no_grad():
        h, _, _ = model.forward_hidden(_tokens(cfg, batch=2), n_loop_passes_override=1)

    # 2 prelude + 2 mid + 2 loop layers reach channels 0..2 of 7 (channel = layer * 7 // 12).
    assert seen == {0: {((1,), (1,))}, 1: {((2,), (2,))}}
    assert bool(torch.isfinite(h).all())


@pytest.mark.parametrize("n_wide_cortex", [1, 4])
@pytest.mark.parametrize(
    "kv_mode, wide_use_wm_kv",
    [("standard", False), ("standard", True), ("ff_wm", False), ("cyclic_wm", False)],
)
def test_wide_layers_keep_their_own_kv_when_whitematter_does_not_feed_them(kv_mode: str, wide_use_wm_kv: bool, n_wide_cortex: int):
    torch.manual_seed(32)
    cfg = _mid2_cfg(n_wide_cortex=n_wide_cortex, kv_mode=kv_mode, wide_use_wm_kv=wide_use_wm_kv)
    model = OrganosWMModel(cfg).eval()
    seen = _spy_wide_kv(model)

    with torch.no_grad():
        h, _, diags = model.forward_hidden(_tokens(cfg, batch=2))

    assert seen == {i: {OWN_KV} for i in range(n_wide_cortex)}
    assert h.shape == (2, cfg.seq_len, cfg.d_model) and bool(torch.isfinite(h).all())
    assert sorted(k for k in diags if k.startswith("wide_loads_l")) == [f"wide_loads_l{i}" for i in range(n_wide_cortex)]


@pytest.mark.parametrize("kv_mode", ["cyclic_wm", "ff_wm"])
def test_four_wide_layers_keep_strict_causality_and_eos_isolation(kv_mode: str):
    torch.manual_seed(33)
    cfg = _mid2_cfg(kv_mode=kv_mode)
    model = OrganosWMModel(cfg).eval()
    _wake_limbic_into_wide(model)
    _wake_wm_routers(model)

    x1 = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    t_cut = 9
    x2 = x1.clone()
    x2[:, t_cut:] = ((x1[:, t_cut:] + 5) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        h1, _, _ = model.forward_hidden(x1)
        h2, _, _ = model.forward_hidden(x2)
    assert float((h1[:, :t_cut, :] - h2[:, :t_cut, :]).abs().max().item()) == 0.0
    assert float((h1[:, t_cut:, :] - h2[:, t_cut:, :]).abs().max().item()) > 1e-4

    x_e1 = x1.clone()
    x_e1[:, 6] = cfg.eot_id
    x_e2 = x_e1.clone()
    x_e2[:, :6] = ((x_e1[:, :6] + 7) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        he1, _, _ = model.forward_hidden(x_e1)
        he2, _, _ = model.forward_hidden(x_e2)
    assert float((he1[:, 7:, :] - he2[:, 7:, :]).abs().max().item()) < 1e-5


def test_four_wide_layers_block_diffusion_cached_inference_matches_vectorized():
    torch.manual_seed(34)
    cfg = _mid2_cfg(**BLOCK_DIFFUSION)
    model = OrganosWMModel(cfg).eval()
    _wake_limbic_into_wide(model)
    with torch.no_grad():
        model.diff_t_w2.normal_(0, 0.05)
        model.diff_t_to_theme.normal_(0, 0.05)
    x = _tokens(cfg, batch=2)
    mask_bool, t_per_tok = model.sample_block_diffusion_noise(x)

    with torch.no_grad():
        h_vec, _, _ = model.forward_hidden_block_diffusion(x, mask_bool, t_per_tok)
        h_seq = model.forward_block_diffusion_cached_exact(x, mask_bool, t_per_tok)
    assert h_vec.shape == (2, cfg.seq_len, cfg.d_model) and bool(torch.isfinite(h_vec).all())
    assert float((h_vec - h_seq).abs().max().item()) < 1e-4


# --------------------------------------------------------------------------- criterion 3: tiny mid2/w4 model


@functools.cache
def _one_training_step(kv_mode: str) -> tuple[WMTorchConfig, OrganosWMModel, torch.Tensor, dict]:
    torch.manual_seed(21)
    cfg = _mid2_cfg(kv_mode=kv_mode)
    model = OrganosWMModel(cfg).train()
    # 4 rows * 0.25 = exactly 1 row gets the synthetic mid-sequence KV-eviction cut.
    x = _tokens(cfg, batch=4)
    y = torch.roll(x, shifts=-1, dims=1)
    loss, _, diags = model.compute_loss_and_diags(x, y, kv_evict_frac_active=0.25)
    loss.backward()
    return cfg, model, loss.detach(), diags


@pytest.mark.parametrize("kv_mode", ["cyclic_wm", "ff_wm"])
def test_tiny_w4_model_backward_gives_finite_gradient_on_every_trainable_parameter(kv_mode: str):
    _, model, loss, _ = _one_training_step(kv_mode)
    assert loss.ndim == 0 and bool(torch.isfinite(loss)), f"loss={loss}"

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert len({n.split(".")[1] for n, _ in trainable if n.startswith("wide.")}) == 4
    assert [n for n, p in trainable if p.grad is None] == []
    assert [n for n, p in trainable if not bool(torch.isfinite(p.grad).all())] == []


@pytest.mark.parametrize("kv_mode", ["cyclic_wm", "ff_wm"])
def test_tiny_w4_model_backward_gives_nonzero_gradient_on_every_loop_gain_pass(kv_mode: str):
    _, model, _, _ = _one_training_step(kv_mode)
    grad = model.loop_gain.grad
    assert grad is not None and tuple(grad.shape) == (4,)
    assert bool(torch.isfinite(grad).all()), grad
    assert bool((grad != 0).all()), grad


@pytest.mark.parametrize("kv_mode", ["cyclic_wm", "ff_wm"])
def test_tiny_w4_model_reports_expert_loads_for_all_four_wide_layers(kv_mode: str):
    cfg, _, _, diags = _one_training_step(kv_mode)
    loads = {k: v for k, v in diags.items() if k.startswith("wide_loads_l")}
    assert sorted(loads) == ["wide_loads_l0", "wide_loads_l1", "wide_loads_l2", "wide_loads_l3"]
    for name, load in loads.items():
        assert tuple(load.shape) == (cfg.wide_n_experts,), name
        assert bool(torch.isfinite(load).all()) and float(load.min()) >= 0.0, name
        assert float(load.sum()) == pytest.approx(1.0, abs=1e-5), name


def test_tiny_w4_cyclic_six_pass_forward_matches_exact_autoregressive():
    torch.manual_seed(24)
    cfg = _mid2_cfg(kv_mode="cyclic_wm")
    model = OrganosWMModel(cfg).eval()
    _wake_limbic_into_wide(model)  # WM routers stay at their prior: see _wake_wm_routers
    x = _tokens(cfg, batch=2)
    y = torch.roll(x, shifts=-1, dims=1)

    with torch.no_grad():
        h_ar = model.forward_hidden_autoregressive_exact(x)
        h_one, _, _ = model.forward_hidden(x, n_nograd_passes_override=1, n_grad_passes_override=0)
        h_six, _, _ = model.forward_hidden(x, n_nograd_passes_override=6, n_grad_passes_override=0)
        loss_ar = float(model.chunked_cross_entropy(h_ar, y)[0].item())
        loss_six = float(model.chunked_cross_entropy(h_six, y)[0].item())

    assert h_ar.shape == h_six.shape == (2, cfg.seq_len, cfg.d_model)
    assert math.isfinite(loss_ar) and math.isfinite(loss_six)
    # The cyclic passes do real work here: one pass is far from the 6-pass state.
    assert float((h_one - h_six).abs().max().item()) > 1e-2
    # 16 tokens / 4 cyclic groups reach the fixed point in 4 passes, so 6 passes equal exact AR up to fp32 noise
    # (hidden-state bounds of test_cyclic_converges_to_exact_autoregressive).
    diff = (h_six - h_ar).abs()
    assert float(diff.mean().item()) < 5e-4 and float(diff.max().item()) < 1e-2
    assert abs(loss_six - loss_ar) < 1e-4


# --------------------------------------------------------------------------- criterion 4: train.py diagnostics


def test_update_moe_biases_nudges_each_of_four_wide_layers_from_its_own_loads():
    cfg = _mid2_cfg()
    model = OrganosWMModel(cfg)
    n_exp = cfg.wide_n_experts
    uniform = 1.0 / n_exp  # 1/16 is exact in fp32: an expert on target does not move

    diags = {}
    for i in range(4):
        loads = torch.full((n_exp,), uniform)
        loads[i] = uniform + 0.5  # overloaded expert, different per layer
        loads[i + 4] = 0.0  # starved expert
        diags[f"wide_loads_l{i}"] = loads
    model.update_moe_biases_(diags, bias_lr_scale=1.0)

    for i, blk in enumerate(model.wide):
        want = torch.zeros(n_exp)
        want[i] = -cfg.moe_bias_lr
        want[i + 4] = cfg.moe_bias_lr
        assert torch.allclose(blk.moe_bias, want, atol=1e-9), f"wide[{i}].moe_bias = {blk.moe_bias.tolist()}"


def _domain_val_sets(cfg: WMTorchConfig) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    """Three synthetic domains on disjoint token ranges, two batches of 8 rows each."""
    rng = np.random.default_rng(40)
    domains = ("fineweb", "code", "math")
    span = (cfg.vocab_size - 1) // len(domains)
    val_sets = {}
    for d_i, dom in enumerate(domains):
        batches = []
        for _ in range(2):
            x = rng.integers(1 + d_i * span, 1 + (d_i + 1) * span, size=(8, cfg.seq_len), dtype=np.int64)
            batches.append((x, np.roll(x, -1, axis=1)))
        val_sets[dom] = batches
    return val_sets


def _reference_domain_tvd(model: OrganosWMModel, val_sets: dict, n_layers: int) -> list[float]:
    """Per Wide layer: mean pairwise total-variation distance between the per-domain mean expert loads."""
    per_domain: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    with torch.no_grad():
        for batches in val_sets.values():
            diags = [model.compute_loss_and_diags(torch.from_numpy(x), torch.from_numpy(y))[2] for x, y in batches]
            for layer in range(n_layers):
                loads = torch.stack([d[f"wide_loads_l{layer}"] for d in diags])
                per_domain[layer].append(loads.double().mean(dim=0).numpy())
    return [
        float(np.mean([0.5 * np.abs(a - b).sum() for i, a in enumerate(doms) for b in doms[i + 1 :]]))
        for doms in per_domain
    ]


@pytest.mark.parametrize("n_wide_cortex", [2, 4])
def test_domain_expert_probe_reports_domain_tvd_for_every_wide_layer(n_wide_cortex: int):
    torch.manual_seed(3)
    cfg = _mid2_cfg(n_wide_cortex=n_wide_cortex)
    model = OrganosWMModel(cfg).eval()
    _wake_limbic_into_wide(model)
    val_sets = _domain_val_sets(cfg)

    out = train_mod.run_domain_expert_probe(model, val_sets, torch.device("cpu"))

    reference = _reference_domain_tvd(model, val_sets, n_wide_cortex)
    want = {f"tvd_domain_spec_l{i}": tvd for i, tvd in enumerate(reference)}
    # Fixture precondition: the domains differ and the layers do not all share one TVD, so wrong wiring shows.
    assert min(reference) > 0.0 and len({round(v, 9) for v in reference}) > 1, want
    got = {k: v for k, v in out.items() if k.startswith("tvd_domain_spec_l")}
    assert sorted(got) == sorted(want)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("n_wide_cortex", [2, 4])
def test_training_loop_balances_and_logs_every_wide_layer(n_wide_cortex: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The real `run_preset` training loop + final diagnostics; only sizes shrink to CPU scale."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(50)
    rng.integers(1, TINY_SCALE["vocab_size"], size=4096, dtype=np.uint16).tofile(data_dir / "shard_0000.bin")
    for dom in ("fineweb", "code"):
        rng.integers(1, TINY_SCALE["vocab_size"], size=1024, dtype=np.uint16).tofile(data_dir / f"val_{dom}.bin")

    real_ar_parity_check = train_mod.run_ar_parity_check

    def _ar_parity_check_at_tiny_scale(model, val_file, device, **_sizes):
        # `run_preset` asks for a 128-token parity window; shrink it to the tiny context.
        return real_ar_parity_check(model, val_file, device, seq_len=TINY_SCALE["seq_len"], batch_size=2)

    monkeypatch.setattr(train_mod, "run_ar_parity_check", _ar_parity_check_at_tiny_scale)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    total_steps = 5
    tcfg = WMTorchTrainConfig(
        batch_size=2,
        micro_batch_size=1,
        total_steps=total_steps,
        midpoint_eval_step=0,
        warmup_steps=1,
        log_every=1,
        ckpt_every=0,
        eval_batches_per_domain=1,
        eval_batch_size=2,
    )
    out_dir = tmp_path / "out"
    res = train_mod.run_preset(
        "apex_250m_16exp",
        data_dir,
        out_dir,
        tcfg,
        cfg_overrides={**TINY_SCALE, "n_global_mid": 2, "n_wide_cortex": n_wide_cortex},
        resume=False,
    )

    assert res["skips"] == 0
    assert [h["step"] for h in res["history"]] == [1, 2, 3, 4, 5]
    assert all(math.isfinite(h["train_loss"]) for h in res["history"])
    # Smallest expert load relative to a uniform share: between "one expert unused" and "perfectly balanced".
    assert all(0.0 <= h["moe_min_load_rel"] <= 1.0 for h in res["history"])

    state = torch.load(out_dir / "final_apex_250m_16exp_bf16.pt", weights_only=False)["model_bf16"]
    assert sorted(k for k in state if k.endswith(".moe_bias")) == [f"wide.{i}.moe_bias" for i in range(n_wide_cortex)]
    # Load-balancing biases move by `moe_bias_lr` per step until the freeze at 80% of the steps (4 of 5 here).
    max_bias = 4 * 0.005
    for i in range(n_wide_cortex):
        bias = state[f"wide.{i}.moe_bias"].float()
        assert float(bias.abs().max()) > 0.0, f"wide[{i}] load-balancing bias never moved"
        assert float(bias.abs().max()) <= max_bias * 1.01, f"wide[{i}].moe_bias = {bias.tolist()}"


def test_train_cli_runs_bench_for_mid2_w4_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`train.py --presets apex_250m_16exp_mid2_w4 --bench-only` parses and trains; `run_preset` is only shrunk to CPU size."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.random.default_rng(60).integers(1, TINY_SCALE["vocab_size"], size=4096, dtype=np.uint16).tofile(data_dir / "shard_0000.bin")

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
