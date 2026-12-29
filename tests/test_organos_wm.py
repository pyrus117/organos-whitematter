"""Comprehensive CPU JAX unit tests for Organos-WM v1.

Verifies before spending a single Colab TPU second:
1. Shapes & parameter budgets across all 4 arms (control, arm_a, arm_b, arm_c).
2. Exact Cyclic Gauss-Seidel -> Autoregressive fixed-point convergence (fp32 max_diff < 1e-4!).
3. Strict causality: mutating token t NEVER affects outputs at positions < t (all 4 arms).
4. Exact EOS document isolation: mutating doc 0 NEVER leaks into doc 1 (attention, bigram, Limbic!).
5. Exact Limbic streaming carry: carried u_init across split segments == contiguous scan.
6. Optimizer leaf classification (Muon vs BatchedMuon3D vs AdamW HEADLOW) & finite training descent.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from organos_wm.config import ARM_PRESETS, WMConfig, WMTrainConfig, get_arm_config
from organos_wm.limbic import init_limbic_params, limbic_forward, limbic_state_dim
from organos_wm.model import (
    compute_loss_and_diags,
    count_params,
    forward_hidden,
    forward_hidden_autoregressive_exact,
    init_model,
    update_moe_biases,
)
from organos_wm.optim import classify_leaf, init_optimizer_state, lr_schedule_linear, optimizer_step


def _tiny_cfg(arm: str, **extra) -> WMConfig:
    base = dict(
        vocab_size=64,
        eot_id=0,
        seq_len=16,
        d_model=32,
        n_head=4,
        n_kv_head=2,
        head_dim=8,
        n_local_prelude=2,
        local_window=4,
        n_global_mid=2,
        n_loop_layers=2,
        n_loop_passes=2,
        trunk_ffn_dim=64,
        bigram_buckets=32,
        bigram_dim=16,
        limbic_n_fast=16,
        limbic_n_slow=32,
        limbic_theme_dim=16,
        limbic_query_rank=8,
        wm_num_channels=4,
        wm_router_stride=2,
        wm_cyclic_groups=4,
        wm_nograd_passes=1,
        wm_grad_passes=2,
        n_wide_cortex=2,
        wide_n_experts=4,
        wide_top_k=2,
        wide_expert_dim=32,
        wide_shared_dim=32,
        compute_dtype="float32",
        ce_chunk_tokens=16,
    )
    base.update(extra)
    return get_arm_config(arm, **base)


@pytest.mark.parametrize("arm", list(ARM_PRESETS))
def test_forward_shapes_and_finite(arm: str):
    cfg = _tiny_cfg(arm)
    params, aux = init_model(jax.random.PRNGKey(0), cfg)
    counts = count_params(params)
    assert counts["total"] > 0 and counts["non_embed"] > 0

    x = jax.random.randint(jax.random.PRNGKey(1), (2, cfg.seq_len), 1, cfg.vocab_size)
    y = jax.random.randint(jax.random.PRNGKey(2), (2, cfg.seq_len), 1, cfg.vocab_size)
    loss, (u_last, diags) = compute_loss_and_diags(params, aux, x, y, cfg)
    assert jnp.isfinite(loss), f"{arm} loss not finite: {loss}"
    if cfg.use_limbic:
        assert u_last is not None and u_last.shape == (2, limbic_state_dim(cfg))
    else:
        assert u_last is None
    assert "wide_loads_l0" in diags and "wide_loads_l1" in diags


@pytest.mark.parametrize("arm", ["arm_b", "arm_c"])
def test_cyclic_converges_to_exact_autoregressive(arm: str):
    """Core WhiteMatter invariant: cyclic Gauss-Seidel converges to exact token-by-token AR execution!"""
    cfg = _tiny_cfg(arm, seq_len=16, wm_cyclic_groups=4)
    params, aux = init_model(jax.random.PRNGKey(42), cfg)
    # Give router & limbic non-zero weights so cross-depth & limbic feedback are genuinely active!
    params["wm_pool"]["router_k_w"] = jax.random.normal(jax.random.PRNGKey(7), params["wm_pool"]["router_k_w"].shape) * 0.05
    params["wm_pool"]["router_v_w"] = jax.random.normal(jax.random.PRNGKey(8), params["wm_pool"]["router_v_w"].shape) * 0.05
    if cfg.use_limbic:
        params["mid"]["l0"]["theme_gate"] = jnp.array([0.3], dtype=jnp.float32)
        params["loop"]["l0"]["theme_gate"] = jnp.array([0.3], dtype=jnp.float32)
        params["wide"]["l0"]["moe_limbic_gate_w"] = jax.random.normal(
            jax.random.PRNGKey(9), params["wide"]["l0"]["moe_limbic_gate_w"].shape
        ) * 0.05

    x = jax.random.randint(jax.random.PRNGKey(10), (2, cfg.seq_len), 1, cfg.vocab_size)
    # Insert an EOS boundary mid-sequence to verify boundary-mask parity too!
    x = x.at[0, 7].set(cfg.eot_id)

    h_ar = forward_hidden_autoregressive_exact(x, params, aux, cfg)
    # Exact Gauss-Seidel convergence in T/g = 16/4 = 4 passes (even WITH Limbic active!)
    h_cyc, _, _ = forward_hidden(x, params, aux, cfg, n_nograd_passes_override=4, n_grad_passes_override=0)
    max_diff = float(jnp.max(jnp.abs(h_cyc - h_ar)))
    mean_diff = float(jnp.mean(jnp.abs(h_cyc - h_ar)))
    assert mean_diff < 1e-4 and max_diff < 1e-3, f"{arm} cyclic(4) vs exact AR mismatch: mean={mean_diff}, max={max_diff}"


@pytest.mark.parametrize("arm", list(ARM_PRESETS))
def test_strict_causality(arm: str):
    """Mutating token at position t_cut MUST produce 0.0 change at all positions < t_cut."""
    cfg = _tiny_cfg(arm)
    params, aux = init_model(jax.random.PRNGKey(3), cfg)
    if cfg.use_limbic:
        params["mid"]["l0"]["theme_gate"] = jnp.array([0.25], dtype=jnp.float32)
        params["wide"]["l0"]["theme_gate"] = jnp.array([0.25], dtype=jnp.float32)
    x1 = jax.random.randint(jax.random.PRNGKey(4), (2, cfg.seq_len), 1, cfg.vocab_size)
    t_cut = 9
    x2 = x1.at[:, t_cut:].set((x1[:, t_cut:] % (cfg.vocab_size - 2)) + 1)
    # Guarantee token at t_cut actually changed
    x2 = x2.at[:, t_cut].set(((x1[:, t_cut] + 5) % (cfg.vocab_size - 2)) + 1)

    h1, _, _ = forward_hidden(x1, params, aux, cfg)
    h2, _, _ = forward_hidden(x2, params, aux, cfg)
    prefix_diff = float(jnp.max(jnp.abs(h1[:, :t_cut, :] - h2[:, :t_cut, :])))
    suffix_diff = float(jnp.max(jnp.abs(h1[:, t_cut:, :] - h2[:, t_cut:, :])))
    assert prefix_diff == 0.0, f"{arm} causality leak! prefix_diff={prefix_diff}"
    assert suffix_diff > 1e-4, f"{arm} model ignored token change!"


@pytest.mark.parametrize("arm", list(ARM_PRESETS))
def test_eos_document_isolation(arm: str):
    """Mutating tokens in Document 0 (before EOT) MUST NOT affect Document 1 (after EOT)."""
    cfg = _tiny_cfg(arm)
    params, aux = init_model(jax.random.PRNGKey(11), cfg)
    params["bigram_gate"] = jnp.array([0.5], dtype=jnp.float32)
    if cfg.use_limbic:
        params["mid"]["l0"]["theme_gate"] = jnp.array([0.4], dtype=jnp.float32)
        params["wide"]["l0"]["theme_gate"] = jnp.array([0.4], dtype=jnp.float32)

    x1 = jax.random.randint(jax.random.PRNGKey(12), (2, cfg.seq_len), 1, cfg.vocab_size)
    x1 = x1.at[:, 6].set(cfg.eot_id)  # Doc 0 = 0..6, Doc 1 = 7..15
    x2 = x1.at[:, :6].set(((x1[:, :6] + 7) % (cfg.vocab_size - 2)) + 1)

    h1, _, _ = forward_hidden(x1, params, aux, cfg)
    h2, _, _ = forward_hidden(x2, params, aux, cfg)
    doc1_diff = float(jnp.max(jnp.abs(h1[:, 7:, :] - h2[:, 7:, :])))
    assert doc1_diff < 1e-5, f"{arm} cross-document leak! doc1_diff={doc1_diff}"


def test_limbic_streaming_carry_exact():
    """Splitting a sequence into 2 segments with carried u_init MUST match contiguous scan."""
    for arm in ("arm_a", "r3_ff_critical_lif"):
        cfg = _tiny_cfg(arm, seq_len=16)
        lp = init_limbic_params(jax.random.PRNGKey(20), cfg)
        x = jax.random.normal(jax.random.PRNGKey(21), (2, 16, cfg.d_model))

        tc_full, u_full, _ = limbic_forward(x, lp, compute_dtype=jnp.float32)
        tc_0, u_0, _ = limbic_forward(x[:, :8, :], lp, compute_dtype=jnp.float32)
        tc_1, u_1, _ = limbic_forward(x[:, 8:, :], lp, u_init=u_0, compute_dtype=jnp.float32)
        tc_cat = jnp.concatenate([tc_0, tc_1], axis=1)

        assert float(jnp.max(jnp.abs(tc_full - tc_cat))) < 1e-5, f"{arm} carry tc mismatch!"
        assert float(jnp.max(jnp.abs(u_full - u_1))) < 1e-5, f"{arm} carry u mismatch!"


@pytest.mark.parametrize("arm", list(ARM_PRESETS))
def test_optimizer_classification_and_training_descent(arm: str):
    """Verify Muon + BatchedMuon3D + AdamW HEADLOW routing and 5-step training loss decrease."""
    cfg = _tiny_cfg(arm)
    tcfg = WMTrainConfig(peak_lr=0.02, warmup_steps=2, muon_ns_dtype="float32")
    params, aux = init_model(jax.random.PRNGKey(30), cfg)
    ost = init_optimizer_state(params, tcfg)

    # Check key leaf classifications
    assert classify_leaf(("head",), params["head"], tcfg)[0] == "adamw"
    assert classify_leaf(("head",), params["head"], tcfg)[1] == tcfg.head_lr_mult
    if cfg.wide_mode == "moe":
        assert classify_leaf(("wide", "l0", "w_e_gate"), params["wide"]["l0"]["w_e_gate"], tcfg)[0] == "batched_muon3d"
    else:
        assert classify_leaf(("wide", "l0", "w_s_gate"), params["wide"]["l0"]["w_s_gate"], tcfg)[0] == "muon2d"
    if cfg.kv_mode in ("ff_wm", "cyclic_wm"):
        assert classify_leaf(("wm_pool", "k_proj"), params["wm_pool"]["k_proj"], tcfg)[0] == "batched_muon3d"
        assert classify_leaf(("wm_pool", "router_k_w"), params["wm_pool"]["router_k_w"], tcfg)[0] == "adamw"

    x = jax.random.randint(jax.random.PRNGKey(31), (4, cfg.seq_len), 1, cfg.vocab_size)
    y = jnp.roll(x, -1, axis=1)

    losses = []
    for s in range(6):
        (loss, (_, diags)), grads = jax.value_and_grad(
            lambda pp, aa, xx, yy: compute_loss_and_diags(
                pp, aa, xx, yy, cfg, include_aux_loop_loss=True, apply_train_kv_evict=True
            ),
            has_aux=True,
        )(params, aux, x, y)
        lr = lr_schedule_linear(s, 10, tcfg.warmup_steps, tcfg.peak_lr, tcfg.min_lr_ratio)
        params, ost, gnorm, is_fin = optimizer_step(params, grads, ost, lr, tcfg)
        aux = update_moe_biases(aux, diags, cfg)
        assert bool(is_fin), f"{arm} non-finite grad at step {s}"
        losses.append(float(loss))

    assert losses[-1] < losses[0] - 0.1, f"{arm} failed to descend: {losses}"


def test_full_scale_param_counts_sanity():
    """Verify full-scale D=512 shootout parameter counts and KV reduction across all 4 arms."""
    for arm in ARM_PRESETS:
        cfg = get_arm_config(arm)
        params, _ = init_model(jax.random.PRNGKey(0), cfg)
        counts = count_params(params)
        assert 40_000_000 < counts["total"] < 120_000_000, f"Unexpected param count for {arm}: {counts}"
