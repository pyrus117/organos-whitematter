"""Unit tests for MiniMax MSA2 Shared-KV MQA (Stage 1) in `organos_wm_torch`."""
from __future__ import annotations

from dataclasses import replace
import math

import pytest
import torch

from organos_wm_torch.config import WMTorchTrainConfig, get_preset_config
from organos_wm_torch.model import (
    OrganosWMModel,
    WhiteMatterKVPool,
    _gqa_sdpa,
    precompute_rope,
    standard_causal_mask,
)
from organos_wm_torch.optim import build_optimizers, classify_param


def _tiny_msa2_cfg(kv_mode: str = "cyclic_wm"):
    preset = "msa2_wm_85m" if kv_mode == "cyclic_wm" else ("msa2_ff_wm_85m" if kv_mode == "ff_wm" else "msa2_std_85m")
    return replace(
        get_preset_config(preset),
        vocab_size=128,
        seq_len=16,
        d_model=64,
        n_head=2,
        n_kv_head=1,
        head_dim=64,
        msa2_rope_dim=16,
        msa2_v_dim=48,
        n_local_prelude=1,
        local_window=8,
        n_global_mid=1,
        n_loop_layers=1,
        n_loop_passes=2,
        trunk_ffn_dim=128,
        bigram_buckets=64,
        bigram_dim=16,
        limbic_n_fast=32,
        limbic_n_slow=64,
        limbic_lat_rank=8,
        limbic_theme_dim=32,
        limbic_query_rank=8,
        wm_num_channels=2,
        wm_cyclic_groups=4,
        wm_nograd_passes=1,
        wm_grad_passes=1,
        n_wide_cortex=1,
        wide_n_experts=4,
        wide_top_k=2,
        wide_expert_dim=32,
        wide_shared_dim=64,
        moe_chunk_tokens=64,
        ce_chunk_tokens=16,
        compute_dtype="float32",
        grad_checkpoint=False,
    )


def test_msa2_preset_kv_geometry_and_4kib_page_alignment() -> None:
    apex = get_preset_config("apex_85m_base")
    std_gqa = replace(apex, kv_mode="standard", wide_use_wm_kv=False)
    m_std = get_preset_config("msa2_std_85m")
    m_wm = get_preset_config("msa2_wm_85m")
    m_ff = get_preset_config("msa2_ff_wm_85m")

    # 16-token FP8 block == exact 4 KiB NVMe page per stored channel/layer
    for cfg in (m_std, m_wm, m_ff):
        assert cfg.is_msa2_shared_kv
        assert cfg.rope_dim == 64
        assert cfg.v_head_dim == 192
        assert cfg.rope_dim + cfg.v_head_dim == cfg.head_dim == 256
        assert 16 * cfg.n_kv_head * cfg.head_dim * 1 == 4096

    # KV byte ratios vs standard GQA (12 eff layers * 2 * 4 * 64 = 6144 B/tok FP8)
    assert std_gqa.kv_bytes_per_token(1) == 6144
    assert apex.kv_bytes_per_token(1) == 2560  # 41.67%
    assert m_std.kv_bytes_per_token(1) == 3072  # 50.00%
    assert m_wm.kv_bytes_per_token(1) == 1280  # 20.83% (4.8x cut!)
    assert m_ff.kv_bytes_per_token(1) == 1280  # 20.83% (4.8x cut!)


def test_rotary_free_values_and_partial_rope() -> None:
    torch.manual_seed(0)
    cfg = _tiny_msa2_cfg("cyclic_wm")
    pool = WhiteMatterKVPool(cfg)
    assert hasattr(pool, "c_proj") and not hasattr(pool, "k_proj") and not hasattr(pool, "v_proj")

    b, t, l_src, d = 2, 8, cfg.n_trunk_effective, cfg.d_model
    stacked = torch.randn(b, t, l_src, d)
    cos, sin = precompute_rope(32, cfg.rope_dim, cfg.rope_base, stacked.device)
    pos_a = torch.arange(t)
    pos_b = torch.arange(t) + 10

    k_a, v_a = pool.project_cyclic(stacked, cos, sin, pos_a)
    k_b, v_b = pool.project_cyclic(stacked, cos, sin, pos_b)

    assert k_a.shape == (cfg.wm_num_channels, b, cfg.n_kv_head, t, cfg.head_dim)
    assert v_a.shape == (cfg.wm_num_channels, b, cfg.n_kv_head, t, cfg.v_head_dim)
    # V must be 100% rotary-free (bit-identical across positions)
    assert torch.equal(v_a, v_b)
    # K's rotary slice must change with position, while K's non-rotary slice must stay identical
    assert not torch.allclose(k_a[..., : cfg.msa2_rope_dim], k_b[..., : cfg.msa2_rope_dim])
    assert torch.equal(k_a[..., cfg.msa2_rope_dim :], k_b[..., cfg.msa2_rope_dim :])


def test_padded_sdpa_matches_exact_manual_attention() -> None:
    torch.manual_seed(1)
    b, h_q, h_kv, t, d_qk, d_v = 2, 4, 1, 16, 64, 48
    q = torch.randn(b, h_q, t, d_qk)
    k = torch.randn(b, h_kv, t, d_qk)
    v = torch.randn(b, h_kv, t, d_v)
    seg = torch.zeros((b, t), dtype=torch.long)
    mask = standard_causal_mask(seg, local_window=0, dtype=torch.float32)

    y_sdpa = _gqa_sdpa(q, k, v, mask)
    assert y_sdpa.shape == (b, h_q, t, d_v)

    k_rep = k.repeat_interleave(h_q // h_kv, dim=1)
    v_rep = v.repeat_interleave(h_q // h_kv, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-2, -1)) / math.sqrt(d_qk) + mask
    probs = torch.softmax(scores, dim=-1)
    y_ref = torch.matmul(probs, v_rep)
    assert torch.allclose(y_sdpa, y_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kv_mode", ["standard", "ff_wm", "cyclic_wm"])
def test_msa2_strict_causality(kv_mode: str) -> None:
    torch.manual_seed(42)
    cfg = _tiny_msa2_cfg(kv_mode)
    model = OrganosWMModel(cfg).eval()
    if model.wm_pool is not None:
        with torch.no_grad():
            model.wm_pool.router_c_w.normal_(0, 0.05)

    tokens = torch.randint(1, cfg.vocab_size, (2, 16))
    tokens_pert = tokens.clone()
    tokens_pert[:, 10:] = (tokens_pert[:, 10:] + 17) % (cfg.vocab_size - 1) + 1

    with torch.no_grad():
        h_a, _, _ = model.forward_hidden(tokens)
        h_b, _, _ = model.forward_hidden(tokens_pert)

    diff_prefix = (h_a[:, :10, :] - h_b[:, :10, :]).abs().max().item()
    diff_suffix = (h_a[:, 10:, :] - h_b[:, 10:, :]).abs().max().item()
    assert diff_prefix == 0.0, f"{kv_mode} causality leak: {diff_prefix}"
    assert diff_suffix > 1e-4, f"{kv_mode} perturbation had no effect on suffix"


@pytest.mark.parametrize("kv_mode", ["standard", "ff_wm", "cyclic_wm"])
def test_msa2_backward_and_optimizer_step(kv_mode: str) -> None:
    torch.manual_seed(7)
    cfg = _tiny_msa2_cfg(kv_mode)
    tcfg = WMTorchTrainConfig(peak_lr=1e-3, total_steps=10, warmup_steps=2)
    model = OrganosWMModel(cfg).train()

    # Check optimizer routing for MSA2 params
    for name, p in model.named_parameters():
        kind, _, _ = classify_param(name, p, tcfg)
        if name.endswith("wm_pool.c_proj"):
            assert kind == "batched_muon3d"
        if name.endswith(".w_c"):
            assert kind == "muon2d"

    opts = build_optimizers(model, tcfg)
    x = torch.randint(1, cfg.vocab_size, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)
    loss, _, _ = model.compute_loss_and_diags(x, y, kv_evict_frac_active=0.12)
    assert torch.isfinite(loss)
    loss.backward()

    # Every core attention / WM param should have finite non-zero gradients
    checked = 0
    for name, p in model.named_parameters():
        if name.endswith((".w_q", ".w_proj", ".w_c", "wm_pool.c_proj")):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
            assert p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"
            checked += 1
    assert checked > 0

    for opt in opts:
        opt.step()
        opt.zero_grad(set_to_none=True)


def test_msa2_cyclic_ar_exact_parity() -> None:
    torch.manual_seed(99)
    cfg = _tiny_msa2_cfg("cyclic_wm")
    model = OrganosWMModel(cfg).eval()
    with torch.no_grad():
        model.wm_pool.router_c_w.normal_(0, 0.05)
        model.wide[0].theme_gate.fill_(0.3)
        model.wide[0].moe_limbic_gate_w.normal_(0, 0.05)

    x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    x[0, 7] = cfg.eot_id
    with torch.no_grad():
        h_ar = model.forward_hidden_autoregressive_exact(x)
        p_conv = cfg.seq_len // cfg.wm_cyclic_groups
        h_cyc_a, _, _ = model.forward_hidden(x, n_nograd_passes_override=p_conv, n_grad_passes_override=0)
        h_cyc_b, _, _ = model.forward_hidden(x, n_nograd_passes_override=p_conv + 2, n_grad_passes_override=0)

    # Exact fixed-point convergence (0.0!)
    assert float((h_cyc_a - h_cyc_b).abs().max().item()) == 0.0
    mean_diff = float((h_cyc_a - h_ar).abs().mean().item())
    max_diff = float((h_cyc_a - h_ar).abs().max().item())
    assert mean_diff < 5e-4 and max_diff < 1e-2, f"MSA2 cyclic-vs-AR mismatch: mean={mean_diff}, max={max_diff}"
