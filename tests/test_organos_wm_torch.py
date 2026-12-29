"""Unit & parity tests for PyTorch ROCm/CUDA Organos-WM (`src/organos_wm_torch/`)."""
from __future__ import annotations

import pytest
import torch

from organos_wm_torch.config import PRESETS, WMTorchConfig, WMTorchTrainConfig, get_preset_config
from organos_wm_torch.limbic import CriticalGatedLIFLimbic, limbic_state_dim, parallel_leaky_scan
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import build_optimizers, lr_schedule_linear, set_optimizers_lr


def _tiny_cfg(preset: str, **extra) -> WMTorchConfig:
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
        limbic_lat_rank=8,
        limbic_theme_dim=16,
        limbic_query_rank=8,
        wm_num_channels=4,
        wm_router_stride=2,
        wm_cyclic_groups=4,
        wm_nograd_passes=1,
        wm_grad_passes=1,
        n_wide_cortex=2,
        wide_n_experts=8,
        wide_top_k=2,
        wide_expert_dim=16,
        wide_shared_dim=32,
        moe_chunk_tokens=16,
        ce_chunk_tokens=16,
        compute_dtype="float32",
        grad_checkpoint=False,
    )
    base.update(extra)
    if get_preset_config(preset).is_msa2_shared_kv:
        base.setdefault("n_kv_head", 1)
        if "head_dim" not in extra:
            base["head_dim"] = 16
        base.setdefault("msa2_rope_dim", 4)
        base.setdefault("msa2_v_dim", base["head_dim"] - base["msa2_rope_dim"])
    return get_preset_config(preset, **base)


def test_parallel_leaky_scan_matches_sequential_exact():
    """Verify O(log T) Hillis-Steele scan matches exact sequential recurrence with resets & u_init."""
    torch.manual_seed(0)
    b, t, n = 2, 19, 12
    inp = torch.randn(b, t, n)
    beta = torch.rand(b, t, n) * 0.4 + 0.55
    reset = torch.zeros(b, t, dtype=torch.bool)
    reset[0, 5] = True
    reset[1, 11] = True
    u0 = torch.randn(b, n)

    u_par, last_par = parallel_leaky_scan(inp, beta, reset_mask=reset, u_init=u0)
    # Sequential reference
    u_ref = []
    cur = u0.clone()
    for step in range(t):
        cur = torch.where(reset[:, step : step + 1], torch.zeros_like(cur), cur)
        cur = beta[:, step, :] * cur + inp[:, step, :]
        u_ref.append(cur)
    u_seq = torch.stack(u_ref, dim=1)
    assert float((u_par - u_seq).abs().max().item()) < 1e-5
    assert float((last_par - u_seq[:, -1, :]).abs().max().item()) < 1e-5


def test_gated_lif_streaming_carry_exact():
    """Split-segment streaming carry for CriticalGatedLIFLimbic MUST match contiguous scan."""
    torch.manual_seed(1)
    cfg = _tiny_cfg("apex_250m_64exp", seq_len=16)
    lim = CriticalGatedLIFLimbic(cfg)
    x = torch.randn(2, 16, cfg.d_model)
    tc_full, u_full, _ = lim(x)
    tc_0, u_0, _ = lim(x[:, :8, :])
    tc_1, u_1, _ = lim(x[:, 8:, :], u_init=u_0)
    tc_cat = torch.cat([tc_0, tc_1], dim=1)
    assert float((tc_full - tc_cat).abs().max().item()) < 1e-5
    assert float((u_full - u_1).abs().max().item()) < 1e-5


@pytest.mark.parametrize("preset", list(PRESETS))
def test_strict_causality_and_eos_isolation(preset: str):
    torch.manual_seed(2)
    cfg = _tiny_cfg(preset)
    model = OrganosWMModel(cfg).eval()
    if model.wm_pool is not None:
        with torch.no_grad():
            if cfg.is_msa2_shared_kv:
                model.wm_pool.router_c_w.normal_(0, 0.05)
            else:
                model.wm_pool.router_k_w.normal_(0, 0.05)
                model.wm_pool.router_v_w.normal_(0, 0.05)
    if cfg.use_limbic:
        with torch.no_grad():
            model.wide[0].theme_gate.fill_(0.35)
            model.wide[0].moe_limbic_gate_w.normal_(0, 0.05)
    if cfg.use_interoception:
        with torch.no_grad():
            model.intero_to_loop.normal_(0, 0.05)
            model.intero_to_limbic.normal_(0, 0.05)
            model.intero_to_theme.normal_(0, 0.05)

    x1 = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    t_cut = 9
    x2 = x1.clone()
    x2[:, t_cut:] = ((x1[:, t_cut:] + 5) % (cfg.vocab_size - 2)) + 1

    with torch.no_grad():
        h1, u1, _ = model.forward_hidden(x1)
        h2, _, _ = model.forward_hidden(x2)
    if cfg.use_limbic:
        assert u1 is not None and u1.shape == (2, limbic_state_dim(cfg))
    assert float((h1[:, :t_cut, :] - h2[:, :t_cut, :]).abs().max().item()) == 0.0
    assert float((h1[:, t_cut:, :] - h2[:, t_cut:, :]).abs().max().item()) > 1e-4

    # EOS document isolation
    x_e1 = x1.clone()
    x_e1[:, 6] = cfg.eot_id
    x_e2 = x_e1.clone()
    x_e2[:, :6] = ((x_e1[:, :6] + 7) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        he1, _, _ = model.forward_hidden(x_e1)
        he2, _, _ = model.forward_hidden(x_e2)
    assert float((he1[:, 7:, :] - he2[:, 7:, :]).abs().max().item()) < 1e-5


def test_cyclic_converges_to_exact_autoregressive():
    for preset in ("apex_250m_64exp", "apex_85m_intero"):
        torch.manual_seed(42)
        cfg = _tiny_cfg(preset, seq_len=16, wm_cyclic_groups=4)
        model = OrganosWMModel(cfg).eval()
        with torch.no_grad():
            model.wm_pool.router_k_w.normal_(0, 0.05)
            model.wm_pool.router_v_w.normal_(0, 0.05)
            model.wide[0].theme_gate.fill_(0.3)
            model.wide[0].moe_limbic_gate_w.normal_(0, 0.05)
            if cfg.use_interoception:
                model.intero_to_loop.normal_(0, 0.05)
                model.intero_to_limbic.normal_(0, 0.05)
                model.intero_to_theme.normal_(0, 0.05)
        x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
        x[0, 7] = cfg.eot_id
        with torch.no_grad():
            h_ar = model.forward_hidden_autoregressive_exact(x)
            p_conv = cfg.seq_len if cfg.use_interoception else (cfg.seq_len // cfg.wm_cyclic_groups)
            h_cyc_a, _, _ = model.forward_hidden(x, n_nograd_passes_override=p_conv, n_grad_passes_override=0)
            h_cyc_b, _, _ = model.forward_hidden(x, n_nograd_passes_override=p_conv + 2, n_grad_passes_override=0)
        # Exact fixed-point convergence (bit-exact 0.0!)
        assert float((h_cyc_a - h_cyc_b).abs().max().item()) == 0.0, f"{preset} did not reach fixed point"
        # Matches token-by-token AR up to fp32 BLAS reduction-order noise across 16 recurrent steps
        mean_diff = float((h_cyc_a - h_ar).abs().mean().item())
        max_diff = float((h_cyc_a - h_ar).abs().max().item())
        assert mean_diff < 5e-4 and max_diff < 1e-2, f"{preset}: mean={mean_diff}, max={max_diff}"


@pytest.mark.parametrize("preset", ["apex_250m_64exp", "control_250m_64exp", "ff_250m_64exp", "apex_85m_base", "apex_85m_intero"])
def test_training_descent_and_grad_checkpoint(preset: str):
    torch.manual_seed(7)
    cfg = _tiny_cfg(preset, grad_checkpoint=True)
    tcfg = WMTorchTrainConfig(peak_lr=0.02, warmup_steps=2, total_steps=10)
    model = OrganosWMModel(cfg).train()
    opts = build_optimizers(model, tcfg)
    x = torch.randint(1, cfg.vocab_size, (4, cfg.seq_len))
    y = torch.roll(x, shifts=-1, dims=1)

    losses = []
    for s in range(6):
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss, _, diags = model.compute_loss_and_diags(x, y, kv_evict_frac_active=0.25)
        loss.backward()
        set_optimizers_lr(opts, lr_schedule_linear(s, 10, 2, 0.02, 0.0))
        for o in opts:
            o.step()
        model.post_step_constraints_()
        model.update_moe_biases_(diags, bias_lr_scale=1.0)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] - 0.1, f"{preset} failed to descend: {losses}"


def test_full_250m_param_counts():
    for preset in ("apex_250m_64exp", "apex_250m_32exp", "control_250m_64exp", "apex_250m_16exp", "apex_250m_64exp_bd3"):
        cfg = get_preset_config(preset)
        # Use meta device so we check 250M parameter counts instantaneously with 0 RAM!
        with torch.device("meta"):
            m = OrganosWMModel(cfg)
            counts = m.param_counts()
        assert 190_000_000 < counts["total"] < 280_000_000, f"{preset}: {counts}"


def test_block_diffusion_zero_leak_and_eos_isolation():
    """Verify (1) masked tokens NEVER leak from x_clean -> x_noisy, (2) future blocks NEVER leak, (3) EOT isolates docs."""
    torch.manual_seed(101)
    cfg = _tiny_cfg("apex_250m_64exp_bd3", seq_len=16, diffusion_block_size=4, local_window=6)
    model = OrganosWMModel(cfg).eval()
    with torch.no_grad():
        model.wm_pool.router_k_w.normal_(0, 0.05)
        model.wm_pool.router_v_w.normal_(0, 0.05)
        model.wide[0].theme_gate.fill_(0.35)
        model.wide[0].moe_limbic_gate_w.normal_(0, 0.05)
        model.diff_t_w2.normal_(0, 0.05)
        model.diff_t_to_theme.normal_(0, 0.05)
        model.bigram_gate.fill_(0.3)

    x1 = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    mask_bool = torch.zeros((2, cfg.seq_len), dtype=torch.bool)
    mask_bool[:, [1, 2, 5, 6, 9, 10, 14, 15]] = True
    t_per_tok = torch.full((2, cfg.seq_len), 0.5, dtype=torch.float32)

    # (1) Mutating masked tokens inside block 2 (indices 9, 10) must NOT change block 2's noisy output at all!
    x_mut_mask = x1.clone()
    x_mut_mask[:, [9, 10]] = ((x1[:, [9, 10]] + 11) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        h1, _, _ = model.forward_hidden_block_diffusion(x1, mask_bool, t_per_tok)
        h_mut, _, _ = model.forward_hidden_block_diffusion(x_mut_mask, mask_bool, t_per_tok)
    assert float((h1[:, :12, :] - h_mut[:, :12, :]).abs().max().item()) == 0.0
    # Future block 3 DOES see clean block 2, so block 3 should change!
    assert float((h1[:, 12:, :] - h_mut[:, 12:, :]).abs().max().item()) > 1e-4

    # (2) Mutating any token in block 3 (indices 12..15) must NOT change blocks 0..2!
    x_mut_fut = x1.clone()
    x_mut_fut[:, 12:] = ((x1[:, 12:] + 9) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        h_fut, _, _ = model.forward_hidden_block_diffusion(x_mut_fut, mask_bool, t_per_tok)
    assert float((h1[:, :12, :] - h_fut[:, :12, :]).abs().max().item()) == 0.0

    # (3) EOT isolation: mutating tokens before EOT at pos 7 must not affect blocks 2..3 (pos 8..15)!
    x_e1 = x1.clone()
    x_e1[:, 7] = cfg.eot_id
    x_e2 = x_e1.clone()
    x_e2[:, :7] = ((x_e1[:, :7] + 13) % (cfg.vocab_size - 2)) + 1
    with torch.no_grad():
        he1, _, _ = model.forward_hidden_block_diffusion(x_e1, mask_bool, t_per_tok)
        he2, _, _ = model.forward_hidden_block_diffusion(x_e2, mask_bool, t_per_tok)
    assert float((he1[:, 8:, :] - he2[:, 8:, :]).abs().max().item()) < 1e-5


def test_block_diffusion_cached_inference_parity_exact():
    """Vectorized `[x_clean | x_noisy]` training MUST match sequential 7-channel WM KV block-cached inference!"""
    torch.manual_seed(202)
    cfg = _tiny_cfg("apex_250m_64exp_bd3", seq_len=16, diffusion_block_size=4, local_window=6)
    model = OrganosWMModel(cfg).eval()
    with torch.no_grad():
        model.wm_pool.router_k_w.normal_(0, 0.05)
        model.wm_pool.router_v_w.normal_(0, 0.05)
        model.wide[0].theme_gate.fill_(0.35)
        model.wide[0].moe_limbic_gate_w.normal_(0, 0.05)
        model.diff_t_w2.normal_(0, 0.05)
        model.diff_t_to_theme.normal_(0, 0.05)

    x = torch.randint(1, cfg.vocab_size, (2, cfg.seq_len))
    x[0, 7] = cfg.eot_id
    mask_bool, t_per_tok = model.sample_block_diffusion_noise(x)
    u0 = torch.randn(2, limbic_state_dim(cfg)) * 0.2

    with torch.no_grad():
        h_vec, _, _ = model.forward_hidden_block_diffusion(x, mask_bool, t_per_tok, u_init=u0)
        h_seq = model.forward_block_diffusion_cached_exact(x, mask_bool, t_per_tok, u_init=u0)
    max_diff = float((h_vec - h_seq).abs().max().item())
    assert max_diff < 1e-4, f"Vectorized vs sequential block-cached parity drift: max_diff={max_diff}"


def test_block_diffusion_training_descent_and_sampler():
    """Verify Arm 4 BD3-LM training descends cleanly with grad_checkpoint and parallel sampler runs."""
    torch.manual_seed(303)
    cfg = _tiny_cfg("apex_250m_64exp_bd3", seq_len=16, diffusion_block_size=4, grad_checkpoint=True)
    tcfg = WMTorchTrainConfig(peak_lr=0.02, warmup_steps=2, total_steps=10)
    model = OrganosWMModel(cfg).train()
    opts = build_optimizers(model, tcfg)
    x = torch.randint(1, cfg.vocab_size, (4, cfg.seq_len))
    mb, tp = model.sample_block_diffusion_noise(x, fixed_t=0.5)

    losses = []
    for s in range(6):
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss, _, diags = model.compute_loss_and_diags(x, x, mask_bool=mb, t_per_tok=tp, kv_evict_frac_active=0.25)
        loss.backward()
        set_optimizers_lr(opts, lr_schedule_linear(s, 10, 2, 0.02, 0.0))
        for o in opts:
            o.step()
        model.post_step_constraints_()
        model.update_moe_biases_(diags, bias_lr_scale=1.0)
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] - 0.1, f"apex_250m_64exp_bd3 failed to descend: {losses}"

    model.eval()
    prompt = x[:2, :8]
    out = model.generate_block_diffusion(prompt, n_new_blocks=2, steps_per_block=4, temperature=0.8)
    assert out.shape == (2, 16)
    assert torch.equal(out[:, :8], prompt)
    assert int(out.min().item()) >= 0 and int(out.max().item()) < cfg.vocab_size


def test_compute_step_lr_resume_ramp():
    from organos_wm_torch.train import compute_step_lr

    tcfg = WMTorchTrainConfig(total_steps=21880, warmup_steps=300, peak_lr=0.003, min_lr_ratio=0.0)
    lr_start = lr_schedule_linear(12500, 15258, 300, 0.003, 0.0)
    lr_target_end = lr_schedule_linear(12700, 21880, 300, 0.003, 0.0)

    lr_first = compute_step_lr(12500, tcfg, resume_step=12500, resume_lr_start=lr_start, resume_lr_ramp_steps=200)
    lr_mid = compute_step_lr(12599, tcfg, resume_step=12500, resume_lr_start=lr_start, resume_lr_ramp_steps=200)
    lr_last = compute_step_lr(12699, tcfg, resume_step=12500, resume_lr_start=lr_start, resume_lr_ramp_steps=200)
    lr_after = compute_step_lr(12700, tcfg, resume_step=12500, resume_lr_start=lr_start, resume_lr_ramp_steps=200)

    assert lr_start < lr_first < lr_mid < lr_last
    assert abs(lr_last - lr_target_end) < 1e-12
    assert abs(lr_after - lr_target_end) < 1e-12
    # Disabled ramp returns exact base schedule
    assert compute_step_lr(12500, tcfg, resume_step=12500, resume_lr_start=lr_start, resume_lr_ramp_steps=0) == lr_schedule_linear(12500, 21880, 300, 0.003, 0.0)

