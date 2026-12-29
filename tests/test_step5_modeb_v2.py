"""Unit & integration tests for Step 5 (Unchaining Mode B: BatchedMuon3D, mid-Cortex limbic_layer,
limbic_detach_router, and phrase-chunked limbic_fast_every).
"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.model import build_model
from organos.optim import BatchedMuon3D, build_optimizers
from organos.train import run_training


ALL_LIMBIC = ("lif_surrogate", "hebbian_oja", "hybrid")


def _mid_modeb_cfg(arch: str = "hybrid", **overrides) -> ModelConfig:
    base = dict(
        arch=arch,
        vocab=64,
        ctx=16,
        d_model=32,
        n_layer=4,
        n_head=4,
        mlp_mult=2,
        theme_dim=16,
        limbic_nodes=8,
        limbic_mode="mode_b",
        limbic_micro_hidden=16,
        limbic_layer=2,
        limbic_detach_input=False,
        limbic_detach_router=True,
        limbic_decay_min=0.60,
        limbic_decay_max=0.97,
        limbic_threshold=0.8,
        limbic_target_rate=0.15,
        limbic_lateral_scale=0.5,
        limbic_homeo_lr=0.05,
        limbic_hebb_lr=0.05,
        limbic_fast_every=4,
    )
    base.update(overrides)
    return ModelConfig(**base)


def test_batched_muon3d_matches_torch_muon_slice_by_slice():
    """BatchedMuon3D on (M, R, C) must match PyTorch 2.14 torch.optim.Muon applied per-slice."""
    g = torch.Generator().manual_seed(42)
    m, r, c = 4, 24, 12
    w_init = torch.randn(m, r, c, generator=g)

    p_batched = nn.Parameter(w_init.clone())
    opt_b = BatchedMuon3D([p_batched], lr=8e-3, weight_decay=0.1, momentum=0.95, nesterov=True)

    p_slices = [nn.Parameter(w_init[i].clone()) for i in range(m)]
    opt_s = torch.optim.Muon(
        p_slices, lr=8e-3, weight_decay=0.1, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw"
    )

    for _ in range(3):
        grad = torch.randn(m, r, c, generator=g) * 0.1
        p_batched.grad = grad.clone()
        for i in range(m):
            p_slices[i].grad = grad[i].clone()
        opt_b.step()
        opt_s.step()

    for i in range(m):
        diff = (p_batched.data[i] - p_slices[i].data).abs().max().item()
        assert diff < 5e-4, f"Slice {i} diverged from torch.optim.Muon (max_diff={diff:.2e})"


def test_batched_muon3d_skips_dormant_slices():
    """Dormant expert slices (exact zero grad) must be completely untouched — no decay or drift."""
    w_init = torch.randn(4, 16, 8)
    p = nn.Parameter(w_init.clone())
    opt = BatchedMuon3D([p], lr=1e-2, weight_decay=0.2)

    grad = torch.randn(4, 16, 8) * 0.1
    grad[2].zero_()  # expert 2 dormant
    p.grad = grad
    opt.step()

    assert torch.equal(p.data[2], w_init[2]), "Dormant expert 2 weights were modified!"
    assert torch.equal(opt.state[p]["momentum_buffer"][2], torch.zeros(16, 8))
    assert not torch.equal(p.data[0], w_init[0]), "Active expert 0 was not updated!"


@pytest.mark.parametrize("arch", ALL_LIMBIC)
def test_mid_cortex_strict_causality(arch):
    """Mutating token t=6 must have ZERO effect on logits at positions < 6 with limbic_layer=2."""
    cfg = _mid_modeb_cfg(arch)
    model = build_model(cfg, seed=7)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for i, blk in enumerate(model.blocks):
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if i < cfg.limbic_layer:
                assert blk.theme_proj is None and blk.theme_gate is None
            else:
                assert blk.theme_proj is not None and blk.theme_gate is not None
                blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]])
    x2 = x1.clone()
    x2[0, 6] = 59
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    assert torch.allclose(l1[:, :6], l2[:, :6], atol=1e-5), f"Mid-Cortex {arch} leaked future token!"
    assert not torch.allclose(l1[:, 6:], l2[:, 6:], atol=1e-5)


def test_limbic_detach_router_lets_micronets_train_early_cortex():
    """With limbic_detach_router=True & limbic_detach_input=False, MicroNetBank gradients reach Block 0."""
    cfg = _mid_modeb_cfg("hybrid", limbic_detach_input=False, limbic_detach_router=True, limbic_threshold=0.05)
    model = build_model(cfg, seed=3)
    with torch.no_grad():
        model.blocks[0].attn.proj.weight.normal_(0.0, 0.1)
        model.blocks[0].mlp.down.weight.normal_(0.0, 0.1)
    x = torch.randint(0, cfg.vocab, (2, 10))
    limbic_in = model.extract_limbic_input(x)
    assert model.limbic is not None
    theme_ctx, _ = model.limbic(limbic_in, x)
    theme_ctx.sum().backward()

    # Early Cortex Block 0 MUST receive gradients through MicroNetBank's h_norm path
    assert model.blocks[0].attn.qkv.weight.grad is not None
    assert model.blocks[0].attn.qkv.weight.grad.abs().sum().item() > 0.0
    # And the router weights w_in ALSO received gradients from JumpReLU
    assert model.limbic.w_in.weight.grad is not None
    assert model.limbic.w_in.weight.grad.abs().sum().item() > 0.0


def test_optimizer_routes_micronet_bank_to_batched_muon3d():
    cfg = _mid_modeb_cfg("hybrid")
    model = build_model(cfg, seed=0)
    tcfg = TrainConfig(optimizer="muon", lr=8e-3, limbic_lr_mult=0.25, micro_lr_mult=1.0, micro_muon=True)
    opts = build_optimizers(model, tcfg)
    assert len(opts) == 3  # Muon (2D), BatchedMuon3D (3D micro_bank), AdamW (rest)
    bm_opts = [o for o in opts if isinstance(o, BatchedMuon3D)]
    assert len(bm_opts) == 1
    assert bm_opts[0].param_groups[0]["lr_mult"] == 1.0
    assert bm_opts[0].param_groups[0]["weight_decay"] == tcfg.weight_decay
    assert len(bm_opts[0].param_groups[0]["params"]) == 2  # w1 and w2

    # theme_gate must use limbic_lr_mult (not full Cortex AdamW LR)
    adam_opts = [o for o in opts if isinstance(o, torch.optim.AdamW)]
    assert len(adam_opts) == 1
    gate_ids = {id(b.theme_gate) for b in model.blocks if b.theme_gate is not None}
    assert gate_ids
    for g in adam_opts[0].param_groups:
        g_ids = {id(p) for p in g["params"]}
        if g_ids & gate_ids:
            assert g["lr_mult"] == pytest.approx(tcfg.adam_mult * tcfg.limbic_lr_mult)


def test_init_weights_cortex_parity_across_flat_l0_l2():
    """Cortex weights (embed, blocks.0..N-1 attn/mlp, head) must be bit-identical across flat, l0, and l2."""
    flat_cfg = ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=4, n_head=4, mlp_mult=2)
    l0_cfg = _mid_modeb_cfg("hybrid", limbic_layer=0)
    l2_cfg = _mid_modeb_cfg("hybrid", limbic_layer=2)

    m_flat = build_model(flat_cfg, seed=0)
    m_l0 = build_model(l0_cfg, seed=0)
    m_l2 = build_model(l2_cfg, seed=0)
    f_sd = dict(m_flat.named_parameters())

    for arm in (m_l0, m_l2):
        for name, p in arm.named_parameters():
            if name in f_sd:
                assert torch.equal(p, f_sd[name]), f"Cortex init diverged from flat on {name}"


def test_post_step_update_zeros_w_lat_diagonal():
    """Hybrid/LIF post_step_update must re-zero the masked w_lat diagonal after Muon steps."""
    for arch in ("hybrid", "lif_surrogate"):
        m = build_model(_mid_modeb_cfg(arch), seed=0)
        with torch.no_grad():
            m.limbic.w_lat.fill_(1.25)
        m.limbic.post_step_update()
        assert torch.diagonal(m.limbic.w_lat).abs().max().item() == 0.0


def test_nonfinite_grad_guard_and_separate_limbic_clip():
    """Separate limbic clipping protects Cortex; non-finite gradients trigger False so step is skipped."""
    from organos.train import _clip_and_check_grads

    m = build_model(_mid_modeb_cfg("hybrid"), seed=0)
    for n, p in m.named_parameters():
        p.grad = torch.full_like(p, 1e4 if n.startswith("limbic.") else 0.01)
    assert _clip_and_check_grads(m, grad_clip=1.0) is True
    # Cortex grad must NOT be squashed by the 1e4 limbic spike
    assert m.blocks[0].attn.qkv.weight.grad.abs().mean().item() > 1e-3

    # Inject a NaN gradient in limbic -> must return False
    m.limbic.w_lat.grad[0, 1] = float("nan")
    assert _clip_and_check_grads(m, grad_clip=1.0) is False


def test_hybrid_causal_input_centering_counters_anisotropy():
    """Hybrid causal input centering removes a large constant mean shift without leaking future tokens."""
    cfg = _mid_modeb_cfg("hybrid", limbic_center=0.95)
    m = build_model(cfg, seed=0)
    m.train()
    # Strongly biased hidden states (like mid-Cortex Muon anisotropy)
    bias = torch.ones(1, 1, cfg.d_model) * 5.0
    x_biased = bias + 0.2 * torch.randn(4, 16, cfg.d_model)
    m.limbic(x_biased)
    m.limbic.post_step_update()
    assert int(m.limbic.in_mean_ready.item()) == 1
    assert m.limbic.in_mean.norm().item() > 1.0
    # Legacy checkpoint without in_mean / in_mean_ready must still load cleanly with strict=True
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith(("in_mean", "in_mean_ready"))}
    m2 = build_model(cfg, seed=0)
    m2.load_state_dict(sd, strict=True)
    assert int(m2.limbic.in_mean_ready.item()) == 0


@pytest.mark.parametrize("micro_input", ("ema", "token_and_ema"))
def test_modeb_multi_token_ema_input_strict_causality_and_shapes(micro_input):
    """Multi-token EMA micro-net inputs must be strictly causal, unit-RMS normalized, and zero-leak."""
    cfg = _mid_modeb_cfg(
        "hybrid",
        limbic_layer=0,
        limbic_detach_input=True,
        limbic_detach_router=False,
        limbic_micro_input=micro_input,
        limbic_micro_ema_decay=0.90,
        limbic_micro_hidden=8 if micro_input == "token_and_ema" else 16,
    )
    model = build_model(cfg, seed=5)
    expected_d_in = cfg.d_model * 2 if micro_input == "token_and_ema" else cfg.d_model
    assert model.limbic.micro_bank.w1.shape == (cfg.limbic_nodes, expected_d_in, cfg.limbic_micro_hidden)

    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if blk.theme_gate is not None:
                blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]])
    x2 = x1.clone()
    x2[0, 6] = 59
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    assert torch.allclose(l1[:, :6], l2[:, :6], atol=1e-5), f"{micro_input} leaked future token!"
    assert not torch.allclose(l1[:, 6:], l2[:, 6:], atol=1e-5)

    # For token_and_ema, position 0's past-EMA half must be exact zero (no NaN, no self-leak)
    if micro_input == "token_and_ema":
        h = torch.randn(2, 12, cfg.d_model)
        prep = model.limbic._prepare_micro_input(h)
        assert torch.equal(prep[:, 0, cfg.d_model :], torch.zeros(2, cfg.d_model))
        assert torch.isfinite(prep).all()


def test_step5_end_to_end_training_and_exact_resume(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    cfg = ExperimentConfig(
        name="step5_smoke",
        model=_mid_modeb_cfg("hybrid"),
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            limbic_lr_mult=0.25,
            micro_lr_mult=1.0,
            micro_muon=True,
            warmup_steps=2,
            eval_every=3,
            eval_tokens=256,
            ckpt_every=3,
            log_every=2,
            precision="fp32",
        ),
    )

    res_full = run_training(cfg, out_dir=tmp_path / "full", seed=0, device_str="cpu")
    assert res_full["steps_completed"] == 6
    assert "theme_ablation_delta" in res_full

    # Exact checkpoint resume with BatchedMuon3D state_dict
    run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu", max_steps=3)
    res_res = run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu")
    assert abs(res_res["final_val_loss"] - res_full["final_val_loss"]) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton GPU parity check requires CUDA/ROCm")
def test_triton_limbic_matches_pytorch_reference_fwd_and_bwd():
    """On CUDA/ROCm with Triton, Hybrid and Hebbian Triton kernels must match PyTorch reference."""
    from organos.limbic_triton import (
        hebbian_recurrence_triton,
        hybrid_recurrence_triton,
        triton_limbic_available,
    )
    from organos.limbic import jump_relu

    device = torch.device("cuda")
    if not triton_limbic_available(device, 64):
        pytest.skip("Triton limbic kernels not available")

    torch.manual_seed(11)
    bsz, seq_len, m, fast_every = 4, 64, 64, 8
    inp = torch.randn(bsz, seq_len, m, device=device, requires_grad=True)
    diag = 1.0 - torch.eye(m, device=device)
    w_slow = (torch.randn(m, m, device=device) * 0.05 * diag).detach().requires_grad_()
    beta = torch.linspace(0.6, 0.97, m, device=device).detach().requires_grad_()
    theta = torch.full((m,), 1.4, device=device)

    # 1. Hybrid FWD + BWD parity
    act_t, dir_t = hybrid_recurrence_triton(
        inp, w_slow, beta, theta,
        reset_scale=0.5, fast_decay=0.9, fast_scale=0.25, fast_lr=0.05, alpha=4.0, fast_every=fast_every,
    )
    act_t.sum().backward()
    dinp_t, dw_t, db_t = inp.grad.clone(), w_slow.grad.clone(), beta.grad.clone()

    inp_r = inp.detach().clone().requires_grad_()
    w_r = w_slow.detach().clone().requires_grad_()
    b_r = beta.detach().clone().requires_grad_()
    u = torch.zeros(bsz, m, device=device)
    s = torch.zeros(bsz, m, device=device)
    trace = torch.zeros(bsz, m, device=device)
    fast_lat = torch.zeros(bsz, m, m, device=device)
    chunk_fb = torch.zeros(bsz, m, device=device)
    chunk_tr = torch.zeros(bsz, m, device=device)
    fdc = 0.9**fast_every
    ws = w_r * diag
    acts_r, dirs_r = [], []
    for step in range(seq_len):
        u = b_r * u + inp_r[:, step] + (s.detach() @ ws) + torch.bmm(s.detach().unsqueeze(1), fast_lat).squeeze(1) * 0.25 - 0.5 * theta * s.detach()
        s0 = jump_relu(u - theta, 4.0)
        u = u + (s0.detach() @ ws) + torch.bmm(s0.detach().unsqueeze(1), fast_lat).squeeze(1) * 0.25
        s = jump_relu(u - theta, 4.0)
        with torch.no_grad():
            fb = (s.detach() > 0.0).float()
            chunk_fb = 0.9 * chunk_fb + fb
            chunk_tr = chunk_tr + trace
            if (step + 1) % fast_every == 0:
                tr_avg = chunk_tr * (1.0 / fast_every)
                outer = torch.bmm(tr_avg.unsqueeze(2), chunk_fb.unsqueeze(1)) * diag
                f_raw = (fdc * fast_lat + 0.05 * outer).clamp_min(0.0)
                fast_lat = f_raw / f_raw.sum(dim=1, keepdim=True).clamp_min(1.0)
                chunk_fb = torch.zeros_like(chunk_fb)
                chunk_tr = torch.zeros_like(chunk_tr)
            trace = (0.9 * trace + fb).clamp_max(1.0)
        acts_r.append(s)
        dirs_r.append((s0 > 0.0).float())
    act_r = torch.stack(acts_r, dim=1)
    dir_r = torch.stack(dirs_r, dim=1)
    act_r.sum().backward()

    assert (act_t - act_r).abs().max().item() < 1e-4
    assert torch.equal(dir_t, dir_r)
    assert (dinp_t - inp_r.grad).abs().max().item() < 1e-4
    assert (dw_t - w_r.grad).abs().max().item() < 1e-2
    assert (db_t - b_r.grad).abs().max().item() < 1e-2

    # 2. Hebbian FWD + lat_co parity
    w_pos = (torch.rand(m, m, device=device) * 0.02 * diag).detach()
    act_ht, dir_ht, co_t = hebbian_recurrence_triton(
        inp.detach(), w_pos, beta.detach(), theta,
        lateral_scale=0.5, reset_scale=0.5, trace_decay=0.9, track_co=True,
    )
    u = torch.zeros(bsz, m, device=device)
    s = torch.zeros(bsz, m, device=device)
    trace = torch.zeros(bsz, m, device=device)
    co_r = torch.zeros(m, m, device=device)
    ah_r = []
    for step in range(seq_len):
        u = beta.detach() * u + inp.detach()[:, step] + 0.5 * (s @ w_pos) - 0.5 * theta * s
        s0 = torch.tanh(torch.relu(u - theta))
        u = u + 0.5 * (s0 @ w_pos)
        s = torch.tanh(torch.relu(u - theta))
        co_r.addmm_(trace.T, (s > 0.0).float())
        trace.mul_(0.9).add_((s > 0.0).float())
        ah_r.append(s)
    act_hr = torch.stack(ah_r, dim=1)
    assert (act_ht - act_hr).abs().max().item() < 1e-4
    assert (co_t - co_r).abs().max().item() < 1e-2

