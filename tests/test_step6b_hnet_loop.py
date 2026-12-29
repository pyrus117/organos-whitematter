"""Step 6B unit tests: H-Net Option 1A conv-only byte blocks + Split-Cortex loop + Mode B EMA + padding mask."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.hnet import HNetOrganosLM, pack_chunks, smooth_and_dechunk
from organos.model import build_model
from organos.optim import BatchedMuon3D, build_optimizers
from organos.train import run_training


def _step6b_cfg(
    *,
    micro_input: str = "token",
    micro_hidden: int = 16,
    ema_decay: float = 0.95,
    d_model: int = 32,
    d_byte: int = 24,
    ctx: int = 64,
    n_layer: int = 6,
    loop_passes: int = 3,
    n_nodes: int = 8,
    theme_dim: int = 16,
    enc_layers: int = 3,
    dec_layers: int = 3,
) -> ModelConfig:
    return ModelConfig(
        arch="hybrid",
        vocab=256,
        ctx=ctx,
        d_model=d_model,
        n_layer=n_layer,
        n_head=4,
        mlp_mult=2,
        act="leaky2",
        softcap=15.0,
        tie_embeddings=False,
        loop_passes=loop_passes,
        loop_prelude=2,
        loop_coda=2,
        loop_anchor="gated",
        theme_dim=theme_dim,
        limbic_nodes=n_nodes,
        limbic_mode="mode_b",
        limbic_micro_hidden=micro_hidden,
        limbic_micro_input=micro_input,
        limbic_micro_ema_decay=ema_decay,
        limbic_layer=0,
        limbic_decay_min=0.60,
        limbic_decay_max=0.97,
        limbic_threshold=1.0,
        limbic_target_rate=0.08,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.5,
        limbic_homeo_lr=0.20,
        limbic_hebb_lr=0.05,
        limbic_center=0.99,
        limbic_detach_input=True,
        limbic_detach_router=False,
        limbic_fast_decay=0.9,
        limbic_fast_scale=0.25,
        limbic_fast_every=4,
        limbic_surrogate_alpha=4.0,
        chunking="hnet_1stage",
        hnet_d_byte=d_byte,
        hnet_byte_heads=4,
        hnet_byte_attn=False,
        hnet_byte_kernel=8,
        hnet_byte_mlp_mult=3,
        hnet_residual_proj=True,
        hnet_enc_layers=enc_layers,
        hnet_dec_layers=dec_layers,
        hnet_target_ratio=4.0,
        hnet_ratio_weight=0.03,
    )


def _reference_smooth_and_dechunk(
    z_chunks: torch.Tensor,
    chunk_p: torch.Tensor,
    chunk_ids: torch.Tensor,
    p_bytes: torch.Tensor,
    boundary: torch.Tensor,
) -> torch.Tensor:
    """Exact sequential loop reference matching Step 3's original implementation."""
    _, l_max, d = z_chunks.shape
    z_f = z_chunks.float()
    p_f = chunk_p.float().unsqueeze(-1)
    smoothed = [z_f[:, 0]]
    cur = z_f[:, 0]
    for j in range(1, l_max):
        pj = p_f[:, j]
        cur = pj * z_f[:, j] + (1.0 - pj) * cur
        smoothed.append(cur)
    z_bar = torch.stack(smoothed, dim=1)
    gather_idx = chunk_ids.unsqueeze(-1).expand(-1, -1, d)
    z_up = torch.gather(z_bar, dim=1, index=gather_idx)
    conf = torch.where(boundary, p_bytes.float(), 1.0 - p_bytes.float()).unsqueeze(-1)
    ste_scale = 1.0 + (conf - conf.detach())
    return (z_up * ste_scale).to(z_chunks.dtype)


def test_smooth_and_dechunk_closed_form_matches_loop_fwd_and_bwd():
    """Vectorized closed-form smooth_and_dechunk must match sequential loop in forward AND backward with zero NaNs."""
    torch.manual_seed(7)
    for b, t, d in ((3, 64, 16), (2, 512, 8)):
        x = torch.randn(b, t, d)
        p_raw = torch.rand(b, t) * 0.45 + 0.50  # boundaries in [0.50, 0.95]
        p_raw[:, 0] = 1.0
        # Inject extreme edge case P_j == 1.0 (cos_sim == -1.0) on one interior boundary
        p_raw[0, min(5, t - 1)] = 1.0
        boundary = torch.zeros(b, t, dtype=torch.bool)
        boundary[:, 0] = True
        boundary[:, 1:] = torch.rand(b, t - 1) < 0.28
        boundary[0, min(5, t - 1)] = True
        p_bytes = torch.where(boundary, p_raw, torch.rand(b, t) * 0.45)

        chunks, chunk_p, chunk_ids, _ = pack_chunks(x, p_bytes, boundary)
        z_a = torch.randn_like(chunks, requires_grad=True)
        z_b = z_a.detach().clone().requires_grad_()
        cp_a = chunk_p.detach().clone().requires_grad_()
        cp_b = chunk_p.detach().clone().requires_grad_()
        pb_a = p_bytes.detach().clone().requires_grad_()
        pb_b = p_bytes.detach().clone().requires_grad_()

        out_vec = smooth_and_dechunk(z_a, cp_a, chunk_ids, pb_a, boundary)
        out_ref = _reference_smooth_and_dechunk(z_b, cp_b, chunk_ids, pb_b, boundary)

        assert torch.isfinite(out_vec).all()
        assert torch.allclose(out_vec, out_ref, atol=1e-4, rtol=1e-4), (
            f"max diff={(out_vec - out_ref).abs().max().item()}"
        )

        # Verify backward parity and zero NaNs (especially on upper-triangle masking!)
        grad_out = torch.randn_like(out_vec)
        out_vec.backward(grad_out)
        out_ref.backward(grad_out)
        assert torch.isfinite(z_a.grad).all()
        assert torch.isfinite(cp_a.grad).all()
        assert torch.isfinite(pb_a.grad).all()
        assert torch.allclose(z_a.grad, z_b.grad, atol=2e-4, rtol=1e-3)
        assert torch.allclose(pb_a.grad, pb_b.grad, atol=1e-4, rtol=1e-3)
        # Interior non-clamped chunk_p grads match tightly
        interior = (cp_b < 0.999) & (cp_b > 0.0)
        assert torch.allclose(cp_a.grad[interior], cp_b.grad[interior], atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("micro_input", ("token", "token_and_ema"))
def test_step6b_hnet_strict_byte_causality(micro_input):
    """Mutating byte t must have ZERO effect on Step 6B conv-only looped H-Net logits at positions < t."""
    cfg = _step6b_cfg(micro_input=micro_input)
    model = build_model(cfg, seed=19)
    assert isinstance(model, HNetOrganosLM)
    assert model.byte_cos is None and model.byte_sin is None
    assert model.residual_proj is not None
    assert model.loop_gain is not None and model.loop_gate is not None

    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        model.residual_proj.weight.normal_(0.0, 0.1)
        model.loop_gate.weight.normal_(0.0, 0.1)
        for blk in list(model.enc_blocks) + list(model.dec_blocks):
            assert blk.block is None and blk.mlp is not None
            blk.conv_proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if blk.theme_gate is not None:
                blk.theme_gate.fill_(0.5)
        # Also test non-zero in_mean centering on EMA & router
        model.limbic.in_mean.normal_(0.0, 0.5)
        model.limbic.in_mean_ready.fill_(1)
    model.eval()

    x1 = torch.randint(32, 122, (1, 32))
    x2 = x1.clone()
    x2[0, 17] = (x2[0, 17] + 29) % 120 + 32

    with torch.no_grad():
        l1, _, aux1 = model(x1)
        l2, _, aux2 = model(x2)
    assert torch.allclose(l1[:, :17], l2[:, :17], atol=1e-5), f"Step 6B ({micro_input}) leaked future byte!"
    assert not torch.allclose(l1[:, 17:], l2[:, 17:], atol=1e-5)
    assert aux1["l_max"] >= 1.0
    assert 0.0 <= aux1["pad_share"] < 1.0


def test_step6b_init_values_and_optimizer_routing_by_name():
    """Verify exact init values and AdamW vs Muon vs BatchedMuon3D routing for every critical Step 6B param."""
    cfg = _step6b_cfg(micro_input="token_and_ema")
    model = build_model(cfg, seed=0)
    assert isinstance(model, HNetOrganosLM)

    # Exact init checks
    assert torch.equal(model.loop_gain, torch.ones_like(model.loop_gain))
    assert torch.equal(model.loop_gate_bias, torch.ones_like(model.loop_gate_bias))
    assert torch.equal(model.loop_gate.weight, torch.zeros_like(model.loop_gate.weight))
    assert torch.equal(model.residual_proj.weight, torch.zeros_like(model.residual_proj.weight))
    assert torch.equal(model.head.weight, torch.zeros_like(model.head.weight))
    for blk in list(model.enc_blocks) + list(model.dec_blocks):
        assert torch.equal(blk.conv_proj.weight, torch.zeros_like(blk.conv_proj.weight))
        assert torch.equal(blk.mlp.down.weight, torch.zeros_like(blk.mlp.down.weight))

    tcfg = TrainConfig(
        optimizer="muon",
        lr=0.008,
        adam_mult=1.0,
        limbic_lr_mult=0.25,
        micro_lr_mult=0.25,
        micro_muon=True,
        weight_decay=0.1,
    )
    opts = build_optimizers(model, tcfg)
    assert len(opts) == 3  # Muon, BatchedMuon3D, AdamW

    param_to_name = {id(p): n for n, p in model.named_parameters()}
    routing: dict[str, tuple[str, float, float]] = {}
    for opt in opts:
        opt_name = type(opt).__name__
        for g in opt.param_groups:
            for p in g["params"]:
                routing[param_to_name[id(p)]] = (opt_name, float(g["lr"]), float(g["weight_decay"]))

    # AdamW (wd=0) params
    for nm in ("embed.weight", "head.weight", "loop_gain", "loop_gate_bias", "enc_blocks.0.dw_conv.weight", "dec_blocks.2.dw_conv.weight"):
        opt_name, lr, wd = routing[nm]
        assert opt_name == "AdamW", f"{nm} routed to {opt_name}"
        assert wd == 0.0, f"{nm} had wd={wd}"
        assert abs(lr - 0.008) < 1e-9

    # Limbic AdamW (0.25x, wd=0)
    for nm in ("limbic.decay_logit", "blocks.0.theme_gate"):
        opt_name, lr, wd = routing[nm]
        assert opt_name == "AdamW", f"{nm} routed to {opt_name}"
        assert wd == 0.0
        assert abs(lr - 0.002) < 1e-9

    # Cortex / H-Net Muon (1.0x, wd=0.1)
    for nm in (
        "loop_gate.weight",
        "residual_proj.weight",
        "enc_blocks.0.conv_proj.weight",
        "enc_blocks.0.mlp.up.weight",
        "enc_blocks.0.mlp.down.weight",
        "dec_blocks.0.conv_proj.weight",
        "router.w_q.weight",
        "router.w_k.weight",
        "enc_to_main.weight",
        "main_to_dec.weight",
    ):
        opt_name, lr, wd = routing[nm]
        assert opt_name == "Muon", f"{nm} routed to {opt_name}"
        assert abs(wd - 0.1) < 1e-9
        assert abs(lr - 0.008) < 1e-9

    # Limbic slow Muon (0.25x, wd=0.1)
    for nm in ("limbic.w_in.weight", "limbic.w_lat"):
        opt_name, lr, wd = routing[nm]
        assert opt_name == "Muon", f"{nm} routed to {opt_name}"
        assert abs(wd - 0.1) < 1e-9
        assert abs(lr - 0.002) < 1e-9

    # Mode B 3D micro-bank BatchedMuon3D (0.25x, wd=0.1)
    for nm in ("limbic.micro_bank.w1", "limbic.micro_bank.w2"):
        opt_name, lr, wd = routing[nm]
        assert opt_name == "BatchedMuon3D", f"{nm} routed to {opt_name}"
        assert abs(wd - 0.1) < 1e-9
        assert abs(lr - 0.002) < 1e-9


@pytest.mark.parametrize("micro_input", ("token", "token_and_ema"))
def test_limbic_valid_mask_matches_unpadded_fwd_bwd_and_stats(micro_input):
    """Trailing zero pad slots with valid_mask=False must NOT perturb outputs, grads, in_mean, ema_rate, or aux stats."""
    cfg = _step6b_cfg(micro_input=micro_input, limbic_nodes=8) if False else _step6b_cfg(micro_input=micro_input)
    m_unpad = build_model(cfg, seed=3)
    m_pad = build_model(cfg, seed=3)

    # Set non-zero in_mean so centering bug (-in_mean on zero pads) would fire loudly if unmasked!
    with torch.no_grad():
        mean_vec = torch.ones(cfg.d_model) * 1.5
        for m in (m_unpad, m_pad):
            m.limbic.in_mean.copy_(mean_vec)
            m.limbic.in_mean_ready.fill_(1)
            m.limbic.theta.fill_(0.4)  # low threshold so nodes actively fire

    torch.manual_seed(42)
    x_short = torch.randn(1, 10, cfg.d_model)
    x_padded = torch.cat([x_short, torch.zeros(1, 6, cfg.d_model)], dim=1)
    mask = torch.tensor([[True] * 10 + [False] * 6])

    m_unpad.train()
    m_pad.train()
    out_u, aux_u = m_unpad.limbic(x_short)
    out_p, aux_p = m_pad.limbic(x_padded, valid_mask=mask)

    # Valid slice identical; padded slice exact zero
    assert torch.allclose(out_p[:, :10], out_u, atol=1e-5)
    assert torch.equal(out_p[:, 10:], torch.zeros_like(out_p[:, 10:]))

    # Aux stats identical despite 37.5% padding
    for k in ("fire_rate", "active_per_token", "active_min", "active_max", "live_node_share", "lateral_share"):
        assert abs(aux_p[k] - aux_u[k]) < 1e-5, f"aux[{k}] mismatch: padded={aux_p[k]} vs unpadded={aux_u[k]}"
    assert torch.equal(aux_p["node_counts"], aux_u["node_counts"])

    # Backward grads identical
    g_u = torch.randn_like(out_u)
    g_p = torch.cat([g_u, torch.randn(1, 6, cfg.theme_dim)], dim=1)
    out_u.backward(g_u)
    out_p.backward(g_p)
    for (n1, p1), (n2, p2) in zip(m_unpad.limbic.named_parameters(), m_pad.limbic.named_parameters()):
        assert n1 == n2
        if p1.grad is not None or p2.grad is not None:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch on {n1}"

    # Homeostasis and in_mean updates identical
    m_unpad.limbic.post_step_update()
    m_pad.limbic.post_step_update()
    assert torch.allclose(m_pad.limbic.ema_rate, m_unpad.limbic.ema_rate, atol=1e-6)
    assert torch.allclose(m_pad.limbic.theta, m_unpad.limbic.theta, atol=1e-6)
    assert torch.allclose(m_pad.limbic.in_mean, m_unpad.limbic.in_mean, atol=1e-6)


def test_arm1_and_arm2_state_dicts_identical_except_micro_w1():
    """Seed isolation: Arm 1 (token) and Arm 2 (token_and_ema) must match bit-for-bit on every tensor except w1."""
    m1 = build_model(_step6b_cfg(micro_input="token", micro_hidden=16), seed=0)
    m2 = build_model(_step6b_cfg(micro_input="token_and_ema", micro_hidden=16), seed=0)
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert set(sd1.keys()) == set(sd2.keys())
    for k in sd1:
        if k == "limbic.micro_bank.w1":
            assert sd2[k].shape[1] == 2 * sd1[k].shape[1]
        else:
            assert torch.equal(sd1[k], sd2[k]), f"Init mismatch on {k} between Arm 1 and Arm 2!"


def test_step6b_real_scale_param_counts_and_guardrails():
    """Verify full Step 6B scale param counts (~16.56M Arm 1, ~18.13M Arm 2) and limbic_layer guardrail."""
    cfg1 = ModelConfig(
        arch="hybrid",
        vocab=256,
        ctx=2048,
        d_model=384,
        n_layer=6,
        n_head=6,
        mlp_mult=4,
        act="leaky2",
        softcap=15.0,
        tie_embeddings=False,
        loop_passes=3,
        loop_prelude=2,
        loop_coda=2,
        loop_anchor="gated",
        theme_dim=128,
        limbic_nodes=64,
        limbic_mode="mode_b",
        limbic_micro_hidden=64,
        limbic_micro_input="token",
        limbic_layer=0,
        chunking="hnet_1stage",
        hnet_d_byte=256,
        hnet_byte_attn=False,
        hnet_byte_kernel=8,
        hnet_byte_mlp_mult=3,
        hnet_residual_proj=True,
        hnet_enc_layers=3,
        hnet_dec_layers=3,
    )
    m1 = build_model(cfg1, seed=0)
    cfg2 = ModelConfig(**{**cfg1.__dict__, "limbic_micro_input": "token_and_ema", "limbic_micro_ema_decay": 0.95})
    m2 = build_model(cfg2, seed=0)
    # Hand-verified count: 16,557,638 non-emb for Arm 1, +1,572,864 for Arm 2
    assert m1.non_embedding_params() == 16_557_638, f"got {m1.non_embedding_params()}"
    assert m2.non_embedding_params() - m1.non_embedding_params() == 1_572_864

    bad_cfg = ModelConfig(**{**cfg1.__dict__, "limbic_layer": 2})
    with pytest.raises(ValueError, match="limbic_layer == 0"):
        build_model(bad_cfg, seed=0)


@pytest.mark.parametrize("micro_input", ("token", "token_and_ema"))
def test_step6b_end_to_end_training_and_resume(micro_input, tmp_path):
    data_dir = tmp_path / "bytes"
    data_dir.mkdir()
    sample = b"In ancient Rome, a freedman earned liberty through dedicated service and law. " * 200
    arr = np.frombuffer(sample, dtype=np.uint8)
    arr.tofile(data_dir / "train_bytes.bin")
    arr[:4096].tofile(data_dir / "val_bytes.bin")

    cfg = ExperimentConfig(
        name=f"step6b_smoke_{micro_input}",
        model=_step6b_cfg(micro_input=micro_input),
        train=TrainConfig(
            data_dir=str(data_dir),
            train_file="train_bytes.bin",
            val_file="val_bytes.bin",
            dtype="uint8",
            tokens=4 * 4 * 64,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            limbic_lr_mult=0.25,
            micro_lr_mult=0.25,
            micro_muon=True,
            warmup_steps=1,
            eval_every=2,
            eval_tokens=512,
            ckpt_every=2,
            log_every=1,
            precision="fp32",
        ),
    )
    res_full = run_training(cfg, out_dir=tmp_path / f"full_{micro_input}", seed=0, device_str="cpu")
    assert res_full["steps_completed"] == 4
    assert res_full["nonfinite_grad_skips"] == 0
    assert res_full["compression_ratio"] >= 1.0
    assert "theme_ablation_delta" in res_full

    run_training(cfg, out_dir=tmp_path / f"split_{micro_input}", seed=0, device_str="cpu", max_steps=2)
    res_res = run_training(cfg, out_dir=tmp_path / f"split_{micro_input}", seed=0, device_str="cpu")
    assert abs(res_res["final_val_loss"] - res_full["final_val_loss"]) < 1e-4
