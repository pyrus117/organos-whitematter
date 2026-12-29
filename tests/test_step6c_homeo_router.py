"""Unit tests for Homeostatic H-Net Router (tau_cos homeostasis, per-sequence ratio loss, causal max_chunks cap)."""
from __future__ import annotations

import numpy as np
import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.hnet import DynamicChunkRouter, HNetOrganosLM
from organos.model import build_model
from organos.train import run_training


def _homeo_cfg(
    *,
    ctx: int = 64,
    homeo_lr: float = 0.05,
    beta: float = 4.0,
    ema_decay: float = 0.10,
    ratio_per_seq: bool = True,
    max_chunks: int = 32,
) -> ModelConfig:
    return ModelConfig(
        arch="hybrid",
        vocab=256,
        ctx=ctx,
        d_model=32,
        n_layer=6,
        n_head=4,
        mlp_mult=2,
        act="leaky2",
        softcap=15.0,
        tie_embeddings=False,
        loop_passes=3,
        loop_prelude=2,
        loop_coda=2,
        loop_anchor="gated",
        theme_dim=16,
        limbic_nodes=8,
        limbic_mode="mode_b",
        limbic_micro_hidden=16,
        limbic_micro_input="token",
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
        limbic_fast_decay=0.9,
        limbic_fast_scale=0.25,
        limbic_fast_every=4,
        limbic_surrogate_alpha=4.0,
        chunking="hnet_1stage",
        hnet_d_byte=24,
        hnet_byte_heads=4,
        hnet_byte_attn=False,
        hnet_byte_kernel=8,
        hnet_byte_mlp_mult=3,
        hnet_residual_proj=True,
        hnet_enc_layers=3,
        hnet_dec_layers=3,
        hnet_target_ratio=4.0,
        hnet_ratio_weight=0.03,
        hnet_router_homeo_lr=homeo_lr,
        hnet_router_beta=beta,
        hnet_router_ema_decay=ema_decay,
        hnet_ratio_per_seq=ratio_per_seq,
        hnet_max_chunks=max_chunks,
    )


def test_legacy_router_backward_compatible_state_dict():
    """Default homeo_lr=0.0 must preserve exact legacy state_dict keys (no tau_cos/ema_b_rate)."""
    r = DynamicChunkRouter(d_byte=16, target_ratio=4.0)
    assert set(r.state_dict().keys()) == {"w_q.weight", "w_k.weight"}
    assert r.tau_cos is None and r.ema_b_rate is None


def test_homeostatic_router_tracks_target_rate_both_directions():
    """tau_cos must rise when over-segmenting and fall when under-segmenting, converging near target 1/N."""
    torch.manual_seed(0)
    r = DynamicChunkRouter(d_byte=16, target_ratio=4.0, homeo_lr=0.10, beta=4.0, ema_decay=0.20)
    r.train()
    x = torch.randn(4, 256, 16)

    # Start from tau_cos = -0.6 (way too many boundaries) -> must drive f_frac down near 0.25
    with torch.no_grad():
        r.tau_cos.fill_(-0.6)
    for _ in range(120):
        p, b, _ = r(x)
        r.post_step_update()
    f_high = float(b[:, 1:].float().mean().item())
    assert 0.20 <= f_high <= 0.30, f"expected f_frac near 0.25 after homeo from low tau, got {f_high:.3f}"
    assert float(r.tau_cos.item()) > -0.5

    # Start from tau_cos = +0.6 (way too few boundaries) -> must drive f_frac up near 0.25
    with torch.no_grad():
        r.tau_cos.fill_(0.6)
        r.ema_b_rate.fill_(0.25)
    for _ in range(120):
        p, b, _ = r(x)
        r.post_step_update()
    f_low = float(b[:, 1:].float().mean().item())
    assert 0.20 <= f_low <= 0.30, f"expected f_frac near 0.25 after homeo from high tau, got {f_low:.3f}"
    assert float(r.tau_cos.item()) < 0.5


def test_homeostatic_router_eval_and_reset_pending_no_mutation():
    """Eval mode and reset_pending() must never mutate tau_cos or ema_b_rate."""
    torch.manual_seed(1)
    r = DynamicChunkRouter(d_byte=16, target_ratio=4.0, homeo_lr=0.10, beta=4.0, ema_decay=0.20)
    x = torch.randn(2, 64, 16)
    tau0 = float(r.tau_cos.item())
    ema0 = float(r.ema_b_rate.item())

    # Eval pass must not accumulate
    r.eval()
    with torch.no_grad():
        r(x)
    r.post_step_update()
    assert float(r.tau_cos.item()) == tau0
    assert float(r.ema_b_rate.item()) == ema0

    # Train pass + reset_pending() (nonfinite skip) must not mutate
    r.train()
    r(x)
    assert r._pending_count > 0
    r.reset_pending()
    r.post_step_update()
    assert float(r.tau_cos.item()) == tau0
    assert float(r.ema_b_rate.item()) == ema0


def test_per_seq_ratio_loss_catches_outlier_and_zero_interference_at_target():
    """Per-sequence ratio_loss must penalize a 0.50/0.00 outlier pair even when batch mean == 0.25,
    and have exact zero gradient on sequences already at F == 1/N."""
    torch.manual_seed(2)
    r_batch = DynamicChunkRouter(d_byte=8, target_ratio=4.0, homeo_lr=0.05, ratio_per_seq=False)
    r_seq = DynamicChunkRouter(d_byte=8, target_ratio=4.0, homeo_lr=0.05, ratio_per_seq=True)
    r_seq.load_state_dict(r_batch.state_dict())

    # Construct orthogonal/opposite vs identical sequence inputs so seq 0 has F > 0.25 and seq 1 has F < 0.25
    with torch.no_grad():
        r_batch.w_q.weight.copy_(torch.eye(8))
        r_batch.w_k.weight.copy_(torch.eye(8))
        r_seq.w_q.weight.copy_(torch.eye(8))
        r_seq.w_k.weight.copy_(torch.eye(8))

    # Seq 0: alternating +e0 / -e0 (every step cos_sim = -1 -> F_0 = 1.0);
    # Seq 1..3: constant +e0 (every step cos_sim = +1 -> F_1..3 = 0.0) -> exact batch mean F = 0.25!
    x = torch.zeros(4, 17, 8)
    x[:, :, 0] = 1.0
    x[0, 1::2, 0] = -1.0
    # Add tiny orthogonal perturbation so gradients into x are non-degenerate
    x = x + 0.05 * torch.randn_like(x)
    x_a = x.clone().requires_grad_(True)
    x_b = x.clone().requires_grad_(True)

    p_a, b_a, loss_a = r_batch(x_a)
    p_b, b_b, loss_b = r_seq(x_b)
    p_a.retain_grad()
    p_b.retain_grad()
    assert abs(float(b_a[:, 1:].float().mean().item()) - 0.25) < 1e-6
    assert abs(float(b_b[:, 1:].float().mean().item()) - 0.25) < 1e-6

    loss_a.backward()
    loss_b.backward()
    # Batch-mean loss sees F=0.25 so dL/dG = 0 -> exact zero grad!
    assert p_a.grad[:, 1:].abs().max().item() < 1e-6
    assert x_a.grad.abs().max().item() < 1e-6
    # Per-sequence loss sees F_0=1.0 (push p DOWN -> positive dL/dp) and F_1..3=0.0 (push p UP -> negative dL/dp)
    assert p_b.grad[0, 1:].mean().item() > 1e-2
    assert p_b.grad[1, 1:].mean().item() < -1e-2
    assert x_b.grad[0].abs().max().item() > 1e-3
    assert x_b.grad[1].abs().max().item() > 1e-4

    # Sequence already at exact F == 0.25 must have exact zero ratio_loss gradient
    x_eq = torch.zeros(1, 17, 8)
    x_eq[0, :, 0] = 1.0
    # Flip sign every 4 bytes (positions 4, 8, 12, 16 -> 4 of 16 steps = exact 0.25)
    for pos in (4, 8, 12, 16):
        x_eq[0, pos:, 0] *= -1.0
    x_eq = (x_eq + 0.05 * torch.randn_like(x_eq)).detach().requires_grad_(True)
    p_eq, b_eq, loss_eq = r_seq(x_eq)
    p_eq.retain_grad()
    assert abs(float(b_eq[:, 1:].float().mean().item()) - 0.25) < 1e-6
    loss_eq.backward()
    assert p_eq.grad[:, 1:].abs().max().item() < 1e-6
    assert x_eq.grad.abs().max().item() < 1e-6


def test_causal_max_chunks_cap_enforces_bound_and_strict_byte_causality():
    """GeneZip causal max_chunks cap must bound l_max <= max_chunks AND preserve strict byte causality even when triggered."""
    cfg = _homeo_cfg(ctx=32, homeo_lr=0.05, max_chunks=8)
    model = build_model(cfg, seed=11)
    assert isinstance(model, HNetOrganosLM)

    with torch.no_grad():
        # Force nearly every byte to open a boundary so max_chunks=8 actively triggers!
        model.router.tau_cos.fill_(-0.99)
        model.head.weight.normal_(0.0, 0.1)
        model.residual_proj.weight.normal_(0.0, 0.1)
        model.loop_gate.weight.normal_(0.0, 0.1)
        for blk in list(model.enc_blocks) + list(model.dec_blocks):
            blk.conv_proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if blk.theme_gate is not None:
                blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.randint(32, 122, (2, 32))
    x2 = x1.clone()
    x2[:, 15] = (x2[:, 15] + 31) % 90 + 32

    with torch.no_grad():
        l1, _, aux1 = model(x1)
        l2, _, aux2 = model(x2)

    assert aux1["l_max"] <= 8.0, f"cap failed: l_max={aux1['l_max']}"
    assert aux1["router_capped_share"] > 0.0, "test expected cap to actively trigger"
    assert torch.allclose(l1[:, :15], l2[:, :15], atol=1e-5), "max_chunks cap leaked future byte!"
    assert not torch.allclose(l1[:, 15:], l2[:, 15:], atol=1e-5)

    # Also verify pre-cap boundary rate still feeds homeostasis so cap never hides excess pressure
    model.train()
    model.router.reset_pending()
    _, _, _ = model(x1)
    raw_rate = model.router._pending_b_sum / max(1, model.router._pending_count)
    assert raw_rate > 8.0 / 32.0, f"expected raw pre-cap rate > cap rate, got {raw_rate:.3f}"


def test_homeostatic_hnet_end_to_end_training_and_resume(tmp_path):
    """Homeostatic router buffers (tau_cos, ema_b_rate) must save/restore cleanly for exact resume parity."""
    data_dir = tmp_path / "bytes"
    data_dir.mkdir()
    sample = b"In ancient Rome, a freedman earned liberty through dedicated service and law. " * 200
    arr = np.frombuffer(sample, dtype=np.uint8)
    arr.tofile(data_dir / "train_bytes.bin")
    arr[:4096].tofile(data_dir / "val_bytes.bin")

    cfg = ExperimentConfig(
        name="step6c_homeo_smoke",
        model=_homeo_cfg(ctx=64, homeo_lr=0.05, ratio_per_seq=True, max_chunks=32),
        train=TrainConfig(
            data_dir=str(data_dir),
            train_file="train_bytes.bin",
            val_file="val_bytes.bin",
            dtype="uint8",
            tokens=6 * 4 * 64,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            limbic_lr_mult=0.25,
            micro_lr_mult=0.25,
            micro_muon=True,
            warmup_steps=1,
            eval_every=3,
            eval_tokens=512,
            ckpt_every=3,
            log_every=1,
            precision="fp32",
        ),
    )
    res_full = run_training(cfg, out_dir=tmp_path / "full", seed=0, device_str="cpu")
    assert res_full["steps_completed"] == 6
    assert res_full["nonfinite_grad_skips"] == 0
    assert "router_tau_cos" in res_full
    assert "router_g_prob" in res_full
    assert "router_capped_share" in res_full
    assert res_full["router_tau_cos"] != 0.0

    run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu", max_steps=3)
    res_res = run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu")
    assert abs(res_res["final_val_loss"] - res_full["final_val_loss"]) < 1e-4
    assert abs(res_res["router_tau_cos"] - res_full["router_tau_cos"]) < 1e-5
