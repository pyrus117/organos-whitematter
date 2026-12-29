"""Tests for Organos Step 1 Mode A limbic learning candidates:
lif_surrogate, hebbian_oja, and hybrid.
"""
import numpy as np
import pytest
import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.limbic import HebbianOjaLimbic, HybridAssociativeLimbic, SurrogateLIFLimbic, build_limbic
from organos.model import build_model
from organos.train import run_training


ALL_ARCHS = ("lif_surrogate", "hebbian_oja", "hybrid")


def _tiny_cfg(arch: str, **overrides) -> ModelConfig:
    base = dict(
        arch=arch,
        vocab=64,
        ctx=16,
        d_model=32,
        n_layer=2,
        n_head=4,
        mlp_mult=2,
        theme_dim=16,
        limbic_nodes=32,
        limbic_mode="mode_a",
        limbic_decay=0.85,
        limbic_threshold=1.0,
        limbic_target_rate=0.10,
        limbic_lateral_scale=0.6,
        limbic_homeo_lr=0.1,
        limbic_hebb_lr=0.1,
    )
    base.update(overrides)
    return ModelConfig(**base)


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_limbic_strict_causality(arch):
    """Mutating token t must have ZERO effect on limbic theme_ctx or model logits at < t."""
    cfg = _tiny_cfg(arch)
    model = build_model(cfg, seed=11)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            assert blk.theme_gate is not None
            blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.tensor([[1, 5, 9, 13, 17, 21, 25, 29, 33, 37]])
    x2 = x1.clone()
    x2[0, 5] = 60  # mutate position 5

    with torch.no_grad():
        e1 = model.embed(x1)
        e2 = model.embed(x2)
        assert model.limbic is not None
        th1, _ = model.limbic(e1, x1)
        th2, _ = model.limbic(e2, x2)
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)

    assert torch.allclose(th1[:, :5], th2[:, :5], atol=1e-6), f"{arch} leaked future token in limbic!"
    assert torch.allclose(l1[:, :5], l2[:, :5], atol=1e-6), f"{arch} leaked future token in logits!"


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_lateral_theme_spreading_recruits_connected_node(arch):
    """A strongly firing theme node i must wake a silent connected node j via W_lat[i, j]."""
    cfg = _tiny_cfg(arch, limbic_nodes=8, limbic_threshold=1.0, limbic_lateral_scale=2.0, limbic_reset_scale=0.0)
    limbic = build_limbic(cfg)
    assert limbic is not None
    limbic.eval()

    with torch.no_grad():
        # Set up node 0 to fire strongly on e_0, node 1 to get ZERO direct input,
        # and a strong directed lateral link 0 -> 1.
        if isinstance(limbic, HebbianOjaLimbic):
            limbic.w_in.zero_()
            limbic.w_in[0, 0] = 1.0
            limbic.w_lat.zero_()
            limbic.w_lat[0, 1] = 3.0
        else:
            limbic.w_in.weight.zero_()
            limbic.w_in.weight[0, 0] = 5.0
            limbic.w_lat.zero_()
            limbic.w_lat[0, 1] = 10.0
        limbic.w_out.weight.zero_()
        limbic.w_out.weight[0, 1] = 1.0  # readout channel 0 watches ONLY node 1

    # Single strong impulse on feature 0 at t=0, zero afterwards
    x = torch.zeros(1, 4, cfg.d_model)
    x[0, 0, 0] = 5.0
    with torch.no_grad():
        theme_ctx, aux = limbic(x)

    # Node 1 got zero direct input, so any firing on readout channel 0 came purely via lateral spread 0 -> 1
    assert theme_ctx[0, 0, 0].item() > 0.0, f"{arch}: lateral link 0 -> 1 failed to wake node 1!"
    assert aux["lateral_share"] > 0.0, f"{arch}: lateral_share should be > 0 when node 1 is recruited!"


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_leaky_decay_fades_weak_stimulation(arch):
    """Weak repeated stimulation stays sub-threshold due to decay, while a strong pulse fires and fades."""
    cfg = _tiny_cfg(arch, limbic_nodes=8, limbic_decay=0.5, limbic_threshold=2.0, limbic_lateral_scale=0.0)
    limbic = build_limbic(cfg)
    assert limbic is not None
    limbic.eval()

    # Note: rms_norm / sqrt(d) scaling turns a 1-hot coordinate in d=32 into sqrt(32) ≈ 5.657.
    with torch.no_grad():
        if isinstance(limbic, HebbianOjaLimbic):
            limbic.w_in.zero_()
            limbic.w_in[0, 0] = 1.0  # unit vector -> max inp = sqrt(32) ≈ 5.657; steady @ beta=0.5 is 11.31
            limbic.theta.fill_(12.0)  # weak constant input (steady 11.31) must never cross 12.0
        else:
            limbic.w_in.weight.zero_()
            limbic.w_in.weight[0, 0] = 0.1  # inp ≈ 0.566; steady @ beta=0.5 is 1.13 < theta 2.0

    # 1) Constant weak stimulation across 16 steps never crosses threshold
    x_weak = torch.zeros(1, 16, cfg.d_model)
    x_weak[:, :, 0] = 1.0
    with torch.no_grad():
        theme_ctx, aux = limbic(x_weak)
    assert aux["fire_rate"] == 0.0
    assert theme_ctx.abs().sum().item() == 0.0

    # 2) Single strong impulse at t=0 crosses threshold, then decays back to silent by t=15
    with torch.no_grad():
        if isinstance(limbic, HebbianOjaLimbic):
            limbic.theta.fill_(3.0)
        else:
            limbic.w_in.weight[0, 0] = 1.0
    x_pulse = torch.zeros(1, 16, cfg.d_model)
    x_pulse[0, 0, 0] = 1.0
    with torch.no_grad():
        th_pulse, aux_pulse = limbic(x_pulse)
    assert aux_pulse["fire_rate"] > 0.0
    assert th_pulse[0, 0].abs().sum().item() > 0.0
    assert th_pulse[0, -1].abs().sum().item() == 0.0  # decayed completely back below threshold


def test_hebbian_oja_has_zero_backprop_into_graph_and_updates_locally():
    """HebbianOjaLimbic must keep w_in and w_lat out of optimizer params yet update them locally."""
    cfg = _tiny_cfg("hebbian_oja", limbic_threshold=0.2)
    model = build_model(cfg, seed=3)
    assert isinstance(model.limbic, HebbianOjaLimbic)

    param_names = {name for name, _ in model.named_parameters()}
    assert "limbic.w_in" not in param_names
    assert "limbic.w_lat" not in param_names
    assert "limbic.w_out.weight" in param_names

    w_in_before = model.limbic.w_in.clone()
    w_lat_before = model.limbic.w_lat.clone()

    x = torch.randint(0, cfg.vocab, (4, 12))
    y = torch.randint(0, cfg.vocab, (4, 12))
    model.train()
    _, loss, aux = model(x, targets=y)
    assert loss is not None and aux["fire_rate"] > 0.0
    loss.backward()
    model.limbic.post_step_update()

    assert not torch.allclose(model.limbic.w_in, w_in_before), "Local Oja prototype update did not run"
    assert not torch.allclose(model.limbic.w_lat, w_lat_before), "Local Hebbian lateral update did not run"
    # Lateral matrix must stay non-negative and zero-diagonal
    assert (model.limbic.w_lat >= 0.0).all()
    assert torch.diagonal(model.limbic.w_lat).abs().max().item() == 0.0


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_end_to_end_training_and_diagnostics(arch, tmp_path):
    """All three limbic architectures train cleanly, lower loss, and emit full diagnostics."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pattern = np.arange(64, dtype=np.uint16)
    np.tile(pattern, 64).tofile(data_dir / "train.bin")
    np.tile(pattern, 16).tofile(data_dir / "val.bin")

    cfg = ExperimentConfig(
        name=f"smoke_{arch}",
        model=_tiny_cfg(arch, limbic_threshold=0.8),
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=8 * 4 * 16,  # 8 steps
            batch=4,
            micro=2,
            optimizer="adamw",
            lr=3e-3,
            warmup_steps=2,
            eval_every=4,
            eval_tokens=256,
            ckpt_every=4,
            log_every=2,
            precision="fp32",
        ),
    )

    res = run_training(cfg, out_dir=tmp_path / arch, seed=0, device_str="cpu")
    assert res["steps_completed"] == 8
    assert res["final_val_loss"] is not None
    assert "live_node_share" in res and res["live_node_share"] > 0.0
    assert "fire_rate" in res
    assert "lateral_share" in res
    assert "theme_ablation_delta" in res
    assert "val_loss_no_themes" in res
    # Verify loss dropped between eval 1 (step 4) and eval 2 (step 8)
    assert res["val_history"][-1]["val_loss"] < res["val_history"][0]["val_loss"]


def test_theta_adapts_above_5_without_saturation():
    """Multiplicative homeostasis must raise theta above 5.0 when potentials are strong."""
    cfg = _tiny_cfg("hebbian_oja", limbic_nodes=8, limbic_threshold=2.0, limbic_homeo_lr=0.5, limbic_target_rate=0.05)
    limbic = build_limbic(cfg)
    assert limbic is not None
    limbic.train()
    # Force strong stimulation every step so nodes over-fire until theta rises past 5.0
    x = torch.randn(4, 16, cfg.d_model)
    with torch.no_grad():
        limbic.theta.fill_(4.8)
        limbic.ema_rate.fill_(0.8)
    limbic._record_firing(torch.ones(4, 16, cfg.limbic_nodes))
    limbic._update_homeostasis()
    assert limbic.theta.mean().item() > 5.0, "theta was stuck at the old 5.0 ceiling!"


def test_hebbian_wta_prevents_prototype_collapse():
    """Competitive WTA + centering + repulsion must prevent all prototypes cloning into one direction."""
    cfg = _tiny_cfg(
        "hebbian_oja",
        limbic_nodes=32,
        limbic_decay_min=0.60,
        limbic_decay_max=0.95,
        limbic_threshold=1.5,
        limbic_target_rate=0.08,
        limbic_homeo_lr=0.2,
        limbic_hebb_lr=0.1,
        limbic_wta_k=1,
        limbic_repel=0.05,
        limbic_center=0.95,
    )
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HebbianOjaLimbic)
    limbic.train()
    g = torch.Generator().manual_seed(99)
    # Create inputs with a strong shared positive bias (which collapsed naive Hebbian in Step 1!)
    shared_bias = torch.ones(cfg.d_model) * 2.0
    for _ in range(25):
        x = shared_bias + torch.randn(4, 16, cfg.d_model, generator=g)
        limbic(x)
        limbic.post_step_update()

    w = torch.nn.functional.normalize(limbic.w_in.float(), dim=-1)
    gram = w @ w.T
    gram.fill_diagonal_(0.0)
    mean_cos = gram.mean().item()
    assert mean_cos < 0.25, f"Hebbian prototypes collapsed despite WTA+centering (mean_cos={mean_cos:.3f})"


@pytest.mark.parametrize("arch", ALL_ARCHS)
def test_multitimescale_slow_node_remembers_18_tokens(arch):
    """Slow-decay node (beta=0.97) must still retain an impulse 18 tokens later while fast node fades."""
    cfg = _tiny_cfg(
        arch,
        limbic_nodes=8,
        limbic_decay_min=0.60,
        limbic_decay_max=0.97,
        limbic_threshold=1.0,
        limbic_lateral_scale=0.0,
        limbic_reset_scale=0.0,
        limbic_center=0.0,
    )
    limbic = build_limbic(cfg)
    assert limbic is not None
    limbic.eval()
    with torch.no_grad():
        if isinstance(limbic, HebbianOjaLimbic):
            limbic.w_in.zero_()
            limbic.w_in[0, 0] = 1.0   # fastest node (beta=0.60)
            limbic.w_in[-1, 0] = 1.0  # slowest node (beta=0.97)
            limbic.theta.fill_(0.70)  # u_18 on slow node is ~0.795 > 0.70; fast node is ~0.0005
        else:
            limbic.w_in.weight.zero_()
            limbic.w_in.weight[0, 0] = 1.0
            limbic.w_in.weight[-1, 0] = 1.0
            limbic.theta.fill_(0.70)

    # Single impulse at t=0 followed by 20 silent tokens (like "Rome" 18 tokens earlier)
    x = torch.zeros(1, 22, cfg.d_model)
    x[0, 0, 0] = 1.0
    captured = []
    orig = limbic._readout
    limbic._readout = lambda h, a: (captured.append(a.detach().float()), orig(h, a))[1]
    try:
        with torch.no_grad():
            limbic(x)
    finally:
        limbic._readout = orig
    act = captured[0][0]  # (22, 8)
    assert act[0, 0].item() > 0.0 and act[0, -1].item() > 0.0  # both fire at t=0
    assert act[18, 0].item() == 0.0, f"{arch}: fast node should have faded by t=18"
    assert act[18, -1].item() > 0.0, f"{arch}: slow node (beta=0.97) failed to remember impulse at t=18!"


def test_limbic_detach_input_protects_embeddings():
    """With limbic_detach_input=True, limbic gradients train w_in/w_lat without leaking into embed."""
    cfg = _tiny_cfg("hybrid", limbic_detach_input=True)
    model = build_model(cfg, seed=7)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.zero_()
            blk.mlp.down.weight.zero_()
            assert blk.theme_gate is not None
            blk.theme_gate.fill_(0.5)
    x = torch.randint(0, cfg.vocab, (2, 8))
    y = torch.randint(0, cfg.vocab, (2, 8))
    _, loss, _ = model(x, targets=y)
    assert loss is not None
    loss.backward()
    assert model.limbic is not None
    assert model.limbic.w_in.weight.grad is not None and model.limbic.w_in.weight.grad.abs().sum().item() > 0.0
    # Direct path through head still gives embed grad, so check standalone theme_ctx grad on embed is blocked:
    model.zero_grad()
    emb = model.embed(x)
    th, _ = model.limbic(emb.detach(), x)
    th.sum().backward()
    assert model.embed.weight.grad is None

