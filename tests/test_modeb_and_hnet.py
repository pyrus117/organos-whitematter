"""Tests for Organos Step 2 (Mode B specialist micro-nets), Step 3 (H-Net dynamic chunking),
and the Theme Context Inspector.
"""
import numpy as np
import pytest
import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.hnet import HNetOrganosLM
from organos.model import build_model
from organos.train import run_training


ALL_LIMBIC = ("lif_surrogate", "hebbian_oja", "hybrid")


def _modeb_cfg(arch: str, **overrides) -> ModelConfig:
    base = dict(
        arch=arch,
        vocab=64,
        ctx=16,
        d_model=32,
        n_layer=2,
        n_head=4,
        mlp_mult=2,
        theme_dim=16,
        limbic_nodes=8,
        limbic_mode="mode_b",
        limbic_micro_hidden=16,
        limbic_decay=0.85,
        limbic_threshold=0.8,
        limbic_target_rate=0.15,
        limbic_lateral_scale=0.5,
        limbic_homeo_lr=0.05,
        limbic_hebb_lr=0.05,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _hnet_cfg(arch: str = "flat", **overrides) -> ModelConfig:
    base = dict(
        arch=arch,
        vocab=256,
        ctx=32,
        d_model=32,
        n_layer=2,
        n_head=4,
        mlp_mult=2,
        chunking="hnet_1stage",
        hnet_d_byte=24,
        hnet_byte_heads=4,
        hnet_enc_layers=1,
        hnet_dec_layers=1,
        hnet_target_ratio=4.0,
        hnet_ratio_weight=0.03,
        theme_dim=16 if arch != "flat" else 0,
        limbic_nodes=16 if arch != "flat" else 0,
        limbic_mode="mode_a" if arch != "flat" else "none",
        limbic_threshold=0.8,
    )
    base.update(overrides)
    return ModelConfig(**base)


@pytest.mark.parametrize("arch", ALL_LIMBIC)
def test_modeb_strict_causality(arch):
    cfg = _modeb_cfg(arch)
    model = build_model(cfg, seed=5)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            assert blk.theme_gate is not None
            blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.tensor([[2, 4, 6, 8, 10, 12, 14, 16, 18, 20]])
    x2 = x1.clone()
    x2[0, 6] = 55
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    assert torch.allclose(l1[:, :6], l2[:, :6], atol=1e-6), f"Mode B {arch} leaked future token!"


def test_modeb_dormant_micronet_gets_zero_gradient():
    """A micro-net that never crosses threshold must receive exact zero gradient (true event-driven sparsity)."""
    cfg = _modeb_cfg("hebbian_oja", limbic_nodes=4, limbic_threshold=0.5, limbic_lateral_scale=0.0)
    model = build_model(cfg, seed=0)
    assert model.limbic is not None and model.limbic.micro_bank is not None
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            assert blk.theme_gate is not None
            blk.theme_gate.fill_(0.5)
        # Force node 0 to fire easily and node 3 to stay completely dormant
        model.limbic.theta[0] = 0.01
        model.limbic.theta[3] = 100.0

    x = torch.randint(0, cfg.vocab, (2, 12))
    y = torch.randint(0, cfg.vocab, (2, 12))
    _, loss, _ = model(x, targets=y)
    assert loss is not None
    loss.backward()

    w1_grad = model.limbic.micro_bank.w1.grad
    assert w1_grad is not None
    assert w1_grad[0].abs().sum().item() > 0.0, "Active micro-net 0 received no gradient!"
    assert w1_grad[3].abs().sum().item() == 0.0, "Dormant micro-net 3 should receive exact zero gradient!"


@pytest.mark.parametrize("arch", ALL_LIMBIC)
def test_modeb_end_to_end_training(arch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    cfg = ExperimentConfig(
        name=f"modeb_{arch}",
        model=_modeb_cfg(arch),
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            warmup_steps=2,
            eval_every=3,
            eval_tokens=256,
            ckpt_every=3,
            log_every=2,
            precision="fp32",
        ),
    )
    res = run_training(cfg, out_dir=tmp_path / f"out_{arch}", seed=0, device_str="cpu")
    assert res["steps_completed"] == 6
    assert res["live_node_share"] > 0.0


@pytest.mark.parametrize("arch", ("flat", "hebbian_oja", "lif_surrogate"))
def test_hnet_strict_byte_causality(arch):
    """Mutating byte t must have ZERO effect on H-Net output logits at any byte position < t."""
    cfg = _hnet_cfg(arch)
    model = build_model(cfg, seed=13)
    assert isinstance(model, HNetOrganosLM)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in list(model.enc_blocks) + list(model.dec_blocks):
            blk.conv_proj.weight.normal_(0.0, 0.1)
            blk.block.attn.proj.weight.normal_(0.0, 0.1)
            blk.block.mlp.down.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if blk.theme_gate is not None:
                blk.theme_gate.fill_(0.5)
    model.eval()

    x1 = torch.randint(32, 122, (1, 24))
    x2 = x1.clone()
    x2[0, 12] = (x2[0, 12] + 17) % 120 + 32  # mutate byte 12

    with torch.no_grad():
        l1, _, aux1 = model(x1)
        l2, _, aux2 = model(x2)
    assert torch.allclose(l1[:, :12], l2[:, :12], atol=1e-5), f"H-Net ({arch}) leaked future byte into past!"
    assert not torch.allclose(l1[:, 12:], l2[:, 12:], atol=1e-5)
    assert aux1["compression_ratio"] >= 1.0


def test_hnet_router_receives_gradients_from_ce_and_ratio():
    cfg = _hnet_cfg("flat", hnet_ratio_weight=0.0)  # pure CE loss only — tests smoothing/STE gradient!
    model = build_model(cfg, seed=1)
    assert isinstance(model, HNetOrganosLM)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
    x = torch.randint(32, 122, (2, 24))
    y = torch.randint(32, 122, (2, 24))
    model.train()
    _, loss, _ = model(x, targets=y)
    assert loss is not None
    loss.backward()
    assert model.router.w_q.weight.grad is not None and model.router.w_q.weight.grad.abs().sum().item() > 0.0
    assert model.router.w_k.weight.grad is not None and model.router.w_k.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("arch", ("flat", "hebbian_oja"))
def test_hnet_end_to_end_byte_training(arch, tmp_path):
    data_dir = tmp_path / "bytes"
    data_dir.mkdir()
    sample = b"In ancient Rome, a freedman earned liberty through dedicated service. " * 120
    arr = np.frombuffer(sample, dtype=np.uint8)
    arr.tofile(data_dir / "train_bytes.bin")
    arr[:2048].tofile(data_dir / "val_bytes.bin")

    cfg = ExperimentConfig(
        name=f"hnet_{arch}",
        model=_hnet_cfg(arch),
        train=TrainConfig(
            data_dir=str(data_dir),
            train_file="train_bytes.bin",
            val_file="val_bytes.bin",
            dtype="uint8",
            tokens=6 * 4 * 32,  # 6 steps
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            warmup_steps=2,
            eval_every=3,
            eval_tokens=512,
            ckpt_every=3,
            log_every=2,
            precision="fp32",
        ),
    )
    res = run_training(cfg, out_dir=tmp_path / f"run_{arch}", seed=0, device_str="cpu")
    assert res["steps_completed"] == 6
    assert res["bytes_per_token"] == 1.0
    assert res["final_val_bpb"] is not None
    assert "compression_ratio" in res and res["compression_ratio"] >= 1.0
    if arch != "flat":
        assert "theme_ablation_delta" in res


@pytest.mark.parametrize("mode", ("mode_a", "mode_b"))
def test_inspect_themes_capture_works_on_mode_a_and_b(mode):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from inspect_themes import capture_limbic_activations

    cfg = _modeb_cfg("hebbian_oja", limbic_mode=mode)
    model = build_model(cfg, seed=0)
    x = torch.randint(0, cfg.vocab, (2, 10))
    act = capture_limbic_activations(model.limbic, model.embed(x))
    assert act.shape == (2, 10, cfg.limbic_nodes)
    assert (act >= 0.0).all()

