"""Unit & integration tests for Step 6 (Split-Cortex Looped Core — Inkling 2 Mini Style)."""
import numpy as np
import pytest
import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.model import build_model
from organos.optim import BatchedMuon3D, build_optimizers
from organos.train import run_training


def _loop_cfg(arch: str = "flat", limbic_layer: int = 0, **overrides) -> ModelConfig:
    base = dict(
        arch=arch,
        vocab=64,
        ctx=16,
        d_model=32,
        n_layer=6,
        n_head=4,
        mlp_mult=2,
        loop_passes=3,
        loop_prelude=2,
        loop_coda=2,
        loop_anchor="gated",
    )
    if arch != "flat":
        base.update(
            theme_dim=16,
            limbic_nodes=8,
            limbic_mode="mode_b",
            limbic_micro_hidden=16,
            limbic_layer=limbic_layer,
            limbic_detach_input=(limbic_layer == 0),
            limbic_detach_router=(limbic_layer > 0),
            limbic_decay_min=0.60,
            limbic_decay_max=0.97,
            limbic_threshold=0.8,
            limbic_target_rate=0.15,
            limbic_lateral_scale=0.5,
            limbic_homeo_lr=0.05,
            limbic_hebb_lr=0.05,
            limbic_center=0.99,
            limbic_fast_every=4,
        )
    base.update(overrides)
    return ModelConfig(**base)


def test_loop_init_values_and_cortex_parity_with_flat():
    """loop_gain & loop_gate_bias init to 1.0, loop_gate.weight to 0.0, and Cortex matches flat bit-for-bit."""
    flat = build_model(ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=6, n_head=4, mlp_mult=2), seed=0)
    f_sd = dict(flat.named_parameters())

    for m in (
        build_model(_loop_cfg("flat"), seed=0),
        build_model(_loop_cfg("hybrid", limbic_layer=0), seed=0),
        build_model(_loop_cfg("hybrid", limbic_layer=2), seed=0),
    ):
        assert m.loop_gain is not None and torch.all(m.loop_gain == 1.0)
        assert m.loop_gate_bias is not None and torch.all(m.loop_gate_bias == 1.0)
        assert m.loop_gate is not None and torch.all(m.loop_gate.weight == 0.0)
        for name, p in m.named_parameters():
            if name in f_sd:
                assert torch.equal(p, f_sd[name]), f"Cortex init diverged from flat on {name}"


def test_loop_gain_routed_to_adamw_not_muon():
    """Per Stage 2N, loop_gain (2D) & loop_gate_bias must use AdamW (wd=0), never Muon."""
    m = build_model(_loop_cfg("hybrid", limbic_layer=2), seed=0)
    tcfg = TrainConfig(optimizer="muon", lr=8e-3, adam_mult=1.0, limbic_lr_mult=0.25, micro_lr_mult=0.25, micro_muon=True)
    opts = build_optimizers(m, tcfg)
    assert len(opts) == 3

    muon_opt = [o for o in opts if isinstance(o, torch.optim.Muon)][0]
    adam_opt = [o for o in opts if isinstance(o, torch.optim.AdamW)][0]
    bm_opt = [o for o in opts if isinstance(o, BatchedMuon3D)][0]

    muon_ids = {id(p) for g in muon_opt.param_groups for p in g["params"]}
    adam_ids = {id(p) for g in adam_opt.param_groups for p in g["params"]}
    bm_ids = {id(p) for g in bm_opt.param_groups for p in g["params"]}

    assert id(m.loop_gain) in adam_ids and id(m.loop_gain) not in muon_ids
    assert id(m.loop_gate_bias) in adam_ids and id(m.loop_gate_bias) not in muon_ids
    assert id(m.loop_gate.weight) in muon_ids
    assert id(m.limbic.micro_bank.w1) in bm_ids


@pytest.mark.parametrize("arch,layer,anchor", [
    ("flat", 0, "gated"),
    ("flat", 0, "residual"),
    ("hybrid", 0, "gated"),
    ("hybrid", 2, "gated"),
])
def test_looped_cortex_strict_causality_and_gradients(arch, layer, anchor):
    """Mutating future token t=6 must have zero effect on positions < 6 across all 3 passes."""
    cfg = _loop_cfg(arch, limbic_layer=layer, loop_anchor=anchor)
    m = build_model(cfg, seed=7)
    with torch.no_grad():
        m.head.weight.normal_(0.0, 0.1)
        for blk in m.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            if blk.theme_gate is not None:
                blk.theme_gate.fill_(0.5)
        if m.loop_gate is not None:
            m.loop_gate.weight.normal_(0.0, 0.1)
    m.eval()

    x1 = torch.tensor([[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]])
    x2 = x1.clone()
    x2[0, 6] = 59
    with torch.no_grad():
        l1, _, _ = m(x1)
        l2, _, _ = m(x2)
    assert torch.allclose(l1[:, :6], l2[:, :6], atol=1e-5), f"Looped {arch} L{layer} leaked future token!"
    assert not torch.allclose(l1[:, 6:], l2[:, 6:], atol=1e-5)

    # Verify gradients flow into loop_gain and loop_gate even when loop_gate.weight starts at 0
    m2 = build_model(cfg, seed=7)
    with torch.no_grad():
        m2.head.weight.normal_(0.0, 0.1)
        for blk in m2.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
    y = torch.randint(0, cfg.vocab, x1.shape)
    _, loss, _ = m2(x1, targets=y)
    loss.backward()
    assert m2.loop_gain.grad is not None and m2.loop_gain.grad.abs().sum().item() > 0.0
    if m2.loop_gate is not None:
        assert m2.loop_gate.weight.grad is not None and m2.loop_gate.weight.grad.abs().sum().item() > 0.0


def test_step6_end_to_end_training_and_exact_resume(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    cfg = ExperimentConfig(
        name="step6_smoke",
        model=_loop_cfg("hybrid", limbic_layer=2),
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            limbic_lr_mult=0.25,
            micro_lr_mult=0.25,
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
    run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu", max_steps=3)
    res_res = run_training(cfg, out_dir=tmp_path / "split", seed=0, device_str="cpu")
    assert abs(res_res["final_val_loss"] - res_full["final_val_loss"]) < 1e-5
