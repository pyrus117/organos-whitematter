"""Unit tests for pure-PyTorch LFM3 backbone & Oracle Port (`src/organos/lfm3.py`)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from organos.config import TrainConfig
from organos.lfm3 import (
    Lfm3Backbone,
    Lfm3OraclePortLM,
    Lfm3ShortConv,
    apply_lfm3_rope,
    build_sliding_window_mask,
    compute_lfm3_rope,
)
from organos.optim import build_optimizers


def _tiny_lfm3_cfg() -> dict:
    return {
        "model_type": "lfm3",
        "vocab_size": 128,
        "bos_token_id": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "norm_eps": 1e-5,
        "sliding_window": 4,
        "conv_L_cache": 7,
        "conv_bias": False,
        "tie_word_embeddings": True,
        "use_sandwich_norm": True,
        "layer_types": [
            "conv",
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
        ],
        "rope_parameters": {
            "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        },
    }


def test_zero_tail_partial_rope_leaves_tail_unrotated():
    cos, sin = compute_lfm3_rope(16, head_dim=16, rope_theta=1_000_000.0, partial_rotary_factor=0.5, device=torch.device("cpu"), dtype=torch.bfloat16)
    torch.manual_seed(0)
    q = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
    k = torch.randn(1, 2, 16, 16, dtype=torch.bfloat16)
    qr, kr = apply_lfm3_rope(q, k, cos, sin)
    # rope_angles = 0.5 * 16 // 2 = 4 -> dims [4..7] and [12..15] must be untouched
    assert torch.equal(qr[..., 4:8], q[..., 4:8])
    assert torch.equal(qr[..., 12:16], q[..., 12:16])
    assert torch.equal(kr[..., 4:8], k[..., 4:8])
    assert torch.equal(kr[..., 12:16], k[..., 12:16])
    # Position > 0 prefix dims must rotate
    assert not torch.equal(qr[:, :, 1:, 0:4], q[:, :, 1:, 0:4])


def test_short_conv_causality_and_receptive_field():
    torch.manual_seed(0)
    conv = Lfm3ShortConv(hidden_size=16, kernel_size=7, bias=False).eval()
    x1 = torch.randn(1, 12, 16)
    x2 = x1.clone()
    x2[:, 5, :] += 10.0  # perturb position 5
    y1 = conv(x1)
    y2 = conv(x2)
    # Positions 0..4 must be identical (causal)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=0.0, rtol=0.0)
    # Positions 5..11 (width 7: 5,6,7,8,9,10,11) can change
    assert not torch.allclose(y1[:, 5:12], y2[:, 5:12])
    # Perturbing pos 0 must not affect pos 7 (distance 7 >= kernel_size 7)
    x3 = x1.clone()
    x3[:, 0, :] += 10.0
    y3 = conv(x3)
    assert torch.allclose(y1[:, 7:], y3[:, 7:], atol=1e-6, rtol=0.0)


def test_sliding_window_mask_semantics():
    mask = build_sliding_window_mask(seq_len=8, sliding_window=4, device=torch.device("cpu"))
    assert mask.shape == (8, 8)
    for q in range(8):
        for kv in range(8):
            expected = (kv <= q) and (kv > q - 4)
            assert bool(mask[q, kv]) is expected


def test_from_pretrained_loads_both_base_and_omni_checkpoints(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _tiny_lfm3_cfg()
    ref = Lfm3Backbone(cfg).to(dtype=torch.bfloat16)
    idx = torch.randint(0, cfg["vocab_size"], (1, 16))
    ref_out = ref.forward_hidden(idx)

    # 1) Base layout (`model.*`)
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps(cfg))
    base_sd = {f"model.{k}": v.contiguous() for k, v in ref.state_dict().items()}
    save_file(base_sd, str(base_dir / "model.safetensors"))

    loaded_base = Lfm3Backbone.from_pretrained(base_dir, device="cpu", dtype=torch.bfloat16)
    assert torch.equal(loaded_base.forward_hidden(idx), ref_out)

    # 2) Omni layout (`model.language_model.*` + extra vision/audio tensors ignored)
    omni_dir = tmp_path / "omni"
    omni_dir.mkdir()
    omni_cfg = {"model_type": "lfm3_omni", "text_config": cfg}
    (omni_dir / "config.json").write_text(json.dumps(omni_cfg))
    omni_sd = {f"model.language_model.{k}": v.contiguous() for k, v in ref.state_dict().items()}
    omni_sd["model.vision_tower.dummy.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    omni_sd["model.audio_encoder.dummy.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    save_file(omni_sd, str(omni_dir / "model.safetensors"))

    loaded_omni = Lfm3Backbone.from_pretrained(omni_dir, device="cpu", dtype=torch.bfloat16)
    assert torch.equal(loaded_omni.forward_hidden(idx), ref_out)


def test_oracle_port_parity_calibration_grads_and_optim():
    torch.manual_seed(0)
    cfg = _tiny_lfm3_cfg()
    backbone = Lfm3Backbone(cfg).to(dtype=torch.bfloat16)
    oracle = Lfm3OraclePortLM(
        backbone,
        tap_layer=2,
        inject_layers=(3, 6),
        hidden_dim=32,
        theme_dim=16,
        site_res_rms=[1.2, 1.5],
        grad_checkpoint=True,
    )
    oracle.backbone.to(dtype=torch.bfloat16)
    for mod in (oracle.w1, oracle.w2, oracle.theme_proj):
        mod.to(dtype=torch.float32)

    seq = torch.randint(0, cfg["vocab_size"], (1, 17))
    inp, tgt = seq[:, :-1], seq[:, 1:]

    # 1) gate=0 bit-exact C0 parity (with BOS sink pinned at pos 0)
    with torch.no_grad():
        h_full, _, _ = oracle.forward_segments(inp, seg_len=4, source_mode="full", compute_aux=False)
        h_zero, _, _ = oracle.forward_segments(inp, seg_len=4, source_mode="zero", compute_aux=False)
        bos_col = torch.full((4, 1), cfg["bos_token_id"], dtype=inp.dtype)
        h_direct = backbone.forward_hidden(torch.cat([bos_col, inp.reshape(4, 4)], dim=1))[:, 1:, :].reshape(
            1, 16, cfg["hidden_size"]
        )
    assert h_full is not None and h_zero is not None
    assert torch.equal(h_full, h_zero)
    assert torch.equal(h_zero, h_direct)

    # 2) segment_cross_entropy_fp32 parity vs dense CE
    with torch.no_grad():
        ce_seg = backbone.segment_cross_entropy_fp32(h_zero.reshape(4, 4, -1), tgt.reshape(4, 4))
        ce_dense = F.cross_entropy(
            backbone.lm_head(h_zero).float().reshape(-1, cfg["vocab_size"]),
            tgt.reshape(-1),
            reduction="none",
        ).reshape(4, 4)
    assert torch.allclose(ce_seg, ce_dense, atol=1e-6, rtol=1e-6)

    # 3) Calibration normalizes port_scale while keeping theme_proj weight untouched
    w_before = oracle.theme_proj.weight.detach().clone()
    cal = oracle.calibrate_port([inp], seg_len=4)
    assert cal["port_scale"] > 0.0
    assert torch.equal(oracle.theme_proj.weight, w_before)

    # 4) Backward pass updates only trainable port params; gates must get nonzero grad even from 0 init
    oracle.train()
    _, loss, aux = oracle.forward_segments(inp, tgt, seg_len=4, source_mode="full", compute_aux=True)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    assert oracle.site_gate_raw.grad is not None and oracle.site_gate_raw.grad.abs().sum() > 0
    for p in oracle.backbone.parameters():
        assert not p.requires_grad and p.grad is None

    # After 1 step with non-zero gate, w1/w2/theme_proj must also receive finite nonzero grads
    with torch.no_grad():
        oracle.site_gate_raw.fill_(0.1)
    oracle.zero_grad(set_to_none=True)
    _, loss2, _ = oracle.forward_segments(inp, tgt, seg_len=4, source_mode="full", compute_aux=False)
    assert loss2 is not None
    loss2.backward()
    for name, mod in (("w1", oracle.w1), ("w2", oracle.w2), ("theme_proj", oracle.theme_proj)):
        assert mod.weight.grad is not None, f"missing grad on {name}"
        assert torch.isfinite(mod.weight.grad).all() and mod.weight.grad.abs().sum() > 0

    # 5) Optimizer routing (Muon for 2D weights, AdamW for 1D site_gate_raw)
    tcfg = TrainConfig(optimizer="muon", lr=3e-3, adam_mult=1.0, limbic_lr_mult=1.0, weight_decay=0.0)
    opts = build_optimizers(oracle, tcfg)
    assert len(opts) == 2
    opt_params = {id(p) for o in opts for g in o.param_groups for p in g["params"]}
    trainable_ids = {id(p) for p in oracle.parameters() if p.requires_grad}
    assert opt_params == trainable_ids


def test_l_persist_and_dense_leaky_carry_and_fd() -> None:
    """Verify L_persist and DenseLeakyLimbic (C4) state handover, reset_every, and FD gradients."""
    from organos.config import ModelConfig
    from organos.limbic import DenseLeakyLimbic, HybridAssociativeLimbic, build_limbic

    torch.manual_seed(7)
    x = torch.randn(2, 16, 32)

    # 1) HybridAssociativeLimbic with persist_mode=True
    cfg_p = ModelConfig(
        arch="hybrid",
        d_model=32,
        theme_dim=16,
        limbic_nodes=32,
        limbic_nuclei=2,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=0.60,
        limbic_decay_max=0.99,
        limbic_persist_mode=True,
        limbic_reset_scale=0.0,
        limbic_fast_every=4,
        limbic_center=0.0,
    )
    lim_p = build_limbic(cfg_p)
    assert isinstance(lim_p, HybridAssociativeLimbic) and lim_p.persist_mode
    lim_p.eval()
    with torch.no_grad():
        th_full, _ = lim_p(x, compute_aux=False)
        th_s0, aux0 = lim_p(x[:, :8], compute_aux=False, return_state=True)
        th_s1, _ = lim_p(x[:, 8:], compute_aux=False, state=aux0["state"])
    assert torch.allclose(th_full, torch.cat([th_s0, th_s1], dim=1), atol=1e-6, rtol=1e-6)

    # 2) DenseLeakyLimbic (C4): handover, reset_every, and exact FD/autograd == 1.0
    cfg_d = ModelConfig(
        arch="dense_leaky",
        d_model=32,
        theme_dim=16,
        limbic_nodes=32,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=0.60,
        limbic_decay_max=0.99,
        limbic_center=0.0,
    )
    lim_d = build_limbic(cfg_d)
    assert isinstance(lim_d, DenseLeakyLimbic)
    lim_d.eval()
    with torch.no_grad():
        d_full, _ = lim_d(x, compute_aux=False)
        d_s0, d_aux0 = lim_d(x[:, :8], compute_aux=False, return_state=True)
        d_s1, _ = lim_d(x[:, 8:], compute_aux=False, state=d_aux0["state"])
    assert torch.allclose(d_full, torch.cat([d_s0, d_s1], dim=1), atol=1e-6, rtol=1e-6)

    # Finite-difference check on seg1->seg2 carry gradient through w_in for DenseLeakyLimbic
    x_fd = x.clone().requires_grad_(True)
    th, _ = lim_d(x_fd, compute_aux=False)
    loss_seg2 = th[:, 8:].square().mean()
    loss_seg2.backward()
    g_auto = x_fd.grad[:, :8].detach().clone()
    direction = torch.randn_like(g_auto)
    direction = direction / direction.norm()
    eps = 1e-3
    with torch.no_grad():
        xp = x.clone()
        xp[:, :8] += eps * direction
        xm = x.clone()
        xm[:, :8] -= eps * direction
        lp = lim_d(xp, compute_aux=False)[0][:, 8:].square().mean().item()
        lm = lim_d(xm, compute_aux=False)[0][:, 8:].square().mean().item()
    fd_dir = (lp - lm) / (2.0 * eps)
    auto_dir = float((g_auto * direction).sum().item())
    assert abs(auto_dir) > 1e-6
    assert abs(fd_dir / auto_dir - 1.0) < 1e-2, f"FD/autograd mismatch: {fd_dir} vs {auto_dir}"

    # Variable per-row reset_mask on DenseLeakyLimbic
    rmask = torch.zeros((2, 16), dtype=torch.bool)
    rmask[0, 5] = True
    rmask[0, 11] = True
    rmask[1, 8] = True
    lim_d.eval()
    with torch.no_grad():
        y_rm, _ = lim_d(x, compute_aux=False, reset_mask=rmask)
        y_r0_mid, _ = lim_d(x[0:1, 5:11], compute_aux=False)
        assert torch.allclose(y_rm[0:1, 5:11], y_r0_mid, atol=1e-6)
        y_c0, aux_c0 = lim_d(x[:, :8], compute_aux=False, reset_mask=rmask[:, :8], return_state=True)
        y_c1, _ = lim_d(x[:, 8:], compute_aux=False, reset_mask=rmask[:, 8:], state=aux_c0["state"])
        assert torch.allclose(y_rm, torch.cat([y_c0, y_c1], dim=1), atol=1e-6)
    x_rm = x.clone().requires_grad_(True)
    y_rm_g, _ = lim_d(x_rm, compute_aux=False, reset_mask=rmask)
    y_rm_g[1, 8:].square().mean().backward()
    assert x_rm.grad[1, :8].abs().max().item() == 0.0
    assert x_rm.grad[1, 8:].abs().max().item() > 1e-5


def test_lfm3_organos_lm_invariants() -> None:
    """Verify Lfm3OrganosLM gate=0 identity, BOS stripping, F10 handover, chat Bar 7, and ckpt roundtrip."""
    from organos.config import ModelConfig
    from organos.lfm3 import Lfm3OrganosLM
    from organos.limbic import build_limbic

    torch.manual_seed(11)
    cfg = _tiny_lfm3_cfg()
    backbone = Lfm3Backbone(cfg)

    for arch, persist in [("hybrid", True), ("dense_leaky", False), ("dual_leaky", False)]:
        mcfg = ModelConfig(
            arch=arch,
            d_model=cfg["hidden_size"],
            theme_dim=16,
            limbic_nodes=32,
            limbic_nuclei=2,
            limbic_mode="mode_a",
            limbic_decay_param="log",
            limbic_decay_min=0.60,
            limbic_decay_max=0.99,
            limbic_persist_mode=persist,
            limbic_reset_scale=0.0 if persist else 0.5,
            limbic_fast_nodes=12,
            limbic_query_rank=8,
            limbic_fast_every=4,
        )
        limbic = build_limbic(mcfg)
        assert limbic is not None
        model = Lfm3OrganosLM(
            backbone,
            limbic,
            tap_layer=1,
            inject_layers=(2, 3),
            site_res_rms=(1.0, 1.0),
            theme_dim=16,
            grad_checkpoint=True,
            prepend_bos=True,
        )

        seq = torch.randint(0, cfg["vocab_size"], (2, 17))
        inp, tgt = seq[:, :-1], seq[:, 1:]

        # 1) Step-0 gate=0 bit-exact identity
        model.eval()
        with torch.no_grad():
            h_zero, _, _ = model.forward_segments(inp, None, seg_len=4, carry_mode="zero", compute_aux=False)
            h_def, _, _ = model.forward_segments(inp, None, seg_len=4, carry_mode="default", compute_aux=False)
        assert h_zero is not None and h_def is not None
        assert torch.equal(h_zero, h_def)

        # 2) Calibrate on segmented BOS-pinned h_tap
        cal = model.calibrate_port_and_theta([inp], seg_len=4, n_iters=2)
        assert cal["port_scale"] > 0.0

        # 3) Non-zero gate -> F10 split-(1+3) handover equivalence < 1e-5
        with torch.no_grad():
            model.site_gate_raw.fill_(0.2)
            _, _, aux_full = model.forward_segments(inp, tgt, seg_len=4, carry_mode="default", compute_aux=True)
            _, _, aux_s0 = model.forward_segments(
                inp[:, :4], tgt[:, :4], seg_len=4, carry_mode="default", state=None, return_state=True, compute_aux=True
            )
            _, _, aux_s13 = model.forward_segments(
                inp[:, 4:], tgt[:, 4:], seg_len=4, carry_mode="default", state=aux_s0["state"], compute_aux=True
            )
            split_losses = torch.cat([aux_s0["doc_seg_losses"], aux_s13["doc_seg_losses"]], dim=1)
            assert torch.allclose(aux_full["doc_seg_losses"], split_losses, atol=1e-5, rtol=1e-5)

        # 4) Bar 7 chat path with pre-existing BOS at pos 0
        chat_seq = torch.randint(0, cfg["vocab_size"], (2, 10))
        chat_seq[:, 0] = cfg["bos_token_id"]
        chat_mask = torch.zeros((2, 9), dtype=torch.float32)
        chat_mask[:, 4:] = 1.0
        with torch.no_grad():
            model.site_gate_raw.zero_()
            nz, tz = model.forward_chat_with_bos(chat_seq[:, :-1], chat_seq[:, 1:], chat_mask, disable_limbic=True)
            nt, tt = model.forward_chat_with_bos(chat_seq[:, :-1], chat_seq[:, 1:], chat_mask, disable_limbic=False)
            assert abs(nz - nt) < 1e-6 and tz == tt == 10.0

        # 5) Trainable-only checkpoint roundtrip & backward pass
        model.train()
        with torch.no_grad():
            model.site_gate_raw.fill_(0.15)
        model.zero_grad(set_to_none=True)
        _, loss, _ = model.forward_segments(inp, tgt, seg_len=4, carry_mode="default", compute_aux=False)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert model.site_gate_raw.grad is not None and torch.isfinite(model.site_gate_raw.grad).all()
        assert model.theme_proj.weight.grad is not None and torch.isfinite(model.theme_proj.weight.grad).all()
        sd = model.trainable_state_dict()
        assert all(not k.startswith("backbone.") for k in sd)
        model.load_trainable_state_dict(sd)


def test_dual_path_leaky_limbic_invariants_and_fd() -> None:
    """Verify Option A DualPathLeakyLimbic: exact param count, step-0 query identity, zero-leakage,
    F10 handover, reset_every, stateless causality, 1:1 calib balance, ablations, and FD/autograd."""
    from organos.config import ModelConfig
    from organos.limbic import DualPathLeakyLimbic, build_limbic

    # 1) Production-scale parameter count check (matched to ~2.5M Pilot 1 budget)
    prod_cfg = ModelConfig(
        arch="dual_leaky",
        d_model=2048,
        theme_dim=128,
        limbic_nodes=960,
        limbic_fast_nodes=320,
        limbic_query_rank=64,
        limbic_decay_param="log",
        limbic_decay_min=0.80,
        limbic_decay_max=0.9993,
    )
    prod_lim = build_limbic(prod_cfg)
    assert isinstance(prod_lim, DualPathLeakyLimbic)
    lim_params = sum(p.numel() for p in prod_lim.parameters() if p.requires_grad)
    # Plus theme_proj (128*2048=262,144) + 3 site_gates = 2,524,739 total
    assert lim_params == 2_262_592, f"unexpected limbic params: {lim_params}"
    assert lim_params + 128 * 2048 + 3 == 2_524_739

    # 2) Functional invariants on small synthetic module
    torch.manual_seed(17)
    cfg = ModelConfig(
        arch="dual_leaky",
        d_model=32,
        theme_dim=12,
        limbic_nodes=24,
        limbic_fast_nodes=8,
        limbic_query_rank=6,
        limbic_decay_param="log",
        limbic_decay_min=0.75,
        limbic_decay_max=0.99,
        limbic_center=0.99,
    )
    lim = build_limbic(cfg)
    assert isinstance(lim, DualPathLeakyLimbic)
    x = torch.randn(2, 16, 32)

    # Step-0 query gate is identically 1.0 -> disable_query makes zero difference
    lim.eval()
    with torch.no_grad():
        th_init, aux_init = lim(x, compute_aux=True)
        th_noq, _ = lim(x, compute_aux=False, disable_query=True)
    assert torch.allclose(th_init, th_noq, atol=1e-7)
    assert abs(aux_init["gate_q_mean"] - 1.0) < 1e-6 and aux_init["gate_q_std"] < 1e-6

    # Calibration balances fast and slow RMS cleanly
    cal = lim.calibrate_theta([x])
    assert cal["slow_scale"] > 0.0
    assert abs(cal["init_fast_rms"] - cal["init_slow_rms_raw"] * cal["slow_scale"]) < 1e-5

    # Activate non-trivial query weights and verify F10 handover, zero-leakage, and ablations
    with torch.no_grad():
        assert lim.q_up is not None
        torch.nn.init.normal_(lim.q_up.weight, std=0.5)
        torch.nn.init.normal_(lim.q_up.bias, std=0.2)

        th_full, aux_full = lim(x, compute_aux=True)
        th_s0, aux0 = lim(x[:, :8], compute_aux=False, return_state=True)
        th_s1, _ = lim(x[:, 8:], compute_aux=False, state=aux0["state"])
        assert torch.allclose(th_full, torch.cat([th_s0, th_s1], dim=1), atol=1e-6, rtol=1e-6)
        assert aux_full["gate_q_std"] > 0.01

        # Ablation additivity: disable_fast + disable_slow == full; both disabled == 0
        th_only_slow, _ = lim(x, compute_aux=False, disable_fast=True)
        th_only_fast, _ = lim(x, compute_aux=False, disable_slow=True)
        th_neither, _ = lim(x, compute_aux=False, disable_fast=True, disable_slow=True)
        assert torch.allclose(th_only_slow + th_only_fast, th_full, atol=1e-6)
        assert torch.equal(th_neither, torch.zeros_like(th_full))

        # Query gate strict zero-leakage: if w_slow_in == 0 -> u_slow == 0 -> theme_slow == 0 even with active q_up
        orig_w_slow = lim.w_slow_in.weight.clone()
        lim.w_slow_in.weight.zero_()
        th_zero_u, _ = lim(x, compute_aux=False, disable_fast=True)
        assert torch.equal(th_zero_u, torch.zeros_like(th_full))
        lim.w_slow_in.weight.copy_(orig_w_slow)

    # 3) Reset-every equivalence (C2_dual_reset)
    cfg_r = ModelConfig(
        arch="dual_leaky",
        d_model=32,
        theme_dim=12,
        limbic_nodes=24,
        limbic_fast_nodes=8,
        limbic_query_rank=6,
        limbic_decay_param="log",
        limbic_decay_min=0.75,
        limbic_decay_max=0.99,
        limbic_reset_every=8,
        limbic_center=0.0,
    )
    lim_r = build_limbic(cfg_r)
    assert isinstance(lim_r, DualPathLeakyLimbic)
    lim_r.eval()
    with torch.no_grad():
        r_full, _ = lim_r(x, compute_aux=False)
        r_seg0, _ = lim_r(x[:, :8], compute_aux=False)
        r_seg1, _ = lim_r(x[:, 8:], compute_aux=False)
    assert torch.allclose(r_full, torch.cat([r_seg0, r_seg1], dim=1), atol=1e-6)

    # 4) Stateless control (C1_dual_stateless): zero dependence on past tokens
    cfg_s = ModelConfig(
        arch="dual_leaky",
        d_model=32,
        theme_dim=12,
        limbic_nodes=24,
        limbic_fast_nodes=8,
        limbic_query_rank=6,
        limbic_decay_param="log",
        limbic_decay_min=0.75,
        limbic_decay_max=0.99,
        limbic_stateless=True,
        limbic_center=0.0,
    )
    lim_s = build_limbic(cfg_s)
    assert isinstance(lim_s, DualPathLeakyLimbic)
    lim_s.eval()
    with torch.no_grad():
        x_pert = x.clone()
        x_pert[:, :8] = torch.randn_like(x_pert[:, :8]) * 5.0
        s_a, _ = lim_s(x, compute_aux=False)
        s_b, _ = lim_s(x_pert, compute_aux=False)
    assert torch.allclose(s_a[:, 8:], s_b[:, 8:], atol=1e-6)

    # 5) Finite-difference vs autograd cross-segment carry gradient (through u_slow and active gate_q)
    lim.eval()
    x_fd = x.clone().requires_grad_(True)
    th, _ = lim(x_fd, compute_aux=False)
    loss_seg2 = th[:, 8:].square().mean()
    loss_seg2.backward()
    g_auto = x_fd.grad[:, :8].detach().clone()
    direction = torch.randn_like(g_auto)
    direction = direction / direction.norm()
    eps = 1e-3
    with torch.no_grad():
        xp = x.clone()
        xp[:, :8] += eps * direction
        xm = x.clone()
        xm[:, :8] -= eps * direction
        lp = lim(xp, compute_aux=False)[0][:, 8:].square().mean().item()
        lm = lim(xm, compute_aux=False)[0][:, 8:].square().mean().item()
    fd_dir = (lp - lm) / (2.0 * eps)
    auto_dir = float((g_auto * direction).sum().item())
    assert abs(auto_dir) > 1e-6
    assert abs(fd_dir / auto_dir - 1.0) < 1e-2, f"FD/autograd mismatch: {fd_dir} vs {auto_dir}"

    # 6) Variable per-row reset_mask (Phase 2 Q3 fix): asymmetric boundaries + split handover + zero cross-boundary grad
    rmask = torch.zeros((2, 16), dtype=torch.bool)
    rmask[0, 5] = True
    rmask[0, 11] = True
    rmask[1, 8] = True
    lim.eval()
    with torch.no_grad():
        y_rm, _ = lim(x, compute_aux=False, reset_mask=rmask)
        # Verify row 0 segment [5:11] matches running x[0:1, 5:11] standalone
        y_r0_mid, _ = lim(x[0:1, 5:11], compute_aux=False)
        assert torch.allclose(y_rm[0:1, 5:11], y_r0_mid, atol=1e-6)
        # Verify split handover at t=8 (where row 1 has reset_mask=True at step 0 of chunk 2!)
        y_c0, aux_c0 = lim(x[:, :8], compute_aux=False, reset_mask=rmask[:, :8], return_state=True)
        y_c1, _ = lim(x[:, 8:], compute_aux=False, reset_mask=rmask[:, 8:], state=aux_c0["state"])
        assert torch.allclose(y_rm, torch.cat([y_c0, y_c1], dim=1), atol=1e-6)
    # Verify ZERO gradient leaks backward across reset_mask boundary on row 1 (t=8 resets)
    x_rm = x.clone().requires_grad_(True)
    y_rm_g, _ = lim(x_rm, compute_aux=False, reset_mask=rmask)
    y_rm_g[1, 8:].square().mean().backward()
    assert x_rm.grad[1, :8].abs().max().item() == 0.0
    assert x_rm.grad[1, 8:].abs().max().item() > 1e-5


def test_phase2_modality_centering_and_omni_helpers() -> None:
    """Verify P0-MM per-modality causal centering, Phase 1 ckpt backward-compat, gfx1200 guard, and MaskGIT mask."""
    import pytest
    from organos.config import ModelConfig
    from organos.lfm3_omni import assert_gfx1200_safe_rows, build_stratified_maskgit_mask
    from organos.limbic import DualPathLeakyLimbic, build_limbic

    torch.manual_seed(23)
    cfg = ModelConfig(
        arch="dual_leaky", d_model=32, theme_dim=12, limbic_nodes=24,
        limbic_fast_nodes=8, limbic_query_rank=6, limbic_decay_param="log",
        limbic_decay_min=0.80, limbic_decay_max=0.99, limbic_center=0.99,
    )
    lim = build_limbic(cfg)
    assert isinstance(lim, DualPathLeakyLimbic)

    # 1) Backward compatibility with Phase 1 checkpoint lacking in_mean_mod / in_mean_mod_ready
    sd = lim.state_dict()
    sd.pop("in_mean_mod")
    sd.pop("in_mean_mod_ready")
    sd["in_mean"] = torch.ones(32) * 0.5
    sd["in_mean_ready"] = torch.tensor(1, dtype=torch.long)
    lim.load_state_dict(sd, strict=True)
    assert int(lim.in_mean_mod_ready[0].item()) == 1 and int(lim.in_mean_mod_ready[3].item()) == 0
    assert torch.allclose(lim.in_mean_mod[0], torch.ones(32) * 0.5)

    # 2) Per-modality calibration removes distinct modality DC offsets
    x = torch.randn(2, 16, 32)
    x[:, 8:] += 10.0  # simulate shifted audio_out subspace at L10
    mids = torch.zeros((2, 16), dtype=torch.long)
    mids[:, 8:] = 3
    cnts = lim.calibrate_modality_means([x], [mids])
    assert cnts["mod_0_tokens"] == 16 and cnts["mod_3_tokens"] == 16
    assert int(lim.in_mean_mod_ready[3].item()) == 1
    lim.eval()
    with torch.no_grad():
        _, h_r = lim._prepare_router_input(x, vm=None, update_stats=False, modality_ids=mids)
    assert h_r[:, 8:].mean(dim=(0, 1)).abs().max().item() < 0.5

    # 3) gfx1200 row safety guard
    assert_gfx1200_safe_rows(262_144, "ok")
    with pytest.raises(RuntimeError, match="gfx1200"):
        assert_gfx1200_safe_rows(262_145, "too_big")

    # 4) Deterministic stratified MaskGIT mask (cycles 3, 6, 9, 12; EOS always masks all 12)
    codes = torch.randint(0, 2016, (8, 12), dtype=torch.int16)
    codes[7] = 2016
    m1 = build_stratified_maskgit_mask(codes, audio_eos_code=2016, seed=42)
    m2 = build_stratified_maskgit_mask(codes, audio_eos_code=2016, seed=42)
    assert torch.equal(m1, m2)
    assert m1[:4].sum(dim=-1).tolist() == [3, 6, 9, 12]
    assert int(m1[7].sum().item()) == 12


def test_lfm3_bounded_kv_streamer_invariants() -> None:
    """Verify StreamingLLM bounded-KV engine: pre-eviction exact parity (chunk=1/4/full),
    post-eviction strict cache bounds + permanent BOS sink, Limbic carry/reset/swap, and greedy decode."""
    from organos.config import ModelConfig
    from organos.lfm3 import Lfm3OrganosLM
    from organos.lfm3_streaming import Lfm3BoundedKVStreamer
    from organos.limbic import build_limbic

    torch.manual_seed(31)
    cfg = _tiny_lfm3_cfg()
    backbone = Lfm3Backbone(cfg)
    mcfg = ModelConfig(
        arch="dual_leaky",
        d_model=cfg["hidden_size"],
        theme_dim=16,
        limbic_nodes=24,
        limbic_fast_nodes=8,
        limbic_query_rank=6,
        limbic_decay_param="log",
        limbic_decay_min=0.75,
        limbic_decay_max=0.99,
        limbic_center=0.0,
    )
    limbic = build_limbic(mcfg)
    assert limbic is not None
    model = Lfm3OrganosLM(
        backbone,
        limbic,
        tap_layer=1,
        inject_layers=(2, 3),
        site_res_rms=(1.0, 1.0),
        theme_dim=16,
        grad_checkpoint=False,
        prepend_bos=True,
    )
    with torch.no_grad():
        model.site_gate_raw.fill_(0.35)
    model.eval()

    # 1) Pre-eviction exact parity: T=8 <= full_window_size=8 (BOS + 8 content tokens)
    ids = torch.randint(0, cfg["vocab_size"], (2, 8))
    embeds = backbone.embed_tokens(ids)
    with torch.no_grad():
        h_ref_zero, _, _ = model.forward_segments(ids, None, seg_len=8, carry_mode="zero", compute_aux=False)
        h_ref_carried, _, _ = model.forward_segments(ids, None, seg_len=8, carry_mode="default", compute_aux=False)
    assert h_ref_zero is not None and h_ref_carried is not None

    streamer = Lfm3BoundedKVStreamer(model, full_window_size=8)
    for chunk_sz in (1, 4, 8):
        h_z, _ = streamer.forward_stream_embeds(embeds, chunk_size=chunk_sz, limbic_mode="zero")
        h_c, _ = streamer.forward_stream_embeds(embeds, chunk_size=chunk_sz, limbic_mode="carried")
        assert torch.allclose(h_z, h_ref_zero, atol=1e-5, rtol=1e-5), f"zero mismatch at chunk={chunk_sz}"
        assert torch.allclose(h_c, h_ref_carried, atol=1e-5, rtol=1e-5), f"carried mismatch at chunk={chunk_sz}"

    # 2) Post-eviction (T=24 > full_window_size=8, sliding_window=4): strict cache bounds + permanent BOS sink
    ids_long = torch.randint(0, cfg["vocab_size"], (2, 24))
    emb_long = backbone.embed_tokens(ids_long)
    # Grab BOS K/V immediately after prefill to verify BOS slot 0 never drifts or gets evicted
    st_bos = streamer.init_state(2)
    streamer.prefill_bos(st_bos, device=emb_long.device, dtype=emb_long.dtype)
    ref_bos_k = {
        i: ls.full_k_bos_pre.clone()
        for i, ls in enumerate(st_bos.layers)
        if ls.layer_type == "full_attention" and ls.full_k_bos_pre is not None
    }

    h_carried, st_c = streamer.forward_stream_embeds(emb_long, chunk_size=4, limbic_mode="carried")
    h_reset, _ = streamer.forward_stream_embeds(emb_long, chunk_size=4, limbic_mode="reset", limbic_reset_every=8)
    h_zero, _ = streamer.forward_stream_embeds(emb_long, chunk_size=4, limbic_mode="zero")

    kv_caps = st_c.max_cached_kv_len()
    assert kv_caps["conv"] == cfg["conv_L_cache"] - 1
    assert kv_caps["sliding_attention"] <= cfg["sliding_window"] - 1
    assert kv_caps["full_attention"] == 1 + (8 - 1)  # 1 BOS + (W_full - 1) rolling window
    for i, k_ref in ref_bos_k.items():
        assert torch.equal(st_c.layers[i].full_k_bos_pre, k_ref)

    # First 8 tokens identical between carried & reset; beyond t=8 Limbic carry diverges cleanly
    assert torch.allclose(h_carried[:, :8], h_reset[:, :8], atol=1e-5)
    assert (h_carried[:, 8:] - h_reset[:, 8:]).abs().max().item() > 1e-4
    assert (h_carried - h_zero).abs().max().item() > 1e-4

    # 3) Swap-state control changes post-swap predictions cleanly
    _, st_s0 = streamer.forward_stream_embeds(emb_long[:, :8], chunk_size=4, limbic_mode="carried")
    assert st_s0.limbic_state is not None
    donor = {k: torch.roll(v, shifts=1, dims=0) for k, v in st_s0.limbic_state.items()}
    h_swap, _ = streamer.forward_stream_embeds(
        emb_long, chunk_size=4, limbic_mode="carried", swap_state_at=8, donor_limbic_state=donor
    )
    assert torch.allclose(h_swap[:, :8], h_carried[:, :8], atol=1e-5)
    assert (h_swap[:, 8:] - h_carried[:, 8:]).abs().max().item() > 1e-4

    # 4) Greedy decode parity against full uncached autoregressive loop (pre-eviction)
    prompt = torch.randint(0, cfg["vocab_size"], (1, 4))
    prompt_with_bos = torch.cat([torch.tensor([[cfg["bos_token_id"]]]), prompt], dim=1)
    streamer_big = Lfm3BoundedKVStreamer(model, full_window_size=32)
    gen_stream = streamer_big.generate_greedy(
        backbone.embed_tokens(prompt_with_bos),
        prompt_has_bos=True,
        max_new_tokens=4,
        eos_token_ids=(),
        limbic_mode="carried",
    )
    # Reference uncached greedy decode using forward_segments on BOS-stripped tokens
    cur = prompt.clone()
    gen_ref: list[int] = []
    with torch.no_grad():
        for _ in range(4):
            h_cur, _, _ = model.forward_segments(cur, None, seg_len=cur.shape[1], carry_mode="default", compute_aux=False)
            assert h_cur is not None
            nxt = int(backbone.lm_head(h_cur[:, -1:, :]).argmax(dim=-1).item())
            gen_ref.append(nxt)
            cur = torch.cat([cur, torch.tensor([[nxt]])], dim=1)
    assert gen_stream == gen_ref, f"Greedy decode mismatch: {gen_stream} vs {gen_ref}"

