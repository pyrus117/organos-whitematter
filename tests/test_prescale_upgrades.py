"""Unit tests for Opus pre-scale upgrades + bounded per-head QK gain + hybrid local->global attention."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.data import EpochWindowSampler
from organos.model import OrganosLM, build_model, make_local_causal_mask
from organos.optim import Muon2D, build_optimizers
from organos.train import lr_schedule, run_training


def _base_loop_cfg(**overrides) -> ModelConfig:
    kw = dict(
        arch="hybrid",
        vocab=64,
        ctx=32,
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
        limbic_threshold=0.8,
        limbic_target_rate=0.10,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.5,
        limbic_homeo_lr=0.10,
        limbic_hebb_lr=0.05,
        limbic_center=0.99,
        limbic_detach_input=True,
        limbic_fast_decay=0.9,
        limbic_fast_scale=0.25,
        limbic_fast_every=4,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


def test_qk_gain_init_bounds_and_adamw_routing():
    """Bounded per-head QK gain must start at exact 1.0, stay inside (0.5, max), and route to AdamW wd=0."""
    m_legacy = build_model(_base_loop_cfg(qk_gain_max=0.0), seed=0)
    assert all(blk.attn.qk_gain_logit is None for blk in m_legacy.blocks)

    m_qk = build_model(_base_loop_cfg(qk_gain_max=3.0), seed=0)
    for blk in m_qk.blocks:
        assert blk.attn.qk_gain_logit is not None
        g0 = blk.attn.qk_gain()
        assert g0 is not None
        assert torch.allclose(g0, torch.ones_like(g0), atol=1e-6)
        with torch.no_grad():
            blk.attn.qk_gain_logit.fill_(100.0)
            assert (blk.attn.qk_gain() <= 3.0 + 1e-6).all() and (blk.attn.qk_gain() > 2.99).all()
            blk.attn.qk_gain_logit.fill_(-100.0)
            assert (blk.attn.qk_gain() >= 0.5 - 1e-6).all() and (blk.attn.qk_gain() < 0.51).all()
            blk.attn.qk_gain_logit.zero_()

    # Verify optimizer routes 1D qk_gain_logit to AdamW with weight_decay == 0.0
    tcfg = TrainConfig(optimizer="muon", lr=8e-3, limbic_lr_mult=0.25, micro_lr_mult=0.25, micro_muon=True, weight_decay=0.1)
    opts = build_optimizers(m_qk, tcfg)
    qk_ids = {id(blk.attn.qk_gain_logit) for blk in m_qk.blocks}
    found = 0
    for opt in opts:
        for g in opt.param_groups:
            for p in g["params"]:
                if id(p) in qk_ids:
                    assert type(opt).__name__ == "AdamW"
                    assert g["weight_decay"] == 0.0
                    found += 1
    assert found == len(m_qk.blocks)


def test_local_global_hybrid_attention_locality_causality_and_global_only_qk():
    """Local sliding-window blocks must enforce strict locality + causality, and qk_gain_global_only must skip local blocks."""
    # Single local block (arch="flat" so no limbic cross-token path) must NOT see tokens older than window - 1
    cfg_local_only = ModelConfig(
        arch="flat",
        vocab=64,
        ctx=32,
        d_model=32,
        n_layer=1,
        n_head=4,
        mlp_mult=2,
        local_attn_window=4,
        full_attn_from=1,
        qk_gain_max=3.0,
        qk_gain_global_only=True,
    )
    m_loc = build_model(cfg_local_only, seed=7)
    assert m_loc.blocks[0].attn.qk_gain_logit is None  # skipped because global_only=True
    with torch.no_grad():
        m_loc.head.weight.normal_(0.0, 0.1)
        m_loc.blocks[0].attn.proj.weight.normal_(0.0, 0.1)
        m_loc.blocks[0].mlp.down.weight.normal_(0.0, 0.1)
    m_loc.eval()

    x1 = torch.randint(0, 64, (1, 16))
    x2 = x1.clone()
    x2[0, 2] = (x2[0, 2] + 19) % 64  # mutate position 2
    with torch.no_grad():
        l1, _, _ = m_loc(x1)
        l2, _, _ = m_loc(x2)
    # Strict causality: positions < 2 unaffected
    assert torch.allclose(l1[:, :2], l2[:, :2], atol=1e-6)
    # Within window (positions 2, 3, 4, 5): affected
    assert not torch.allclose(l1[:, 2:6], l2[:, 2:6], atol=1e-5)
    # Beyond window (positions >= 6, since 6 - 2 = 4 >= window=4): exact zero leakage!
    assert torch.allclose(l1[:, 6:], l2[:, 6:], atol=1e-6), "Local window leaked past W=4!"

    # Full 6-layer Split-Cortex hybrid: blocks 0,1,2 local (no QK gain), blocks 3,4,5 global (with QK gain)
    cfg_hyb = _base_loop_cfg(local_attn_window=8, full_attn_from=3, qk_gain_max=3.0, qk_gain_global_only=True)
    m_hyb = build_model(cfg_hyb, seed=3)
    for i, blk in enumerate(m_hyb.blocks):
        if i < 3:
            assert blk.local_attn_window == 8 and blk.attn.qk_gain_logit is None
        else:
            assert blk.local_attn_window == 0 and blk.attn.qk_gain_logit is not None
    with torch.no_grad():
        m_hyb.head.weight.normal_(0.0, 0.1)
        m_hyb.loop_gate.weight.normal_(0.0, 0.1)
        for blk in m_hyb.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
            blk.theme_gate.fill_(0.5)
    m_hyb.eval()
    xh1 = torch.randint(0, 64, (1, 20))
    xh2 = xh1.clone()
    xh2[0, 11] = (xh2[0, 11] + 23) % 64
    with torch.no_grad():
        lh1, _, _ = m_hyb(xh1)
        lh2, _, _ = m_hyb(xh2)
    assert torch.allclose(lh1[:, :11], lh2[:, :11], atol=1e-5), "Hybrid local->global leaked future token!"
    assert not torch.allclose(lh1[:, 11:], lh2[:, 11:], atol=1e-5)


def test_epoch_window_sampler_full_unique_coverage_and_stateless_resume():
    """EpochWindowSampler must visit every non-overlapping window exactly once per epoch and match across splits."""
    sampler = EpochWindowSampler(stream_len=10 * 16 + 1, ctx=16, seed=42)
    assert sampler.n_windows == 10
    ep0 = sampler.slice_starts(0, 10)
    assert sorted(ep0.tolist()) == [i * 16 for i in range(10)]
    ep1 = sampler.slice_starts(10, 10)
    assert sorted(ep1.tolist()) == [i * 16 for i in range(10)]
    assert not np.array_equal(ep0, ep1)  # reshuffled for epoch 1

    # Cross-epoch wrap + stateless fresh sampler matches chunked calls identically
    fresh = EpochWindowSampler(stream_len=10 * 16 + 1, ctx=16, seed=42)
    wrapped = fresh.slice_starts(8, 5)
    expected = np.concatenate([ep0[8:10], ep1[0:3]])
    assert np.array_equal(wrapped, expected)


def test_wsd_schedule_and_cooldown_shape():
    """WSD must warm up linearly, hold flat through stable trunk, and decay linearly over final decay_steps."""
    lrs = [
        lr_schedule(s, total_steps=100, warmup_steps=10, base_lr=0.01, min_lr_ratio=0.1, schedule="wsd", decay_ratio=0.20)
        for s in range(100)
    ]
    assert math.isclose(lrs[0], 0.001, rel_tol=1e-6)
    assert math.isclose(lrs[9], 0.01, rel_tol=1e-6)
    # Stable plateau steps 10..79
    assert all(math.isclose(lrs[s], 0.01, rel_tol=1e-6) for s in range(10, 80))
    # Linear decay steps 80..99 (80 -> 0.01, 99 -> 0.001)
    assert math.isclose(lrs[80], 0.01, rel_tol=1e-6)
    assert math.isclose(lrs[99], 0.001, rel_tol=1e-6)
    assert all(lrs[s] > lrs[s + 1] for s in range(80, 99))

    # Pure stable trunk (decay_ratio=0.0) stays flat to the end
    trunk = [
        lr_schedule(s, total_steps=50, warmup_steps=5, base_lr=0.01, min_lr_ratio=0.1, schedule="wsd", decay_ratio=0.0)
        for s in range(5, 50)
    ]
    assert all(math.isclose(v, 0.01, rel_tol=1e-9) for v in trunk)


def test_muon2d_fallback_matches_torch_optim_muon():
    """Pure-PyTorch Muon2D fallback must match native torch.optim.Muon closely."""
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("native torch.optim.Muon not available for comparison")
    g = torch.Generator().manual_seed(9)
    w = torch.randn(24, 12, generator=g)
    p1 = nn.Parameter(w.clone())
    p2 = nn.Parameter(w.clone())
    opt1 = Muon2D([p1], lr=8e-3, weight_decay=0.1, momentum=0.95, nesterov=True)
    opt2 = torch.optim.Muon([p2], lr=8e-3, weight_decay=0.1, momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw")
    for _ in range(4):
        grad = torch.randn(24, 12, generator=g) * 0.1
        p1.grad = grad.clone()
        p2.grad = grad.clone()
        opt1.step()
        opt2.step()
    assert (p1.data - p2.data).abs().max().item() < 5e-4


def test_compute_aux_false_and_branchless_centering_exact_parity():
    """compute_aux=False and branchless GPU in_mean centering must give bit-identical logits & gradients."""
    cfg = _base_loop_cfg(qk_gain_max=3.0)
    m1 = build_model(cfg, seed=5)
    m2 = build_model(cfg, seed=5)
    with torch.no_grad():
        m1.head.weight.normal_(0.0, 0.1)
        m1.limbic.in_mean.normal_(0.0, 0.5)
        m1.limbic.in_mean_ready.fill_(1)
        m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    l1, loss1, aux1 = m1(x, targets=y, compute_aux=True)
    l2, loss2, aux2 = m2(x, targets=y, compute_aux=False)
    assert aux1 and not aux2
    assert torch.equal(l1, l2)
    assert torch.equal(loss1, loss2)
    loss1.backward()
    loss2.backward()
    for (n, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        if p1.grad is not None:
            assert torch.equal(p1.grad, p2.grad), f"grad mismatch on {n}"


def test_end_to_end_epoch_wsd_cooldown_branch_and_qk_local_global(tmp_path):
    """End-to-end test: epoch sampler + WSD trunk + exact resume + init_from cooldown branch + QK gain + local->global."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    mcfg = _base_loop_cfg(ctx=16, local_attn_window=8, full_attn_from=3, qk_gain_max=3.0, qk_gain_global_only=True)
    trunk_cfg = ExperimentConfig(
        name="wsd_trunk",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            lr_schedule="wsd",
            decay_ratio=0.0,
            sample_mode="epoch",
            limbic_lr_mult=0.25,
            micro_lr_mult=0.25,
            micro_muon=True,
            warmup_steps=2,
            eval_every=3,
            eval_tokens=128,
            ckpt_every=3,
            log_every=2,
            precision="fp32",
        ),
    )
    res_full = run_training(trunk_cfg, out_dir=tmp_path / "trunk_full", seed=0, device_str="cpu")
    assert res_full["steps_completed"] == 6
    assert "qk_gain_min" in res_full and "qk_gain_max" in res_full
    assert 0.5 <= res_full["qk_gain_min"] <= res_full["qk_gain_max"] <= 3.0

    # Split 3 + 3 epoch resume must match full run identically
    run_training(trunk_cfg, out_dir=tmp_path / "trunk_split", seed=0, device_str="cpu", max_steps=3)
    res_res = run_training(trunk_cfg, out_dir=tmp_path / "trunk_split", seed=0, device_str="cpu")
    assert abs(res_res["final_val_loss"] - res_full["final_val_loss"]) < 1e-4

    # Cooldown branch from saved stable trunk via init_from: must carry optimizer state & offset data stream
    cool_cfg = ExperimentConfig(
        name="wsd_cooldown",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=3 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            min_lr_ratio=0.1,
            lr_schedule="wsd",
            decay_ratio=1.0,
            sample_mode="epoch",
            init_from=str(tmp_path / "trunk_full" / "ckpt.pt"),
            limbic_lr_mult=0.25,
            micro_lr_mult=0.25,
            micro_muon=True,
            warmup_steps=0,
            eval_every=3,
            eval_tokens=128,
            ckpt_every=3,
            log_every=1,
            precision="fp32",
        ),
    )
    res_cool = run_training(cool_cfg, out_dir=tmp_path / "cooldown", seed=0, device_str="cpu")
    assert res_cool["steps_completed"] == 3
    assert res_cool["nonfinite_grad_skips"] == 0
    cool_ckpt = torch.load(tmp_path / "cooldown" / "ckpt.pt", map_location="cpu", weights_only=False)
    assert cool_ckpt["epoch_window_offset"] == 6 * 4

    # Resuming/branching with a mismatched non-shape model config (e.g. local_attn_window) must raise ValueError
    bad_mcfg = _base_loop_cfg(ctx=16, local_attn_window=4, full_attn_from=3, qk_gain_max=3.0, qk_gain_global_only=True)
    bad_cfg = ExperimentConfig(name="bad_branch", model=bad_mcfg, train=cool_cfg.train)
    with pytest.raises(ValueError, match="model config mismatch"):
        run_training(bad_cfg, out_dir=tmp_path / "bad_branch", seed=0, device_str="cpu")


def test_silent_noop_local_attn_configs_raise_and_bf16_qk_gain_not_quantized():
    """No-op local attention configs must raise; fp32 QK gain multiply must not quantize tiny gains to 1.0 in bf16."""
    with pytest.raises(ValueError, match="full_attn_from > 0"):
        build_model(_base_loop_cfg(ctx=32, local_attn_window=8, full_attn_from=0), seed=0)
    with pytest.raises(ValueError, match="< ctx"):
        build_model(_base_loop_cfg(ctx=32, local_attn_window=32, full_attn_from=2), seed=0)

    # Verify small gain shift (1.003, smaller than 1 bf16 ULP=0.0078) still changes bf16 attention outputs
    from organos.model import CausalSelfAttention, precompute_rope

    torch.manual_seed(0)
    attn = CausalSelfAttention(d_model=32, n_head=4, qk_gain_max=3.0).to(torch.bfloat16)
    attn.qk_gain_logit.data = attn.qk_gain_logit.data.float()
    cos, sin = precompute_rope(16, 8)
    x = torch.randn(2, 16, 32, dtype=torch.bfloat16)
    with torch.no_grad():
        y0 = attn(x, cos, sin)
        attn.qk_gain_logit.fill_(0.01)  # gain ~ 1.004 (< 1 bf16 ULP of 0.0078)
        y1 = attn(x, cos, sin)
    assert not torch.equal(y0, y1), "tiny QK gain was quantized away before multiplying q!"


def test_check_corpus_disjoint_detects_unaligned_copy(tmp_path):
    """Alignment-free 64-gram checker must catch a 100-token verbatim copy at an arbitrary odd offset."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from check_corpus_disjoint import check_disjoint

    rng = np.random.default_rng(123)
    val = rng.integers(0, 8192, size=512, dtype=np.uint16)
    train = rng.integers(0, 8192, size=4096, dtype=np.uint16)
    val_p, train_p = tmp_path / "val.bin", tmp_path / "train.bin"
    val.tofile(val_p)
    train.tofile(train_p)
    clean = check_disjoint(train_p, val_p, ngram=64, stride=32)
    assert clean["ok"] is True and clean["overlap_hits"] == 0

    # Inject a 100-token verbatim passage at odd offset 777 from val offset 113
    train[777 : 777 + 100] = val[113 : 113 + 100]
    train.tofile(train_p)
    dirty = check_disjoint(train_p, val_p, ngram=64, stride=32)
    assert dirty["ok"] is False and dirty["overlap_hits"] >= 1


def test_wsd_saves_pre_decay_checkpoint_and_logs_head_norms(tmp_path):
    """WSD with decay_ratio > 0 must preserve ckpt_pre_decay.pt at exact decay_start and log head norms."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    mcfg = _base_loop_cfg(ctx=16, local_attn_window=8, full_attn_from=2, qk_gain_max=3.0)
    cfg = ExperimentConfig(
        name="wsd_predecay",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=10 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            min_lr_ratio=0.1,
            lr_schedule="wsd",
            decay_ratio=0.20,  # 2 decay steps -> decay_start = 8
            sample_mode="epoch",
            warmup_steps=2,
            eval_every=5,
            eval_tokens=128,
            ckpt_every=5,
            log_every=5,
            precision="fp32",
        ),
    )
    res = run_training(cfg, out_dir=tmp_path / "run", seed=0, device_str="cpu")
    pre = tmp_path / "run" / "ckpt_pre_decay.pt"
    assert pre.exists(), "expected ckpt_pre_decay.pt to be saved before WSD cooldown!"
    ck = torch.load(pre, map_location="cpu", weights_only=False)
    assert ck["step"] == 8
    assert res["head_weight_norm"] > 0.0
    assert res["head_row_norm_max"] > 0.0


def test_init_from_preserves_new_optimizer_hyperparams(tmp_path):
    """Branching via init_from must honor new adam_mult and weight_decay instead of restoring stale ckpt values."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    mcfg = _base_loop_cfg(ctx=16, local_attn_window=8, full_attn_from=2, qk_gain_max=3.0)
    base_cfg = ExperimentConfig(
        name="base_opt",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=3 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=8e-3,
            adam_mult=1.0,
            weight_decay=0.1,
            lr_schedule="wsd",
            decay_ratio=0.0,
            sample_mode="epoch",
            warmup_steps=1,
            eval_every=3,
            eval_tokens=128,
            ckpt_every=3,
            log_every=3,
            precision="fp32",
        ),
    )
    run_training(base_cfg, out_dir=tmp_path / "base", seed=0, device_str="cpu")

    branch_cfg = ExperimentConfig(
        name="branch_opt",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=2 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=6e-3,
            adam_mult=0.5,
            weight_decay=0.03,
            lr_schedule="wsd",
            decay_ratio=1.0,
            min_lr_ratio=0.0,
            sample_mode="epoch",
            init_from=str(tmp_path / "base" / "ckpt.pt"),
            warmup_steps=0,
            eval_every=2,
            eval_tokens=128,
            ckpt_every=2,
            log_every=2,
            precision="fp32",
        ),
    )
    run_training(branch_cfg, out_dir=tmp_path / "branch", seed=0, device_str="cpu")
    bck = torch.load(tmp_path / "branch" / "ckpt.pt", map_location="cpu", weights_only=False)
    muon_groups = bck["optimizers"][0]["param_groups"]
    adam_groups = bck["optimizers"][-1]["param_groups"]
    assert all(math.isclose(g["weight_decay"], 0.03, rel_tol=1e-6) for g in muon_groups)
    assert math.isclose(adam_groups[0]["lr_mult"], 0.5, rel_tol=1e-6)


def test_resume_preserves_val_history_and_milestones(tmp_path):
    """Resuming from ckpt.pt must retain prior eval history in results.json and save non-overwriting milestones."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pat = np.arange(64, dtype=np.uint16)
    np.tile(pat, 64).tofile(data_dir / "train.bin")
    np.tile(pat, 16).tofile(data_dir / "val.bin")

    mcfg = _base_loop_cfg(ctx=16, local_attn_window=8, full_attn_from=2, qk_gain_max=3.0)
    cfg = ExperimentConfig(
        name="resume_milestone",
        model=mcfg,
        train=TrainConfig(
            data_dir=str(data_dir),
            tokens=6 * 4 * 16,
            batch=4,
            micro=2,
            optimizer="muon",
            lr=5e-3,
            adam_mult=0.5,
            weight_decay=0.035,
            lr_schedule="wsd",
            decay_ratio=1.0,
            min_lr_ratio=0.0,
            sample_mode="epoch",
            warmup_steps=1,
            eval_every=2,
            eval_tokens=128,
            ckpt_every=2,
            milestone_every=3,
            log_every=1,
            precision="fp32",
        ),
    )
    out = tmp_path / "run"
    # Simulate Colab disconnect after step 4 (two evals completed: step 2 and step 4, milestone at step 3)
    run_training(cfg, out_dir=out, seed=0, device_str="cpu", max_steps=4)
    assert (out / "ckpt_step000003.pt").exists()
    # Resume cleanly to step 6
    res = run_training(cfg, out_dir=out, seed=0, device_str="cpu")
    eval_steps = [h["step"] for h in res["val_history"]]
    assert eval_steps == [2, 4, 6], f"Expected full eval history [2, 4, 6] across resume, got {eval_steps}"
    assert (out / "ckpt_step000003.pt").exists() and (out / "ckpt_step000006.pt").exists()




