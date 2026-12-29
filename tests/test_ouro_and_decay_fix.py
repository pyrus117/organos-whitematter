"""Tests for Opus F1 log-space decay fix, Multi-Nucleus scaling, C1/C2 controls, and OuroOrganosLM."""
import pytest
import torch

from organos.config import ModelConfig, TrainConfig
from organos.limbic import HybridAssociativeLimbic, build_limbic
from organos.optim import BatchedMuon3D, build_optimizers
from organos.ouro import OuroBackbone, OuroOraclePortLM, OuroOrganosLM


def _ouro_limbic_cfg(**overrides) -> ModelConfig:
    base = dict(
        arch="hybrid",
        vocab=64,
        ctx=64,
        d_model=32,
        n_layer=2,
        n_head=4,
        theme_dim=16,
        limbic_nodes=32,
        limbic_nuclei=4,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=0.71,
        limbic_decay_max=0.999,
        limbic_threshold=1.5,
        limbic_target_rate=0.05,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.5,
        limbic_homeo_lr=0.20,
        limbic_hebb_lr=0.05,
        limbic_fast_decay=0.998,
        limbic_fast_scale=0.25,
        limbic_fast_every=4,
        limbic_center=0.99,
    )
    base.update(overrides)
    return ModelConfig(**base)


def _tiny_ouro_cfg() -> dict:
    return {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 8,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "total_ut_steps": 4,
    }


def test_sigmoid_decay_guards_against_silent_clipping():
    """Legacy sigmoid mode must loudly reject decay_max > 0.9845 instead of silently clipping."""
    with pytest.raises(ValueError, match="caps beta below 0.985"):
        build_limbic(_ouro_limbic_cfg(limbic_decay_param="sigmoid", limbic_decay_max=0.995))


def test_log_decay_reaches_0999_and_remembers_512_tokens():
    """Log-space decay reaches beta=0.999 and retains an impulse across 512 tokens."""
    cfg = _ouro_limbic_cfg(
        limbic_nodes=16,
        limbic_nuclei=2,
        limbic_decay_param="log",
        limbic_decay_min=0.71,
        limbic_decay_max=0.999,
        limbic_lateral_scale=0.0,
        limbic_fast_scale=0.0,
        limbic_reset_scale=0.0,
        limbic_center=0.0,
    )
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    beta = limbic.current_beta()
    assert beta.shape == (16,)
    # Both nuclei share the exact same fast-to-slow decay spectrum
    assert torch.allclose(beta[:8], beta[8:], atol=1e-6)
    assert abs(beta[0].item() - 0.71) < 1e-3
    assert abs(beta[7].item() - 0.999) < 1e-4

    # Single impulse at t=0; after 512 silent steps 0.999**512 ≈ 0.599 -> slow node still fires, fast node silent
    limbic.eval()
    with torch.no_grad():
        limbic.w_in.weight.zero_()
        limbic.w_in.weight[0, 0] = 1.0  # fast (beta=0.71)
        limbic.w_in.weight[7, 0] = 1.0  # slow (beta=0.999)
        limbic.theta.fill_(0.08)        # slow inp_gain*sqrt(32)*0.599 ≈ 0.0447*5.657*0.599 ≈ 0.151 > 0.08
    x = torch.zeros(1, 520, cfg.d_model)
    x[0, 0, 0] = 1.0
    captured = []
    orig = limbic._readout
    limbic._readout = lambda h, a: (captured.append(a.detach().float()), orig(h, a))[1]
    try:
        with torch.no_grad():
            _, aux = limbic(x)
    finally:
        limbic._readout = orig
    act = captured[0][0]
    assert act[0, 0].item() > 0.0 and act[0, 7].item() > 0.0
    assert act[512, 0].item() == 0.0, "Fast node should have decayed long before t=512"
    assert act[512, 7].item() > 0.0, "Slow beta=0.999 node failed to remember across 512 tokens!"
    assert aux["slow_fire_share"] > 0.0


def test_multinucleus_block_w_lat_routed_to_batched_muon3d():
    """Multi-nucleus 3D w_lat (G, M, M) must route into BatchedMuon3D automatically."""
    cfg = _ouro_limbic_cfg(limbic_nodes=32, limbic_nuclei=4)
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    assert limbic.w_lat.shape == (4, 8, 8)
    opts = build_optimizers(limbic, TrainConfig(optimizer="muon", lr=3e-3, weight_decay=0.0))
    b3d = [o for o in opts if isinstance(o, BatchedMuon3D)]
    assert len(b3d) == 1
    assert any(p is limbic.w_lat for g in b3d[0].param_groups for p in g["params"])


def test_stateless_control_c1_has_no_temporal_memory():
    """Control C1 (stateless=True) must depend only on current token x_t."""
    cfg = _ouro_limbic_cfg(limbic_stateless=True, limbic_center=0.0, limbic_threshold=0.1)
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    assert not limbic.w_lat.requires_grad
    assert limbic.decay_log is not None and not limbic.decay_log.requires_grad
    limbic.eval()
    torch.manual_seed(0)
    x1 = torch.randn(1, 16, cfg.d_model)
    x2 = x1.clone()
    x2[0, :8] = torch.randn(8, cfg.d_model)
    with torch.no_grad():
        y1, _ = limbic(x1)
        y2, _ = limbic(x2)
    assert torch.allclose(y1[:, 8:], y2[:, 8:], atol=1e-6)


def test_segment_reset_c2_matches_independent_segments_fwd_and_bwd():
    """Control C2 (reset_every=8) must match running two 8-token segments separately in fwd AND bwd."""
    torch.manual_seed(42)
    cfg = _ouro_limbic_cfg(limbic_reset_every=8, limbic_fast_every=4, limbic_center=0.0, limbic_threshold=0.2)
    m_c2 = build_limbic(cfg)
    torch.manual_seed(42)
    m_ind = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0, limbic_fast_every=4, limbic_center=0.0, limbic_threshold=0.2))
    assert isinstance(m_c2, HybridAssociativeLimbic) and isinstance(m_ind, HybridAssociativeLimbic)

    x = torch.randn(2, 16, cfg.d_model)
    y_c2, _ = m_c2(x)
    y_c2.square().mean().backward()

    y_a, _ = m_ind(x[:, :8])
    y_b, _ = m_ind(x[:, 8:])
    y_ind = torch.cat([y_a, y_b], dim=1)
    y_ind.square().mean().backward()

    assert torch.allclose(y_c2, y_ind, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(m_c2.named_parameters(), m_ind.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch on {n1}"


def test_carry_state_api_matches_full_stream():
    """Running 8 + 8 with return_state/state must match one continuous 16-token stream."""
    torch.manual_seed(5)
    cfg = _ouro_limbic_cfg(limbic_center=0.0, limbic_threshold=0.2, limbic_fast_every=4)
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    limbic.eval()
    x = torch.randn(2, 16, cfg.d_model)
    with torch.no_grad():
        y_full, _ = limbic(x)
        y_p1, aux1 = limbic(x[:, :8], return_state=True)
        y_p2, _ = limbic(x[:, 8:], state=aux1["state"])
    assert torch.allclose(y_full, torch.cat([y_p1, y_p2], dim=1), atol=1e-6)


def test_calibrate_theta_hits_target_rate():
    """calibrate_theta initializes centering + per-node theta quantiles near target_rate."""
    torch.manual_seed(9)
    cfg = _ouro_limbic_cfg(limbic_target_rate=0.05, limbic_threshold=5.0)
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    batches = [torch.randn(2, 32, cfg.d_model) + 1.5 for _ in range(4)]
    limbic.calibrate_theta(batches, n_iters=3)
    limbic.eval()
    with torch.no_grad():
        _, aux = limbic(batches[0])
    assert 0.025 <= aux["fire_rate"] <= 0.10, f"calibrated fire_rate={aux['fire_rate']:.4f}"
    assert limbic.in_mean_ready.item() == 1


def test_ouro_organos_zero_gate_exact_parity_and_bf16_mixed_grad():
    """OuroOrganosLM with gate=0 matches stock Ouro bit-for-bit and trains fp32 limbic on bf16 frozen trunk."""
    torch.manual_seed(123)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)
    limbic = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0, limbic_threshold=0.2))
    assert isinstance(limbic, HybridAssociativeLimbic)
    model = OuroOrganosLM(backbone, limbic, tap_pass=0, pass_res_rms=[1.0, 1.0, 1.0], grad_checkpoint=False)

    idx = torch.randint(0, 64, (1, 16))
    targets = torch.randint(0, 64, (1, 16))

    # 1) Zero-shock exact parity with stock Ouro on 2 x 8 segments
    model.eval()
    with torch.no_grad():
        logits_graft, _, _ = model.forward_segments(idx, targets, seg_len=8)
        h_list, _ = backbone.forward_passes(idx.reshape(2, 8))
        logits_stock = backbone.lm_head(h_list[-1]).reshape(1, 16, 64)
    assert torch.equal(logits_graft, logits_stock), "gate=0 must match frozen stock Ouro bit-for-bit!"

    # 2) Non-zero gate trains fp32 limbic + port cleanly on frozen bf16 backbone
    model.train()
    with torch.no_grad():
        model.pass_gate_raw.fill_(0.2)
    _, loss, aux = model.forward_segments(idx, targets, seg_len=8)
    assert loss is not None and torch.isfinite(loss)
    assert len(aux["seg_losses"]) == 2
    loss.backward()

    for name, p in model.backbone.named_parameters():
        assert not p.requires_grad and p.grad is None, f"Frozen backbone param {name} got grad!"
    for name in ("pass_gate_raw", "theme_proj.weight", "limbic.w_in.weight", "limbic.w_out.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0


def test_ouro_oracle_port_zero_gate_parity_and_seg1_exact_match():
    """Oracle port matches C0 bit-for-bit at gate=0, matches seg/full on Seg 1, and trains cleanly."""
    torch.manual_seed(99)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)
    oracle = OuroOraclePortLM(backbone, hidden_dim=32, theme_dim=16, pass_res_rms=[1.0, 1.0, 1.0], grad_checkpoint=False)
    idx = torch.randint(0, 64, (1, 16))
    targets = torch.randint(0, 64, (1, 16))

    oracle.eval()
    with torch.no_grad():
        l_full, _, _ = oracle.forward_segments(idx, targets, seg_len=8, source_mode="full")
        l_zero, _, _ = oracle.forward_segments(idx, targets, seg_len=8, source_mode="zero")
    assert torch.equal(l_full, l_zero), "gate=0 oracle must match frozen C0 bit-for-bit!"

    with torch.no_grad():
        oracle.pass_gate_raw.fill_(0.25)
        l_full2, _, _ = oracle.forward_segments(idx, targets, seg_len=8, source_mode="full")
        l_seg2, _, _ = oracle.forward_segments(idx, targets, seg_len=8, source_mode="seg")
    # Segment 1 (tokens 0..7) has identical h_0_full and h_0_seg -> bit-exact match on seg 1, differs on seg 2
    assert torch.allclose(l_full2[:, :8], l_seg2[:, :8], atol=1e-5)
    assert not torch.allclose(l_full2[:, 8:], l_seg2[:, 8:], atol=1e-4)

    oracle.train()
    _, loss, _ = oracle.forward_segments(idx, targets, seg_len=8, source_mode="full")
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for name in ("pass_gate_raw", "theme_proj.weight", "w1.weight", "w2.weight"):
        p = dict(oracle.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0


def test_ouro_batched_micro_docs_matches_grad_accum():
    """Batched B_doc=2 (A100 fast path) must match B_doc=1 x grad_accum=2 in loss, per-doc CE, grads, and homeostasis."""
    torch.manual_seed(321)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)

    def _make():
        torch.manual_seed(7)
        lim = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0, limbic_threshold=0.2))
        m = OuroOrganosLM(backbone, lim, tap_pass=0, pass_res_rms=[0.6, 0.9, 1.0], grad_checkpoint=False)
        with torch.no_grad():
            m.pass_gate_raw.fill_(0.15)
        return m

    m_batched = _make()
    m_accum = _make()
    idx = torch.randint(0, 64, (2, 16))
    tgt = torch.randint(0, 64, (2, 16))

    m_batched.train()
    _, loss_b, aux_b = m_batched.forward_segments(idx, tgt, seg_len=8)
    assert loss_b is not None
    loss_b.backward()
    m_batched.limbic.post_step_update()

    m_accum.train()
    per_doc_accum = []
    loss_a_val = 0.0
    for i in range(2):
        _, li, ai = m_accum.forward_segments(idx[i : i + 1], tgt[i : i + 1], seg_len=8)
        assert li is not None
        (li / 2.0).backward()
        loss_a_val += float(li.item()) / 2.0
        per_doc_accum.append(ai["doc_seg_losses"])
    m_accum.limbic.post_step_update()

    assert abs(loss_b.item() - loss_a_val) < 1e-4
    assert torch.allclose(aux_b["doc_seg_losses"], torch.cat(per_doc_accum, dim=0), atol=1e-4)
    assert torch.allclose(m_batched.limbic.theta, m_accum.limbic.theta, atol=1e-5)
    assert torch.allclose(m_batched.limbic.in_mean, m_accum.limbic.in_mean, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_batched.named_parameters(), m_accum.named_parameters()):
        if not p1.requires_grad:
            continue
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-3, rtol=1e-2), f"Batched vs accum grad mismatch on {n1}"


def test_port_scale_keeps_theme_proj_weight_untouched_and_clears_pending():
    """Opus F4/F7: calibration puts 1/proj_rms into port_scale buffer (leaving theme_proj std untouched) and clears pending stats."""
    torch.manual_seed(17)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)
    limbic = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0))
    model = OuroOrganosLM(backbone, limbic, tap_pass=0, pass_res_rms=[1.0, 1.0, 1.0], grad_checkpoint=False)
    w_before = model.theme_proj.weight.detach().clone()

    calib_docs = [torch.randint(0, 64, (1, 16)) for _ in range(4)]
    stats = model.calibrate_port_and_theta(calib_docs, seg_len=8, n_iters=2)
    assert torch.equal(model.theme_proj.weight, w_before), "theme_proj.weight must stay untouched by port calibration!"
    assert stats["port_scale"] > 0.0 and abs(model.port_scale.item() - stats["port_scale"]) < 1e-6
    assert model.limbic._pending_fire_sum is None and model.limbic._pending_tokens == 0
    assert model.limbic._pend_in_sum is None and model.limbic._pend_in_count == 0


def test_ouro_self_donor_sanity_and_return_logits_false():
    """Opus F10/F11: self-donor carry matches continuous forward to <1e-5, and return_logits=False frees logits."""
    torch.manual_seed(55)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)
    limbic = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0, limbic_threshold=0.1))
    model = OuroOrganosLM(backbone, limbic, tap_pass=0, pass_res_rms=[0.6, 0.9, 1.0], grad_checkpoint=False)
    with torch.no_grad():
        model.pass_gate_raw.fill_(0.2)
    model.eval()

    idx = torch.randint(0, 64, (1, 16))
    tgt = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        logits_none, loss_full, aux_full = model.forward_segments(idx, tgt, seg_len=8, return_logits=False)
        assert logits_none is None and loss_full is not None

        h0 = model.extract_tap_stream(idx[:, :8], 8)
        _, aux_st = model.limbic(h0, idx[:, :8], compute_aux=False, return_state=True)
        _, _, aux_s0 = model.forward_segments(idx[:, :8], tgt[:, :8], seg_len=8, return_logits=False)
        _, _, aux_s1 = model.forward_segments(
            idx[:, 8:], tgt[:, 8:], seg_len=8, return_logits=False, limbic_state=aux_st["state"]
        )
    assert abs(aux_s0["seg_losses"][0] - aux_full["seg_losses"][0]) < 1e-5
    assert abs(aux_s1["seg_losses"][0] - aux_full["seg_losses"][1]) < 1e-5


def test_ouro_jspace_init_preserves_norm_orthonormality_and_zero_gate_parity():
    """J-space SVD init matches Gaussian Frobenius/entry RMS, is orthonormal up to scale, and keeps gate=0 bit-exact."""
    import math
    import numpy as np

    torch.manual_seed(42)
    backbone = OuroBackbone(_tiny_ouro_cfg()).to(dtype=torch.bfloat16)
    torch.manual_seed(0)
    lim_a = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0))
    m_iso = OuroOrganosLM(backbone, lim_a, tap_pass=0, pass_res_rms=[1.0, 1.0, 1.0], grad_checkpoint=False)

    torch.manual_seed(0)
    lim_b = build_limbic(_ouro_limbic_cfg(limbic_reset_every=0))
    m_j = OuroOrganosLM(backbone, lim_b, tap_pass=0, pass_res_rms=[1.0, 1.0, 1.0], grad_checkpoint=False)

    # Synthetic low-rank Jacobian (rank-4 dominant subspace inside d_model=32, theme_dim=16)
    rng = np.random.default_rng(7)
    u_syn = rng.standard_normal((24, 4))
    v_syn = rng.standard_normal((4, 32))
    j_mat = u_syn @ v_syn + 1e-3 * rng.standard_normal((24, 32))
    stats = m_j.init_theme_proj_from_jspace(j_mat)

    # Exact Frobenius norm == sqrt(d_model) and entry RMS == 1/sqrt(theme_dim)
    assert abs(stats["jspace_init_frobenius"] - math.sqrt(32.0)) < 1e-4
    assert abs(stats["jspace_init_entry_rms"] - 1.0 / math.sqrt(16.0)) < 1e-4
    assert stats["jspace_init_energy_captured"] > 0.999

    # Orthonormal columns up to exact scale sqrt(d_out / d_in)
    w = m_j.theme_proj.weight.detach().float()
    gram = w.T @ w
    expected_gram = (32.0 / 16.0) * torch.eye(16)
    assert torch.allclose(gram, expected_gram, atol=1e-4)

    # Limbic initial parameters remain bit-identical to isotropic baseline
    for (n1, p1), (n2, p2) in zip(m_iso.limbic.named_parameters(), m_j.limbic.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2)

    # gate=0 remains bit-exact C0 parity
    m_j.eval()
    idx = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        l_graft, _, _ = m_j.forward_segments(idx, seg_len=8, compute_aux=False)
        h_stock, _ = backbone.forward_passes(idx.reshape(2, 8))
        l_stock = backbone.lm_head(h_stock[-1]).reshape(1, 16, 64)
    assert l_graft is not None and torch.equal(l_graft, l_stock)


def test_hybrid_high_theta_bptt_remains_bounded():
    """High calibrated theta + active fast_lat must stay bounded in BPTT (no 1e10/inf blowup over long streams)."""
    torch.manual_seed(0)
    cfg = _ouro_limbic_cfg(
        ctx=512,
        limbic_nodes=32,
        limbic_nuclei=4,
        limbic_decay_param="log",
        limbic_decay_min=0.71,
        limbic_decay_max=0.999,
        limbic_threshold=8.0,
        limbic_reset_scale=0.5,
        limbic_fast_scale=0.25,
        limbic_fast_every=8,
        limbic_center=0.0,
    )
    limbic = build_limbic(cfg)
    assert isinstance(limbic, HybridAssociativeLimbic)
    with torch.no_grad():
        limbic.theta.fill_(8.0)
        # Positive w_lat block with max_real_eig ~ 0.05 (exceeds 1 - 0.999 = 0.001) to stress-test slow-lateral BPTT stability
        limbic.w_lat.fill_(0.05)
        limbic.w_lat.mul_(limbic.diag_mask)
    # Coherent repeating input drives sustained firing at theta=8.0 and saturates fast_lat
    base = torch.randn(1, 1, cfg.d_model) * 3.0
    x = base.expand(1, 512, cfg.d_model) + 0.1 * torch.randn(1, 512, cfg.d_model)
    y, aux = limbic(x)
    assert aux["fire_rate"] > 0.01, f"Expected active firing to exercise reset/fast_lat, got {aux['fire_rate']:.4f}"
    y.square().mean().backward()
    for name, p in limbic.named_parameters():
        if p.requires_grad and p.grad is not None:
            gn = float(p.grad.float().norm().item())
            assert torch.isfinite(p.grad).all() and gn < 1e3, f"Exploding grad on {name}: norm={gn:.3e}"
    # Verify w_lat, decay_log, and w_in all still receive non-zero learning signal
    assert limbic.w_lat.grad is not None and limbic.w_lat.grad.abs().sum().item() > 0.0
    assert limbic.decay_log is not None and limbic.decay_log.grad is not None and limbic.decay_log.grad.abs().sum().item() > 0.0
    assert limbic.w_in.weight.grad is not None and limbic.w_in.weight.grad.abs().sum().item() > 0.0






