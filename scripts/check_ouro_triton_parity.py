#!/usr/bin/env python3
"""Verify 2D Multi-Nucleus Triton parity (fwd + bwd, carry & segment-reset) and M=64 vs M=128 speed."""
from __future__ import annotations

import time
import torch

import organos.limbic as limbic_mod
from organos.config import ModelConfig
from organos.limbic import HybridAssociativeLimbic, build_limbic
from organos.limbic_triton import triton_limbic_available


def _make_cfg(n_nuclei: int, m_per: int, reset_every: int) -> ModelConfig:
    return ModelConfig(
        arch="hybrid",
        vocab=49152,
        ctx=2048,
        d_model=256,  # fast parity check width; recurrence depends only on G, M, T
        n_layer=2,
        n_head=4,
        theme_dim=64,
        limbic_nodes=n_nuclei * m_per,
        limbic_nuclei=n_nuclei,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=0.71,
        limbic_decay_max=0.999,
        limbic_threshold=0.4,
        limbic_target_rate=0.04,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.5,
        limbic_homeo_lr=0.20,
        limbic_hebb_lr=0.05,
        limbic_fast_decay=0.998,
        limbic_fast_scale=0.25,
        limbic_fast_every=8,
        limbic_reset_every=reset_every,
        limbic_center=0.99,
    )


def check_parity(dev: torch.device, n_nuclei: int, m_per: int, seq_len: int, reset_every: int, bsz: int = 1) -> None:
    cfg = _make_cfg(n_nuclei, m_per, reset_every)
    torch.manual_seed(77)
    x = torch.randn(bsz, seq_len, cfg.d_model, device=dev, dtype=torch.float32)

    orig = limbic_mod.triton_limbic_available
    try:
        limbic_mod.triton_limbic_available = orig
        torch.manual_seed(0)
        m_tri = build_limbic(cfg).to(dev)
        assert isinstance(m_tri, HybridAssociativeLimbic)
        t0 = time.perf_counter()
        y_t, _ = m_tri(x, compute_aux=False)
        loss_t = y_t.square().mean()
        loss_t.backward()
        torch.cuda.synchronize(dev)
        dt_tri = (time.perf_counter() - t0) * 1000.0

        limbic_mod.triton_limbic_available = lambda d, n: False
        torch.manual_seed(0)
        m_ref = build_limbic(cfg).to(dev)
        assert isinstance(m_ref, HybridAssociativeLimbic)
        t0 = time.perf_counter()
        y_r, _ = m_ref(x, compute_aux=False)
        loss_r = y_r.square().mean()
        loss_r.backward()
        torch.cuda.synchronize(dev)
        dt_ref = (time.perf_counter() - t0) * 1000.0
    finally:
        limbic_mod.triton_limbic_available = orig

    loss_diff = abs(loss_t.item() - loss_r.item())
    y_diff = (y_t.detach() - y_r.detach()).abs().max().item()
    max_rel = 0.0
    worst = ""
    for (name, pt), (_, pr) in zip(m_tri.named_parameters(), m_ref.named_parameters()):
        if pt.grad is None and pr.grad is None:
            continue
        assert pt.grad is not None and pr.grad is not None, f"grad None mismatch on {name}"
        diff = (pt.grad - pr.grad).abs().max().item()
        denom = pr.grad.abs().max().item() + 1e-8
        rel = diff / denom
        if rel > max_rel:
            max_rel = rel
            worst = name

    rel_loss_diff = loss_diff / max(1.0, abs(loss_r.item()))
    print(
        f"[OURO-PARITY] G={n_nuclei:2d}x{m_per:3d} T={seq_len} reset={reset_every:3d}: "
        f"loss_diff={loss_diff:.2e} (rel={rel_loss_diff:.2e}) y_max={y_diff:.2e} max_rel_grad={max_rel:.2e} ({worst}) "
        f"| tri={dt_tri:.1f}ms ref={dt_ref:.1f}ms"
    )
    assert rel_loss_diff <= 1e-6, f"Loss parity failed: abs={loss_diff:.2e} rel={rel_loss_diff:.2e}"
    assert max_rel <= 1e-4, f"Grad parity failed on {worst}: {max_rel:.2e}"


def bench_kernel(dev: torch.device, n_nuclei: int, m_per: int, seq_len: int = 2048, bsz: int = 1, iters: int = 10) -> None:
    cfg = _make_cfg(n_nuclei, m_per, reset_every=0)
    torch.manual_seed(0)
    m = build_limbic(cfg).to(dev)
    x = torch.randn(bsz, seq_len, cfg.d_model, device=dev, dtype=torch.float32)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    # Warmup compile
    for _ in range(3):
        m.zero_grad(set_to_none=True)
        y, _ = m(x, compute_aux=False)
        y.square().mean().backward()
    torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(iters):
        m.zero_grad(set_to_none=True)
        y, _ = m(x, compute_aux=False)
        y.square().mean().backward()
    torch.cuda.synchronize(dev)
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    vram = torch.cuda.max_memory_allocated(dev) / (1024**2)
    print(f"[KERNEL-BENCH] G={n_nuclei:2d}x{m_per:3d} B={bsz} T={seq_len} fe=8: {ms:6.2f} ms/fwd+bwd | peak VRAM={vram:6.1f} MiB")


def main() -> None:
    assert torch.cuda.is_available(), "GPU required"
    dev = torch.device("cuda")
    print(f"[OURO-PARITY] Device: {torch.cuda.get_device_name(0)}")
    assert triton_limbic_available(dev, 64) and triton_limbic_available(dev, 128)

    # Full 2048-token parity for both Arm L (carry) and Arm C2 (reset_every=512), at B=1 and batched B=4 (Opus F3)
    check_parity(dev, n_nuclei=16, m_per=64, seq_len=2048, reset_every=0, bsz=1)
    check_parity(dev, n_nuclei=16, m_per=64, seq_len=2048, reset_every=512, bsz=1)
    check_parity(dev, n_nuclei=16, m_per=64, seq_len=2048, reset_every=0, bsz=4)
    check_parity(dev, n_nuclei=16, m_per=64, seq_len=2048, reset_every=512, bsz=4)

    # Opus M=64 vs M=128 spill microbenchmark
    bench_kernel(dev, n_nuclei=16, m_per=64, seq_len=2048, bsz=1)
    bench_kernel(dev, n_nuclei=8, m_per=128, seq_len=2048, bsz=1)
    print("[OURO-PARITY] ALL PASSED")


if __name__ == "__main__":
    main()
