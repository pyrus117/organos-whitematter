#!/usr/bin/env python3
"""Verify GPU Triton limbic kernels match pure-PyTorch reference (fwd + bwd) on real configs."""
from __future__ import annotations

import time
import torch

import organos.limbic as limbic_mod
from organos.config import load_config
from organos.limbic_triton import triton_limbic_available
from organos.model import build_model


def check_config(cfg_path: str, dev: torch.device, batch: int = 4, seq_len: int = 512) -> None:
    cfg = load_config(cfg_path)
    torch.manual_seed(123)
    x = torch.randint(0, cfg.model.vocab, (batch, seq_len), device=dev)
    y = torch.randint(0, cfg.model.vocab, (batch, seq_len), device=dev)

    def make_model():
        m = build_model(cfg.model, seed=0).to(dev)
        with torch.no_grad():
            m.head.weight.normal_(0.0, 0.02)
            for blk in m.blocks:
                blk.attn.proj.weight.normal_(0.0, 0.02)
                blk.mlp.down.weight.normal_(0.0, 0.02)
                if blk.theme_gate is not None:
                    blk.theme_gate.fill_(0.05)
        return m

    orig = limbic_mod.triton_limbic_available
    try:
        limbic_mod.triton_limbic_available = orig
        m_tri = make_model()
        t0 = time.perf_counter()
        _, loss_t, _ = m_tri(x, targets=y)
        loss_t.backward()
        torch.cuda.synchronize(dev)
        dt_tri = (time.perf_counter() - t0) * 1000.0

        limbic_mod.triton_limbic_available = lambda d, n: False
        m_ref = make_model()
        t0 = time.perf_counter()
        _, loss_r, _ = m_ref(x, targets=y)
        loss_r.backward()
        torch.cuda.synchronize(dev)
        dt_ref = (time.perf_counter() - t0) * 1000.0
    finally:
        limbic_mod.triton_limbic_available = orig

    loss_diff = abs(loss_t.item() - loss_r.item())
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

    print(
        f"[PARITY] {cfg.name}: loss_diff={loss_diff:.2e} max_rel_grad_err={max_rel:.2e} ({worst}) "
        f"| tri={dt_tri:.0f}ms ref={dt_ref:.0f}ms"
    )
    assert loss_diff < 1e-5, f"Loss parity failed on {cfg.name}: {loss_diff:.2e}"
    assert max_rel < 1e-4, f"Grad parity failed on {cfg.name} ({worst}): {max_rel:.2e}"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA/ROCm GPU required"
    dev = torch.device("cuda")
    assert triton_limbic_available(dev, 64), "Triton limbic kernels unavailable on GPU"
    print(f"[PARITY] Device: {torch.cuda.get_device_name(0)}")
    for cfg_path in (
        "configs/step5_modeb_hybrid_muon_l0_200m.json",
        "configs/step5_modeb_hybrid_muon_l2_200m.json",
        "configs/step5_modeb_hebbian_muon_l2_200m.json",
    ):
        check_config(cfg_path, dev)
    print("[PARITY] ALL PASSED")


if __name__ == "__main__":
    main()
