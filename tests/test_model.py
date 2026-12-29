"""Unit tests for Organos Cortex Transformer and theme-conditioning hooks."""
import torch

from organos.config import ModelConfig, TrainConfig
from organos.model import build_model
from organos.optim import build_optimizers


def test_flat_param_count_and_shapes():
    cfg = ModelConfig(vocab=8192, ctx=512, d_model=384, n_layer=6, n_head=6, mlp_mult=4)
    model = build_model(cfg, seed=0)
    # 6 blocks * (4*d^2 + 8*d^2) = 6 * 12 * 384^2 = 10,616,832 + head (384 * 8192 = 3,145,728) = 13,762,560
    assert model.non_embedding_params() == 13_762_560
    assert model.total_params() == 13_762_560 + 384 * 8192

    x = torch.randint(0, cfg.vocab, (2, 16))
    y = torch.randint(0, cfg.vocab, (2, 16))
    logits, loss, aux = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab)
    assert loss is not None and torch.isfinite(loss)
    assert aux == {}


def test_strict_causality():
    """Perturbing future token t+1 must not alter logits at any position <= t."""
    cfg = ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=2, n_head=4, mlp_mult=2)
    model = build_model(cfg, seed=42)
    # Make head non-zero so logits actually reflect internal activations
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            blk.attn.proj.weight.normal_(0.0, 0.1)
            blk.mlp.down.weight.normal_(0.0, 0.1)
    model.eval()

    x1 = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    x2 = x1.clone()
    x2[0, 5] = 42  # mutate token 5
    with torch.no_grad():
        l1, _, _ = model(x1)
        l2, _, _ = model(x2)
    assert torch.allclose(l1[:, :5], l2[:, :5], atol=1e-6), "Future token leaked into past logits!"
    assert not torch.allclose(l1[:, 5:], l2[:, 5:], atol=1e-5)


def test_theme_context_hook_zero_init_and_grad():
    """Theme conditioning hook starts neutral (gate=0) and receives gradients cleanly."""
    cfg = ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=2, n_head=4, mlp_mult=2, theme_dim=24)
    model = build_model(cfg, seed=7)
    x = torch.randint(0, cfg.vocab, (2, 8))
    y = torch.randint(0, cfg.vocab, (2, 8))
    theme = torch.randn(2, 8, 24, requires_grad=True)

    # With zero-init gates, theme_ctx should produce identical initial logits to theme_ctx=None
    with torch.no_grad():
        l_no, _, _ = model(x)
        l_th, _, _ = model(x, theme_ctx=theme)
    assert torch.allclose(l_no, l_th, atol=1e-6)

    # Enable gate slightly and verify gradient flows into theme_ctx
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.1)
        for blk in model.blocks:
            assert blk.theme_gate is not None
            blk.theme_gate.fill_(0.5)
    _, loss, _ = model(x, targets=y, theme_ctx=theme)
    assert loss is not None
    loss.backward()
    assert theme.grad is not None and theme.grad.abs().sum().item() > 0.0


def test_adamw_and_muon_optimizer_steps():
    cfg = ModelConfig(vocab=64, ctx=16, d_model=32, n_layer=2, n_head=4, mlp_mult=2)
    x = torch.randint(0, cfg.vocab, (2, 8))
    y = torch.randint(0, cfg.vocab, (2, 8))

    for opt_name, lr in (("adamw", 1e-3), ("muon", 8e-3)):
        model = build_model(cfg, seed=0)
        opts = build_optimizers(model, TrainConfig(optimizer=opt_name, lr=lr))
        _, loss0, _ = model(x, targets=y)
        assert loss0 is not None
        loss0.backward()
        for opt in opts:
            opt.step()
            opt.zero_grad(set_to_none=True)
        _, loss1, _ = model(x, targets=y)
        assert loss1 is not None and torch.isfinite(loss1)
        assert loss1.item() < loss0.item()
