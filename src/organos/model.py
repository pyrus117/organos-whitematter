"""Organos Cortex Transformer (standalone, ROCm + CUDA clean, Step 1 limbic-ready)."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from organos.config import ModelConfig


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free RMSNorm computed in fp32 for bf16 stability on both ROCm and CUDA."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def precompute_rope(ctx: int, head_dim: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(ctx, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (ctx, head_dim // 2)
    return angles.cos(), angles.sin()


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, T, D)."""
    t = x.shape[2]
    c = cos[:t].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    s = sin[:t].to(device=x.device, dtype=x.dtype)[None, None, :, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def make_local_causal_mask(ctx: int, window: int) -> torch.Tensor:
    """Boolean (ctx, ctx) mask where True = allowed: strictly causal within sliding window."""
    if window < 1:
        raise ValueError(f"local_attn_window must be >= 1, got {window}")
    rows = torch.arange(ctx).unsqueeze(1)
    cols = torch.arange(ctx).unsqueeze(0)
    return (cols <= rows) & ((rows - cols) < window)


class CausalSelfAttention(nn.Module):
    """Pre-RMSNorm causal self-attention with QK-norm, optional bounded per-head QK gain, and RoPE."""

    def __init__(self, d_model: int, n_head: int, qk_gain_max: float = 0.0):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError(f"d_model {d_model} not divisible by n_head {n_head}")
        head_dim = d_model // n_head
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim {head_dim} must be even")
        self.n_head = n_head
        self.head_dim = head_dim
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.qk_gain_max = float(qk_gain_max)
        if self.qk_gain_max > 0.0:
            if self.qk_gain_max <= 1.0:
                raise ValueError(f"qk_gain_max must be > 1.0 (or 0.0 to disable), got {self.qk_gain_max}")
            p0 = (1.0 - 0.5) / (self.qk_gain_max - 0.5)
            self._qk_logit_bias = math.log(p0 / (1.0 - p0))
            self.qk_gain_logit: nn.Parameter | None = nn.Parameter(torch.zeros(n_head))
        else:
            self._qk_logit_bias = 0.0
            self.qk_gain_logit = None

    def qk_gain(self) -> torch.Tensor | None:
        """Smoothly bounded per-head attention temperature in (0.5, qk_gain_max), exact 1.0 at init."""
        if self.qk_gain_logit is None:
            return None
        return 0.5 + (self.qk_gain_max - 0.5) * torch.sigmoid(self.qk_gain_logit.float() + self._qk_logit_bias)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(rms_norm(x)).view(b, t, 3, self.n_head, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = apply_rotary(rms_norm(q), cos, sin)
        k = apply_rotary(rms_norm(k), cos, sin)
        gain = self.qk_gain()
        if gain is not None:
            q = (q.float() * gain.view(1, self.n_head, 1, 1)).to(q.dtype)
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask[:t, :t], is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(b, t, d))


class FeedForward(nn.Module):
    def __init__(self, d_model: int, hidden: int, act: str = "leaky2"):
        super().__init__()
        if act not in ("leaky2", "gelu"):
            raise ValueError(f"unsupported activation {act!r}")
        self.act = act
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(rms_norm(x))
        if self.act == "leaky2":
            h = F.leaky_relu(h, negative_slope=0.5).square()
        else:
            h = F.gelu(h)
        return self.down(h)


class CortexBlock(nn.Module):
    """Standard Transformer block with an optional zero-overhead gated theme conditioning hook.

    When theme_dim == 0 (Step 0 flat baseline), this is a pure pre-norm Transformer block.
    When theme_dim > 0 (Step 1+ Organos), active limbic theme vectors condition each block
    through a zero-initialized residual gate so the Cortex starts clean and learns to read them.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        mlp_mult: int,
        act: str,
        theme_dim: int = 0,
        *,
        qk_gain_max: float = 0.0,
        local_attn_window: int = 0,
    ):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_head, qk_gain_max=qk_gain_max)
        self.mlp = FeedForward(d_model, d_model * mlp_mult, act)
        self.local_attn_window = int(local_attn_window)
        self.theme_proj = nn.Linear(theme_dim, d_model, bias=False) if theme_dim > 0 else None
        self.theme_gate = nn.Parameter(torch.zeros(1)) if theme_dim > 0 else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        theme_ctx: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if theme_ctx is not None and self.theme_proj is not None and self.theme_gate is not None:
            x = x + self.theme_gate * self.theme_proj(theme_ctx)
        use_mask = local_mask if (self.local_attn_window > 0 and local_mask is not None and x.shape[1] > self.local_attn_window) else None
        x = x + self.attn(x, cos, sin, attn_mask=use_mask)
        x = x + self.mlp(x)
        return x


def validate_loop_config(cfg: ModelConfig) -> None:
    if cfg.loop_passes < 1:
        raise ValueError(f"loop_passes must be >= 1, got {cfg.loop_passes}")
    if cfg.local_attn_window < 0:
        raise ValueError(f"local_attn_window must be >= 0, got {cfg.local_attn_window}")
    if cfg.full_attn_from < 0 or cfg.full_attn_from > cfg.n_layer:
        raise ValueError(f"full_attn_from ({cfg.full_attn_from}) must be in [0, {cfg.n_layer}]")
    if cfg.local_attn_window > 0:
        if cfg.full_attn_from == 0:
            raise ValueError("local_attn_window > 0 requires full_attn_from > 0 (otherwise every layer is global)")
        if cfg.local_attn_window >= cfg.ctx:
            raise ValueError(
                f"local_attn_window ({cfg.local_attn_window}) must be < ctx ({cfg.ctx}) (otherwise no-op)"
            )
    if cfg.loop_passes > 1:
        if cfg.loop_prelude < 0 or cfg.loop_coda < 0 or cfg.loop_prelude + cfg.loop_coda >= cfg.n_layer:
            raise ValueError(
                f"invalid split ({cfg.loop_prelude} prelude + {cfg.loop_coda} coda) for n_layer={cfg.n_layer}"
            )
        if cfg.loop_anchor not in ("gated", "residual"):
            raise ValueError(f"loop_anchor must be 'gated' or 'residual', got {cfg.loop_anchor!r}")
        if cfg.limbic_layer > cfg.loop_prelude:
            raise ValueError(
                f"limbic_layer ({cfg.limbic_layer}) must be <= loop_prelude ({cfg.loop_prelude}) when looping"
            )


def _block_attn_spec(cfg: ModelConfig, layer_idx: int) -> tuple[float, int]:
    """Return (qk_gain_max, local_attn_window) for Cortex block `layer_idx`."""
    use_local = cfg.local_attn_window > 0 and layer_idx < cfg.full_attn_from
    local_win = int(cfg.local_attn_window) if use_local else 0
    qk_max = 0.0 if (cfg.qk_gain_global_only and use_local) else float(cfg.qk_gain_max)
    return qk_max, local_win


def run_cortex_blocks(
    blocks: nn.ModuleList,
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    theme_ctx: torch.Tensor | None,
    start_layer: int,
    loop_passes: int,
    loop_prelude: int,
    loop_coda: int,
    loop_gain: nn.Parameter | None,
    loop_gate: nn.Linear | None,
    loop_gate_bias: nn.Parameter | None,
    local_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run Cortex blocks sequentially or as Split-Cortex (prelude -> looped core x K -> coda)."""
    if loop_passes == 1:
        for i in range(start_layer, len(blocks)):
            x = blocks[i](x, cos, sin, theme_ctx=theme_ctx, local_mask=local_mask)
        return x

    prelude_end = loop_prelude
    coda_start = len(blocks) - loop_coda
    for i in range(start_layer, prelude_end):
        x = blocks[i](x, cos, sin, theme_ctx=theme_ctx, local_mask=local_mask)
    x_prelude = x
    assert loop_gain is not None
    for r in range(loop_passes):
        if r == 0 or loop_gate is None:
            h = x
        else:
            assert loop_gate_bias is not None
            g_in = torch.cat((rms_norm(x_prelude), rms_norm(x)), dim=-1)
            g = torch.sigmoid(loop_gate(g_in) + loop_gate_bias)
            h = x_prelude + g * (x - x_prelude)
        y = h
        for i in range(prelude_end, coda_start):
            y = blocks[i](y, cos, sin, theme_ctx=theme_ctx, local_mask=local_mask)
        x = h + loop_gain[r] * (y - h)
    for i in range(coda_start, len(blocks)):
        x = blocks[i](x, cos, sin, theme_ctx=theme_ctx, local_mask=local_mask)
    return x


class OrganosLM(nn.Module):
    """Organos Language Model: optional Limbic associative layer feeding a GPU Transformer Cortex."""

    def __init__(self, cfg: ModelConfig, limbic: nn.Module | None = None):
        super().__init__()
        if not (0 <= cfg.limbic_layer < cfg.n_layer):
            raise ValueError(f"limbic_layer ({cfg.limbic_layer}) must be in [0, {cfg.n_layer})")
        validate_loop_config(cfg)
        self.cfg = cfg
        self.limbic_layer = int(cfg.limbic_layer)
        self.loop_passes = int(cfg.loop_passes)
        self.loop_prelude = int(cfg.loop_prelude)
        self.loop_coda = int(cfg.loop_coda)
        self.loop_anchor = str(cfg.loop_anchor)
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        self.limbic = limbic
        self.blocks = nn.ModuleList(
            CortexBlock(
                cfg.d_model,
                cfg.n_head,
                cfg.mlp_mult,
                cfg.act,
                cfg.theme_dim if i >= self.limbic_layer else 0,
                qk_gain_max=_block_attn_spec(cfg, i)[0],
                local_attn_window=_block_attn_spec(cfg, i)[1],
            )
            for i in range(cfg.n_layer)
        )
        # Split-Cortex Looped Core parameters (Step 6): per-pass channel gain + optional Inkling prelude-anchored gate
        if self.loop_passes > 1:
            self.loop_gain: nn.Parameter | None = nn.Parameter(torch.ones(self.loop_passes, cfg.d_model))
            if self.loop_anchor == "gated":
                self.loop_gate: nn.Linear | None = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
                self.loop_gate_bias: nn.Parameter | None = nn.Parameter(torch.ones(cfg.d_model))
            else:
                self.loop_gate = None
                self.loop_gate_bias = None
        else:
            self.loop_gain = None
            self.loop_gate = None
            self.loop_gate_bias = None
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight

        cos, sin = precompute_rope(cfg.ctx, cfg.d_model // cfg.n_head, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        if cfg.local_attn_window > 0 and cfg.full_attn_from > 0:
            self.register_buffer("local_attn_mask", make_local_causal_mask(cfg.ctx, cfg.local_attn_window), persistent=False)
        else:
            self.local_attn_mask: torch.Tensor | None = None

    def extract_limbic_input(self, idx: torch.Tensor) -> torch.Tensor:
        """Compute the exact representation fed into the limbic layer (Layer 0 or mid-Cortex)."""
        x = rms_norm(self.embed(idx))
        for i in range(self.limbic_layer):
            x = self.blocks[i](x, self.cos, self.sin, theme_ctx=None, local_mask=self.local_attn_mask)
        return x

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        theme_ctx: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        b, t = idx.shape
        if t > self.cfg.ctx:
            raise ValueError(f"sequence length {t} exceeds model ctx {self.cfg.ctx}")

        x = rms_norm(self.embed(idx))
        aux: dict[str, Any] = {}

        for i in range(self.limbic_layer):
            x = self.blocks[i](x, self.cos, self.sin, theme_ctx=None, local_mask=self.local_attn_mask)

        if self.limbic is not None and theme_ctx is None:
            limbic_in = x.detach() if self.cfg.limbic_detach_input else x
            theme_ctx, limbic_aux = self.limbic(limbic_in, idx, compute_aux=compute_aux)
            if limbic_aux:
                aux.update(limbic_aux)

        x = run_cortex_blocks(
            self.blocks,
            x,
            self.cos,
            self.sin,
            theme_ctx=theme_ctx,
            start_layer=self.limbic_layer,
            loop_passes=self.loop_passes,
            loop_prelude=self.loop_prelude,
            loop_coda=self.loop_coda,
            loop_gain=self.loop_gain,
            loop_gate=self.loop_gate,
            loop_gate_bias=self.loop_gate_bias,
            local_mask=self.local_attn_mask,
        )

        logits = self.head(rms_norm(x)).float()
        if self.cfg.softcap > 0.0:
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        return logits, loss, aux

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_embedding_params(self) -> int:
        emb_id = id(self.embed.weight)
        return sum(p.numel() for p in self.parameters() if id(p) != emb_id)


def init_weights(model: nn.Module, seed: int) -> None:
    """Deterministic per-parameter initialization (zero residual outputs & untied head).

    Limbic submodules initialize themselves according to their learning rule, so we only apply
    Cortex/H-Net initialization outside `limbic.*` while keeping seeding deterministic.
    """
    g = torch.Generator().manual_seed(seed)
    cfg = model.cfg  # type: ignore[attr-defined]
    deferred_theme_projs: list[nn.Parameter] = []
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.startswith("limbic."):
                continue
            if name.endswith(".theme_proj.weight"):
                deferred_theme_projs.append(p)
                continue
            if name in ("loop_gain", "loop_gate_bias"):
                p.fill_(1.0)
                continue
            if name == "loop_gate.weight":
                p.zero_()
                continue
            if name == "residual_proj.weight" or name.endswith(
                (".proj.weight", ".down.weight", ".conv_proj.weight", ".theme_gate")
            ):
                p.zero_()
            elif name == "head.weight" and not cfg.tie_embeddings:
                p.zero_()
            elif name == "embed.weight":
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 / math.sqrt(p.shape[1])))
            elif p.dim() >= 2:
                fan_in = p[0].numel() if p.dim() > 2 else p.shape[1]
                bound = 1.0 / math.sqrt(max(1, fan_in))
                p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=g))
            else:
                p.zero_()
        # Draw theme_proj last so Cortex block init is bit-identical to flat across all limbic_layer settings
        for p in deferred_theme_projs:
            bound = 1.0 / math.sqrt(max(1, p.shape[1]))
            p.copy_(torch.empty(p.shape).uniform_(-bound, bound, generator=g))


def build_model(cfg: ModelConfig, seed: int = 0, limbic: nn.Module | None = None) -> nn.Module:
    if limbic is None and cfg.arch != "flat":
        from organos.limbic import build_limbic

        torch.manual_seed(seed)
        limbic = build_limbic(cfg)
    if cfg.chunking == "hnet_1stage":
        from organos.hnet import HNetOrganosLM

        model: nn.Module = HNetOrganosLM(cfg, limbic=limbic)
    elif cfg.chunking == "none":
        model = OrganosLM(cfg, limbic=limbic)
    else:
        raise ValueError(f"unknown chunking mode {cfg.chunking!r}; expected 'none' or 'hnet_1stage'")
    init_weights(model, seed)
    return model
