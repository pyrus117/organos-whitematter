"""Pure-PyTorch ROCm-native 1-stage H-Net Dynamic Chunking (arXiv:2507.07955) for Organos.

Zero CUDA-only mamba_ssm dependency: supports both Step 3 attention byte blocks and Step 6B
local causal depthwise-conv + MLP byte blocks (preventing global byte-attention bypass),
exact H-Net cosine-similarity boundary routing + ratio loss + vectorized causal smoothing/dechunking,
and runs the Organos Limbic + Split-Cortex Looped Transformer at the learned chunk level.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from organos.config import ModelConfig
from organos.model import (
    CortexBlock,
    FeedForward,
    _block_attn_spec,
    make_local_causal_mask,
    precompute_rope,
    rms_norm,
    run_cortex_blocks,
    validate_loop_config,
)


class CausalByteBlock(nn.Module):
    """Strictly causal byte-level block: left-padded depthwise conv + either CortexBlock (legacy) or FeedForward."""

    def __init__(
        self,
        d_byte: int,
        n_head: int,
        kernel_size: int = 4,
        mlp_mult: int = 2,
        act: str = "leaky2",
        use_attn: bool = True,
    ):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.use_attn = bool(use_attn)
        self.dw_conv = nn.Conv1d(d_byte, d_byte, kernel_size=self.kernel_size, groups=d_byte, bias=False)
        self.conv_proj = nn.Linear(d_byte, d_byte, bias=False)
        if self.use_attn:
            self.block: CortexBlock | None = CortexBlock(d_byte, n_head, mlp_mult=mlp_mult, act=act, theme_dim=0)
            self.mlp: FeedForward | None = None
        else:
            self.block = None
            self.mlp = FeedForward(d_byte, d_byte * mlp_mult, act=act)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Left-pad by (kernel_size - 1) so conv at byte t sees strictly bytes <= t
        h = rms_norm(x).transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.dw_conv(h).transpose(1, 2)
        x = x + self.conv_proj(h)
        if self.use_attn:
            assert self.block is not None and cos is not None and sin is not None
            return self.block(x, cos, sin)
        assert self.mlp is not None
        return x + self.mlp(x)


class DynamicChunkRouter(nn.Module):
    """H-Net boundary router with optional homeostatic cosine threshold, per-sequence ratio loss, and causal chunk cap.

    Legacy mode (`homeo_lr == 0.0`):
        p_t = 0.5 * (1 - cos(W_q x_t, W_k x_{t-1})), b_t = (p_t >= 0.5).
    Homeostatic mode (`homeo_lr > 0.0`):
        s_t = -cos(W_q x_t, W_k x_{t-1}) in [-1, 1],
        p_t = sigmoid(beta * (s_t - tau_cos)), b_t = (s_t >= tau_cos),
        where `tau_cos` adapts once per optimizer step via `post_step_update()` from an EMA of hard `f_frac`.
    """

    def __init__(
        self,
        d_byte: int,
        target_ratio: float = 4.0,
        *,
        homeo_lr: float = 0.0,
        beta: float = 4.0,
        ema_decay: float = 0.10,
        ratio_per_seq: bool = False,
        max_chunks: int = 0,
    ):
        super().__init__()
        self.w_q = nn.Linear(d_byte, d_byte, bias=False)
        self.w_k = nn.Linear(d_byte, d_byte, bias=False)
        self.target_ratio = float(target_ratio)
        self.homeo_lr = float(homeo_lr)
        self.beta = float(beta)
        self.ema_decay = float(ema_decay)
        self.ratio_per_seq = bool(ratio_per_seq)
        self.max_chunks = int(max_chunks)
        if self.homeo_lr > 0.0:
            self.register_buffer("tau_cos", torch.zeros(()))
            self.register_buffer("ema_b_rate", torch.tensor(1.0 / max(self.target_ratio, 1.0)))
        else:
            self.tau_cos: torch.Tensor | None = None
            self.ema_b_rate: torch.Tensor | None = None
        self._pending_b_sum: float = 0.0
        self._pending_count: int = 0
        self._last_capped_share: float = 0.0

    @torch.no_grad()
    def reset_pending(self) -> None:
        self._pending_b_sum = 0.0
        self._pending_count = 0

    @torch.no_grad()
    def post_step_update(self) -> None:
        """Update homeostatic cosine threshold once per optimizer step from accumulated microbatch boundary rate."""
        if self.homeo_lr <= 0.0 or self.tau_cos is None or self.ema_b_rate is None:
            self.reset_pending()
            return
        if self._pending_count == 0:
            return
        batch_rate = self._pending_b_sum / float(self._pending_count)
        self.ema_b_rate.lerp_(self.ema_b_rate.new_tensor(batch_rate), self.ema_decay)
        target_rate = 1.0 / max(self.target_ratio, 1.0)
        err = self.ema_b_rate - target_rate
        delta = (self.homeo_lr * err).clamp(-0.05, 0.05)
        self.tau_cos.add_(delta).clamp_(-0.85, 0.85)
        self.reset_pending()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape
        h = rms_norm(x)
        q = F.normalize(self.w_q(h).float(), dim=-1)
        k = F.normalize(self.w_k(h).float(), dim=-1)

        # Position 0 always opens chunk 0 (p_0 = 1.0); positions >= 1 compare q_t with k_{t-1}
        cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1).clamp(-1.0, 1.0)
        if self.tau_cos is not None:
            score = -cos_sim  # in [-1, 1]; higher = more dissimilar
            p_rest = torch.sigmoid(self.beta * (score - self.tau_cos))
            boundary_raw_rest = score >= self.tau_cos
        else:
            p_rest = 0.5 * (1.0 - cos_sim)
            boundary_raw_rest = p_rest >= 0.5

        p = torch.cat([torch.ones(b, 1, device=x.device, dtype=torch.float32), p_rest], dim=1)
        boundary_raw = torch.cat([torch.ones(b, 1, device=x.device, dtype=torch.bool), boundary_raw_rest], dim=1)

        if self.training and torch.is_grad_enabled() and self.homeo_lr > 0.0 and t > 1:
            with torch.no_grad():
                self._pending_b_sum += float(boundary_raw_rest.float().sum().item())
                self._pending_count += int(boundary_raw_rest.numel())

        # Exact H-Net ratio loss (Sec 2.3): minimized at F = G = 1 / N; uses pre-cap boundary_raw so cap cannot hide excess
        n_ratio = self.target_ratio
        if t > 1 and n_ratio > 1.0:
            if self.ratio_per_seq:
                f_frac = boundary_raw[:, 1:].float().mean(dim=1)
                g_prob = p[:, 1:].mean(dim=1)
            else:
                f_frac = boundary_raw[:, 1:].float().mean()
                g_prob = p[:, 1:].mean()
            ratio_loss = (
                (n_ratio / (n_ratio - 1.0))
                * ((n_ratio - 1.0) * f_frac * g_prob + (1.0 - f_frac) * (1.0 - g_prob))
            ).mean()
        else:
            ratio_loss = torch.zeros((), device=x.device, dtype=torch.float32)

        # Strictly causal GeneZip-style per-sequence safety cap (never looks at future bytes)
        boundary = boundary_raw
        if self.max_chunks > 0 and t > self.max_chunks:
            c_prefix = boundary_raw.long().cumsum(dim=1)
            boundary = boundary_raw & (c_prefix <= self.max_chunks)
            with torch.no_grad():
                self._last_capped_share = float((c_prefix[:, -1] > self.max_chunks).float().mean().item())
        else:
            self._last_capped_share = 0.0

        return p, boundary, ratio_loss


def pack_chunks(
    x: torch.Tensor,
    p: torch.Tensor,
    boundary: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather boundary byte states into right-padded chunk tensors (B, L_max, D) + bool valid mask."""
    b, t, d = x.shape
    lengths = boundary.long().sum(dim=1)  # (B,), always >= 1
    l_max = int(lengths.max().item())
    chunk_ids = boundary.long().cumsum(dim=1) - 1  # (B, T) in 0..L_i-1
    chunk_mask = torch.arange(l_max, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, L_max) bool

    chunks = x.new_zeros(b, l_max, d)
    chunk_p = p.new_zeros(b, l_max)
    b_idx, t_idx = boundary.nonzero(as_tuple=True)
    c_idx = chunk_ids[b_idx, t_idx]
    chunks[b_idx, c_idx] = x[b_idx, t_idx]
    chunk_p[b_idx, c_idx] = p[b_idx, t_idx]
    return chunks, chunk_p, chunk_ids, chunk_mask


def smooth_and_dechunk(
    z_chunks: torch.Tensor,
    chunk_p: torch.Tensor,
    chunk_ids: torch.Tensor,
    p_bytes: torch.Tensor,
    boundary: torch.Tensor,
) -> torch.Tensor:
    """H-Net causal exponential chunk smoothing (vectorized fp32 bmm) + straight-through byte upsampling."""
    _, l_max, d = z_chunks.shape
    with torch.amp.autocast(device_type=z_chunks.device.type, enabled=False):
        # Closed-form causal smoothing: z_bar_j = P_j * z_j + (1 - P_j) * z_bar_{j-1}
        # Let C_0 = 0, C_j = sum_{m=1..j} log(max(1 - P_m, 1e-6)).
        # Then for i <= j: W[j, i] = P_i * exp(C_j - C_i) (with P_0 = 1.0).
        z_f = z_chunks.float()
        p_f = chunk_p.float()
        if l_max == 1:
            z_bar = z_f
        else:
            log_decay = torch.zeros_like(p_f)
            log_decay[:, 1:] = torch.log((1.0 - p_f[:, 1:]).clamp(min=1e-6))
            c = torch.cumsum(log_decay, dim=1)  # (B, L_max)
            diff = c.unsqueeze(2) - c.unsqueeze(1)  # (B, L_max, L_max), <= 0 on lower triangle
            tril = torch.ones((l_max, l_max), device=z_chunks.device, dtype=torch.bool).tril()
            # Mask upper triangle BEFORE exp() so positive diffs never overflow to +inf -> 0*inf NaN in backward
            diff_masked = torch.where(tril.unsqueeze(0), diff, diff.new_full((), -1e9))
            w = torch.exp(diff_masked) * p_f.unsqueeze(1)
            w = w * tril.unsqueeze(0).to(w.dtype)
            z_bar = torch.bmm(w, z_f)

        # Strictly causal gather: byte t reads chunk_ids[b, t] (boundary at or before t)
        gather_idx = chunk_ids.unsqueeze(-1).expand(-1, -1, d)
        z_up = torch.gather(z_bar, dim=1, index=gather_idx)

        # Straight-through confidence scaling passes gradient into p_t at every byte position
        conf = torch.where(boundary, p_bytes.float(), 1.0 - p_bytes.float()).unsqueeze(-1)
        ste_scale = 1.0 + (conf - conf.detach())
        out = z_up * ste_scale
    return out.to(z_chunks.dtype)


class HNetOrganosLM(nn.Module):
    """1-Stage H-Net Dynamic Chunking wrapping Organos Limbic + (Looped) Cortex at the chunk level."""

    def __init__(self, cfg: ModelConfig, limbic: nn.Module | None = None):
        super().__init__()
        if cfg.limbic_layer != 0:
            raise ValueError(f"HNetOrganosLM currently requires limbic_layer == 0, got {cfg.limbic_layer}")
        validate_loop_config(cfg)
        self.cfg = cfg
        self.d_byte = cfg.hnet_d_byte
        self.ratio_loss_weight = cfg.hnet_ratio_weight
        self.loop_passes = int(cfg.loop_passes)
        self.loop_prelude = int(cfg.loop_prelude)
        self.loop_coda = int(cfg.loop_coda)
        self.loop_anchor = str(cfg.loop_anchor)

        # Byte-level embedding & causal encoder (E)
        self.embed = nn.Embedding(cfg.vocab, self.d_byte)
        self.enc_blocks = nn.ModuleList(
            CausalByteBlock(
                self.d_byte,
                cfg.hnet_byte_heads,
                kernel_size=cfg.hnet_byte_kernel,
                mlp_mult=cfg.hnet_byte_mlp_mult,
                act=cfg.act,
                use_attn=cfg.hnet_byte_attn,
            )
            for _ in range(cfg.hnet_enc_layers)
        )
        self.router = DynamicChunkRouter(
            self.d_byte,
            target_ratio=cfg.hnet_target_ratio,
            homeo_lr=cfg.hnet_router_homeo_lr,
            beta=cfg.hnet_router_beta,
            ema_decay=cfg.hnet_router_ema_decay,
            ratio_per_seq=cfg.hnet_ratio_per_seq,
            max_chunks=cfg.hnet_max_chunks,
        )

        # Bridge encoder -> main chunk dimension
        self.enc_to_main = nn.Linear(self.d_byte, cfg.d_model, bias=False) if self.d_byte != cfg.d_model else nn.Identity()

        # Main chunk-level Organos Limbic + (Split-Cortex Looped) Transformer
        self.limbic = limbic
        self.blocks = nn.ModuleList(
            CortexBlock(
                cfg.d_model,
                cfg.n_head,
                cfg.mlp_mult,
                cfg.act,
                cfg.theme_dim,
                qk_gain_max=_block_attn_spec(cfg, i)[0],
                local_attn_window=_block_attn_spec(cfg, i)[1],
            )
            for i in range(cfg.n_layer)
        )
        # Keep loop_gain / loop_gate / loop_gate_bias top-level so init_weights & optim._NO_DECAY_PREFIXES match exactly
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

        # Bridge main -> byte decoder (D) + optional zero-init residual skip projection + efferent byte head
        self.main_to_dec = nn.Linear(cfg.d_model, self.d_byte, bias=False) if cfg.d_model != self.d_byte else nn.Identity()
        self.residual_proj: nn.Linear | None = (
            nn.Linear(self.d_byte, self.d_byte, bias=False) if cfg.hnet_residual_proj else None
        )
        self.dec_blocks = nn.ModuleList(
            CausalByteBlock(
                self.d_byte,
                cfg.hnet_byte_heads,
                kernel_size=cfg.hnet_byte_kernel,
                mlp_mult=cfg.hnet_byte_mlp_mult,
                act=cfg.act,
                use_attn=cfg.hnet_byte_attn,
            )
            for _ in range(cfg.hnet_dec_layers)
        )
        self.head = nn.Linear(self.d_byte, cfg.vocab, bias=False)

        if cfg.hnet_byte_attn:
            b_cos, b_sin = precompute_rope(cfg.ctx, self.d_byte // cfg.hnet_byte_heads, cfg.rope_base)
            self.register_buffer("byte_cos", b_cos, persistent=False)
            self.register_buffer("byte_sin", b_sin, persistent=False)
        else:
            self.byte_cos = None
            self.byte_sin = None
        m_cos, m_sin = precompute_rope(cfg.ctx, cfg.d_model // cfg.n_head, cfg.rope_base)
        self.register_buffer("cos", m_cos, persistent=False)
        self.register_buffer("sin", m_sin, persistent=False)
        if cfg.local_attn_window > 0 and cfg.full_attn_from > 0:
            self.register_buffer("local_attn_mask", make_local_causal_mask(cfg.ctx, cfg.local_attn_window), persistent=False)
        else:
            self.local_attn_mask: torch.Tensor | None = None

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        theme_ctx: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        _, t = idx.shape
        if t > self.cfg.ctx:
            raise ValueError(f"byte length {t} exceeds model ctx {self.cfg.ctx}")

        # 1. Byte-level causal encoder
        x_enc = rms_norm(self.embed(idx))
        for blk in self.enc_blocks:
            x_enc = blk(x_enc, self.byte_cos, self.byte_sin)

        # 2. Dynamic chunk boundary routing
        p_bytes, boundary, ratio_loss = self.router(x_enc)
        chunks, chunk_p, chunk_ids, chunk_mask = pack_chunks(x_enc, p_bytes, boundary)
        # Keep chunk Cortex residual stream in fp32 (matching OrganosLM), with exact zeros on trailing pads
        h_main = rms_norm(self.enc_to_main(chunks)).float() * chunk_mask.unsqueeze(-1).float()

        # 3. Chunk-level Organos Limbic + (Looped) Cortex Transformer
        aux: dict[str, Any] = {}
        if self.limbic is not None and theme_ctx is None:
            limbic_in = h_main.detach() if self.cfg.limbic_detach_input else h_main
            theme_ctx, limbic_aux = self.limbic(limbic_in, None, valid_mask=chunk_mask, compute_aux=compute_aux)
            if limbic_aux:
                aux.update(limbic_aux)
        elif theme_ctx is not None and theme_ctx.shape[1] != h_main.shape[1]:
            # Support zero-theme ablation passed at byte length by slicing to chunk length
            theme_ctx = theme_ctx[:, : h_main.shape[1]]

        z_main = run_cortex_blocks(
            self.blocks,
            h_main,
            self.cos,
            self.sin,
            theme_ctx=theme_ctx,
            start_layer=0,
            loop_passes=self.loop_passes,
            loop_prelude=self.loop_prelude,
            loop_coda=self.loop_coda,
            loop_gain=self.loop_gain,
            loop_gate=self.loop_gate,
            loop_gate_bias=self.loop_gate_bias,
            local_mask=self.local_attn_mask,
        )
        z_main = rms_norm(z_main)

        # 4. Causal smoothing, byte upsampling, and causal byte decoder
        z_up = smooth_and_dechunk(z_main, chunk_p, chunk_ids, p_bytes, boundary)
        if self.residual_proj is not None:
            x_dec = self.main_to_dec(z_up) + self.residual_proj(x_enc)
        else:
            x_dec = x_enc + self.main_to_dec(z_up)
        for blk in self.dec_blocks:
            x_dec = blk(x_dec, self.byte_cos, self.byte_sin)

        logits = self.head(rms_norm(x_dec)).float()
        if self.cfg.softcap > 0.0:
            logits = self.cfg.softcap * torch.tanh(logits / self.cfg.softcap)

        if compute_aux:
            with torch.no_grad():
                b_rate = float(boundary[:, 1:].float().mean().item()) if t > 1 else 1.0
                aux["boundary_rate"] = b_rate
                aux["compression_ratio"] = float(1.0 / max(b_rate, 1e-4))
                aux["router_g_prob"] = float(p_bytes[:, 1:].mean().item()) if t > 1 else 1.0
                aux["router_capped_share"] = float(self.router._last_capped_share)
                if self.router.tau_cos is not None:
                    aux["router_tau_cos"] = float(self.router.tau_cos.item())
                aux["ratio_loss"] = float(ratio_loss.item())
                aux["l_max"] = float(h_main.shape[1])
                aux["pad_share"] = float((~chunk_mask).float().mean().item())

        loss = None
        if targets is not None:
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            if compute_aux:
                aux["ce_loss"] = float(ce.item())
            # Add auxiliary ratio loss only during training; eval always reports pure next-byte CE
            loss = ce + self.ratio_loss_weight * ratio_loss if self.training else ce
        return logits, loss, aux

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def non_embedding_params(self) -> int:
        emb_id = id(self.embed.weight)
        return sum(p.numel() for p in self.parameters() if id(p) != emb_id)
