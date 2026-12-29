"""Pure-PyTorch LiquidAI LFM3 backbone + Organos Oracle Port (zero transformers dependency).

Supports both `LiquidAI/LFM3-1.7B-Base` (`model.*` keys) and `LiquidAI/LFM3-Omni-2B`
(`model.language_model.*` keys inside `model.safetensors`, skipping vision/audio/depth tensors
during text-only P0/P2 evaluation to save VRAM and host RAM).

Matches Liquid AI's official `modeling_lfm3.py` exactly:
  - Tri-hybrid 24-layer stack: 13 gated width-7 short convolutions (`conv`), 5 sliding-window
    attention layers (`sliding_attention`, W=256), and 6 global attention layers (`full_attention`).
  - Zero-tail partial RoPE computed in float32 (`partial_rotary_factor=0.5`, `theta=1e6` on
    `full_attention`; `partial_rotary_factor=1.0`, `theta=1e4` on `sliding_attention`).
  - QK RMSNorm + per-head sigmoid output gate (`gate_proj`) before `o_proj`.
  - Sandwich RMSNorm (`operator_norm`, `post_operator_norm`, `ffn_norm`, `post_ffn_norm`),
    SwiGLU MLP (`w1`, `w3`, `w2`), final `embedding_norm`, and tied `lm_head`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class Lfm3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        xf = hidden_states.to(torch.float32)
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (xf * inv_rms).to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_lfm3_rope(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    partial_rotary_factor: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LFM3 zero-tail partial RoPE: rotate prefix `partial_rotary_factor * head_dim`, zero tail."""
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, 2 * rope_angles, 2, device=device, dtype=torch.float32) / head_dim)
    )
    if rope_angles < head_dim // 2:
        inv_freq = torch.cat(
            (inv_freq, torch.zeros(head_dim // 2 - rope_angles, device=device, dtype=torch.float32))
        )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    # Match HF Lfm3RotaryEmbedding: cast cos/sin to x.dtype, then apply in float32.
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


def apply_lfm3_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE in float32 (matching official `modeling_lfm3.py`)."""
    c = cos[None, None, : q.shape[2], :].float()
    s = sin[None, None, : q.shape[2], :].float()
    qf = q.float()
    kf = k.float()
    q_out = (qf * c + _rotate_half(qf) * s).to(q.dtype)
    k_out = (kf * c + _rotate_half(kf) * s).to(k.dtype)
    return q_out, k_out


def build_sliding_window_mask(seq_len: int, sliding_window: int, device: torch.device) -> torch.Tensor:
    """Boolean causal sliding-window mask: True where `0 <= q - kv < sliding_window` (HF semantics)."""
    q = torch.arange(seq_len, device=device)[:, None]
    kv = torch.arange(seq_len, device=device)[None, :]
    return (kv <= q) & (kv > q - sliding_window)


class Lfm3ShortConv(nn.Module):
    """LFM3 gated depthwise short convolution (`in_proj -> B*x -> causal Conv1d(k=7) -> C*h -> out_proj`)."""

    def __init__(self, hidden_size: int, kernel_size: int = 7, bias: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.conv_kernel_size = int(kernel_size)
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)
        self.conv = nn.Conv1d(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=self.conv_kernel_size,
            groups=hidden_size,
            bias=bias,
            padding=self.conv_kernel_size - 1,
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        bcx = self.in_proj(hidden_states).transpose(-1, -2)  # (B, 3*D, T)
        b_gate, c_gate, x = bcx.chunk(3, dim=-2)
        h = b_gate * x
        h = self.conv(h.to(self.conv.weight.dtype))[..., :seq_len].to(hidden_states.dtype)
        y = (c_gate * h).transpose(-1, -2).contiguous()
        return self.out_proj(y)


class Lfm3Attention(nn.Module):
    """LFM3 GQA with QK RMSNorm, zero-tail float32 RoPE, optional sliding window, and per-head sigmoid gate."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        norm_eps: float,
        sliding_window: int | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_head = num_attention_heads
        self.n_kv_head = num_key_value_heads
        self.head_dim = head_dim
        self.n_rep = num_attention_heads // num_key_value_heads
        self.sliding_window = sliding_window

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)
        self.q_norm = Lfm3RMSNorm(head_dim, eps=norm_eps)
        self.k_norm = Lfm3RMSNorm(head_dim, eps=norm_eps)
        self.gate_proj = nn.Linear(hidden_size, num_attention_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        b, t, _ = hidden_states.shape
        q = self.q_norm(self.q_proj(hidden_states).view(b, t, self.n_head, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(b, t, self.n_kv_head, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        q, k = apply_lfm3_rope(q, k, cos, sin)

        if self.n_rep > 1:
            k = k[:, :, None, :, :].expand(b, self.n_kv_head, self.n_rep, t, self.head_dim).reshape(
                b, self.n_head, t, self.head_dim
            )
            v = v[:, :, None, :, :].expand(b, self.n_kv_head, self.n_rep, t, self.head_dim).reshape(
                b, self.n_head, t, self.head_dim
            )

        if attn_mask is not None:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        attn_out = attn_out.transpose(1, 2).contiguous()  # (B, T, n_head, head_dim)
        gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)  # (B, T, n_head, 1)
        attn_out = (attn_out * gate).reshape(b, t, self.n_head * self.head_dim).contiguous()
        return self.o_proj(attn_out)


class Lfm3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Lfm3DecoderLayer(nn.Module):
    """Exact LFM3 decoder block: sandwich RMSNorm around (ShortConv | Sliding/Full Attn) + SwiGLU MLP."""

    def __init__(self, text_cfg: dict[str, Any], layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = str(text_cfg["layer_types"][layer_idx])
        self.is_attention_layer = self.layer_type in ("full_attention", "sliding_attention")
        self.use_sandwich_norm = bool(text_cfg.get("use_sandwich_norm", True))

        hidden_size = int(text_cfg["hidden_size"])
        intermediate_size = int(text_cfg["intermediate_size"])
        norm_eps = float(text_cfg.get("norm_eps", 1e-5))

        if self.is_attention_layer:
            n_head = int(text_cfg["num_attention_heads"])
            n_kv_head = int(text_cfg.get("num_key_value_heads", n_head))
            head_dim = int(text_cfg.get("head_dim", hidden_size // n_head))
            sw = int(text_cfg["sliding_window"]) if self.layer_type == "sliding_attention" else None
            self.self_attn = Lfm3Attention(hidden_size, n_head, n_kv_head, head_dim, norm_eps, sliding_window=sw)
        else:
            self.conv = Lfm3ShortConv(
                hidden_size,
                kernel_size=int(text_cfg.get("conv_L_cache", 7)),
                bias=bool(text_cfg.get("conv_bias", False)),
            )

        self.feed_forward = Lfm3MLP(hidden_size, intermediate_size)
        self.operator_norm = Lfm3RMSNorm(hidden_size, eps=norm_eps)
        self.ffn_norm = Lfm3RMSNorm(hidden_size, eps=norm_eps)
        if self.use_sandwich_norm:
            self.post_operator_norm = Lfm3RMSNorm(hidden_size, eps=norm_eps)
            self.post_ffn_norm = Lfm3RMSNorm(hidden_size, eps=norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = True,
    ) -> torch.Tensor:
        residual = hidden_states
        if self.is_attention_layer:
            assert cos is not None and sin is not None
            h = self.self_attn(self.operator_norm(hidden_states), cos, sin, attn_mask=attn_mask, is_causal=is_causal)
        else:
            h = self.conv(self.operator_norm(hidden_states))
        if self.use_sandwich_norm:
            h = self.post_operator_norm(h)
        hidden_states = residual + h

        ffn_out = self.feed_forward(self.ffn_norm(hidden_states))
        if self.use_sandwich_norm:
            ffn_out = self.post_ffn_norm(ffn_out)
        return hidden_states + ffn_out


def extract_lfm3_text_config(raw_cfg: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Return `(text_cfg, weight_prefix)` for either `lfm3` base/text or `lfm3_omni` checkpoints."""
    model_type = str(raw_cfg.get("model_type", "lfm3"))
    if model_type == "lfm3_omni" or "text_config" in raw_cfg:
        return dict(raw_cfg["text_config"]), "model.language_model."
    return dict(raw_cfg), "model."


class Lfm3Backbone(nn.Module):
    """Standalone pure-PyTorch LFM3 language backbone (works with LFM3-1.7B-Base and LFM3-Omni-2B)."""

    def __init__(self, text_cfg: dict[str, Any]):
        super().__init__()
        self.text_cfg = dict(text_cfg)
        self.vocab_size = int(text_cfg["vocab_size"])
        self.hidden_size = int(text_cfg["hidden_size"])
        self.intermediate_size = int(text_cfg["intermediate_size"])
        self.num_hidden_layers = int(text_cfg["num_hidden_layers"])
        self.num_attention_heads = int(text_cfg["num_attention_heads"])
        self.num_key_value_heads = int(text_cfg.get("num_key_value_heads", self.num_attention_heads))
        self.head_dim = int(text_cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.norm_eps = float(text_cfg.get("norm_eps", 1e-5))
        self.sliding_window = int(text_cfg.get("sliding_window", 256))
        self.tie_word_embeddings = bool(text_cfg.get("tie_word_embeddings", True))
        self.bos_token_id = text_cfg.get("bos_token_id", None)
        if self.bos_token_id is not None:
            self.bos_token_id = int(self.bos_token_id)
        self.layer_types = [str(t) for t in text_cfg["layer_types"]]
        self.rope_parameters = dict(text_cfg["rope_parameters"])

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList([Lfm3DecoderLayer(text_cfg, i) for i in range(self.num_hidden_layers)])
        self.embedding_norm = Lfm3RMSNorm(self.hidden_size, eps=self.norm_eps)
        if not self.tie_word_embeddings:
            self.lm_head_proj = nn.Linear(self.hidden_size, self.vocab_size, bias=False)
        else:
            self.lm_head_proj = None

        self._rope_cache: dict[tuple[str, int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
        self._sw_mask_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Lfm3Backbone":
        """Stream only language-model tensors directly from `model.safetensors` onto `device`."""
        from safetensors import safe_open

        model_path = Path(model_dir)
        raw_cfg = json.loads((model_path / "config.json").read_text())
        text_cfg, prefix = extract_lfm3_text_config(raw_cfg)

        with torch.device("meta"):
            model = cls(text_cfg)

        expected_keys = set(model.state_dict().keys())
        remapped: dict[str, torch.Tensor] = {}
        with safe_open(str(model_path / "model.safetensors"), framework="pt", device=str(device)) as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    local_k = k[len(prefix) :]
                    if local_k in expected_keys:
                        remapped[local_k] = sf.get_tensor(k).to(device=device, dtype=dtype)
                elif not model.tie_word_embeddings and k == "lm_head.weight":
                    remapped["lm_head_proj.weight"] = sf.get_tensor(k).to(device=device, dtype=dtype)

        missing = expected_keys - set(remapped.keys())
        if missing:
            raise RuntimeError(f"Missing {len(missing)} keys loading LFM3 from {model_path}: {sorted(missing)[:10]}")
        model.load_state_dict(remapped, strict=True, assign=True)
        del remapped
        return model

    def lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.tie_word_embeddings:
            return F.linear(hidden_states, self.embed_tokens.weight)
        assert self.lm_head_proj is not None
        return self.lm_head_proj(hidden_states)

    def get_rope(
        self, layer_type: str, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_type, seq_len, device, dtype)
        cached = self._rope_cache.get(key)
        if cached is None:
            rp = self.rope_parameters[layer_type]
            theta = float(rp["rope_theta"])
            partial = float(rp.get("partial_rotary_factor", 1.0))
            cached = compute_lfm3_rope(seq_len, self.head_dim, theta, partial, device, dtype)
            self._rope_cache[key] = cached
        return cached

    def get_sliding_mask(self, seq_len: int, device: torch.device) -> torch.Tensor | None:
        if seq_len <= self.sliding_window:
            return None  # standard causal SDPA is exact when T <= sliding_window
        key = (seq_len, device)
        mask = self._sw_mask_cache.get(key)
        if mask is None:
            mask = build_sliding_window_mask(seq_len, self.sliding_window, device)
            self._sw_mask_cache[key] = mask
        return mask

    def run_layers(
        self,
        hidden_states: torch.Tensor,
        start_layer: int,
        end_layer: int,
        *,
        use_checkpoint: bool = False,
        apply_final_norm: bool = False,
    ) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        dev = hidden_states.device
        dt = hidden_states.dtype

        rope_by_type: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        sw_mask: torch.Tensor | None = None
        h = hidden_states
        for idx in range(start_layer, end_layer):
            layer = self.layers[idx]
            lt = layer.layer_type
            if layer.is_attention_layer:
                if lt not in rope_by_type:
                    rope_by_type[lt] = self.get_rope(lt, seq_len, dev, dt)
                cos, sin = rope_by_type[lt]
                mask = None
                if lt == "sliding_attention":
                    if sw_mask is None:
                        sw_mask = self.get_sliding_mask(seq_len, dev)
                    mask = sw_mask
                if use_checkpoint:
                    h = checkpoint(layer, h, cos, sin, mask, use_reentrant=False)
                else:
                    h = layer(h, cos, sin, attn_mask=mask)
            else:
                if use_checkpoint:
                    h = checkpoint(layer, h, use_reentrant=False)
                else:
                    h = layer(h)
        if apply_final_norm:
            h = self.embedding_norm(h)
        return h

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        return self.run_layers(h, 0, self.num_hidden_layers, use_checkpoint=False, apply_final_norm=True)

    def forward_embeds_with_layer_states(
        self, inputs_embeds: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run all layers on arbitrary mixed `inputs_embeds` `(B, T, D)` and return `(final_normed, post_layer_states)`."""
        seq_len = inputs_embeds.shape[1]
        dev = inputs_embeds.device
        dt = inputs_embeds.dtype
        rope_by_type: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        sw_mask = self.get_sliding_mask(seq_len, dev)
        h = inputs_embeds
        states: list[torch.Tensor] = []
        for layer in self.layers:
            lt = layer.layer_type
            if layer.is_attention_layer:
                if lt not in rope_by_type:
                    rope_by_type[lt] = self.get_rope(lt, seq_len, dev, dt)
                cos, sin = rope_by_type[lt]
                mask = sw_mask if lt == "sliding_attention" else None
                h = layer(h, cos, sin, attn_mask=mask)
            else:
                h = layer(h)
            states.append(h)
        final_h = self.embedding_norm(h)
        return final_h, states

    def forward_with_layer_states(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """Return `(embed_out, final_normed, post_layer_states[0..L-1])` for P0 diagnostics."""
        emb = self.embed_tokens(input_ids)
        final_h, states = self.forward_embeds_with_layer_states(emb)
        return emb, final_h, states

    def segment_cross_entropy_fp32(
        self, hidden_states: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-token fp32 CE one segment row at a time to keep 128k-vocab logit VRAM bounded."""
        # hidden_states: (N_seg, seg_len, D), targets: (N_seg, seg_len)
        losses = []
        for s in range(hidden_states.shape[0]):
            logits_s = self.lm_head(hidden_states[s]).float()  # (seg_len, V)
            ce_s = F.cross_entropy(logits_s, targets[s], reduction="none")
            losses.append(ce_s)
        return torch.stack(losses, dim=0)  # (N_seg, seg_len)


class Lfm3OraclePortLM(nn.Module):
    """Pre-Flight P2 Oracle Port for frozen LFM3 (single-pass 24L tri-hybrid analogue to OuroOraclePortLM).

    Taps hidden state AFTER `tap_layer` (e.g. `tap_layer=6` or `10`, both `full_attention` layers),
    passes it through the exact same 2.88M-param stateless oracle adapter
    (`rms_norm -> center -> rms_norm -> 2048->1024 (SiLU) -> 256 -> theme_proj(256->2048)`),
    and injects via bounded residual-relative gates:
        delta_k = 0.5 * tanh(a_k) * s_k * port_scale * theme_proj(z)
    right BEFORE each layer in `inject_layers` (all strictly > `tap_layer`).
    """

    def __init__(
        self,
        backbone: Lfm3Backbone,
        *,
        tap_layer: int = 6,
        inject_layers: tuple[int, ...] | list[int] = (7, 10, 14, 18),
        hidden_dim: int = 1024,
        theme_dim: int = 256,
        site_res_rms: list[float] | tuple[float, ...] | None = None,
        grad_checkpoint: bool = True,
        gate_cap: float = 0.5,
        prepend_bos: bool = True,
    ):
        super().__init__()
        if not (0 <= tap_layer < backbone.num_hidden_layers - 1):
            raise ValueError(f"tap_layer ({tap_layer}) must be in [0, {backbone.num_hidden_layers - 2}]")
        inj = tuple(sorted(set(int(i) for i in inject_layers)))
        if not inj or inj[0] <= tap_layer or inj[-1] >= backbone.num_hidden_layers:
            raise ValueError(
                f"inject_layers ({inj}) must be non-empty and strictly inside ({tap_layer}, {backbone.num_hidden_layers})"
            )

        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.tap_layer = int(tap_layer)
        self.inject_layers = inj
        self.n_sites = len(inj)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.gate_cap = float(gate_cap)
        self.prepend_bos = bool(prepend_bos)
        if self.prepend_bos and self.backbone.bos_token_id is None:
            raise ValueError("prepend_bos=True requires backbone.bos_token_id to be set")
        self.d_model = backbone.hidden_size
        self.theme_dim = int(theme_dim)

        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))
        self.w1 = nn.Linear(self.d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, self.theme_dim, bias=False)
        self.theme_proj = nn.Linear(self.theme_dim, self.d_model, bias=False)
        self.site_gate_raw = nn.Parameter(torch.zeros(self.n_sites))
        self.register_buffer("port_scale", torch.tensor(1.0, dtype=torch.float32))

        with torch.no_grad():
            nn.init.normal_(self.w1.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.w2.weight, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
            nn.init.normal_(self.theme_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.theme_dim))

        if site_res_rms is None:
            rms_init = torch.ones(self.n_sites, dtype=torch.float32)
        else:
            if len(site_res_rms) != self.n_sites:
                raise ValueError(f"site_res_rms length ({len(site_res_rms)}) must match n_sites ({self.n_sites})")
            rms_init = torch.tensor(site_res_rms, dtype=torch.float32)
        self.register_buffer("site_res_rms", rms_init)

    def train(self, mode: bool = True) -> "Lfm3OraclePortLM":
        super().train(mode)
        self.backbone.eval()
        return self

    def site_gates(self) -> torch.Tensor:
        return self.gate_cap * torch.tanh(self.site_gate_raw.float())

    @staticmethod
    def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

    def _with_bos(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.prepend_bos:
            return ids
        assert self.backbone.bos_token_id is not None
        bos_col = torch.full((ids.shape[0], 1), self.backbone.bos_token_id, device=ids.device, dtype=ids.dtype)
        return torch.cat([bos_col, ids], dim=1)

    @torch.no_grad()
    def _run_prefix(self, idx: torch.Tensor, seg_len: int, *, need_full: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run frozen prefix layers 0..tap_layer.

        Returns `(hs_seg_raw, hf_doc_tokens_or_None)` where:
          - `hs_seg_raw` has shape `(B_doc * n_seg, seg_len + bos_off, D)` (retaining BOS sink at pos 0 if enabled)
          - `hf_doc_tokens` has shape `(B_doc, T, D)` (BOS stripped, exact doc token positions)
        """
        b_doc, t_total = idx.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        idx_seg = self._with_bos(idx.reshape(b_doc * n_seg, seg_len))
        hs = self.backbone.embed_tokens(idx_seg)
        hs = self.backbone.run_layers(hs, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)

        hf_doc = None
        if need_full:
            idx_full = self._with_bos(idx)
            hf = self.backbone.embed_tokens(idx_full)
            hf = self.backbone.run_layers(hf, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)
            hf_doc = hf[:, bos_off:, :]
        return hs, hf_doc

    @torch.no_grad()
    def extract_tap_pair(self, idx: torch.Tensor, seg_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(h_tap_seg, h_tap_full)` after `tap_layer`, both shape `(B_doc, T, D)` (BOS stripped)."""
        b_doc, t_total = idx.shape
        bos_off = 1 if self.prepend_bos else 0
        hs_raw, hf_doc = self._run_prefix(idx, seg_len, need_full=True)
        assert hf_doc is not None
        h_seg = hs_raw[:, bos_off:, :].reshape(b_doc, t_total, self.d_model)
        return h_seg, hf_doc

    def encode_oracle(self, h_src: torch.Tensor) -> torch.Tensor:
        h = self._rms_norm_fp32(h_src)
        if self.in_mean_ready.item() > 0:
            h = self._rms_norm_fp32(h - self.in_mean.float())
        return self.w2(F.silu(self.w1(h.to(self.w1.weight.dtype))))

    @torch.no_grad()
    def calibrate_port(self, calib_docs: list[torch.Tensor], seg_len: int) -> dict[str, float]:
        was_training = self.training
        self.eval()
        try:
            h_fulls = [self.extract_tap_pair(doc, seg_len)[1] for doc in calib_docs]
            h_all = torch.cat([self._rms_norm_fp32(hf).reshape(-1, self.d_model) for hf in h_fulls], dim=0)
            self.in_mean.copy_(h_all.mean(dim=0).to(self.in_mean.dtype))
            self.in_mean_ready.fill_(1)

            sq_sum = 0.0
            n_el = 0
            for hf in h_fulls:
                z = self.encode_oracle(hf)
                proj = self.theme_proj(z.to(self.theme_proj.weight.dtype)).float()
                sq_sum += float(proj.square().sum().item())
                n_el += int(proj.numel())
            proj_rms = math.sqrt(max(sq_sum / max(1, n_el), 1e-12))
            if proj_rms > 1e-6:
                self.port_scale.fill_(1.0 / proj_rms)
            return {
                "init_proj_rms_before_scale": proj_rms,
                "port_scale": float(self.port_scale.item()),
            }
        finally:
            self.train(was_training)

    def forward_segments(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        seg_len: int = 512,
        source_mode: str = "full",
        override_h_src: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Run 512-window suffix layers `tap_layer+1..L-1` conditioned on oracle adapter reading `source_mode`.

        Returns `(final_hidden_or_None, loss, aux)`. To keep 128k-vocab fp32 VRAM bounded, computes
        fp32 CE per segment inside `segment_cross_entropy_fp32` when `targets` is given, and returns
        `final_hidden` (shape `(B_doc, T, D)`) when `targets` is None (for exact gate=0 parity checks).
        """
        if source_mode not in ("full", "seg", "zero"):
            raise ValueError(f"source_mode must be 'full', 'seg', or 'zero', got {source_mode!r}")
        b_doc, t_total = idx.shape
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        with torch.no_grad():
            need_full = source_mode == "full" and override_h_src is None
            hs_raw, hf_doc = self._run_prefix(idx, seg_len, need_full=need_full)
            if need_full:
                assert hf_doc is not None
                h_src = hf_doc
            else:
                h_seg_stream = hs_raw[:, bos_off:, :].reshape(b_doc, t_total, self.d_model)
                h_src = override_h_src if override_h_src is not None else h_seg_stream

        if source_mode == "zero":
            proj_seg = torch.zeros((b_doc * n_seg, seg_len, self.d_model), device=idx.device, dtype=torch.float32)
        else:
            z = self.encode_oracle(h_src.detach())
            proj_seg = self.theme_proj(z.to(self.theme_proj.weight.dtype)).reshape(b_doc * n_seg, seg_len, self.d_model)

        h = hs_raw.detach()
        gates = self.site_gates()
        p_scale = self.port_scale.float()
        use_ckpt = self.grad_checkpoint and self.training

        aux: dict[str, Any] = {}
        inj_ratios: list[float] = []
        cur_layer = self.tap_layer + 1
        for k, inj_idx in enumerate(self.inject_layers):
            if inj_idx > cur_layer:
                h = self.backbone.run_layers(
                    h, cur_layer, inj_idx, use_checkpoint=use_ckpt, apply_final_norm=False
                )
            scale = (gates[k] * self.site_res_rms[k] * p_scale).float()
            delta_doc = (scale * proj_seg.float()).to(dtype=h.dtype)
            if compute_aux:
                with torch.no_grad():
                    h_rms = h[:, bos_off:, :].detach().float().square().mean().sqrt().clamp_min(1e-8)
                    d_rms = delta_doc.detach().float().square().mean().sqrt()
                    inj_ratios.append(float((d_rms / h_rms).item()))
            if bos_off:
                # Never perturb the BOS attention sink at position 0.
                delta = F.pad(delta_doc, (0, 0, 1, 0))
            else:
                delta = delta_doc
            h = h + delta
            cur_layer = inj_idx

        h = self.backbone.run_layers(
            h, cur_layer, self.backbone.num_hidden_layers, use_checkpoint=use_ckpt, apply_final_norm=True
        )
        h_doc = h[:, bos_off:, :]

        if compute_aux:
            aux["site_gates"] = [float(g.item()) for g in gates.detach()]
            aux["inj_rms_ratios"] = inj_ratios
            aux["inj_rms_ratio_mean"] = float(sum(inj_ratios) / max(1, len(inj_ratios)))

        loss = None
        if targets is not None:
            tgt_seg = targets.reshape(b_doc * n_seg, seg_len)
            per_tok = self.backbone.segment_cross_entropy_fp32(h_doc, tgt_seg).reshape(b_doc, n_seg, seg_len)
            loss = per_tok.mean()
            if compute_aux:
                with torch.no_grad():
                    doc_seg = per_tok.mean(dim=2)  # (B_doc, n_seg)
                    aux["seg_losses"] = [float(doc_seg[:, s].mean().item()) for s in range(n_seg)]
                    aux["doc_seg_losses"] = doc_seg.detach().cpu()
            return None, loss, aux

        return h_doc.reshape(b_doc, t_total, self.d_model), None, aux

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class Lfm3OrganosLM(nn.Module):
    """Frozen LFM3 backbone + Organos Limbic layer (Hybrid or DenseLeaky) injected at (11, 14, 18).

    Critical invariants:
      1. BOS attention sink (`124894`) is pinned at pos 0 of every 512-token segment.
      2. Pos 0 (BOS) is STRIPPED BEFORE Limbic sees `h_tap`, so Limbic processes pure content
         tokens and `reset_every=512` aligns exactly with 512-token segment boundaries.
      3. Injected delta is zero-padded at pos 0 so the BOS attention sink is never perturbed.
      4. `site_gate_raw` initializes to 0.0 -> bit-exact identity to stock LFM3 at step 0 (Bar 7).
      5. `calibrate_port_and_theta` runs strictly on segmented BOS-pinned `h_tap` (never unsegmented).
    """

    def __init__(
        self,
        backbone: Lfm3Backbone,
        limbic: nn.Module,
        *,
        tap_layer: int = 10,
        inject_layers: tuple[int, ...] = (11, 14, 18),
        site_res_rms: tuple[float, ...] | None = (0.0626, 0.0819, 0.1360),
        theme_dim: int = 128,
        gate_cap: float = 0.25,
        grad_checkpoint: bool = True,
        prepend_bos: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.limbic = limbic
        self.tap_layer = int(tap_layer)
        self.inject_layers = tuple(sorted(int(x) for x in inject_layers))
        if not self.inject_layers:
            raise ValueError("inject_layers must be non-empty")
        if self.inject_layers[0] <= self.tap_layer:
            raise ValueError(f"All inject_layers {self.inject_layers} must be > tap_layer {self.tap_layer}")
        if self.inject_layers[-1] >= self.backbone.num_hidden_layers:
            raise ValueError(f"inject_layers {self.inject_layers} out of range for {self.backbone.num_hidden_layers} layers")

        self.d_model = self.backbone.hidden_size
        self.theme_dim = int(theme_dim)
        self.n_sites = len(self.inject_layers)
        self.gate_cap = float(gate_cap)
        self.grad_checkpoint = bool(grad_checkpoint)
        self.prepend_bos = bool(prepend_bos)
        if self.prepend_bos and self.backbone.bos_token_id is None:
            raise ValueError("prepend_bos=True requires backbone.bos_token_id")

        self.theme_proj = nn.Linear(self.theme_dim, self.d_model, bias=False)
        self.site_gate_raw = nn.Parameter(torch.zeros(self.n_sites))
        self.register_buffer("port_scale", torch.tensor(1.0, dtype=torch.float32))
        with torch.no_grad():
            nn.init.normal_(self.theme_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.theme_dim))

        if site_res_rms is None:
            rms_init = torch.ones(self.n_sites, dtype=torch.float32)
        else:
            if len(site_res_rms) != self.n_sites:
                raise ValueError(f"site_res_rms length ({len(site_res_rms)}) must match n_sites ({self.n_sites})")
            rms_init = torch.tensor(site_res_rms, dtype=torch.float32)
        self.register_buffer("site_res_rms", rms_init)

    def train(self, mode: bool = True) -> "Lfm3OrganosLM":
        super().train(mode)
        self.backbone.eval()
        return self

    def site_gates(self) -> torch.Tensor:
        return self.gate_cap * torch.tanh(self.site_gate_raw.float())

    def _with_bos(self, ids: torch.Tensor) -> torch.Tensor:
        if not self.prepend_bos:
            return ids
        assert self.backbone.bos_token_id is not None
        bos_col = torch.full((ids.shape[0], 1), self.backbone.bos_token_id, device=ids.device, dtype=ids.dtype)
        return torch.cat([bos_col, ids], dim=1)

    @torch.no_grad()
    def extract_segmented_tap(self, idx: torch.Tensor, seg_len: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen prefix layers 0..tap_layer on BOS-pinned segments.

        Returns:
          - `hs_raw`: `(B_doc * n_seg, seg_len + bos_off, D)` (retains BOS at pos 0 for suffix)
          - `hs_doc`: `(B_doc, T, D)` (BOS stripped — exact pure content stream for Limbic)
        """
        b_doc, t_total = idx.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        idx_seg = self._with_bos(idx.reshape(b_doc * n_seg, seg_len))
        hs_raw = self.backbone.embed_tokens(idx_seg)
        hs_raw = self.backbone.run_layers(hs_raw, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)
        hs_doc = hs_raw[:, bos_off:, :].reshape(b_doc, t_total, self.d_model)
        return hs_raw, hs_doc

    @torch.no_grad()
    def calibrate_port_and_theta(
        self,
        calib_docs: list[torch.Tensor],
        *,
        seg_len: int = 512,
        n_iters: int = 3,
    ) -> dict[str, float]:
        """Calibrate Limbic centering + theta quantiles and `port_scale` on segmented BOS-pinned `h_tap`."""
        was_training = self.training
        self.eval()
        try:
            h_segs = [self.extract_segmented_tap(doc, seg_len=seg_len)[1] for doc in calib_docs]
            cal_stats: dict[str, float] = {}
            if hasattr(self.limbic, "calibrate_theta"):
                cal_stats.update(self.limbic.calibrate_theta(h_segs, n_iters=n_iters))

            sq_sum = 0.0
            n_el = 0
            for hs in h_segs:
                theme, _ = self.limbic(hs, compute_aux=False)
                proj = self.theme_proj(theme.to(self.theme_proj.weight.dtype)).float()
                sq_sum += float(proj.square().sum().item())
                n_el += int(proj.numel())
            proj_rms = math.sqrt(max(sq_sum / max(1, n_el), 1e-12))
            if proj_rms > 1e-6:
                self.port_scale.fill_(1.0 / proj_rms)
            cal_stats["init_proj_rms_before_scale"] = proj_rms
            cal_stats["port_scale"] = float(self.port_scale.item())
            return cal_stats
        finally:
            self.train(was_training)

    def _run_suffix(
        self,
        hs_raw: torch.Tensor,
        proj_seg: torch.Tensor,
        *,
        bos_off: int,
        compute_aux: bool,
    ) -> tuple[torch.Tensor, list[float]]:
        h = hs_raw.detach()
        gates = self.site_gates()
        p_scale = self.port_scale.float()
        use_ckpt = self.grad_checkpoint and self.training
        inj_ratios: list[float] = []

        cur_layer = self.tap_layer + 1
        for k, inj_idx in enumerate(self.inject_layers):
            if inj_idx > cur_layer:
                h = self.backbone.run_layers(
                    h, cur_layer, inj_idx, use_checkpoint=use_ckpt, apply_final_norm=False
                )
            scale = (gates[k] * self.site_res_rms[k] * p_scale).float()
            delta_doc = (scale * proj_seg.float()).to(dtype=h.dtype)
            if compute_aux:
                with torch.no_grad():
                    h_rms = h[:, bos_off:, :].detach().float().square().mean().sqrt().clamp_min(1e-8)
                    d_rms = delta_doc.detach().float().square().mean().sqrt()
                    inj_ratios.append(float((d_rms / h_rms).item()))
            if bos_off:
                delta = F.pad(delta_doc, (0, 0, 1, 0))
            else:
                delta = delta_doc
            h = h + delta
            cur_layer = inj_idx

        h = self.backbone.run_layers(
            h, cur_layer, self.backbone.num_hidden_layers, use_checkpoint=use_ckpt, apply_final_norm=True
        )
        return h[:, bos_off:, :], inj_ratios

    def forward_segments(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        seg_len: int = 512,
        carry_mode: str = "default",
        state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
        disable_fast_lat: bool = False,
        disable_w_lat: bool = False,
        override_theme: torch.Tensor | None = None,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Run frozen LFM3 prefix -> Limbic -> injected 512-window suffix.

        `carry_mode`:
          - `"default"`: run Limbic with its configured `reset_every` over full `(B_doc, T, D)`.
          - `"reset"`: force independent per-segment Limbic runs (`state=None` per segment).
          - `"zero"`: bypass Limbic with zero theme projection (exact gate=0 baseline).
        """
        if carry_mode not in ("default", "reset", "zero"):
            raise ValueError(f"carry_mode must be 'default', 'reset', or 'zero', got {carry_mode!r}")
        b_doc, t_total = idx.shape
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        hs_raw, hs_doc = self.extract_segmented_tap(idx, seg_len=seg_len)

        aux: dict[str, Any] = {}
        if carry_mode == "zero":
            proj_seg = torch.zeros((b_doc * n_seg, seg_len, self.d_model), device=idx.device, dtype=torch.float32)
        elif override_theme is not None:
            proj_seg = self.theme_proj(override_theme.to(self.theme_proj.weight.dtype)).reshape(
                b_doc * n_seg, seg_len, self.d_model
            )
        elif carry_mode == "reset":
            theme_chunks: list[torch.Tensor] = []
            for s in range(n_seg):
                hs_s = hs_doc[:, s * seg_len : (s + 1) * seg_len, :]
                th_s, aux_s = self.limbic(
                    hs_s,
                    compute_aux=(compute_aux and s == n_seg - 1),
                    state=None,
                    return_state=False,
                    disable_fast_lat=disable_fast_lat,
                    disable_w_lat=disable_w_lat,
                )
                theme_chunks.append(th_s)
                if compute_aux and s == n_seg - 1:
                    aux.update(aux_s)
            theme = torch.cat(theme_chunks, dim=1)
            proj_seg = self.theme_proj(theme.to(self.theme_proj.weight.dtype)).reshape(
                b_doc * n_seg, seg_len, self.d_model
            )
        else:
            theme, lim_aux = self.limbic(
                hs_doc,
                compute_aux=compute_aux,
                state=state,
                return_state=return_state,
                disable_fast_lat=disable_fast_lat,
                disable_w_lat=disable_w_lat,
            )
            aux.update(lim_aux)
            proj_seg = self.theme_proj(theme.to(self.theme_proj.weight.dtype)).reshape(
                b_doc * n_seg, seg_len, self.d_model
            )

        h_doc, inj_ratios = self._run_suffix(hs_raw, proj_seg, bos_off=bos_off, compute_aux=compute_aux)

        if compute_aux:
            gates = self.site_gates()
            aux["site_gates"] = [float(g.item()) for g in gates.detach()]
            aux["inj_rms_ratios"] = inj_ratios
            aux["inj_rms_ratio_mean"] = float(sum(inj_ratios) / max(1, len(inj_ratios)))

        if targets is not None:
            tgt_seg = targets.reshape(b_doc * n_seg, seg_len)
            per_tok = self.backbone.segment_cross_entropy_fp32(h_doc, tgt_seg).reshape(b_doc, n_seg, seg_len)
            loss = per_tok.mean()
            if compute_aux:
                with torch.no_grad():
                    doc_seg = per_tok.mean(dim=2)  # (B_doc, n_seg)
                    aux["seg_losses"] = [float(doc_seg[:, s].mean().item()) for s in range(n_seg)]
                    aux["doc_seg_losses"] = doc_seg.detach().cpu()
            return None, loss, aux

        return h_doc.reshape(b_doc, t_total, self.d_model), None, aux

    @torch.no_grad()
    def forward_chat_with_bos(
        self,
        idx_with_bos: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        disable_limbic: bool = False,
    ) -> tuple[float, float]:
        """Score assistant-masked NLL on chat sequences that ALREADY have BOS at pos 0 (Bar 7).

        Returns `(nll_sum, tok_sum)` in fp32.
        """
        bsz, seq_len = idx_with_bos.shape
        hs_raw = self.backbone.embed_tokens(idx_with_bos)
        hs_raw = self.backbone.run_layers(hs_raw, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)
        if disable_limbic:
            proj_seg = torch.zeros((bsz, seq_len - 1, self.d_model), device=idx_with_bos.device, dtype=torch.float32)
        else:
            # Strip BOS at pos 0 before Limbic; zero-pad pos 0 in _run_suffix
            hs_content = hs_raw[:, 1:, :]
            theme, _ = self.limbic(hs_content, compute_aux=False)
            proj_seg = self.theme_proj(theme.to(self.theme_proj.weight.dtype))
        h = hs_raw
        gates = self.site_gates()
        p_scale = self.port_scale.float()
        cur_layer = self.tap_layer + 1
        for k, inj_idx in enumerate(self.inject_layers):
            if inj_idx > cur_layer:
                h = self.backbone.run_layers(h, cur_layer, inj_idx, use_checkpoint=False, apply_final_norm=False)
            if not disable_limbic:
                scale = (gates[k] * self.site_res_rms[k] * p_scale).float()
                delta_content = (scale * proj_seg.float()).to(dtype=h.dtype)
                h = h + F.pad(delta_content, (0, 0, 1, 0))
            cur_layer = inj_idx
        h = self.backbone.run_layers(
            h, cur_layer, self.backbone.num_hidden_layers, use_checkpoint=False, apply_final_norm=True
        )
        logits = self.backbone.lm_head(h).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none").reshape_as(
            loss_mask
        )
        m = loss_mask.float()
        return float((ce * m).sum().item()), float(m.sum().item())

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only non-backbone state (Limbic + port + buffers) for ~10 MB checkpoints."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("backbone.")}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith("backbone.")]
        if bad_missing or unexpected:
            raise RuntimeError(f"Trainable checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
