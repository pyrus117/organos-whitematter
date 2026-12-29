"""Phase 2 Multimodal Infrastructure for Organos Limbic on Frozen LiquidAI/LFM3-Omni-2B.

Provides:
  1. `assert_gfx1200_safe_rows`: hard safety guard enforcing `rows <= 262,144` before vision/audio matmuls
     (strictly below the ROCm gfx1200 524,288-row corruption threshold).
  2. Pure-PyTorch frozen multimodal heads loaded directly from `model.safetensors` (~280 MB VRAM total):
       - `Lfm3OmniAudioProjector` (`768 -> 2048` pre-projector audio-in -> LM hidden)
       - `Lfm3OmniCodebookEmbedder` (`12 x 2017 -> 2048` speech-out frame embedder)
       - `Lfm3OmniDepthDecoderPure` (3L bidirectional MaskGIT depth decoder with deterministic stratified
         eval masking for zero-variance Speech-Out carry & swap evaluation)
  3. `Lfm3OmniOrganosLM`: extends `Lfm3OrganosLM` cleanly (100% checkpoint-compatible with Phase 1
     `A_dual_carried` checkpoints!) to run mixed `(text, vision, audio_in, audio_out)` `inputs_embeds`
     with BOS-pinned segments, variable `reset_mask`, and joint `text_loss + audio_loss`.
  4. `Lfm3OmniPreEncoder`: lightweight (<1.5 GiB VRAM) offline pre-encoder wrapping frozen official
     `vision_tower`, `multi_modal_projector`, `audio_encoder`, `LiquidCodecModel`, and `Lfm3OmniProcessor`
     with `<= 30s` chunked audio decoding and chunked `rows <= 262,144` vision encoding.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from organos.lfm3 import (
    Lfm3Backbone,
    Lfm3DecoderLayer,
    Lfm3OrganosLM,
    Lfm3RMSNorm,
    compute_lfm3_rope,
)

# Modality IDs for per-token modality tracking and P0-MM diagnostics
MODALITY_TEXT = 0
MODALITY_VISION = 1
MODALITY_AUDIO_IN = 2
MODALITY_AUDIO_OUT = 3
MODALITY_NAMES = ("text", "vision", "audio_in", "audio_out")

# ROCm gfx1200 hardware invariant (memory:manual-337f0a): corrupts matmul outputs at > 524,288 rows
GFX1200_MAX_MATMUL_ROWS = 262_144


def assert_gfx1200_safe_rows(x: torch.Tensor | int, label: str = "matmul") -> None:
    """Assert 2D flattened row count stays <= 262,144 (half the gfx1200 524,288 corruption threshold)."""
    if isinstance(x, int):
        rows = x
    else:
        rows = int(x.numel() // max(1, x.shape[-1])) if x.ndim >= 2 else int(x.shape[0])
    if rows > GFX1200_MAX_MATMUL_ROWS:
        raise RuntimeError(
            f"[gfx1200 guard] {label} has {rows:,} rows > safe cap {GFX1200_MAX_MATMUL_ROWS:,}! "
            "Chunk vision/audio batches before calling linear/attention layers."
        )


class Lfm3OmniHeadRMSNorm(nn.Module):
    """Exact replica of official `Lfm3OmniRMSNorm` (scales in fp32 and rounds once)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.square().mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps) * self.weight.float()
        return out.to(x.dtype)


class Lfm3OmniAudioProjector(nn.Module):
    """Frozen `768 -> 2048` audio-in projector (`model.audio_projector.*`, ~12 MB bf16)."""

    def __init__(self, in_features: int = 768, out_features: int = 2048) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(in_features)
        self.linear_1 = nn.Linear(in_features, out_features)
        self.act = nn.GELU()
        self.linear_2 = nn.Linear(out_features, out_features)

    def forward(self, audio_pre: torch.Tensor) -> torch.Tensor:
        assert_gfx1200_safe_rows(audio_pre, "audio_projector")
        x = audio_pre.to(self.layer_norm.weight.dtype)
        return self.linear_2(self.act(self.linear_1(self.layer_norm(x))))


class Lfm3OmniCodebookEmbedder(nn.Module):
    """Frozen summed codebook embedder (`model.codebook_embedding.weight`, ~100 MB bf16)."""

    def __init__(self, num_codebooks: int = 12, codebook_size: int = 2017, hidden_size: int = 2048) -> None:
        super().__init__()
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.hidden_size = int(hidden_size)
        self.weight = nn.Parameter(torch.empty(self.num_codebooks * self.codebook_size, self.hidden_size))
        self.register_buffer(
            "offsets",
            torch.arange(self.num_codebooks, dtype=torch.long) * self.codebook_size,
            persistent=False,
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        # codes: (..., num_codebooks) in [0, codebook_size)
        if codes.shape[-1] != self.num_codebooks:
            raise ValueError(f"Expected last dim {self.num_codebooks}, got {tuple(codes.shape)}")
        idx = codes.long() + self.offsets.to(codes.device)
        return F.embedding(idx, self.weight).sum(dim=-2)


class _DepthCodebookSlot(nn.Module):
    def __init__(self, codebook_size: int, hidden_size: int, norm_eps: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(codebook_size, hidden_size)
        self.embedding_norm = Lfm3OmniHeadRMSNorm(hidden_size, eps=norm_eps)

    def forward(self, codes_1d: torch.Tensor) -> torch.Tensor:
        return self.embedding(codes_1d)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.embedding_norm(h), self.embedding.weight)


class _DepthTrunk(nn.Module):
    """3-layer bidirectional LFM3 trunk inside `model.depth_decoder.model.*`."""

    def __init__(self, depth_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.depth_cfg = dict(depth_cfg)
        self.hidden_size = int(depth_cfg["hidden_size"])
        self.num_hidden_layers = int(depth_cfg["num_hidden_layers"])
        self.head_dim = int(depth_cfg.get("head_dim", self.hidden_size // int(depth_cfg["num_attention_heads"])))
        self.norm_eps = float(depth_cfg.get("norm_eps", 1e-5))
        rp = depth_cfg["rope_parameters"]["full_attention"]
        self.rope_theta = float(rp["rope_theta"])
        self.partial_rotary_factor = float(rp.get("partial_rotary_factor", 1.0))

        self.layers = nn.ModuleList([Lfm3DecoderLayer(depth_cfg, i) for i in range(self.num_hidden_layers)])
        self.embedding_norm = Lfm3RMSNorm(self.hidden_size, eps=self.norm_eps)
        self._rope_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        seq_len = hidden_states.shape[1]
        key = (seq_len, hidden_states.device, hidden_states.dtype)
        rope = self._rope_cache.get(key)
        if rope is None:
            rope = compute_lfm3_rope(
                seq_len, self.head_dim, self.rope_theta, self.partial_rotary_factor, hidden_states.device, hidden_states.dtype
            )
            self._rope_cache[key] = rope
        cos, sin = rope
        h = hidden_states
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask=None, is_causal=False)
        return self.embedding_norm(h)


def build_stratified_maskgit_mask(
    codes: torch.Tensor,
    audio_eos_code: int = 2016,
    *,
    frame_offsets: torch.Tensor | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Build deterministic stratified MaskGIT boolean mask `(N_frames, 12)` for zero-variance eval.

    Cycles masked codebook counts across `{3, 6, 9, 12}` (25%, 50%, 75%, 100%) with deterministic
    per-frame permutation so `zero`, `reset`, `self`, and `swap` evaluate the EXACT same masked slots.
    EOS frames (`all == audio_eos_code`) always mask all 12 codebooks (matching official `audio_loss`).
    """
    n_frames, n_cb = codes.shape
    dev = codes.device
    if n_frames == 0:
        return torch.zeros((0, n_cb), device=dev, dtype=torch.bool)
    f_idx = (
        torch.arange(n_frames, device="cpu", dtype=torch.int64)
        if frame_offsets is None
        else frame_offsets.detach().cpu().to(torch.int64)
    )
    # Deterministic per-frame pseudo-random priority in [0, 2^31) using splitmix-style integer mix
    cb_idx = torch.arange(n_cb, dtype=torch.int64)[None, :]
    x = (f_idx[:, None] + int(seed) * 1000003) * 0x9E3779B1 + cb_idx * 0x85EBCA6B + 0x27D4EB2D
    x = ((x ^ (x >> 15)) * 0x2C1B3C6D) & 0x7FFFFFFF
    ranks = x.argsort(dim=-1).argsort(dim=-1)  # (N_frames, n_cb) in 0..n_cb-1

    # Stratified counts: 3, 6, 9, 12 (for n_cb=12; generalizes cleanly to any n_cb)
    step = max(1, n_cb // 4)
    k_mask = (((f_idx % 4) + 1) * step).clamp_max(n_cb)[:, None]
    masked = (ranks < k_mask).to(dev)
    is_eos = (codes == audio_eos_code).all(dim=-1, keepdim=True)
    masked = masked | is_eos
    return masked


class Lfm3OmniDepthDecoderPure(nn.Module):
    """Exact pure-PyTorch `Lfm3OmniDepthDecoder` (~168 MB bf16), supporting deterministic eval masking."""

    def __init__(self, raw_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.num_codebooks = int(raw_cfg["num_codebooks"])
        self.codebook_size = int(raw_cfg["codebook_size"])
        self.audio_eos_code = int(raw_cfg["audio_eos_code"])
        depth_cfg = dict(raw_cfg["depth_config"])
        self.hidden_size = int(depth_cfg["hidden_size"])
        text_hidden = int(raw_cfg["text_config"]["hidden_size"])
        norm_eps = float(depth_cfg.get("norm_eps", 1e-5))

        self.depth_linear = nn.Linear(text_hidden, self.num_codebooks * self.hidden_size, bias=True)
        self.mask_embedding = nn.Parameter(torch.empty(self.hidden_size))
        self.model = _DepthTrunk(depth_cfg)
        self.depth_embeddings = nn.ModuleList(
            [_DepthCodebookSlot(self.codebook_size, self.hidden_size, norm_eps) for _ in range(self.num_codebooks)]
        )

    def forward(self, latents: torch.Tensor, codes: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """Predict `(N_frames, num_codebooks, codebook_size)` logits from preceding LM `latents` `(N_frames, D)`."""
        assert_gfx1200_safe_rows(latents.shape[0] * self.num_codebooks, "depth_decoder")
        dt = self.depth_linear.weight.dtype
        codes_l = codes.long()
        depth_in = self.depth_linear(latents.to(dt)).unflatten(-1, (self.num_codebooks, self.hidden_size))
        code_embeds = torch.stack(
            [slot(codes_l[:, i]) for i, slot in enumerate(self.depth_embeddings)],
            dim=1,
        )
        mask_emb = self.mask_embedding.to(code_embeds.dtype)
        depth_in = depth_in + torch.where(masked.unsqueeze(-1), mask_emb, code_embeds)
        depth_out = self.model(depth_in)
        return torch.stack(
            [slot.logits(depth_out[:, i]) for i, slot in enumerate(self.depth_embeddings)],
            dim=1,
        )

    def compute_audio_loss(
        self,
        latents: torch.Tensor,
        codes: torch.Tensor,
        *,
        deterministic: bool = False,
        frame_offsets: torch.Tensor | None = None,
        seed: int = 0,
        chunk_frames: int = 2048,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute fp32 MaskGIT CE over speech frames.

        Returns `(mean_loss, per_frame_loss_sum, per_frame_mask_count)` so callers can aggregate exact
        per-document / per-segment audio losses as well as differentiable training loss.
        """
        n_frames = codes.shape[0]
        if n_frames == 0:
            zero = latents.sum() * 0.0
            empty = torch.zeros(0, device=latents.device, dtype=torch.float32)
            return zero, empty, empty

        if deterministic:
            masked = build_stratified_maskgit_mask(codes, self.audio_eos_code, frame_offsets=frame_offsets, seed=seed)
        else:
            ratio = torch.rand((n_frames, 1), device=codes.device)
            masked = torch.rand(codes.shape, device=codes.device) < ratio
            masked = masked | (~masked.any(dim=-1, keepdim=True))
            masked = masked | (codes == self.audio_eos_code).all(dim=-1, keepdim=True)

        frame_loss_sums: list[torch.Tensor] = []
        frame_counts: list[torch.Tensor] = []
        for s in range(0, n_frames, chunk_frames):
            e = min(n_frames, s + chunk_frames)
            logits_c = self.forward(latents[s:e], codes[s:e], masked[s:e])
            ce_c = F.cross_entropy(logits_c.transpose(1, 2).float(), codes[s:e].long(), reduction="none")
            m_c = masked[s:e].float()
            frame_loss_sums.append((ce_c * m_c).sum(dim=-1))
            frame_counts.append(m_c.sum(dim=-1))

        loss_sums = torch.cat(frame_loss_sums, dim=0)
        counts = torch.cat(frame_counts, dim=0)
        mean_loss = loss_sums.sum() / counts.sum().clamp_min(1.0)
        return mean_loss, loss_sums, counts


def load_lfm3_omni_heads(
    model_dir: str | Path,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Lfm3OmniAudioProjector, Lfm3OmniCodebookEmbedder, Lfm3OmniDepthDecoderPure, dict[str, Any]]:
    """Stream ONLY the frozen multimodal heads (~280 MB bf16) from `model.safetensors` directly to `device`."""
    model_path = Path(model_dir)
    raw_cfg = json.loads((model_path / "config.json").read_text())

    with torch.device("meta"):
        audio_proj = Lfm3OmniAudioProjector(
            in_features=int(raw_cfg["audio_encoder_config"]["hidden_size"]),
            out_features=int(raw_cfg["text_config"]["hidden_size"]),
        )
        cb_embed = Lfm3OmniCodebookEmbedder(
            num_codebooks=int(raw_cfg["num_codebooks"]),
            codebook_size=int(raw_cfg["codebook_size"]),
            hidden_size=int(raw_cfg["text_config"]["hidden_size"]),
        )
        depth_dec = Lfm3OmniDepthDecoderPure(raw_cfg)

    ap_sd: dict[str, torch.Tensor] = {}
    cb_sd: dict[str, torch.Tensor] = {}
    dd_sd: dict[str, torch.Tensor] = {}

    with safe_open(str(model_path / "model.safetensors"), framework="pt", device=str(device)) as sf:
        for k in sf.keys():
            if k.startswith("model.audio_projector."):
                ap_sd[k[len("model.audio_projector.") :]] = sf.get_tensor(k).to(device=device, dtype=dtype)
            elif k == "model.codebook_embedding.weight":
                cb_sd["weight"] = sf.get_tensor(k).to(device=device, dtype=dtype)
            elif k.startswith("model.depth_decoder."):
                dd_sd[k[len("model.depth_decoder.") :]] = sf.get_tensor(k).to(device=device, dtype=dtype)

    audio_proj.load_state_dict(ap_sd, strict=True, assign=True)
    cb_embed.load_state_dict(cb_sd, strict=True, assign=True)
    cb_embed.offsets = torch.arange(cb_embed.num_codebooks, device=device, dtype=torch.long) * cb_embed.codebook_size
    depth_dec.load_state_dict(dd_sd, strict=True, assign=True)

    for m in (audio_proj, cb_embed, depth_dec):
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval()

    return audio_proj, cb_embed, depth_dec, raw_cfg


class Lfm3OmniOrganosLM(Lfm3OrganosLM):
    """Unified Multimodal (Text + Vision + Audio-In + Speech-Out) Organos LM on Frozen `LFM3-Omni-2B`.

    100% checkpoint-compatible with Phase 1 `Lfm3OrganosLM` (`trainable_state_dict()` contains ONLY
    `limbic.*`, `theme_proj.*`, `site_gate_raw`, `port_scale`, `site_res_rms` — never frozen heads!).
    """

    def __init__(
        self,
        backbone: Lfm3Backbone,
        limbic: nn.Module,
        *,
        audio_projector: Lfm3OmniAudioProjector,
        codebook_embedding: Lfm3OmniCodebookEmbedder,
        depth_decoder: Lfm3OmniDepthDecoderPure,
        omni_cfg: dict[str, Any],
        tap_layer: int = 10,
        inject_layers: tuple[int, ...] = (11, 14, 18),
        site_res_rms: tuple[float, ...] | None = (0.0626, 0.0819, 0.1360),
        theme_dim: int = 128,
        gate_cap: float = 0.25,
        grad_checkpoint: bool = True,
        prepend_bos: bool = True,
    ) -> None:
        super().__init__(
            backbone,
            limbic,
            tap_layer=tap_layer,
            inject_layers=inject_layers,
            site_res_rms=site_res_rms,
            theme_dim=theme_dim,
            gate_cap=gate_cap,
            grad_checkpoint=grad_checkpoint,
            prepend_bos=prepend_bos,
        )
        self.audio_projector = audio_projector
        self.codebook_embedding = codebook_embedding
        self.depth_decoder = depth_decoder
        for m in (self.audio_projector, self.codebook_embedding, self.depth_decoder):
            for p in m.parameters():
                p.requires_grad_(False)
            m.eval()

        self.image_token_id = int(omni_cfg["image_token_id"])
        self.video_token_id = int(omni_cfg["video_token_id"])
        self.audio_token_id = int(omni_cfg["audio_token_id"])
        self.audio_out_token_id = int(omni_cfg["audio_out_token_id"])
        self.text_loss_weight = float(omni_cfg.get("text_loss_weight", 1.0))
        self.audio_loss_weight = float(omni_cfg.get("audio_loss_weight", 1.0))

    def train(self, mode: bool = True) -> "Lfm3OmniOrganosLM":
        super().train(mode)
        self.audio_projector.eval()
        self.codebook_embedding.eval()
        self.depth_decoder.eval()
        return self

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        frozen_prefixes = ("backbone.", "audio_projector.", "codebook_embedding.", "depth_decoder.")
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith(frozen_prefixes)}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        frozen_prefixes = ("backbone.", "audio_projector.", "codebook_embedding.", "depth_decoder.")
        missing, unexpected = self.load_state_dict(sd, strict=False)
        bad_missing = [k for k in missing if not k.startswith(frozen_prefixes)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Trainable checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")

    @torch.no_grad()
    def build_multimodal_embeds(
        self,
        input_ids: torch.Tensor,
        *,
        vision_embeds: torch.Tensor | None = None,
        audio_in_pre: torch.Tensor | None = None,
        audio_out_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Scatter pre-encoded vision, projected audio-in, and summed codebook embeddings into `embed_tokens`."""
        embeds = self.backbone.embed_tokens(input_ids)
        if vision_embeds is not None and vision_embeds.numel() > 0:
            v_mask = (input_ids == self.image_token_id) | (input_ids == self.video_token_id)
            if int(v_mask.sum().item()) != int(vision_embeds.shape[0]):
                raise ValueError(
                    f"Vision placeholder count ({int(v_mask.sum().item())}) != vision_embeds ({vision_embeds.shape[0]})"
                )
            embeds = embeds.masked_scatter(v_mask.unsqueeze(-1), vision_embeds.to(device=embeds.device, dtype=embeds.dtype))
        if audio_in_pre is not None and audio_in_pre.numel() > 0:
            a_mask = input_ids == self.audio_token_id
            if int(a_mask.sum().item()) != int(audio_in_pre.shape[0]):
                raise ValueError(
                    f"Audio-in placeholder count ({int(a_mask.sum().item())}) != audio_in_pre ({audio_in_pre.shape[0]})"
                )
            a_proj = self.audio_projector(audio_in_pre.to(device=embeds.device)).to(dtype=embeds.dtype)
            embeds = embeds.masked_scatter(a_mask.unsqueeze(-1), a_proj)
        if audio_out_codes is not None and audio_out_codes.numel() > 0:
            ao_mask = input_ids == self.audio_out_token_id
            if int(ao_mask.sum().item()) != int(audio_out_codes.shape[0]):
                raise ValueError(
                    f"Audio-out placeholder count ({int(ao_mask.sum().item())}) != audio_out_codes ({audio_out_codes.shape[0]})"
                )
            ao_emb = self.codebook_embedding(audio_out_codes.to(device=embeds.device)).to(dtype=embeds.dtype)
            embeds = embeds.masked_scatter(ao_mask.unsqueeze(-1), ao_emb)
        return embeds

    @torch.no_grad()
    def extract_segmented_tap_embeds(
        self, inputs_embeds: torch.Tensor, seg_len: int = 512
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run frozen prefix layers 0..tap_layer on BOS-pinned segmented `inputs_embeds` `(B_doc, T, D)`."""
        b_doc, t_total, d_model = inputs_embeds.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        emb_seg = inputs_embeds.reshape(b_doc * n_seg, seg_len, d_model)
        if self.prepend_bos:
            assert self.backbone.bos_token_id is not None
            bos_id = torch.full((b_doc * n_seg, 1), self.backbone.bos_token_id, device=inputs_embeds.device, dtype=torch.long)
            bos_emb = self.backbone.embed_tokens(bos_id).to(dtype=emb_seg.dtype)
            emb_seg = torch.cat([bos_emb, emb_seg], dim=1)

        hs_raw = self.backbone.run_layers(emb_seg, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)
        hs_doc = hs_raw[:, bos_off:, :].reshape(b_doc, t_total, d_model)
        return hs_raw, hs_doc

    def forward_multimodal_segments(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        text_labels: torch.Tensor | None = None,
        audio_out_codes: torch.Tensor | None = None,
        audio_out_supervised: torch.Tensor | None = None,
        seg_len: int = 512,
        reset_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        modality_ids: torch.Tensor | None = None,
        carry_mode: str = "default",
        state: dict[str, torch.Tensor] | None = None,
        return_state: bool = False,
        deterministic_audio_mask: bool = False,
        audio_mask_seed: int = 0,
        compute_aux: bool = True,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Run frozen prefix -> DualPathLeakyLimbic -> injected 512-window suffix -> joint text + audio loss.

        Alignment convention (identical to Phase 1 & official `Lfm3OmniForConditionalGeneration`):
          - `text_labels[b, t]` is the target token predicted by hidden state `h[b, t]` (pre-shifted by 1,
            `-100` where ignored or on media placeholders).
          - `audio_out_codes` has shape `(num_ao_frames, 12)` in flat `(B, T)` placeholder order; each
            `<|audio_out|>` at `(b, s, pos)` with `pos > 0` is predicted by `h_seg[b, s, pos - 1]`.
        """
        if carry_mode not in ("default", "reset", "zero"):
            raise ValueError(f"carry_mode must be 'default', 'reset', or 'zero', got {carry_mode!r}")
        b_doc, t_total, _ = inputs_embeds.shape
        n_seg = t_total // seg_len
        bos_off = 1 if self.prepend_bos else 0

        hs_raw, hs_doc = self.extract_segmented_tap_embeds(inputs_embeds, seg_len=seg_len)

        aux: dict[str, Any] = {}
        if carry_mode == "zero":
            proj_seg = torch.zeros((b_doc * n_seg, seg_len, self.d_model), device=inputs_embeds.device, dtype=torch.float32)
        elif carry_mode == "reset":
            theme_chunks: list[torch.Tensor] = []
            for s in range(n_seg):
                sl = slice(s * seg_len, (s + 1) * seg_len)
                vm_s = valid_mask[:, sl] if valid_mask is not None else None
                rm_s = reset_mask[:, sl] if reset_mask is not None else None
                mm_s = modality_ids[:, sl] if modality_ids is not None else None
                th_s, aux_s = self.limbic(
                    hs_doc[:, sl, :],
                    valid_mask=vm_s,
                    compute_aux=(compute_aux and s == n_seg - 1),
                    state=None,
                    return_state=False,
                    reset_mask=rm_s,
                    modality_ids=mm_s,
                )
                theme_chunks.append(th_s)
                if compute_aux and s == n_seg - 1:
                    aux.update(aux_s)
            theme = torch.cat(theme_chunks, dim=1)
            proj_seg = self.theme_proj(theme.to(self.theme_proj.weight.dtype)).reshape(b_doc * n_seg, seg_len, self.d_model)
        else:
            theme, lim_aux = self.limbic(
                hs_doc,
                valid_mask=valid_mask,
                compute_aux=compute_aux,
                state=state,
                return_state=return_state,
                reset_mask=reset_mask,
                modality_ids=modality_ids,
            )
            aux.update(lim_aux)
            proj_seg = self.theme_proj(theme.to(self.theme_proj.weight.dtype)).reshape(b_doc * n_seg, seg_len, self.d_model)

        h_doc_seg, inj_ratios = self._run_suffix(hs_raw, proj_seg, bos_off=bos_off, compute_aux=compute_aux)
        if compute_aux:
            gates = self.site_gates()
            aux["site_gates"] = [float(g.item()) for g in gates.detach()]
            aux["inj_rms_ratios"] = inj_ratios
            aux["inj_rms_ratio_mean"] = float(sum(inj_ratios) / max(1, len(inj_ratios)))

        if text_labels is None and audio_out_codes is None:
            return h_doc_seg.reshape(b_doc, t_total, self.d_model), None, aux

        # 1. Text CE loss (one segment row at a time to keep 128k-vocab logit VRAM bounded!)
        text_loss: torch.Tensor | None = None
        text_count = 0.0
        if text_labels is not None:
            tgt_seg = text_labels.reshape(b_doc * n_seg, seg_len).long()
            valid_txt = tgt_seg != -100
            text_count = float(valid_txt.sum().item())
            if text_count > 0:
                per_tok_list = []
                for row_i in range(b_doc * n_seg):
                    v_row = valid_txt[row_i]
                    if not v_row.any():
                        per_tok_list.append(torch.zeros(seg_len, device=h_doc_seg.device, dtype=torch.float32))
                        continue
                    logits_r = self.backbone.lm_head(h_doc_seg[row_i, v_row]).float()
                    ce_r = F.cross_entropy(logits_r, tgt_seg[row_i, v_row], reduction="none")
                    full_r = torch.zeros(seg_len, device=h_doc_seg.device, dtype=torch.float32)
                    full_r[v_row] = ce_r
                    per_tok_list.append(full_r)
                per_tok = torch.stack(per_tok_list, dim=0).reshape(b_doc, n_seg, seg_len)
                v_mask_3d = valid_txt.reshape(b_doc, n_seg, seg_len).float()
                text_loss = (per_tok * v_mask_3d).sum() / v_mask_3d.sum().clamp_min(1.0)
                if compute_aux:
                    with torch.no_grad():
                        aux["text_loss"] = float(text_loss.item())
                        aux["text_tokens"] = int(text_count)
                        aux["doc_seg_text_loss_sum"] = (per_tok * v_mask_3d).sum(dim=2).detach().cpu()
                        aux["doc_seg_text_count"] = v_mask_3d.sum(dim=2).detach().cpu()
            else:
                text_loss = h_doc_seg.sum() * 0.0

        # 2. Speech-Out MaskGIT depth_decoder loss
        audio_loss: torch.Tensor | None = None
        audio_count = 0.0
        if audio_out_codes is not None and audio_out_codes.numel() > 0:
            ids_seg = input_ids.reshape(b_doc * n_seg, seg_len)
            ao_pos = ids_seg == self.audio_out_token_id
            # Every frame at pos > 0 within a segment is predicted by h_doc_seg[:, pos - 1]
            has_pred = ao_pos.clone()
            has_pred[:, 0] = False
            pred_in_ao = has_pred[ao_pos]  # boolean mask over flat audio_out_codes
            sup = (
                torch.ones(audio_out_codes.shape[0], device=audio_out_codes.device, dtype=torch.bool)
                if audio_out_supervised is None
                else audio_out_supervised.to(device=audio_out_codes.device, dtype=torch.bool)
            )
            keep_ao = pred_in_ao & sup
            audio_count = float(keep_ao.sum().item())
            if audio_count > 0:
                latents_all = h_doc_seg[has_pred.roll(-1, dims=1)]
                sup_among_pred = sup[pred_in_ao]
                latents = latents_all[sup_among_pred]
                codes_sup = audio_out_codes[keep_ao].to(device=h_doc_seg.device)
                frame_offsets = torch.nonzero(keep_ao, as_tuple=False).squeeze(-1)
                audio_loss, f_sums, f_cnts = self.depth_decoder.compute_audio_loss(
                    latents,
                    codes_sup,
                    deterministic=deterministic_audio_mask,
                    frame_offsets=frame_offsets,
                    seed=audio_mask_seed,
                )
                if compute_aux:
                    with torch.no_grad():
                        aux["audio_loss"] = float(audio_loss.item())
                        aux["audio_frames"] = int(audio_count)
                        # Map per-frame losses back to (b_doc, n_seg) for per-segment Speech-Out eval
                        seg_rows = torch.nonzero(has_pred, as_tuple=False)[:, 0][sup_among_pred]
                        seg_l_sum = torch.zeros(b_doc * n_seg, device=h_doc_seg.device, dtype=torch.float32)
                        seg_c_sum = torch.zeros(b_doc * n_seg, device=h_doc_seg.device, dtype=torch.float32)
                        seg_l_sum.index_add_(0, seg_rows, f_sums.detach())
                        seg_c_sum.index_add_(0, seg_rows, f_cnts.detach())
                        aux["doc_seg_audio_loss_sum"] = seg_l_sum.reshape(b_doc, n_seg).cpu()
                        aux["doc_seg_audio_mask_count"] = seg_c_sum.reshape(b_doc, n_seg).cpu()
            else:
                audio_loss = h_doc_seg.sum() * 0.0

        tw = self.text_loss_weight * text_count
        aw = self.audio_loss_weight * audio_count
        total_loss = (
            (tw * text_loss if text_loss is not None else 0.0)
            + (aw * audio_loss if audio_loss is not None else 0.0)
        ) / max(1e-6, tw + aw)
        if not isinstance(total_loss, torch.Tensor):
            total_loss = h_doc_seg.sum() * 0.0
        return None, total_loss, aux

    @torch.no_grad()
    def forward_chat_with_bos(
        self,
        idx_with_bos: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        disable_limbic: bool = False,
    ) -> tuple[float, float]:
        """Bar 3 / Bar 7 chat NLL using exact pure-text `in_mean_mod[MODALITY_TEXT]` centering."""
        bsz, seq_len = idx_with_bos.shape
        hs_raw = self.backbone.embed_tokens(idx_with_bos)
        hs_raw = self.backbone.run_layers(hs_raw, 0, self.tap_layer + 1, use_checkpoint=False, apply_final_norm=False)
        if disable_limbic:
            proj_seg = torch.zeros((bsz, seq_len - 1, self.d_model), device=idx_with_bos.device, dtype=torch.float32)
        else:
            hs_content = hs_raw[:, 1:, :]
            m_txt = torch.full((bsz, seq_len - 1), MODALITY_TEXT, device=idx_with_bos.device, dtype=torch.long)
            theme, _ = self.limbic(hs_content, compute_aux=False, modality_ids=m_txt)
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


class Lfm3OmniPreEncoder:
    """Lightweight (<1.5 GiB VRAM) frozen multimodal pre-encoder for Phase 2 shard creation & P0-MM.

    Loads ONLY the frozen encoders (`vision_tower`, `multi_modal_projector`, `audio_encoder`,
    `LiquidCodecModel`) + `Lfm3OmniProcessor` — never loading the 1.73B language model — and enforces:
      - `rows <= 262,144` chunked vision encoding (`gfx1200` safety invariant)
      - `<= 30s` chunked audio-in / speech-out encoding (keeps host RAM < 1.6 GiB)
    """

    def __init__(
        self,
        model_dir: str | Path = "/root/lfm3_models/LFM3-Omni-2B",
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        load_vision: bool = True,
        load_audio_in: bool = True,
        load_codec: bool = True,
    ) -> None:
        from transformers import AutoProcessor

        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype

        # Ensure clean importable alias for official LFM3-Omni python modules
        alias = self.model_dir.parent / "lfm3_omni_pkg"
        if not alias.exists():
            alias.symlink_to(self.model_dir)
        if str(self.model_dir.parent) not in sys.path:
            sys.path.insert(0, str(self.model_dir.parent))

        from lfm3_omni_pkg.configuration_lfm3_omni import Lfm3OmniConfig
        from lfm3_omni_pkg.modeling_lfm3_omni import Lfm3OmniEncoder, Lfm3OmniMultiModalProjector
        from lfm3_omni_pkg.modeling_lfm3_vl import Lfm3VlVisionModel
        from lfm3_omni_pkg.modeling_liquid_codec import LiquidCodecModel

        self.omni_cfg = Lfm3OmniConfig.from_pretrained(str(self.model_dir))
        self.codec = (
            LiquidCodecModel.from_pretrained(str(self.model_dir / "audio_tokenizer"), dtype=dtype).to(self.device).eval()
            if load_codec
            else None
        )
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir), trust_remote_code=True, audio_tokenizer=self.codec
        )

        self.vision_tower: nn.Module | None = None
        self.mm_projector: nn.Module | None = None
        self.audio_encoder: nn.Module | None = None

        if load_vision:
            with torch.device("meta"):
                self.vision_tower = Lfm3VlVisionModel(self.omni_cfg.vision_config)
                self.mm_projector = Lfm3OmniMultiModalProjector(self.omni_cfg)
        if load_audio_in:
            with torch.device("meta"):
                self.audio_encoder = Lfm3OmniEncoder(self.omni_cfg.audio_encoder_config)

        vt_sd: dict[str, torch.Tensor] = {}
        mp_sd: dict[str, torch.Tensor] = {}
        ae_sd: dict[str, torch.Tensor] = {}
        with safe_open(str(self.model_dir / "model.safetensors"), framework="pt", device=str(self.device)) as sf:
            for k in sf.keys():
                if load_vision and k.startswith("model.vision_tower."):
                    vt_sd[k[len("model.vision_tower.") :]] = sf.get_tensor(k).to(device=self.device, dtype=dtype)
                elif load_vision and k.startswith("model.multi_modal_projector."):
                    mp_sd[k[len("model.multi_modal_projector.") :]] = sf.get_tensor(k).to(device=self.device, dtype=dtype)
                elif load_audio_in and k.startswith("model.audio_encoder."):
                    ae_sd[k[len("model.audio_encoder.") :]] = sf.get_tensor(k).to(device=self.device, dtype=dtype)

        if load_vision:
            assert self.vision_tower is not None and self.mm_projector is not None
            self.vision_tower.load_state_dict(vt_sd, strict=True, assign=True)
            # Re-init non-persistent rotary buffers on device if instantiated under meta
            from lfm3_omni_pkg.modeling_lfm3_vl import Lfm3VlVisionRotaryEmbedding

            if hasattr(self.vision_tower, "rotary_pos_emb"):
                self.vision_tower.rotary_pos_emb = Lfm3VlVisionRotaryEmbedding(self.omni_cfg.vision_config).to(self.device)
            self.mm_projector.load_state_dict(mp_sd, strict=True, assign=True)
            self.vision_tower.eval()
            self.mm_projector.eval()

        if load_audio_in:
            assert self.audio_encoder is not None
            self.audio_encoder.load_state_dict(ae_sd, strict=True, assign=True)
            rot_cls = type(self.audio_encoder.lfm.rotary_emb)
            self.audio_encoder.lfm.rotary_emb = rot_cls(self.omni_cfg.audio_encoder_config.text_config).to(self.device)
            self.audio_encoder.eval()

    @torch.no_grad()
    def encode_vision_chunked(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        max_patches_per_chunk: int = 32_768,
    ) -> torch.Tensor:
        """Encode image/video patches with strict `rows <= 262,144` gfx1200 safety chunking."""
        assert self.vision_tower is not None and self.mm_projector is not None
        pv = pixel_values.to(device=self.device, dtype=self.dtype)
        g = grid_thw.to(device=self.device, dtype=torch.long)
        # Split along whole grid_thw entries (or whole temporal frames) so spatial merge blocks stay intact
        outputs: list[torch.Tensor] = []
        patch_cursor = 0
        for row_idx in range(g.shape[0]):
            t_frames, h_p, w_p = int(g[row_idx, 0]), int(g[row_idx, 1]), int(g[row_idx, 2])
            patches_per_frame = h_p * w_p
            frames_per_chunk = max(1, min(t_frames, max_patches_per_chunk // max(1, patches_per_frame)))
            for f0 in range(0, t_frames, frames_per_chunk):
                f1 = min(t_frames, f0 + frames_per_chunk)
                n_p = (f1 - f0) * patches_per_frame
                pv_c = pv[patch_cursor : patch_cursor + n_p]
                patch_cursor += n_p
                assert_gfx1200_safe_rows(pv_c, "vision_tower")
                g_c = torch.tensor([[f1 - f0, h_p, w_p]], device=self.device, dtype=torch.long)
                v_out = self.vision_tower(pv_c, grid_thw=g_c, return_dict=True).last_hidden_state
                assert_gfx1200_safe_rows(v_out, "multi_modal_projector")
                outputs.append(self.mm_projector(v_out))
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def encode_audio_in_pre(
        self,
        wav_16k: np.ndarray,
        *,
        chunk_sec: float = 30.0,
    ) -> tuple[torch.Tensor, int]:
        """Encode mono 16 kHz waveform in `<= 30s` chunks into pre-projector `768-d bf16` features."""
        assert self.audio_encoder is not None
        sr = 16_000
        # Exact stride-8 mel alignment: 160 samples/mel_frame * 8 = 1,280 samples per encoder token
        chunk_samples = int(round(chunk_sec * sr / 1280) * 1280)
        wav = np.asarray(wav_16k, dtype=np.float32)
        if wav.ndim != 1:
            raise ValueError(f"Expected mono 1D waveform, got {wav.shape}")
        if wav.size == 0:
            return torch.empty((0, self.omni_cfg.audio_encoder_config.hidden_size), dtype=self.dtype), 0

        chunks_out: list[torch.Tensor] = []
        for s in range(0, wav.shape[0], chunk_samples):
            w_c = wav[s : s + chunk_samples]
            if w_c.shape[0] < 400:
                continue
            af = self.processor.feature_extractor([w_c], sampling_rate=sr, return_tensors="pt")
            feats = af["input_features"].to(device=self.device, dtype=self.dtype)
            f_len = af["feature_attention_mask"].sum(-1).to(device=self.device)
            assert_gfx1200_safe_rows(int(feats.shape[0] * feats.shape[-1]), "audio_encoder")
            enc, enc_lens = self.audio_encoder(feats, f_len)
            n_tok = int(enc_lens[0].item())
            chunks_out.append(enc[0, :n_tok].detach().cpu())
        out = torch.cat(chunks_out, dim=0) if chunks_out else torch.empty((0, 768), dtype=self.dtype)
        return out, int(out.shape[0])

    @torch.no_grad()
    def encode_audio_out_codes(
        self,
        wav_24k: np.ndarray,
        *,
        chunk_sec: float = 30.0,
        append_eos: bool = True,
    ) -> torch.Tensor:
        """Encode mono 24 kHz speech into exact `int16` `(N_frames, 12)` `LiquidCodec` codes (`1.08 MB/h`)."""
        assert self.codec is not None
        sr = 24_000
        frame_samples = int(self.codec.config.frame_samples)  # 1920 -> 12.5 Hz
        chunk_samples = max(frame_samples, int(round(chunk_sec * sr / frame_samples) * frame_samples))
        wav = np.clip(np.asarray(wav_24k, dtype=np.float32), -0.999, 0.999)
        if wav.ndim != 1:
            raise ValueError(f"Expected mono 1D waveform, got {wav.shape}")

        parts: list[torch.Tensor] = []
        for s in range(0, wav.shape[0], chunk_samples):
            w_c = wav[s : s + chunk_samples]
            if w_c.shape[0] < frame_samples:
                w_c = np.pad(w_c, (0, frame_samples - w_c.shape[0]))
            codes = self.processor.encode_audio(w_c)  # (F_c, 12) on CPU
            parts.append(codes.to(torch.int16))
        all_codes = torch.cat(parts, dim=0) if parts else torch.empty((0, 12), dtype=torch.int16)
        if append_eos:
            eos = torch.full((1, all_codes.shape[1]), int(self.omni_cfg.audio_eos_code), dtype=torch.int16)
            all_codes = torch.cat([all_codes, eos], dim=0)
        return all_codes
