"""StreamingLLM Bounded-KV + O(1) Conv + O(1) Limbic Serving Engine for Frozen LFM3-Omni-2B.

Implements Phase 2 Bar 4 (`Q4`) live bounded-memory serving and fast autoregressive greedy decoding
for Bar 3 (ASR WER / ChartQA VQA):
  - `conv` layers (`k=7`): exact rolling 6-token pre-conv gated state `(B, D, 6)`.
  - `sliding_attention` layers (`W=256`): exact rolling pre-RoPE K/V cache (at most `W - 1 = 255`
    previous tokens) with contiguous RoPE positions `0 .. prev_len + chunk_len - 1`.
  - `full_attention` layers (`partial_rotary_factor=0.5`, `theta=1e6`): StreamingLLM pre-RoPE K/V
    cache with BOS permanently pinned at slot `0` and a rolling window of at most `W_full - 1`
    previous content tokens (`1 .. W_full - 1`), re-applying contiguous RoPE `0 .. 1 + L_win + C - 1`
    so BOS never drifts and total cache stays strictly bounded at `<= 1 + W_full` entries!
  - `DualPathLeakyLimbic` (or any Organos Limbic): carries O(1) state across all chunks/tokens,
    never ingests BOS (pos 0), and never perturbs BOS at injection sites `(11, 14, 18)`.

Invariants verified by unit tests (`tests/test_lfm3.py`):
  1. For total content length `<= W_full` (pre-eviction), chunked streaming (`chunk_size = 1`, `16`,
     `64`, `W_full`) matches uncached `Lfm3Backbone` / `Lfm3OrganosLM` up to floating-point rounding.
  2. Beyond `W_full`, cache size per layer stays strictly bounded (`<= 6` for conv, `<= W - 1` for
     sliding attention, `1 + <= W_full - 1` for full attention), BOS slot 0 is never evicted, and
     Limbic state carries continuously across arbitrary stream lengths.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from organos.lfm3 import Lfm3Backbone, Lfm3DecoderLayer, Lfm3OrganosLM, _rotate_half
from organos.lfm3_omni import Lfm3OmniOrganosLM, MODALITY_TEXT


def _apply_lfm3_rope_slice(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    start_pos: int,
) -> torch.Tensor:
    """Apply LFM3 float32 RoPE at contiguous positions `[start_pos, start_pos + T)`."""
    t = x.shape[2]
    c = cos[None, None, start_pos : start_pos + t, :].float()
    s = sin[None, None, start_pos : start_pos + t, :].float()
    xf = x.float()
    return (xf * c + _rotate_half(xf) * s).to(x.dtype)


@dataclass
class LayerStreamingState:
    layer_type: str
    # For `conv`: (B, D, k-1)
    conv_state: torch.Tensor | None = None
    # For `sliding_attention`: (B, n_kv, L_sw, Dh) pre-RoPE K and V
    sw_k_pre: torch.Tensor | None = None
    sw_v: torch.Tensor | None = None
    # For `full_attention`: pinned BOS slot (B, n_kv, 1, Dh) + rolling content window (B, n_kv, L_win, Dh)
    full_k_bos_pre: torch.Tensor | None = None
    full_v_bos: torch.Tensor | None = None
    full_k_win_pre: torch.Tensor | None = None
    full_v_win: torch.Tensor | None = None


@dataclass
class BoundedKVState:
    batch_size: int
    full_window_size: int
    has_bos: bool = False
    content_tokens_seen: int = 0
    layers: list[LayerStreamingState] = field(default_factory=list)
    limbic_state: dict[str, torch.Tensor] | None = None

    def max_cached_kv_len(self) -> dict[str, int]:
        max_conv = 0
        max_sw = 0
        max_full = 0
        for ls in self.layers:
            if ls.layer_type == "conv" and ls.conv_state is not None:
                max_conv = max(max_conv, int(ls.conv_state.shape[-1]))
            elif ls.layer_type == "sliding_attention" and ls.sw_k_pre is not None:
                max_sw = max(max_sw, int(ls.sw_k_pre.shape[2]))
            elif ls.layer_type == "full_attention":
                bos_n = int(ls.full_k_bos_pre.shape[2]) if ls.full_k_bos_pre is not None else 0
                win_n = int(ls.full_k_win_pre.shape[2]) if ls.full_k_win_pre is not None else 0
                max_full = max(max_full, bos_n + win_n)
        return {"conv": max_conv, "sliding_attention": max_sw, "full_attention": max_full}


class Lfm3BoundedKVStreamer:
    """Bounded-KV StreamingLLM + Organos Limbic inference engine over a frozen `Lfm3OrganosLM`."""

    def __init__(
        self,
        model: Lfm3OrganosLM,
        *,
        full_window_size: int = 512,
    ) -> None:
        self.model = model
        self.backbone: Lfm3Backbone = model.backbone
        self.full_window_size = int(full_window_size)
        if self.full_window_size < 2:
            raise ValueError(f"full_window_size must be >= 2, got {self.full_window_size}")

    def init_state(self, batch_size: int) -> BoundedKVState:
        layers = [LayerStreamingState(layer_type=lt) for lt in self.backbone.layer_types]
        return BoundedKVState(
            batch_size=int(batch_size),
            full_window_size=self.full_window_size,
            has_bos=False,
            content_tokens_seen=0,
            layers=layers,
            limbic_state=None,
        )

    def _step_conv(
        self,
        layer: Lfm3DecoderLayer,
        ls: LayerStreamingState,
        x_normed: torch.Tensor,
    ) -> torch.Tensor:
        conv_mod = layer.conv
        b, t, d = x_normed.shape
        k = conv_mod.conv_kernel_size
        pad_len = k - 1

        bcx = conv_mod.in_proj(x_normed).transpose(-1, -2)  # (B, 3*D, T)
        b_gate, c_gate, x = bcx.chunk(3, dim=-2)
        h = b_gate * x  # (B, D, T)

        if ls.conv_state is None:
            prev = torch.zeros((b, d, pad_len), device=h.device, dtype=h.dtype)
        else:
            prev = ls.conv_state

        h_cat = torch.cat([prev, h], dim=-1)  # (B, D, pad_len + T)
        w = conv_mod.conv.weight
        bias = conv_mod.conv.bias
        h_conv = F.conv1d(h_cat.to(w.dtype), w, bias, padding=0, groups=d).to(h.dtype)
        ls.conv_state = h_cat[..., -pad_len:].detach()

        y = (c_gate * h_conv).transpose(-1, -2).contiguous()
        return conv_mod.out_proj(y)

    def _step_sliding_attn(
        self,
        layer: Lfm3DecoderLayer,
        ls: LayerStreamingState,
        x_normed: torch.Tensor,
    ) -> torch.Tensor:
        attn = layer.self_attn
        b, c, _ = x_normed.shape
        dev = x_normed.device
        dt = x_normed.dtype
        sw = int(attn.sliding_window or self.backbone.sliding_window)

        q = attn.q_norm(attn.q_proj(x_normed).view(b, c, attn.n_head, attn.head_dim)).transpose(1, 2)
        k_new = attn.k_norm(attn.k_proj(x_normed).view(b, c, attn.n_kv_head, attn.head_dim)).transpose(1, 2)
        v_new = attn.v_proj(x_normed).view(b, c, attn.n_kv_head, attn.head_dim).transpose(1, 2)

        if ls.sw_k_pre is None:
            k_all_pre = k_new
            v_all = v_new
            prev_len = 0
        else:
            k_all_pre = torch.cat([ls.sw_k_pre, k_new], dim=2)
            v_all = torch.cat([ls.sw_v, v_new], dim=2)
            prev_len = int(ls.sw_k_pre.shape[2])

        total_kv = prev_len + c
        cos, sin = self.backbone.get_rope("sliding_attention", total_kv, dev, dt)
        q_rot = _apply_lfm3_rope_slice(q, cos, sin, start_pos=prev_len)
        k_rot = _apply_lfm3_rope_slice(k_all_pre, cos, sin, start_pos=0)

        if attn.n_rep > 1:
            k_exp = k_rot[:, :, None, :, :].expand(b, attn.n_kv_head, attn.n_rep, total_kv, attn.head_dim).reshape(
                b, attn.n_head, total_kv, attn.head_dim
            )
            v_exp = v_all[:, :, None, :, :].expand(b, attn.n_kv_head, attn.n_rep, total_kv, attn.head_dim).reshape(
                b, attn.n_head, total_kv, attn.head_dim
            )
        else:
            k_exp, v_exp = k_rot, v_all

        if c == 1 and prev_len <= sw - 1:
            attn_out = F.scaled_dot_product_attention(q_rot, k_exp, v_exp, is_causal=False)
        else:
            q_pos = torch.arange(prev_len, prev_len + c, device=dev)[:, None]
            kv_pos = torch.arange(0, total_kv, device=dev)[None, :]
            mask = (kv_pos <= q_pos) & (kv_pos > q_pos - sw)
            attn_out = F.scaled_dot_product_attention(q_rot, k_exp, v_exp, attn_mask=mask, is_causal=False)

        keep = min(total_kv, sw - 1)
        ls.sw_k_pre = k_all_pre[:, :, -keep:, :].detach()
        ls.sw_v = v_all[:, :, -keep:, :].detach()

        attn_out = attn_out.transpose(1, 2).contiguous()
        gate = torch.sigmoid(attn.gate_proj(x_normed)).unsqueeze(-1)
        attn_out = (attn_out * gate).reshape(b, c, attn.n_head * attn.head_dim).contiguous()
        return attn.o_proj(attn_out)

    def _step_full_attn(
        self,
        layer: Lfm3DecoderLayer,
        ls: LayerStreamingState,
        x_normed: torch.Tensor,
        *,
        is_bos_step: bool,
        full_window_size: int,
    ) -> torch.Tensor:
        attn = layer.self_attn
        b, c, _ = x_normed.shape
        dev = x_normed.device
        dt = x_normed.dtype

        q = attn.q_norm(attn.q_proj(x_normed).view(b, c, attn.n_head, attn.head_dim)).transpose(1, 2)
        k_new = attn.k_norm(attn.k_proj(x_normed).view(b, c, attn.n_kv_head, attn.head_dim)).transpose(1, 2)
        v_new = attn.v_proj(x_normed).view(b, c, attn.n_kv_head, attn.head_dim).transpose(1, 2)

        if is_bos_step:
            if c != 1:
                raise ValueError(f"BOS prefill expects chunk length 1, got {c}")
            cos, sin = self.backbone.get_rope("full_attention", 1, dev, dt)
            q_rot = _apply_lfm3_rope_slice(q, cos, sin, start_pos=0)
            k_rot = _apply_lfm3_rope_slice(k_new, cos, sin, start_pos=0)
            if attn.n_rep > 1:
                k_exp = k_rot[:, :, None, :, :].expand(b, attn.n_kv_head, attn.n_rep, 1, attn.head_dim).reshape(
                    b, attn.n_head, 1, attn.head_dim
                )
                v_exp = v_new[:, :, None, :, :].expand(b, attn.n_kv_head, attn.n_rep, 1, attn.head_dim).reshape(
                    b, attn.n_head, 1, attn.head_dim
                )
            else:
                k_exp, v_exp = k_rot, v_new
            attn_out = F.scaled_dot_product_attention(q_rot, k_exp, v_exp, is_causal=False)
            ls.full_k_bos_pre = k_new.detach()
            ls.full_v_bos = v_new.detach()
            ls.full_k_win_pre = k_new[:, :, :0, :].detach()
            ls.full_v_win = v_new[:, :, :0, :].detach()
        else:
            if ls.full_k_bos_pre is not None:
                assert ls.full_v_bos is not None and ls.full_k_win_pre is not None and ls.full_v_win is not None
                bos_off = 1
                l_win = int(ls.full_k_win_pre.shape[2])
                k_all_pre = torch.cat([ls.full_k_bos_pre, ls.full_k_win_pre, k_new], dim=2)
                v_all = torch.cat([ls.full_v_bos, ls.full_v_win, v_new], dim=2)
                content_k = torch.cat([ls.full_k_win_pre, k_new], dim=2)
                content_v = torch.cat([ls.full_v_win, v_new], dim=2)
            else:
                bos_off = 0
                if ls.full_k_win_pre is None:
                    l_win = 0
                    k_all_pre = k_new
                    v_all = v_new
                else:
                    assert ls.full_v_win is not None
                    l_win = int(ls.full_k_win_pre.shape[2])
                    k_all_pre = torch.cat([ls.full_k_win_pre, k_new], dim=2)
                    v_all = torch.cat([ls.full_v_win, v_new], dim=2)
                content_k = k_all_pre
                content_v = v_all

            total_kv = bos_off + l_win + c
            cos, sin = self.backbone.get_rope("full_attention", total_kv, dev, dt)
            q_rot = _apply_lfm3_rope_slice(q, cos, sin, start_pos=bos_off + l_win)
            k_rot = _apply_lfm3_rope_slice(k_all_pre, cos, sin, start_pos=0)

            if attn.n_rep > 1:
                k_exp = k_rot[:, :, None, :, :].expand(
                    b, attn.n_kv_head, attn.n_rep, total_kv, attn.head_dim
                ).reshape(b, attn.n_head, total_kv, attn.head_dim)
                v_exp = v_all[:, :, None, :, :].expand(
                    b, attn.n_kv_head, attn.n_rep, total_kv, attn.head_dim
                ).reshape(b, attn.n_head, total_kv, attn.head_dim)
            else:
                k_exp, v_exp = k_rot, v_all

            if c == 1 and l_win <= full_window_size - 1:
                attn_out = F.scaled_dot_product_attention(q_rot, k_exp, v_exp, is_causal=False)
            else:
                q_pos = torch.arange(bos_off + l_win, bos_off + l_win + c, device=dev)[:, None]
                kv_pos = torch.arange(0, total_kv, device=dev)[None, :]
                win_mask = (kv_pos <= q_pos) & (kv_pos > q_pos - full_window_size)
                if bos_off:
                    mask = (kv_pos == 0) | win_mask
                else:
                    mask = win_mask
                attn_out = F.scaled_dot_product_attention(q_rot, k_exp, v_exp, attn_mask=mask, is_causal=False)

            keep = min(int(content_k.shape[2]), full_window_size - 1)
            ls.full_k_win_pre = content_k[:, :, -keep:, :].detach()
            ls.full_v_win = content_v[:, :, -keep:, :].detach()

        attn_out = attn_out.transpose(1, 2).contiguous()
        gate = torch.sigmoid(attn.gate_proj(x_normed)).unsqueeze(-1)
        attn_out = (attn_out * gate).reshape(b, c, attn.n_head * attn.head_dim).contiguous()
        return attn.o_proj(attn_out)

    def _run_layer_range(
        self,
        h: torch.Tensor,
        state: BoundedKVState,
        start_layer: int,
        end_layer: int,
        *,
        is_bos_step: bool = False,
    ) -> torch.Tensor:
        for idx in range(start_layer, end_layer):
            layer = self.backbone.layers[idx]
            ls = state.layers[idx]
            residual = h
            x_norm = layer.operator_norm(h)
            if layer.layer_type == "conv":
                op_out = self._step_conv(layer, ls, x_norm)
            elif layer.layer_type == "sliding_attention":
                op_out = self._step_sliding_attn(layer, ls, x_norm)
            elif layer.layer_type == "full_attention":
                op_out = self._step_full_attn(
                    layer,
                    ls,
                    x_norm,
                    is_bos_step=is_bos_step,
                    full_window_size=state.full_window_size,
                )
            else:
                raise ValueError(f"Unsupported layer_type {layer.layer_type!r}")
            if layer.use_sandwich_norm:
                op_out = layer.post_operator_norm(op_out)
            h = residual + op_out

            ffn_out = layer.feed_forward(layer.ffn_norm(h))
            if layer.use_sandwich_norm:
                ffn_out = layer.post_ffn_norm(ffn_out)
            h = h + ffn_out
        return h

    @torch.no_grad()
    def prefill_bos(
        self,
        state: BoundedKVState,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Process BOS (`124894`) at pos 0 through all 24 layers with ZERO Limbic read/write."""
        if state.has_bos:
            raise RuntimeError("BOS has already been prefilled into this BoundedKVState")
        assert self.backbone.bos_token_id is not None
        bos_ids = torch.full((state.batch_size, 1), self.backbone.bos_token_id, device=device, dtype=torch.long)
        h = self.backbone.embed_tokens(bos_ids).to(dtype=dtype)
        h = self._run_layer_range(h, state, 0, self.backbone.num_hidden_layers, is_bos_step=True)
        state.has_bos = True
        return self.backbone.embedding_norm(h)

    @torch.no_grad()
    def step_embeds(
        self,
        inputs_embeds: torch.Tensor,
        state: BoundedKVState,
        *,
        limbic_mode: str = "carried",
        modality_ids: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance the bounded-KV streamer by one content chunk `(B, C, D)`.

        `limbic_mode`:
          - `"carried"`: carry `state.limbic_state` continuously across chunks (live Organos).
          - `"zero"`: bypass Limbic (`delta = 0`, exact stock LFM3 StreamingLLM baseline).
          - `"reset_chunk"`: reset `state.limbic_state = None` BEFORE this chunk, then carry inside chunk.
        """
        if limbic_mode not in ("carried", "zero", "reset_chunk"):
            raise ValueError(f"limbic_mode must be 'carried', 'zero', or 'reset_chunk', got {limbic_mode!r}")

        if self.model.prepend_bos and not state.has_bos:
            self.prefill_bos(state, device=inputs_embeds.device, dtype=inputs_embeds.dtype)

        # 1. Frozen prefix layers 0..tap_layer
        h = self._run_layer_range(inputs_embeds, state, 0, self.model.tap_layer + 1, is_bos_step=False)

        # 2. Limbic read & theme projection (never sees BOS)
        if limbic_mode == "zero":
            proj = None
        else:
            if limbic_mode == "reset_chunk":
                state.limbic_state = None
            lim_kwargs: dict[str, Any] = {
                "compute_aux": False,
                "state": state.limbic_state,
                "return_state": True,
            }
            if valid_mask is not None:
                lim_kwargs["valid_mask"] = valid_mask
            if reset_mask is not None:
                lim_kwargs["reset_mask"] = reset_mask
            if modality_ids is not None:
                lim_kwargs["modality_ids"] = modality_ids
            theme, aux = self.model.limbic(h, **lim_kwargs)
            state.limbic_state = aux.get("state", None)
            proj = self.model.theme_proj(theme.to(self.model.theme_proj.weight.dtype))

        # 3. Frozen suffix layers tap_layer+1..L-1 with residual injection at (11, 14, 18)
        gates = self.model.site_gates()
        p_scale = self.model.port_scale.float()
        cur_layer = self.model.tap_layer + 1
        for k, inj_idx in enumerate(self.model.inject_layers):
            if inj_idx > cur_layer:
                h = self._run_layer_range(h, state, cur_layer, inj_idx, is_bos_step=False)
            if proj is not None:
                scale = (gates[k] * self.model.site_res_rms[k] * p_scale).float()
                h = h + (scale * proj.float()).to(dtype=h.dtype)
            cur_layer = inj_idx

        h = self._run_layer_range(h, state, cur_layer, self.backbone.num_hidden_layers, is_bos_step=False)
        state.content_tokens_seen += int(inputs_embeds.shape[1])
        return self.backbone.embedding_norm(h)

    @torch.no_grad()
    def forward_stream_embeds(
        self,
        inputs_embeds: torch.Tensor,
        *,
        chunk_size: int = 64,
        limbic_mode: str = "carried",
        limbic_reset_every: int = 512,
        modality_ids: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        swap_state_at: int | None = None,
        donor_limbic_state: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, BoundedKVState]:
        """Run a full sequence `(B, T, D)` through bounded-KV StreamingLLM in chunks of `chunk_size`.

        `limbic_mode`:
          - `"carried"`: carry Limbic state continuously across the whole stream.
          - `"zero"`: stock StreamingLLM (zero Limbic injection).
          - `"reset"`: keep continuous StreamingLLM KV cache, but reset Limbic state at every
            multiple of `limbic_reset_every` tokens (`512, 1024, 1536, ...`).
        """
        if limbic_mode not in ("carried", "zero", "reset"):
            raise ValueError(f"limbic_mode must be 'carried', 'zero', or 'reset', got {limbic_mode!r}")
        b, t_total, _ = inputs_embeds.shape
        state = self.init_state(b)
        if self.model.prepend_bos:
            self.prefill_bos(state, device=inputs_embeds.device, dtype=inputs_embeds.dtype)

        # Build chunk boundaries respecting `limbic_reset_every` and `swap_state_at` cleanly
        cuts = {0, t_total}
        if limbic_mode == "reset" and limbic_reset_every > 0:
            for pos in range(limbic_reset_every, t_total, limbic_reset_every):
                cuts.add(pos)
        if swap_state_at is not None and 0 < swap_state_at < t_total:
            cuts.add(int(swap_state_at))
        # Subdivide each interval into <= chunk_size steps
        sorted_cuts = sorted(cuts)
        spans: list[tuple[int, int]] = []
        for a, b_end in zip(sorted_cuts[:-1], sorted_cuts[1:]):
            for s in range(a, b_end, chunk_size):
                spans.append((s, min(b_end, s + chunk_size)))

        outputs: list[torch.Tensor] = []
        for s, e in spans:
            if swap_state_at is not None and s == swap_state_at and donor_limbic_state is not None:
                state.limbic_state = {k: v.clone() for k, v in donor_limbic_state.items()}
            if limbic_mode == "zero":
                step_mode = "zero"
            elif limbic_mode == "reset" and limbic_reset_every > 0 and s > 0 and (s % limbic_reset_every == 0):
                step_mode = "reset_chunk"
            else:
                step_mode = "carried"

            mm_c = modality_ids[:, s:e] if modality_ids is not None else None
            rm_c = reset_mask[:, s:e] if reset_mask is not None else None
            vm_c = valid_mask[:, s:e] if valid_mask is not None else None
            h_c = self.step_embeds(
                inputs_embeds[:, s:e, :],
                state,
                limbic_mode=step_mode,
                modality_ids=mm_c,
                reset_mask=rm_c,
                valid_mask=vm_c,
            )
            outputs.append(h_c)
        return torch.cat(outputs, dim=1), state

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_embeds: torch.Tensor,
        *,
        prompt_modality_ids: torch.Tensor | None = None,
        prompt_has_bos: bool = True,
        max_new_tokens: int = 64,
        eos_token_ids: tuple[int, ...] = (124900, 124895),
        limbic_mode: str = "carried",
    ) -> list[int]:
        """Exact single-example greedy decoding with bounded KV + Conv + Limbic state (for Bar 3 ASR/VQA).

        If `prompt_has_bos=True`, `prompt_embeds[:, :1, :]` is treated as BOS (prefilled without Limbic)
        and `prompt_embeds[:, 1:, :]` is processed as content; otherwise `prefill_bos()` is called first.
        """
        if prompt_embeds.shape[0] != 1:
            raise ValueError(f"generate_greedy expects batch_size=1, got {prompt_embeds.shape[0]}")
        dev = prompt_embeds.device
        dt = prompt_embeds.dtype
        state = self.init_state(1)

        if prompt_has_bos:
            # Run pos 0 directly as BOS sink (matches exact prompt BOS embedding)
            h_bos = self._run_layer_range(
                prompt_embeds[:, :1, :], state, 0, self.backbone.num_hidden_layers, is_bos_step=True
            )
            state.has_bos = True
            if prompt_embeds.shape[1] > 1:
                mm_p = prompt_modality_ids[:, 1:] if prompt_modality_ids is not None else None
                h_last = self.step_embeds(prompt_embeds[:, 1:, :], state, limbic_mode=limbic_mode, modality_ids=mm_p)
            else:
                h_last = self.backbone.embedding_norm(h_bos)
        else:
            if self.model.prepend_bos:
                self.prefill_bos(state, device=dev, dtype=dt)
            h_last = self.step_embeds(prompt_embeds, state, limbic_mode=limbic_mode, modality_ids=prompt_modality_ids)

        generated: list[int] = []
        eos_set = set(int(x) for x in eos_token_ids)
        mod_text = torch.full((1, 1), MODALITY_TEXT, device=dev, dtype=torch.long)

        for _ in range(int(max_new_tokens)):
            logits = self.backbone.lm_head(h_last[:, -1:, :]).float()
            next_id = int(logits.argmax(dim=-1).item())
            if next_id in eos_set:
                break
            generated.append(next_id)
            tok_emb = self.backbone.embed_tokens(torch.tensor([[next_id]], device=dev, dtype=torch.long)).to(dtype=dt)
            h_last = self.step_embeds(tok_emb, state, limbic_mode=limbic_mode, modality_ids=mod_text)

        return generated

    @torch.no_grad()
    def score_multimodal_stream(
        self,
        inputs_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        *,
        text_labels: torch.Tensor | None = None,
        audio_out_codes: torch.Tensor | None = None,
        audio_out_supervised: torch.Tensor | None = None,
        seg_len: int = 512,
        chunk_size: int = 64,
        limbic_mode: str = "carried",
        modality_ids: torch.Tensor | None = None,
        reset_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        deterministic_audio_mask: bool = True,
        audio_mask_seed: int = 0,
        swap_state_at: int | None = None,
        donor_limbic_state: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        """Score per-segment text NLL and deterministic MaskGIT speech-out `audio_loss` under StreamingLLM."""
        b_doc, t_total, _ = inputs_embeds.shape
        if t_total % seg_len != 0:
            raise ValueError(f"t_total ({t_total}) must be divisible by seg_len ({seg_len})")
        n_seg = t_total // seg_len

        h_all, state = self.forward_stream_embeds(
            inputs_embeds,
            chunk_size=chunk_size,
            limbic_mode=limbic_mode,
            limbic_reset_every=seg_len,
            modality_ids=modality_ids,
            reset_mask=reset_mask,
            valid_mask=valid_mask,
            swap_state_at=swap_state_at,
            donor_limbic_state=donor_limbic_state,
        )
        h_seg = h_all.reshape(b_doc * n_seg, seg_len, self.model.d_model)
        out: dict[str, Any] = {
            "max_cached_kv_len": state.max_cached_kv_len(),
            "limbic_state": state.limbic_state,
        }

        if text_labels is not None:
            tgt_seg = text_labels.reshape(b_doc * n_seg, seg_len).long()
            valid_txt = tgt_seg != -100
            l_sums = torch.zeros(b_doc * n_seg, device=h_all.device, dtype=torch.float32)
            l_cnts = torch.zeros(b_doc * n_seg, device=h_all.device, dtype=torch.float32)
            for r in range(b_doc * n_seg):
                vr = valid_txt[r]
                if vr.any():
                    logits_r = self.backbone.lm_head(h_seg[r, vr]).float()
                    ce_r = F.cross_entropy(logits_r, tgt_seg[r, vr], reduction="none")
                    l_sums[r] = ce_r.sum()
                    l_cnts[r] = vr.float().sum()
            out["doc_seg_text_loss_sum"] = l_sums.reshape(b_doc, n_seg).cpu()
            out["doc_seg_text_count"] = l_cnts.reshape(b_doc, n_seg).cpu()

        if (
            isinstance(self.model, Lfm3OmniOrganosLM)
            and audio_out_codes is not None
            and audio_out_codes.numel() > 0
        ):
            # Predict every `<|audio_out|>` at stream pos t > 0 from h_all[:, t - 1]
            ao_pos = input_ids == self.model.audio_out_token_id  # (B, T)
            has_pred = ao_pos.clone()
            has_pred[:, 0] = False
            pred_in_ao = has_pred[ao_pos]
            sup = (
                torch.ones(audio_out_codes.shape[0], device=audio_out_codes.device, dtype=torch.bool)
                if audio_out_supervised is None
                else audio_out_supervised.to(device=audio_out_codes.device, dtype=torch.bool)
            )
            keep_ao = pred_in_ao & sup
            if bool(keep_ao.any().item()):
                latents_all = h_all[has_pred.roll(-1, dims=1)]
                sup_among_pred = sup[pred_in_ao]
                latents = latents_all[sup_among_pred]
                codes_sup = audio_out_codes[keep_ao].to(device=h_all.device)
                frame_offsets = torch.nonzero(keep_ao, as_tuple=False).squeeze(-1)
                _, f_sums, f_cnts = self.model.depth_decoder.compute_audio_loss(
                    latents,
                    codes_sup,
                    deterministic=deterministic_audio_mask,
                    frame_offsets=frame_offsets,
                    seed=audio_mask_seed,
                )
                # Map each frame back to (b, seg_idx)
                coords = torch.nonzero(has_pred, as_tuple=False)[sup_among_pred]  # (N_sup, 2) -> (b, t)
                seg_idx = coords[:, 0] * n_seg + (coords[:, 1] // seg_len)
                seg_l_sum = torch.zeros(b_doc * n_seg, device=h_all.device, dtype=torch.float32)
                seg_c_sum = torch.zeros(b_doc * n_seg, device=h_all.device, dtype=torch.float32)
                seg_l_sum.index_add_(0, seg_idx, f_sums.detach())
                seg_c_sum.index_add_(0, seg_idx, f_cnts.detach())
                out["doc_seg_audio_loss_sum"] = seg_l_sum.reshape(b_doc, n_seg).cpu()
                out["doc_seg_audio_mask_count"] = seg_c_sum.reshape(b_doc, n_seg).cpu()
            else:
                out["doc_seg_audio_loss_sum"] = torch.zeros(b_doc, n_seg)
                out["doc_seg_audio_mask_count"] = torch.zeros(b_doc, n_seg)

        return out
