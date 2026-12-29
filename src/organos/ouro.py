"""Pure-PyTorch ByteDance/Ouro-1.4B backbone + Organos Limbic graft (zero transformers dependency).

Implements Opus's Ouro-Organos design audit (notes/ouro_organos_design_audit_opus_2026-11-26.md):
  - Loads weights directly from `model.safetensors` (`strict=True`, `bfloat16`) with exact RoPE/SDPA.
  - Evaluates & trains by explicit UT pass index (`h_3` final pass CE, frozen `early_exit_gate`) to
    prevent both bf16 `cumsum` early-exit rounding and exit-gate weight gaming.
  - Records pre-injection `h_k` strictly before adding pass-boundary theme deltas (no `lm_head` bypass).
  - Scales pass-boundary injection relative to measured residual RMS:
        delta_k = 0.5 * tanh(a_k) * s_k * theme_proj(theme_ctx)
    with `a_k` zero-initialized so step 0 is bit-identical to frozen stock Ouro.
  - Supports segmented beyond-window streams: frozen Ouro runs independently on each `seg_len` segment
    (e.g. 4 x 512) while the Limbic graph runs continuously across the full `n_seg * seg_len` stream.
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

from organos.limbic import BaseLimbic


class OuroRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        xf = hidden_states.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * (xf * inv_rms).to(input_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def compute_ouro_rope(
    seq_len: int,
    head_dim: int,
    rope_theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class OuroDecoderLayer(nn.Module):
    """Exact ByteDance/Ouro decoder block: pre/post RMSNorm sandwich around MHA + SwiGLU MLP."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_head = num_attention_heads
        self.n_kv_head = num_key_value_heads
        self.head_dim = head_dim
        self.n_rep = num_attention_heads // num_key_value_heads

        self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.input_layernorm = OuroRMSNorm(hidden_size, eps=rms_norm_eps)
        self.input_layernorm_2 = OuroRMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = OuroRMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm_2 = OuroRMSNorm(hidden_size, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, d = hidden_states.shape
        residual = hidden_states
        h = self.input_layernorm(hidden_states)

        q = self.q_proj(h).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.n_kv_head, self.head_dim).transpose(1, 2)

        c = cos[None, None, :t, :]
        s = sin[None, None, :t, :]
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s

        if self.n_rep > 1:
            k = k[:, :, None, :, :].expand(b, self.n_kv_head, self.n_rep, t, self.head_dim).reshape(
                b, self.n_head, t, self.head_dim
            )
            v = v[:, :, None, :, :].expand(b, self.n_kv_head, self.n_rep, t, self.head_dim).reshape(
                b, self.n_head, t, self.head_dim
            )

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(b, t, d))
        hidden_states = residual + self.input_layernorm_2(attn_out)

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        mlp_out = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return residual + self.post_attention_layernorm_2(mlp_out)


class OuroBackbone(nn.Module):
    """Standalone pure-PyTorch ByteDance/Ouro model (exact match to safetensors checkpoint)."""

    def __init__(self, ouro_cfg: dict[str, Any]):
        super().__init__()
        self.ouro_cfg = dict(ouro_cfg)
        self.vocab_size = int(ouro_cfg["vocab_size"])
        self.hidden_size = int(ouro_cfg["hidden_size"])
        self.intermediate_size = int(ouro_cfg["intermediate_size"])
        self.num_hidden_layers = int(ouro_cfg["num_hidden_layers"])
        self.num_attention_heads = int(ouro_cfg["num_attention_heads"])
        self.num_key_value_heads = int(ouro_cfg.get("num_key_value_heads", self.num_attention_heads))
        self.head_dim = int(ouro_cfg.get("head_dim", self.hidden_size // self.num_attention_heads))
        self.rms_norm_eps = float(ouro_cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(ouro_cfg.get("rope_theta", 1_000_000.0))
        self.total_ut_steps = int(ouro_cfg.get("total_ut_steps", 4))

        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
        self.layers = nn.ModuleList(
            OuroDecoderLayer(
                self.hidden_size,
                self.intermediate_size,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.rms_norm_eps,
            )
            for _ in range(self.num_hidden_layers)
        )
        self.norm = OuroRMSNorm(self.hidden_size, eps=self.rms_norm_eps)
        self.early_exit_gate = nn.Linear(self.hidden_size, 1)
        self.lm_head = nn.Linear(self.hidden_size, self.vocab_size, bias=False)

        self._rope_cache: tuple[int, torch.device, torch.dtype, torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "OuroBackbone":
        from safetensors.torch import load_file

        model_path = Path(model_dir)
        cfg = json.loads((model_path / "config.json").read_text())
        with torch.device("meta"):
            model = cls(cfg)
        raw_sd = load_file(str(model_path / "model.safetensors"), device=str(device))
        remapped = {
            k.removeprefix("model.").replace(".self_attn.", ".").replace(".mlp.", "."): v.to(
                device=device, dtype=dtype
            )
            for k, v in raw_sd.items()
        }
        del raw_sd
        model.load_state_dict(remapped, strict=True, assign=True)
        del remapped
        return model

    def get_rope(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._rope_cache is None
            or self._rope_cache[0] < seq_len
            or self._rope_cache[1] != device
            or self._rope_cache[2] != dtype
        ):
            cos, sin = compute_ouro_rope(seq_len, self.head_dim, self.rope_theta, device, dtype)
            self._rope_cache = (seq_len, device, dtype, cos, sin)
        return self._rope_cache[3][:seq_len], self._rope_cache[4][:seq_len]

    def run_pass(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        use_checkpoint: bool = False,
    ) -> torch.Tensor:
        h = hidden_states
        for layer in self.layers:
            if use_checkpoint:
                h = checkpoint(layer, h, cos, sin, use_reentrant=False)
            else:
                h = layer(h, cos, sin)
        return self.norm(h)

    def forward_passes(
        self,
        input_ids: torch.Tensor,
        *,
        n_passes: int | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run explicit UT passes 0..n_passes-1, returning pre-injection normed hidden states and exit gates."""
        steps = self.total_ut_steps if n_passes is None else int(n_passes)
        h = self.embed_tokens(input_ids)
        cos, sin = self.get_rope(h.shape[1], h.device, h.dtype)
        hidden_list: list[torch.Tensor] = []
        gate_list: list[torch.Tensor] = []
        for _ in range(steps):
            h = self.run_pass(h, cos, sin, use_checkpoint=False)
            hidden_list.append(h)
            gate_list.append(self.early_exit_gate(h))
        return hidden_list, gate_list

    def expected_logits_fp32(
        self,
        hidden_list: list[torch.Tensor],
        gate_list: list[torch.Tensor],
    ) -> torch.Tensor:
        """Diagnostic-only exit-weighted logits computed strictly in fp32 (avoids bf16 cumsum rounding)."""
        remaining = torch.ones_like(gate_list[0].squeeze(-1), dtype=torch.float32)
        probs: list[torch.Tensor] = []
        for idx, g in enumerate(gate_list):
            lam = torch.sigmoid(g.squeeze(-1).float())
            if idx < len(gate_list) - 1:
                p_i = lam * remaining
                remaining = remaining * (1.0 - lam)
            else:
                p_i = remaining
            probs.append(p_i)
        expected = None
        for step_idx, h in enumerate(hidden_list):
            step_logits = self.lm_head(h).float()
            w = probs[step_idx].unsqueeze(-1)
            expected = step_logits * w if expected is None else expected + step_logits * w
        assert expected is not None
        return expected


class OuroOrganosLM(nn.Module):
    """Frozen Ouro-1.4B backbone with an Organos Limbic graft across segmented long-document streams.

    For each document stream of length `n_seg * seg_len` (e.g. 4 x 512 = 2,048):
      1. Frozen Ouro runs Pass `0..tap` independently on each `seg_len` segment under `torch.no_grad()`.
      2. The Limbic module runs continuously over the concatenated `(B_doc, n_seg * seg_len, d_model)`
         stream of `h_tap` states (full BPTT through Triton/PyTorch recurrence).
      3. The resulting `theme_ctx` is split back into segments and injected at the start of each
         remaining UT pass (`tap + 1 .. total_ut_steps - 1`) via:
             delta_k = 0.5 * tanh(pass_gate_raw[k]) * pass_res_rms[k] * theme_proj(theme_ctx)
      4. Final-pass CE loss is computed on `lm_head(h_final)` ONLY (pre-injection `h_final`, frozen gate).
    """

    def __init__(
        self,
        backbone: OuroBackbone,
        limbic: BaseLimbic,
        *,
        tap_pass: int = 0,
        pass_res_rms: list[float] | tuple[float, ...] | None = None,
        grad_checkpoint: bool = True,
        gate_cap: float = 0.5,
    ):
        super().__init__()
        if not (0 <= tap_pass < backbone.total_ut_steps - 1):
            raise ValueError(f"tap_pass ({tap_pass}) must be in [0, {backbone.total_ut_steps - 2}]")
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.limbic = limbic
        self.tap_pass = int(tap_pass)
        self.n_cond_passes = backbone.total_ut_steps - 1 - self.tap_pass
        self.grad_checkpoint = bool(grad_checkpoint)
        self.gate_cap = float(gate_cap)

        self.theme_proj = nn.Linear(limbic.theme_dim, backbone.hidden_size, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.theme_proj.weight, mean=0.0, std=1.0 / math.sqrt(limbic.theme_dim))
        self.pass_gate_raw = nn.Parameter(torch.zeros(self.n_cond_passes))
        # Fixed non-trainable scale putting 1/init_proj_rms outside theme_proj.weight so Muon's relative
        # step size on theme_proj stays identical across arms L, C2, and C1 (Opus F4 / R3.1).
        self.register_buffer("port_scale", torch.tensor(1.0, dtype=torch.float32))

        if pass_res_rms is None:
            rms_init = torch.ones(self.n_cond_passes, dtype=torch.float32)
        else:
            if len(pass_res_rms) != self.n_cond_passes:
                raise ValueError(
                    f"pass_res_rms length ({len(pass_res_rms)}) must match n_cond_passes ({self.n_cond_passes})"
                )
            rms_init = torch.tensor(pass_res_rms, dtype=torch.float32)
        self.register_buffer("pass_res_rms", rms_init)

    def train(self, mode: bool = True) -> "OuroOrganosLM":
        super().train(mode)
        # Keep frozen backbone strictly in eval mode
        self.backbone.eval()
        return self

    def pass_gates(self) -> torch.Tensor:
        return self.gate_cap * torch.tanh(self.pass_gate_raw.float())

    @torch.no_grad()
    def init_theme_proj_from_jspace(self, j_matrix: Any) -> dict[str, float]:
        """Initialize theme_proj onto top-`theme_dim` right singular vectors of J_{tap->final}.

        Rescaled by sqrt(d_model / theme_dim) so entry RMS == 1/sqrt(theme_dim) and Frobenius norm
        == sqrt(d_model), matching isotropic Gaussian init exactly for Muon step invariance (Opus F4).
        Consumes zero RNG state so Limbic init remains bit-identical to the isotropic baseline.
        """
        import numpy as np

        j_np = j_matrix.detach().float().cpu().numpy() if isinstance(j_matrix, torch.Tensor) else np.asarray(j_matrix)
        j_np = j_np.astype(np.float64, copy=False)
        d_out, d_in = self.theme_proj.weight.shape
        if j_np.ndim != 2 or j_np.shape[1] != d_out:
            raise ValueError(f"Expected j_matrix shape (K, {d_out}), got {j_np.shape}")
        if j_np.shape[0] < d_in:
            raise ValueError(f"j_matrix rank K={j_np.shape[0]} < theme_dim={d_in}")

        _, s, vt = np.linalg.svd(j_np, full_matrices=False)
        v_top = vt[:d_in].T  # (d_out, d_in), orthonormal columns
        scale = math.sqrt(float(d_out) / float(d_in))
        w_init = torch.from_numpy((v_top * scale).astype(np.float32)).to(
            device=self.theme_proj.weight.device, dtype=self.theme_proj.weight.dtype
        )
        self.theme_proj.weight.copy_(w_init)
        s2 = s * s
        energy_cap = float(s2[:d_in].sum() / max(float(s2.sum()), 1e-18))
        return {
            "jspace_init_energy_captured": energy_cap,
            "jspace_init_frobenius": float(self.theme_proj.weight.float().norm().item()),
            "jspace_init_entry_rms": float(self.theme_proj.weight.float().square().mean().sqrt().item()),
        }

    @torch.no_grad()
    def extract_tap_stream(self, idx: torch.Tensor, seg_len: int) -> torch.Tensor:
        """Compute frozen Pass `0..tap_pass` hidden states independently per segment -> (B_doc, T, D)."""
        b_doc, t_total = idx.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len
        idx_seg = idx.reshape(b_doc * n_seg, seg_len)
        h = self.backbone.embed_tokens(idx_seg)
        cos, sin = self.backbone.get_rope(seg_len, h.device, h.dtype)
        for _ in range(self.tap_pass + 1):
            h = self.backbone.run_pass(h, cos, sin, use_checkpoint=False)
        return h.reshape(b_doc, t_total, self.backbone.hidden_size)

    @torch.no_grad()
    def calibrate_port_and_theta(self, calib_docs: list[torch.Tensor], seg_len: int, n_iters: int = 3) -> dict[str, Any]:
        """Calibrate Limbic in_mean/theta quantiles and scale theme_proj to unit output RMS at init."""
        h_streams = [self.extract_tap_stream(doc, seg_len) for doc in calib_docs]
        # Batch same-shape calibration streams into one tensor for ~16x faster exact recurrence calibration
        if len(h_streams) > 1 and all(h.shape[1:] == h_streams[0].shape[1:] for h in h_streams):
            calib_batched = [torch.cat(h_streams, dim=0)]
        else:
            calib_batched = h_streams
        theta_stats = self.limbic.calibrate_theta(calib_batched, n_iters=n_iters)  # type: ignore[attr-defined]

        # Scale theme_proj so RMS(theme_proj(theme_ctx)) == 1.0 at typical firing strength (Opus T1)
        was_training = self.training
        self.eval()
        try:
            sq_sum = 0.0
            n_el = 0
            for hs in h_streams:
                th, _ = self.limbic(hs, compute_aux=False)
                proj = self.theme_proj(th.to(self.theme_proj.weight.dtype)).float()
                sq_sum += float(proj.square().sum().item())
                n_el += int(proj.numel())
            proj_rms = math.sqrt(max(sq_sum / max(1, n_el), 1e-12))
            if proj_rms > 1e-6:
                self.port_scale.fill_(1.0 / proj_rms)
            theta_stats["init_proj_rms_before_scale"] = proj_rms
            theta_stats["port_scale"] = float(self.port_scale.item())
        finally:
            # Ensure calibration leaves zero pending training accumulators (Opus F7)
            self.limbic._pending_fire_sum = None
            self.limbic._pending_tokens = 0
            if hasattr(self.limbic, "_pend_in_sum"):
                self.limbic._pend_in_sum = None
                self.limbic._pend_in_sq_sum = None
                self.limbic._pend_in_count = 0
            self.train(was_training)
        return theta_stats

    def forward_segments(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        seg_len: int = 512,
        compute_aux: bool = True,
        return_logits: bool = True,
        limbic_state: dict[str, torch.Tensor] | None = None,
        return_limbic_state: bool = False,
        disable_fast_lat: bool = False,
        disable_w_lat: bool = False,
        zero_theme: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, Any]]:
        """Run segmented Ouro + continuous Limbic stream, returning final-pass logits, loss, and aux."""
        b_doc, t_total = idx.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len

        # 1) Frozen Ouro Pass 0..tap_pass independently per segment (zero activation storage)
        with torch.no_grad():
            h_tap_stream = self.extract_tap_stream(idx, seg_len)  # (B_doc, T, D)

        # 2) Continuous Limbic pass across full document stream
        aux: dict[str, Any] = {}
        if zero_theme:
            theme_stream = torch.zeros(
                (b_doc, t_total, self.limbic.theme_dim),
                device=idx.device,
                dtype=h_tap_stream.dtype,
            )
        else:
            theme_stream, limbic_aux = self.limbic(
                h_tap_stream.detach(),
                idx,
                compute_aux=compute_aux,
                state=limbic_state,
                return_state=return_limbic_state,
                disable_fast_lat=disable_fast_lat,
                disable_w_lat=disable_w_lat,
            )
            if limbic_aux:
                aux.update(limbic_aux)

        # 3) Conditioned Ouro passes tap_pass+1 .. total_ut_steps-1 per segment
        h = h_tap_stream.detach().reshape(b_doc * n_seg, seg_len, self.backbone.hidden_size)
        proj_stream = self.theme_proj(theme_stream.to(self.theme_proj.weight.dtype))
        proj_seg = proj_stream.reshape(b_doc * n_seg, seg_len, self.backbone.hidden_size)
        gates = self.pass_gates()  # (n_cond_passes,) fp32 in (-0.5, +0.5)
        cos, sin = self.backbone.get_rope(seg_len, h.device, h.dtype)

        use_ckpt = self.grad_checkpoint and self.training
        inj_ratios: list[float] = []
        p_scale = self.port_scale.float()
        for k in range(self.n_cond_passes):
            scale = (gates[k] * self.pass_res_rms[k] * p_scale).float()
            delta = (scale * proj_seg.float()).to(dtype=h.dtype)
            if compute_aux:
                with torch.no_grad():
                    h_rms = h.detach().float().square().mean().sqrt().clamp_min(1e-8)
                    d_rms = delta.detach().float().square().mean().sqrt()
                    inj_ratios.append(float((d_rms / h_rms).item()))
            # Pre-injection h is never stored as output; injection enters pass k+1 cleanly
            h = h + delta
            h = self.backbone.run_pass(h, cos, sin, use_checkpoint=use_ckpt)

        if compute_aux:
            aux["pass_gates"] = [float(g.item()) for g in gates.detach()]
            aux["inj_rms_ratios"] = inj_ratios
            aux["inj_rms_ratio_mean"] = float(sum(inj_ratios) / max(1, len(inj_ratios)))

        # 4) Explicit final-pass logits only (fp32 CE, frozen early_exit_gate untouched)
        logits_seg = self.backbone.lm_head(h)  # (B_doc * n_seg, seg_len, V)
        logits = logits_seg.reshape(b_doc, t_total, self.backbone.vocab_size)

        loss = None
        if targets is not None:
            per_tok = F.cross_entropy(
                logits.float().reshape(-1, self.backbone.vocab_size),
                targets.reshape(-1),
                reduction="none",
            ).reshape(b_doc, n_seg, seg_len)
            loss = per_tok.mean()
            if compute_aux:
                with torch.no_grad():
                    doc_seg = per_tok.mean(dim=2)  # (B_doc, n_seg)
                    aux["seg_losses"] = [float(doc_seg[:, s].mean().item()) for s in range(n_seg)]
                    aux["doc_seg_losses"] = doc_seg.detach().cpu()
        return (logits if return_logits else None), loss, aux

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class OuroOraclePortLM(nn.Module):
    """Pre-Flight P2 Oracle Port: tests whether frozen Ouro's pass-boundary read port can use beyond-window context.

    Feeds a dense stateless adapter (`rms_norm(h_0) -> 1024 (SiLU) -> 256`) with `h_0_full` computed under
    FULL 2,048-token causal attention, then injects through the EXACT same pass-boundary port
    (`delta_k = 0.5 * tanh(a_k) * s_k * theme_proj(z)`) into the 512-window Passes 1..3 starting from `h_0_seg`.
    """

    def __init__(
        self,
        backbone: OuroBackbone,
        *,
        hidden_dim: int = 1024,
        theme_dim: int = 256,
        tap_pass: int = 0,
        pass_res_rms: list[float] | tuple[float, ...] | None = None,
        grad_checkpoint: bool = True,
        gate_cap: float = 0.5,
    ):
        super().__init__()
        if not (0 <= tap_pass < backbone.total_ut_steps - 1):
            raise ValueError(f"tap_pass ({tap_pass}) must be in [0, {backbone.total_ut_steps - 2}]")
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

        self.tap_pass = int(tap_pass)
        self.n_cond_passes = backbone.total_ut_steps - 1 - self.tap_pass
        self.grad_checkpoint = bool(grad_checkpoint)
        self.gate_cap = float(gate_cap)
        self.d_model = backbone.hidden_size
        self.theme_dim = int(theme_dim)

        self.register_buffer("in_mean", torch.zeros(self.d_model))
        self.register_buffer("in_mean_ready", torch.tensor(0, dtype=torch.long))
        self.w1 = nn.Linear(self.d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, self.theme_dim, bias=False)
        self.theme_proj = nn.Linear(self.theme_dim, self.d_model, bias=False)
        self.pass_gate_raw = nn.Parameter(torch.zeros(self.n_cond_passes))

        with torch.no_grad():
            nn.init.normal_(self.w1.weight, mean=0.0, std=1.0 / math.sqrt(self.d_model))
            nn.init.normal_(self.w2.weight, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
            nn.init.normal_(self.theme_proj.weight, mean=0.0, std=1.0 / math.sqrt(self.theme_dim))

        if pass_res_rms is None:
            rms_init = torch.ones(self.n_cond_passes, dtype=torch.float32)
        else:
            if len(pass_res_rms) != self.n_cond_passes:
                raise ValueError(
                    f"pass_res_rms length ({len(pass_res_rms)}) must match n_cond_passes ({self.n_cond_passes})"
                )
            rms_init = torch.tensor(pass_res_rms, dtype=torch.float32)
        self.register_buffer("pass_res_rms", rms_init)

    def train(self, mode: bool = True) -> "OuroOraclePortLM":
        super().train(mode)
        self.backbone.eval()
        return self

    def pass_gates(self) -> torch.Tensor:
        return self.gate_cap * torch.tanh(self.pass_gate_raw.float())

    @torch.no_grad()
    def init_theme_proj_from_jspace(self, j_matrix: Any) -> dict[str, float]:
        """Initialize theme_proj onto top-`theme_dim` right singular vectors of J_{tap->final}.

        Rescaled by sqrt(d_model / theme_dim) so entry RMS == 1/sqrt(theme_dim) and Frobenius norm
        == sqrt(d_model), matching isotropic Gaussian init exactly for Muon step invariance (Opus F4).
        Consumes zero RNG state so Limbic init remains bit-identical to the isotropic baseline.
        """
        import numpy as np

        j_np = j_matrix.detach().float().cpu().numpy() if isinstance(j_matrix, torch.Tensor) else np.asarray(j_matrix)
        j_np = j_np.astype(np.float64, copy=False)
        d_out, d_in = self.theme_proj.weight.shape
        if j_np.ndim != 2 or j_np.shape[1] != d_out:
            raise ValueError(f"Expected j_matrix shape (K, {d_out}), got {j_np.shape}")
        if j_np.shape[0] < d_in:
            raise ValueError(f"j_matrix rank K={j_np.shape[0]} < theme_dim={d_in}")

        _, s, vt = np.linalg.svd(j_np, full_matrices=False)
        v_top = vt[:d_in].T  # (d_out, d_in), orthonormal columns
        scale = math.sqrt(float(d_out) / float(d_in))
        w_init = torch.from_numpy((v_top * scale).astype(np.float32)).to(
            device=self.theme_proj.weight.device, dtype=self.theme_proj.weight.dtype
        )
        self.theme_proj.weight.copy_(w_init)
        s2 = s * s
        energy_cap = float(s2[:d_in].sum() / max(float(s2.sum()), 1e-18))
        return {
            "jspace_init_energy_captured": energy_cap,
            "jspace_init_frobenius": float(self.theme_proj.weight.float().norm().item()),
            "jspace_init_entry_rms": float(self.theme_proj.weight.float().square().mean().sqrt().item()),
        }

    @staticmethod
    def _rms_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)

    @torch.no_grad()
    def extract_tap_pair(self, idx: torch.Tensor, seg_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (h_tap_seg, h_tap_full), both shape (B_doc, T, D) under frozen Pass 0..tap_pass."""
        b_doc, t_total = idx.shape
        if t_total % seg_len != 0:
            raise ValueError(f"stream length {t_total} must be divisible by seg_len {seg_len}")
        n_seg = t_total // seg_len

        idx_seg = idx.reshape(b_doc * n_seg, seg_len)
        hs = self.backbone.embed_tokens(idx_seg)
        cos_s, sin_s = self.backbone.get_rope(seg_len, hs.device, hs.dtype)
        for _ in range(self.tap_pass + 1):
            hs = self.backbone.run_pass(hs, cos_s, sin_s, use_checkpoint=False)
        h_seg = hs.reshape(b_doc, t_total, self.d_model)

        hf = self.backbone.embed_tokens(idx)
        cos_f, sin_f = self.backbone.get_rope(t_total, hf.device, hf.dtype)
        for _ in range(self.tap_pass + 1):
            hf = self.backbone.run_pass(hf, cos_f, sin_f, use_checkpoint=False)
        return h_seg, hf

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
                self.theme_proj.weight.div_(proj_rms)
            return {"init_proj_rms_before_scale": proj_rms}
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
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        """Run 512-window Ouro Passes 1..3 conditioned on oracle adapter reading `source_mode` ('full', 'seg', 'zero')."""
        if source_mode not in ("full", "seg", "zero"):
            raise ValueError(f"source_mode must be 'full', 'seg', or 'zero', got {source_mode!r}")
        b_doc, t_total = idx.shape
        n_seg = t_total // seg_len

        with torch.no_grad():
            if source_mode == "full" and override_h_src is None:
                h_seg_stream, h_full_stream = self.extract_tap_pair(idx, seg_len)
                h_src = h_full_stream
            else:
                idx_seg = idx.reshape(b_doc * n_seg, seg_len)
                hs = self.backbone.embed_tokens(idx_seg)
                cos_s, sin_s = self.backbone.get_rope(seg_len, hs.device, hs.dtype)
                for _ in range(self.tap_pass + 1):
                    hs = self.backbone.run_pass(hs, cos_s, sin_s, use_checkpoint=False)
                h_seg_stream = hs.reshape(b_doc, t_total, self.d_model)
                h_src = override_h_src if override_h_src is not None else h_seg_stream

        if source_mode == "zero":
            proj_seg = torch.zeros(
                (b_doc * n_seg, seg_len, self.d_model), device=idx.device, dtype=torch.float32
            )
        else:
            z = self.encode_oracle(h_src.detach())
            proj_seg = self.theme_proj(z.to(self.theme_proj.weight.dtype)).reshape(b_doc * n_seg, seg_len, self.d_model)

        h = h_seg_stream.detach().reshape(b_doc * n_seg, seg_len, self.d_model)
        gates = self.pass_gates()
        cos, sin = self.backbone.get_rope(seg_len, h.device, h.dtype)
        use_ckpt = self.grad_checkpoint and self.training

        aux: dict[str, Any] = {}
        inj_ratios: list[float] = []
        for k in range(self.n_cond_passes):
            scale = (gates[k] * self.pass_res_rms[k]).float()
            delta = (scale * proj_seg.float()).to(dtype=h.dtype)
            if compute_aux:
                with torch.no_grad():
                    h_rms = h.detach().float().square().mean().sqrt().clamp_min(1e-8)
                    d_rms = delta.detach().float().square().mean().sqrt()
                    inj_ratios.append(float((d_rms / h_rms).item()))
            h = h + delta
            h = self.backbone.run_pass(h, cos, sin, use_checkpoint=use_ckpt)

        if compute_aux:
            aux["pass_gates"] = [float(g.item()) for g in gates.detach()]
            aux["inj_rms_ratios"] = inj_ratios
            aux["inj_rms_ratio_mean"] = float(sum(inj_ratios) / max(1, len(inj_ratios)))

        logits = self.backbone.lm_head(h).reshape(b_doc, t_total, self.backbone.vocab_size)
        loss = None
        if targets is not None:
            per_tok = F.cross_entropy(
                logits.float().reshape(-1, self.backbone.vocab_size),
                targets.reshape(-1),
                reduction="none",
            ).reshape(b_doc, n_seg, seg_len)
            loss = per_tok.mean()
            if compute_aux:
                with torch.no_grad():
                    doc_seg = per_tok.mean(dim=2)  # (B_doc, n_seg)
                    aux["seg_losses"] = [float(doc_seg[:, s].mean().item()) for s in range(n_seg)]
                    aux["doc_seg_losses"] = doc_seg.detach().cpu()
        return logits, loss, aux

    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
