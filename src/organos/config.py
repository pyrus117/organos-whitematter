"""Configuration dataclasses for Organos experiments."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    arch: str = "flat"            # "flat" (Step 0); later: "lif_surrogate", "hebbian_oja", "hybrid"
    vocab: int = 8192             # 8192 for FineWeb-Edu BPE; 256 for byte-level H-Net
    ctx: int = 512                # context length (tokens or bytes)
    d_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    mlp_mult: int = 4
    act: str = "leaky2"           # "leaky2" (LeakyReLU(0.5)^2) or "gelu"
    softcap: float = 15.0         # 0.0 disables logit softcapping
    rope_base: float = 10000.0
    tie_embeddings: bool = False
    # Attention sharpness & hybrid local/global schedule (Opus pre-scale audit #1 + Nate local->global variation)
    qk_gain_max: float = 0.0          # 0.0 = legacy fixed QK-norm; >1.0 (e.g. 3.0) = bounded per-head gain in (0.5, max)
    qk_gain_global_only: bool = False # True applies learnable QK gain only to full-global attention layers
    local_attn_window: int = 0        # 0 = full causal all layers; >0 (e.g. 128) = sliding window for layers < full_attn_from
    full_attn_from: int = 0           # first layer index using full global causal attention when local_attn_window > 0
    # Split-Cortex Looped Core (Step 6, Inkling 2 Mini style: prelude -> looped core x K -> coda)
    loop_passes: int = 1          # 1 = standard sequential Cortex; >1 repeats middle core blocks
    loop_prelude: int = 2         # Prelude blocks run once before the looped core (used when loop_passes > 1)
    loop_coda: int = 2            # Coda blocks run once after the looped core (used when loop_passes > 1)
    loop_anchor: str = "gated"    # Cross-pass integration: "gated" (Inkling prelude-anchored) or "residual" (plain LoopGPT)
    # Limbic layer (Step 1 Mode A / Step 2 Mode B) and H-Net dynamic chunking (Step 3)
    theme_dim: int = 0            # > 0 enables gated theme conditioning inside Cortex blocks
    limbic_nodes: int = 0
    limbic_mode: str = "none"     # "none", "mode_a", "mode_b"
    limbic_micro_hidden: int = 128  # Mode B: hidden width of each threshold-woken specialist micro-net
    limbic_micro_input: str = "token"  # Mode B micro-net input: "token", "ema", or "token_and_ema"
    limbic_micro_ema_decay: float = 0.90  # Causal leaky EMA decay for Mode B multi-token micro-net input
    limbic_decay: float = 0.85      # Fallback single decay if decay_min == decay_max
    limbic_decay_min: float = 0.85  # Multi-timescale fast end (e.g. 0.60 -> ~1.4-tok half-life)
    limbic_decay_max: float = 0.85  # Multi-timescale slow end (e.g. 0.999 -> ~693-tok half-life)
    limbic_decay_param: str = "sigmoid"  # "sigmoid" (legacy, <=0.984) or "log" (1 - exp(ell), up to 0.9995)
    limbic_nuclei: int = 1          # 1 = legacy dense (M, M) W_lat; >1 = G block-diagonal nuclei (G, M/G, M/G)
    limbic_stateless: bool = False  # Control C1: u_t = inp_t (no leaky recurrence, no W_lat, no fast_lat)
    limbic_reset_every: int = 0     # Control C2: >0 resets limbic recurrence/fast_lat every N tokens (e.g. 512)
    limbic_channel_norm: bool = False  # Optional per-channel running-std divisor before routing (if outlier channels >25%)
    limbic_threshold: float = 0.5
    limbic_target_rate: float = 0.04
    limbic_lateral_scale: float = 0.5
    limbic_reset_scale: float = 0.5
    limbic_persist_mode: bool = False  # F1/F2 carry fix: reset_scale=0, (1-beta)-scaled recurrent lat, read-time spread only
    limbic_fast_nodes: int = 0         # DualPathLeakyLimbic: stateless nonlinear fast nodes (n_slow = limbic_nodes - fast)
    limbic_query_rank: int = 64        # DualPathLeakyLimbic: low-rank context-query gate bottleneck (0 disables gate)
    limbic_homeo_lr: float = 0.01
    limbic_hebb_lr: float = 0.05
    limbic_wta_k: int = 1           # Hebbian competitive WTA winners per token (0 = no competition)
    limbic_repel: float = 0.05      # Hebbian anti-correlation push when pairwise cosine > 0.25
    limbic_center: float = 0.99     # Hebbian running-mean input centering momentum (0.0 disables)
    limbic_detach_input: bool = False  # Detach x into entire limbic module (Blocks 0..k-1 / embed protected)
    limbic_detach_router: bool = False  # Detach x only into recurrent w_in router (lets Mode B micro-nets train early Cortex)
    limbic_layer: int = 0           # Cortex block index after which limbic runs (0 = Layer 0 embed; 2 = mid-Cortex)
    limbic_fast_decay: float = 0.9
    limbic_fast_scale: float = 0.25
    limbic_fast_every: int = 1      # Update interval (tokens) for Hybrid fast_lat (1=per-token; 8=phrase-chunked Triton fast path)
    limbic_surrogate_alpha: float = 4.0
    chunking: str = "none"        # "none", "hnet_1stage"
    hnet_d_byte: int = 256        # byte-level encoder/decoder width
    hnet_byte_heads: int = 4
    hnet_byte_attn: bool = True   # True = Step 3 attention+conv byte block; False = Step 6B local conv+MLP only
    hnet_byte_kernel: int = 4     # causal depthwise conv kernel size inside byte blocks
    hnet_byte_mlp_mult: int = 2   # MLP expansion ratio inside byte blocks
    hnet_residual_proj: bool = False  # False = Step 3 identity skip; True = zero-init Linear(d_byte, d_byte) skip
    hnet_enc_layers: int = 2
    hnet_dec_layers: int = 2
    hnet_target_ratio: float = 4.0
    hnet_ratio_weight: float = 0.03
    hnet_router_homeo_lr: float = 0.0   # > 0 enables homeostatic shifted-cosine sigmoid router (tau_cos buffer)
    hnet_router_beta: float = 4.0       # sigmoid slope for homeostatic cosine router
    hnet_router_ema_decay: float = 0.10 # EMA smoothing for homeostatic boundary-rate tracker
    hnet_ratio_per_seq: bool = False    # True computes H-Net ratio_loss per sequence before batch mean
    hnet_max_chunks: int = 0            # > 0 enforces strictly causal per-sequence chunk cap (GeneZip safety fuse)


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str = "data"
    train_file: str = "train.bin"
    val_file: str = "val.bin"
    tokenizer_file: str = "tokenizer.json"
    dtype: str = "uint16"         # "uint16" (BPE tokens) or "uint8" (raw bytes for H-Net)
    tokens: int = 40_000_000      # total training tokens (or bytes)
    batch: int = 32               # global sequences per optimizer step
    micro: int = 16               # micro-batch sequences per forward/backward pass
    optimizer: str = "adamw"      # "adamw" or "muon"
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    lr_schedule: str = "cosine"   # "cosine" (legacy) or "wsd" (warmup-stable-decay)
    decay_ratio: float = 0.10     # WSD final cooldown fraction of total_steps (0.0 = pure stable trunk)
    decay_steps: int | None = None  # Optional explicit WSD cooldown step count (overrides decay_ratio)
    sample_mode: str = "random"   # "random" (legacy with-replacement) or "epoch" (shuffled non-overlapping windows)
    init_from: str | None = None  # Optional ckpt.pt path to load weights/buffers from (e.g. WSD cooldown branch)
    adam_mult: float = 1.0        # AdamW LR multiplier when optimizer == "muon"
    limbic_lr_mult: float = 1.0   # Optional gentler LR multiplier for limbic.* parameters
    micro_lr_mult: float | None = None  # Optional dedicated LR multiplier for limbic.micro_bank.* (None = limbic_lr_mult)
    micro_muon: bool = False      # Optimize 3D Mode B MicroNetBank weights with BatchedMuon3D instead of AdamW
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 200
    eval_every: int = 500
    eval_tokens: int = 1_048_576  # ~1M validation tokens (2048 windows @ ctx 512)
    ckpt_every: int = 500
    milestone_every: int = 0      # Optional non-overwriting ckpt_stepXXXXXX.pt interval (0 = disabled)
    log_every: int = 25
    precision: str = "bf16"       # "bf16", "fp16", or "fp32"
    compile_model: bool = False
    tf32: bool = True             # Enable TF32 matmuls on NVIDIA CUDA (no-op on CPU/ROCm)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "step0_flat"
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text())
    return ExperimentConfig(
        name=raw.get("name", Path(path).stem),
        model=ModelConfig(**raw.get("model", {})),
        train=TrainConfig(**raw.get("train", {})),
    )
