"""Configuration & 250M-class scaling presets for PyTorch ROCm/CUDA Organos-WM."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class WMTorchConfig:
    # Vocabulary & context
    vocab_size: int = 32768
    eot_id: int = 0
    seq_len: int = 2048

    # Trunk geometry (250M-class default: D=768, 2 Local + 4 Mid + 2 Looped x 4 = 14 eff trunk + 2 Wide = 16 eff)
    d_model: int = 768
    n_head: int = 12
    n_kv_head: int = 4
    head_dim: int = 64
    attn_mode: str = "gqa"  # "gqa" | "msa2_shared_kv"
    msa2_rope_dim: int = 64  # rotary K/Q slice when attn_mode == "msa2_shared_kv"
    msa2_v_dim: int = 192  # rotary-free V slice (msa2_rope_dim + msa2_v_dim == head_dim = 256 -> 4 KiB / 16 FP8 tok)
    n_local_prelude: int = 2
    local_window: int = 256
    n_global_mid: int = 4
    n_loop_layers: int = 2
    n_loop_passes: int = 4
    trunk_ffn_dim: int = 2304  # 3x D SwiGLU
    rope_base: float = 50000.0  # 2K default (~1,931 usable tokens at head_dim=64); override to 2e6 for 8K/16K stages
    qk_gain_max: float = 4.0
    logit_softcap: float = 30.0
    rms_norm_eps: float = 1e-6

    # Lexical reflex: bigram hash embedding
    use_bigram_hash: bool = True
    bigram_buckets: int = 16384
    bigram_dim: int = 192

    # Post-Loop Critical Gated-LIF Limbic
    use_limbic: bool = True
    limbic_tap: str = "post_loop"  # "prelude" | "post_loop"
    limbic_mode: str = "gated_lif"  # "linear" | "gated_lif"
    limbic_kappa_bound: str = "clamp"  # "clamp" (legacy hard bound) | "smooth" (sigmoid bijection)
    limbic_n_fast: int = 384
    limbic_n_slow: int = 768
    limbic_lat_rank: int = 96
    limbic_theme_dim: int = 384
    limbic_query_rank: int = 96
    limbic_beta_min: float = 0.80
    limbic_beta_max: float = 0.9998  # ~5k-token half-life for T=2048+

    # WhiteMatter Cross-Layer KV Pool
    kv_mode: str = "cyclic_wm"  # "standard" | "ff_wm" | "cyclic_wm"
    wm_num_channels: int = 7  # k=7 out of 16 total eff layers = 56.25% KV cache reduction!
    wm_router_stride: int = 2
    wm_router_prior: float = 0.25
    wm_mix_norm_eps: float = 1e-4
    wm_cyclic_groups: int = 4  # T/g = 512 tokens/group -> saturates RX 9060 XT Tensor Cores!
    wm_nograd_passes: int = 1
    wm_grad_passes: int = 1
    wm_limbic_refresh: str = "pass"  # post_loop runs 1x outside cyclic loop anyway!

    # Wide Cortex: 2 layers OUTSIDE cyclic loop (runs 1x ONLY!)
    n_wide_cortex: int = 2
    wide_mode: str = "moe"  # "moe" | "dense_wide" | "uniform"
    wide_n_experts: int = 64  # Finer-grained 64 experts!
    wide_top_k: int = 8
    wide_expert_dim: int = 320  # 8*320=2560 routed + 1536 shared = 4096 active (~5.33x D)
    wide_shared_dim: int = 1536
    wide_dense_dim: int = 4096
    wide_use_wm_kv: bool = True
    moe_bias_lr: float = 0.005  # DeepSeek-V3 schedule (frozen at 80% steps)
    moe_chunk_tokens: int = 16384  # Fits in 10 GB VRAM on RX 9060 XT & stays 100x below gfx1200 2^19 GEMM bug!
    moe_cap_factor: float = 1.35  # >15 std above mean at 16k tokens -> 0% drop & 23% faster MoE bmm!

    # Synthetic mid-seq KV-eviction training (annealed to 0.0 over final 25% cooldown!)
    kv_evict_train_frac: float = 0.12
    kv_evict_anneal_start: float = 0.75

    # Semi-Autoregressive Block Diffusion (BD3-LM style; "none" for standard AR)
    diffusion_mode: str = "none"  # "none" | "block_mdlm"
    diffusion_block_size: int = 32
    diffusion_t_min: float = 0.05
    diffusion_t_max: float = 1.0

    # Closed-Loop Interoceptive Telemetry (1-step lagged self-state fed from Pass 1 -> Pass 2 & AR step t-1 -> t)
    use_interoception: bool = False
    intero_hidden_dim: int = 64

    # Compute & memory
    compute_dtype: str = "bfloat16"
    ce_chunk_tokens: int = 2048
    grad_checkpoint: bool = True

    @property
    def n_trunk_unique(self) -> int:
        return self.n_local_prelude + self.n_global_mid + self.n_loop_layers

    @property
    def n_trunk_effective(self) -> int:
        return self.n_local_prelude + self.n_global_mid + self.n_loop_layers * self.n_loop_passes

    @property
    def n_total_effective(self) -> int:
        return self.n_trunk_effective + self.n_wide_cortex

    @property
    def is_msa2_shared_kv(self) -> bool:
        return self.attn_mode == "msa2_shared_kv"

    @property
    def rope_dim(self) -> int:
        return int(self.msa2_rope_dim) if self.is_msa2_shared_kv else int(self.head_dim)

    @property
    def v_head_dim(self) -> int:
        return int(self.msa2_v_dim) if self.is_msa2_shared_kv else int(self.head_dim)

    def kv_bytes_per_token(self, dtype_bytes: int = 1) -> int:
        """Total stored KV cache bytes per token across all stored layers/channels at `dtype_bytes` (1=FP8, 2=BF16)."""
        if self.kv_mode == "standard":
            n_stored = self.n_total_effective
        else:
            n_stored = self.wm_num_channels + (0 if self.wide_use_wm_kv else self.n_wide_cortex)
        if self.is_msa2_shared_kv:
            return n_stored * self.n_kv_head * self.head_dim * int(dtype_bytes)
        return 2 * n_stored * self.n_kv_head * self.head_dim * int(dtype_bytes)

    def __post_init__(self) -> None:
        if self.limbic_kappa_bound not in ("clamp", "smooth"):
            raise ValueError(f"limbic_kappa_bound must be 'clamp' or 'smooth', got {self.limbic_kappa_bound!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WMTorchTrainConfig:
    seed: int = 0
    batch_size: int = 16  # 16 * 2048 = 32,768 tokens/step (matches R1-R4 exact batch tokens!)
    micro_batch_size: int = 2  # micro=2 x accum=8 -> fits 240M Apex+64exp comfortably in 15 GB!
    peak_lr: float = 0.003  # scaled gently from 0.004 (D=512) for D=768
    adam_mult: float = 0.5
    head_lr_mult: float = 0.5
    limbic_lr_mult: float = 1.0
    weight_decay: float = 0.035
    grad_clip: float = 1.0
    warmup_steps: int = 300
    min_lr_ratio: float = 0.0
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    total_steps: int = 15258  # 15,258 * 32,768 = 500.0M unique tokens!
    midpoint_eval_step: int = 7629  # 250.0M tokens midpoint!
    log_every: int = 100
    ckpt_every: int = 2500
    eval_batches_per_domain: int = 16  # 16 * 2 * 2048 * 4? No: 16 * 8 * 2048 = 262k tok/dom (fast & low-var)
    eval_batch_size: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS: dict[str, dict[str, Any]] = {
    # --- 230M-Class Apex + Finer-Grained 64-Expert Wide Cortex MoE (T=2048, 56.25% less KV!) ---
    "apex_250m_64exp": {
        "kv_mode": "cyclic_wm",
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 64,
        "wide_top_k": 8,
        "wide_expert_dim": 320,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- 215M-Class Apex + Finer-Grained 32-Expert Wide Cortex MoE (T=2048, 56.25% less KV!) ---
    "apex_250m_32exp": {
        "kv_mode": "cyclic_wm",
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 32,
        "wide_top_k": 8,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Matched 230M-Class Standard KV Control (100% KV, no Limbic, same 64-exp Wide Cortex!) ---
    "control_250m_64exp": {
        "kv_mode": "standard",
        "use_limbic": False,
        "wide_mode": "moe",
        "wide_n_experts": 64,
        "wide_top_k": 8,
        "wide_expert_dim": 320,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": False,
        "kv_evict_train_frac": 0.0,
    },
    # --- Matched 215M-Class Standard KV Control (100% KV, no Limbic, same 32-exp Wide Cortex!) ---
    "control_250m_32exp": {
        "kv_mode": "standard",
        "use_limbic": False,
        "wide_mode": "moe",
        "wide_n_experts": 32,
        "wide_top_k": 8,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": False,
        "kv_evict_train_frac": 0.0,
    },
    # --- 217M-Class Original Coarse 16-Expert Apex (Exact Iso-Param & Iso-FLOP vs apex_250m_64exp!) ---
    "apex_250m_16exp": {
        "kv_mode": "cyclic_wm",
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 2,
        "wide_expert_dim": 1280,  # 2*1280=2560 routed + 1536 shared = 4096 active; 16*1280 == 64*320 total params!
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- apex_250m_16exp with a shallower mid trunk (2) and deeper Wide Cortex (4); still 16 effective layers ---
    "apex_250m_16exp_mid2_w4": {
        "n_global_mid": 2,
        "n_wide_cortex": 4,
        "n_loop_layers": 2,
        "n_loop_passes": 4,
        "wm_num_channels": 7,
        "kv_mode": "cyclic_wm",
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 2,
        "wide_expert_dim": 1280,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Matched 215M-Class Coarse 16-Expert Standard KV Control (for reference) ---
    "control_250m_16exp": {
        "kv_mode": "standard",
        "use_limbic": False,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 2,
        "wide_expert_dim": 1280,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": False,
        "kv_evict_train_frac": 0.0,
    },
    # --- Fast Single-Pass Feedforward 230M-Class (for direct FF vs Apex scaling check if desired) ---
    "ff_250m_64exp": {
        "kv_mode": "ff_wm",
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 64,
        "wide_top_k": 8,
        "wide_expert_dim": 320,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Fast Single-Pass Feedforward 16-Expert (apex_250m_16exp geometry, ff_wm KV: 1 pass => zero AR parity gap) ---
    "ff_250m_16exp": {
        "kv_mode": "ff_wm",
        "wm_num_channels": 7,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 2,
        "wide_expert_dim": 1280,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Option A ~989M 1B: ff_wm KV (7 WM channels), Limbic, 24-expert Wide MoE (7168 B/tok KV) ---
    "organos_wm_1b": {
        "d_model": 1536,
        "n_head": 24,
        "n_kv_head": 4,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 256,
        "n_global_mid": 4,
        "n_loop_layers": 2,
        "n_loop_passes": 4,
        "trunk_ffn_dim": 4608,
        "kv_mode": "ff_wm",
        "wm_num_channels": 7,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_kappa_bound": "smooth",
        "limbic_n_fast": 512,
        "limbic_n_slow": 1024,
        "limbic_lat_rank": 128,
        "limbic_theme_dim": 512,
        "limbic_query_rank": 128,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 24,
        "wide_top_k": 2,
        "wide_expert_dim": 2816,
        "wide_shared_dim": 3072,
        "wide_use_wm_kv": True,
        "rope_base": 50000.0,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Matched 1B standard-KV control for organos_wm_1b (100% KV, 16384 B/tok, no Limbic) ---
    "control_wm_1b": {
        "d_model": 1536,
        "n_head": 24,
        "n_kv_head": 4,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 256,
        "n_global_mid": 4,
        "n_loop_layers": 2,
        "n_loop_passes": 4,
        "trunk_ffn_dim": 4608,
        "kv_mode": "standard",
        "use_limbic": False,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 24,
        "wide_top_k": 2,
        "wide_expert_dim": 2816,
        "wide_shared_dim": 3072,
        "wide_use_wm_kv": False,
        "rope_base": 50000.0,
        "kv_evict_train_frac": 0.0,
    },
    # --- Option A ~49.2M 50M scale-down: ff_wm KV (7 WM channels), smooth gated-LIF Limbic, 24-exp Wide MoE (3584 B/tok BF16 KV) ---
    "organos_wm_50m": {
        "seq_len": 2048,
        "d_model": 256,
        "n_head": 4,
        "n_kv_head": 2,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 256,
        "n_global_mid": 4,
        "n_loop_layers": 2,
        "n_loop_passes": 4,
        "trunk_ffn_dim": 768,
        "kv_mode": "ff_wm",
        "wm_num_channels": 7,
        "use_bigram_hash": True,
        "bigram_buckets": 16384,
        "bigram_dim": 64,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_kappa_bound": "smooth",
        "limbic_n_fast": 128,
        "limbic_n_slow": 256,
        "limbic_lat_rank": 32,
        "limbic_theme_dim": 128,
        "limbic_query_rank": 32,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9998,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 24,
        "wide_top_k": 2,
        "wide_expert_dim": 640,
        "wide_shared_dim": 512,
        "wide_use_wm_kv": True,
        "rope_base": 50000.0,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Matched 50M standard-KV control for organos_wm_50m (100% KV, 8192 B/tok BF16, no Limbic) ---
    "control_wm_50m": {
        "seq_len": 2048,
        "d_model": 256,
        "n_head": 4,
        "n_kv_head": 2,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 256,
        "n_global_mid": 4,
        "n_loop_layers": 2,
        "n_loop_passes": 4,
        "trunk_ffn_dim": 768,
        "kv_mode": "standard",
        "use_bigram_hash": True,
        "bigram_buckets": 16384,
        "bigram_dim": 64,
        "use_limbic": False,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 24,
        "wide_top_k": 2,
        "wide_expert_dim": 640,
        "wide_shared_dim": 512,
        "wide_use_wm_kv": False,
        "rope_base": 50000.0,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.0,
    },
    # --- 217M-Class Apex Block Diffusion (BD3-LM B=32, 56.25% WM KV cut, Prefix Critical LIF, 64-exp Wide MoE) ---
    "apex_250m_64exp_bd3": {
        "kv_mode": "ff_wm",
        "diffusion_mode": "block_mdlm",
        "diffusion_block_size": 32,
        "diffusion_t_min": 0.05,
        "diffusion_t_max": 1.0,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "wide_mode": "moe",
        "wide_n_experts": 64,
        "wide_top_k": 8,
        "wide_expert_dim": 320,
        "wide_shared_dim": 1536,
        "wide_use_wm_kv": True,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
    },
    # --- Stage-1 85M Apex Baseline (Exact Round-4 Geometry: D=512, T=1024, 16-exp Wide MoE, 58.3% KV cut) ---
    "apex_85m_base": {
        "seq_len": 1024,
        "d_model": 512,
        "n_head": 8,
        "n_kv_head": 4,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 128,
        "n_global_mid": 2,
        "n_loop_layers": 2,
        "n_loop_passes": 3,
        "trunk_ffn_dim": 1536,
        "rope_base": 10000.0,
        "bigram_dim": 128,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_n_fast": 256,
        "limbic_n_slow": 512,
        "limbic_lat_rank": 64,
        "limbic_theme_dim": 256,
        "limbic_query_rank": 64,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9993,
        "kv_mode": "cyclic_wm",
        "wm_num_channels": 5,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 4,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 8192,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "use_interoception": False,
    },
    # --- Stage-1 85M Apex + Closed-Loop Interoceptive Self-State Telemetry (Exact Iso-Param Pilot!) ---
    "apex_85m_intero": {
        "seq_len": 1024,
        "d_model": 512,
        "n_head": 8,
        "n_kv_head": 4,
        "head_dim": 64,
        "n_local_prelude": 2,
        "local_window": 128,
        "n_global_mid": 2,
        "n_loop_layers": 2,
        "n_loop_passes": 3,
        "trunk_ffn_dim": 1536,
        "rope_base": 10000.0,
        "bigram_dim": 128,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_n_fast": 256,
        "limbic_n_slow": 512,
        "limbic_lat_rank": 64,
        "limbic_theme_dim": 256,
        "limbic_query_rank": 64,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9993,
        "kv_mode": "cyclic_wm",
        "wm_num_channels": 5,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 4,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 8192,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "use_interoception": True,
    },
    # --- Stage-1 85M MiniMax MSA2 Shared-KV MQA (Standalone Per-Layer KV: 50% KV vs GQA, 4 KiB / 16 FP8 tok) ---
    "msa2_std_85m": {
        "seq_len": 1024,
        "d_model": 512,
        "n_head": 4,
        "n_kv_head": 1,
        "head_dim": 256,
        "attn_mode": "msa2_shared_kv",
        "msa2_rope_dim": 64,
        "msa2_v_dim": 192,
        "n_local_prelude": 2,
        "local_window": 128,
        "n_global_mid": 2,
        "n_loop_layers": 2,
        "n_loop_passes": 3,
        "trunk_ffn_dim": 1536,
        "rope_base": 10000.0,
        "bigram_dim": 128,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_n_fast": 256,
        "limbic_n_slow": 512,
        "limbic_lat_rank": 64,
        "limbic_theme_dim": 256,
        "limbic_query_rank": 64,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9993,
        "kv_mode": "standard",
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 4,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 8192,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "use_interoception": False,
    },
    # --- Stage-1 85M MiniMax MSA2 Shared-KV MQA Stacked with Cyclic WhiteMatter (20.8% KV = 4.8x cut!) ---
    "msa2_wm_85m": {
        "seq_len": 1024,
        "d_model": 512,
        "n_head": 4,
        "n_kv_head": 1,
        "head_dim": 256,
        "attn_mode": "msa2_shared_kv",
        "msa2_rope_dim": 64,
        "msa2_v_dim": 192,
        "n_local_prelude": 2,
        "local_window": 128,
        "n_global_mid": 2,
        "n_loop_layers": 2,
        "n_loop_passes": 3,
        "trunk_ffn_dim": 1536,
        "rope_base": 10000.0,
        "bigram_dim": 128,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_n_fast": 256,
        "limbic_n_slow": 512,
        "limbic_lat_rank": 64,
        "limbic_theme_dim": 256,
        "limbic_query_rank": 64,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9993,
        "kv_mode": "cyclic_wm",
        "wm_num_channels": 5,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 4,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 8192,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "use_interoception": False,
    },
    # --- Stage-1 85M MiniMax MSA2 Shared-KV MQA Stacked with 1-Pass Feedforward WhiteMatter (20.8% KV, 0% AR gap!) ---
    "msa2_ff_wm_85m": {
        "seq_len": 1024,
        "d_model": 512,
        "n_head": 4,
        "n_kv_head": 1,
        "head_dim": 256,
        "attn_mode": "msa2_shared_kv",
        "msa2_rope_dim": 64,
        "msa2_v_dim": 192,
        "n_local_prelude": 2,
        "local_window": 128,
        "n_global_mid": 2,
        "n_loop_layers": 2,
        "n_loop_passes": 3,
        "trunk_ffn_dim": 1536,
        "rope_base": 10000.0,
        "bigram_dim": 128,
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "limbic_n_fast": 256,
        "limbic_n_slow": 512,
        "limbic_lat_rank": 64,
        "limbic_theme_dim": 256,
        "limbic_query_rank": 64,
        "limbic_beta_min": 0.80,
        "limbic_beta_max": 0.9993,
        "kv_mode": "ff_wm",
        "wm_num_channels": 5,
        "n_wide_cortex": 2,
        "wide_mode": "moe",
        "wide_n_experts": 16,
        "wide_top_k": 4,
        "wide_expert_dim": 512,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "moe_chunk_tokens": 8192,
        "kv_evict_train_frac": 0.12,
        "kv_evict_anneal_start": 0.75,
        "use_interoception": False,
    },
}


def get_preset_config(name: str, **overrides: Any) -> WMTorchConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {tuple(PRESETS)}")
    cfg = replace(WMTorchConfig(), **PRESETS[name])
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg


SEMANTIC_RESUME_FIELDS: tuple[str, ...] = (
    "limbic_kappa_bound",
    "limbic_mode",
    "limbic_tap",
    "kv_mode",
    "attn_mode",
    "wide_mode",
    "wide_use_wm_kv",
    "diffusion_mode",
    "use_limbic",
    "use_bigram_hash",
    "use_interoception",
    "logit_softcap",
    "qk_gain_max",
)


def validate_resume_cfg(saved_cfg: dict[str, Any] | WMTorchConfig, active_cfg: WMTorchConfig) -> None:
    """Validate that checkpoint `saved_cfg` matches `active_cfg` on all semantic resume fields.

    Keys absent from a legacy `saved_cfg` dict take the dataclass default. Raises ValueError naming
    every mismatched field.
    """
    saved = saved_cfg.to_dict() if isinstance(saved_cfg, WMTorchConfig) else saved_cfg
    defaults = WMTorchConfig()
    mismatches = []
    for name in SEMANTIC_RESUME_FIELDS:
        saved_val = saved.get(name, getattr(defaults, name))
        active_val = getattr(active_cfg, name)
        if saved_val != active_val:
            mismatches.append(f"{name}: checkpoint={saved_val!r}, active={active_val!r}")
    if mismatches:
        raise ValueError(
            "Cannot resume: checkpoint config differs from active config on semantic fields ("
            + "; ".join(mismatches)
            + "). Resuming would misinterpret the saved weights."
        )
