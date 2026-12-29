"""Configuration & locked 4-arm shootout presets for Organos-WM v1."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any


@dataclass(frozen=True)
class WMConfig:
    # Vocabulary & context
    vocab_size: int = 32768
    eot_id: int = 0
    seq_len: int = 1024

    # Trunk geometry: 2 Local Prelude + 2 Global Mid + 2 Looped Core x R = 4 + 2R effective layers
    d_model: int = 512
    n_head: int = 8
    n_kv_head: int = 4
    head_dim: int = 64
    n_local_prelude: int = 2
    local_window: int = 128
    n_global_mid: int = 2
    n_loop_layers: int = 2
    n_loop_passes: int = 3
    trunk_ffn_dim: int = 1536  # 3x SwiGLU
    rope_base: float = 10000.0
    qk_gain_max: float = 4.0  # raised from 3.0 per Step 9 L1 saturation
    logit_softcap: float = 30.0
    rms_norm_eps: float = 1e-6

    # Optional lexical reflex: bigram hash embedding (connectome-lm Stage 2A/2M)
    use_bigram_hash: bool = True
    bigram_buckets: int = 16384
    bigram_dim: int = 128

    # Organos DualPathLeakyLimbic (tapped after Local Prelude L1 or post-loop L5)
    use_limbic: bool = True
    limbic_tap: str = "prelude"  # "prelude" (after L1 -> primes trunk + wide) | "post_loop" (after L5 -> primes wide)
    limbic_mode: str = "linear"  # "linear" (static beta scan) | "gated_lif" (content-gated decay + soft-LIF + lateral cascade)
    limbic_kappa_bound: str = "clamp"  # "clamp" (legacy hard bound) | "smooth" (sigmoid bijection)
    limbic_n_fast: int = 256
    limbic_n_slow: int = 512
    limbic_lat_rank: int = 64  # low-rank lateral coupling for gated_lif avalanche cascades
    limbic_theme_dim: int = 256
    limbic_query_rank: int = 64
    limbic_beta_min: float = 0.80
    limbic_beta_max: float = 0.9993

    # WhiteMatter Cross-Layer KV Pool
    # kv_mode: "standard" | "ff_wm" (1x feedforward 0..l) | "cyclic_wm" (all-to-all cyclic Gauss-Seidel)
    kv_mode: str = "cyclic_wm"
    wm_num_channels: int = 5  # k=5 -> 50% of 10-layer trunk KV (58.3% total reduction incl. Wide Cortex)
    wm_router_stride: int = 2
    wm_router_prior: float = 0.25
    wm_mix_norm_eps: float = 1e-4
    wm_cyclic_groups: int = 8
    wm_nograd_passes: int = 1
    wm_grad_passes: int = 2
    wm_limbic_refresh: str = "group"  # "group" (exact Gauss-Seidel) | "pass" (1x per pass, faster)

    # Wide Cortex: 2 layers OUTSIDE cyclic loop (runs 1x ONLY!)
    n_wide_cortex: int = 2
    wide_mode: str = "moe"  # "moe" | "dense_wide" (8x SwiGLU) | "uniform" (3x trunk SwiGLU)
    wide_n_experts: int = 16
    wide_top_k: int = 4
    wide_expert_dim: int = 512  # 4 * 512 = 2048 routed active + 1024 shared = 3072 (6x D active, 18x D total)
    wide_shared_dim: int = 1024
    wide_dense_dim: int = 3072  # matched 6x D active FFN width when wide_mode == "dense_wide"
    wide_use_wm_kv: bool = True  # read converged WM KV channels (0 extra KV cache!) on WM arms
    moe_bias_lr: float = 1e-3  # DeepSeek-V3 aux-free load-balancing bias step (bump to 1e-2 in Round 2!)

    # Adaptive test-time loop supervision (0.0 = off; e.g. 0.2 adds aux CE on loop pass R-1)
    aux_loop_loss_weight: float = 0.0
    # Fraction of training sequences with a synthetic mid-seq KV eviction cut (Limbic carries across!)
    kv_evict_train_frac: float = 0.0
    kv_evict_anneal_start: float = 0.75

    # Precision & compute
    compute_dtype: str = "bfloat16"
    ce_chunk_tokens: int = 2048

    @property
    def n_trunk_unique(self) -> int:
        return self.n_local_prelude + self.n_global_mid + self.n_loop_layers

    @property
    def n_trunk_effective(self) -> int:
        return self.n_local_prelude + self.n_global_mid + self.n_loop_layers * self.n_loop_passes

    @property
    def n_total_effective(self) -> int:
        return self.n_trunk_effective + self.n_wide_cortex

    def kv_bytes_per_token(self, dtype_bytes: int = 1) -> int:
        """Total stored KV cache bytes per token across all stored layers/channels at `dtype_bytes` (1=FP8, 2=BF16)."""
        if self.kv_mode == "standard":
            n_stored = self.n_total_effective
        else:
            n_stored = self.wm_num_channels + (0 if self.wide_use_wm_kv else self.n_wide_cortex)
        return 2 * n_stored * self.n_kv_head * self.head_dim * int(dtype_bytes)

    def __post_init__(self) -> None:
        if self.limbic_kappa_bound not in ("clamp", "smooth"):
            raise ValueError(f"limbic_kappa_bound must be 'clamp' or 'smooth', got {self.limbic_kappa_bound!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


try:
    import jax as _jax

    _jax.tree_util.register_pytree_node(WMConfig, lambda cfg: ((), cfg), lambda cfg, _: cfg)
except ImportError:
    pass


@dataclass(frozen=True)
class WMTrainConfig:
    seed: int = 0
    batch_size: int = 32  # 32 * 1024 = 32,768 tokens/step
    peak_lr: float = 0.004
    adam_mult: float = 0.5
    head_lr_mult: float = 0.5
    limbic_lr_mult: float = 1.0
    weight_decay: float = 0.035  # Step 8B winner
    grad_clip: float = 1.0
    warmup_steps: int = 200
    min_lr_ratio: float = 0.0  # Step 7B straight-to-zero linear decay
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    muon_ns_dtype: str = "bfloat16"
    wall_clock_minutes: float = 15.0  # equal-wall-clock budget per arm (post-compile)
    equal_token_mark: int = 120_000_000  # shared equal-token checkpoint evaluated mid-run
    fixed_steps: int | None = None  # if set, overrides wall-clock calibration for strict equal-token shootout!
    max_steps: int = 20000
    log_every: int = 100
    eval_batches_per_domain: int = 32  # 32 * 32 * 1024 = 1.05M tokens/domain fast & low-variance

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ARM_PRESETS: dict[str, dict[str, Any]] = {
    "control": {
        "use_limbic": False,
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
    },
    "arm_a": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
    },
    "arm_b": {
        "use_limbic": True,
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
    },
    "arm_c": {
        "use_limbic": False,
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
    },
    # --- Round 2A: Honest Fixed-MoE Control + Fixed Limbic/WM + Fast Cyclic + Deep Limbic + KV Compression ---
    "r2_control_fixed": {
        "use_limbic": False,
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.02,
    },
    "r2_arm_a_fixed": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
        "kv_evict_train_frac": 0.0,
    },
    "r2_arm_a_evict": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
        "kv_evict_train_frac": 0.25,
    },
    "r2_fast_cyclic": {
        "use_limbic": True,
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "wm_limbic_refresh": "pass",
        "moe_bias_lr": 0.02,
        "kv_evict_train_frac": 0.0,
    },
    "r2_deep_limbic": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
        "kv_evict_train_frac": 0.0,
    },
    "r2_full_cache_ff": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wm_num_channels": 10,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
    },
    "r2_extreme_kv3": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wm_num_channels": 3,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
    },
    # --- Round 2B: Wide Cortex Geometry & Adaptive Loop Scaling ---
    "r2_uniform": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_mode": "uniform",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
    },
    "r2_wide_dense": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_mode": "dense_wide",
        "wide_dense_dim": 3072,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
    },
    "r2_wide_32exp": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_mode": "moe",
        "wide_n_experts": 32,
        "wide_top_k": 8,
        "wide_expert_dim": 256,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.02,
    },
    "r2_adaptive_loop": {
        "use_limbic": True,
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "aux_loop_loss_weight": 0.2,
        "moe_bias_lr": 0.02,
    },
    # --- Round 2B: Un-normed u_seq + DeepSeek-V3 Cooldown-Frozen MoE (0.005 -> 0 @ 80%) + Wide Geometry ---
    "r2b_control_ds3": {
        "use_limbic": False,
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.005,
    },
    "r2b_deep_ff": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r2b_deep_cyclic": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "wm_limbic_refresh": "pass",
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r2b_uniform": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "ff_wm",
        "wide_mode": "uniform",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
    },
    "r2b_wide_dense": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "ff_wm",
        "wide_mode": "dense_wide",
        "wide_dense_dim": 3072,
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
    },
    "r2b_wide_32exp_loop": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "kv_mode": "ff_wm",
        "wide_mode": "moe",
        "wide_n_experts": 32,
        "wide_top_k": 8,
        "wide_expert_dim": 256,
        "wide_shared_dim": 1024,
        "wide_use_wm_kv": True,
        "aux_loop_loss_weight": 0.15,
        "moe_bias_lr": 0.005,
    },
    # --- Round 3A: Strict Equal-Token Intelligence Shootout + Critical Gated-LIF Limbic ---
    "r3_control": {
        "use_limbic": False,
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.005,
    },
    "r3_std_deeplimbic": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "linear",
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r3_ff_deeplimbic": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "linear",
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r3_cyclic_deeplimbic": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "linear",
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "wm_limbic_refresh": "pass",
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r3_ff_critical_lif": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "kv_mode": "ff_wm",
        "wide_use_wm_kv": True,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r3_std_critical_lif": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "kv_mode": "standard",
        "wide_use_wm_kv": False,
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    # --- Round 3B: Apex Synthesis (Fast Cyclic WhiteMatter + Critical Gated-LIF Limbic!) ---
    "r3b_apex_cyclic_lif": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "wm_limbic_refresh": "pass",
        "moe_bias_lr": 0.005,
        "kv_evict_train_frac": 0.12,
    },
    "r3b_apex_cyclic_lif_clean": {
        "use_limbic": True,
        "limbic_tap": "post_loop",
        "limbic_mode": "gated_lif",
        "kv_mode": "cyclic_wm",
        "wide_use_wm_kv": True,
        "wm_cyclic_groups": 4,
        "wm_nograd_passes": 1,
        "wm_grad_passes": 1,
        "wm_limbic_refresh": "pass",
        "moe_bias_lr": 0.005,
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
}


SEMANTIC_RESUME_FIELDS: tuple[str, ...] = (
    "limbic_kappa_bound",
    "limbic_mode",
    "limbic_tap",
    "kv_mode",
    "wide_mode",
    "wide_use_wm_kv",
    "use_limbic",
    "use_bigram_hash",
    "logit_softcap",
    "qk_gain_max",
    "eot_id",
    "local_window",
    "d_model",
    "n_head",
    "n_kv_head",
    "head_dim",
    "n_local_prelude",
    "n_global_mid",
    "n_loop_layers",
    "n_loop_passes",
    "trunk_ffn_dim",
    "bigram_buckets",
    "bigram_dim",
    "limbic_n_fast",
    "limbic_n_slow",
    "limbic_lat_rank",
    "limbic_theme_dim",
    "limbic_query_rank",
    "n_wide_cortex",
    "wide_n_experts",
    "wide_top_k",
    "wide_expert_dim",
    "wide_shared_dim",
    "wide_dense_dim",
    "wm_num_channels",
    "vocab_size",
)


def validate_resume_cfg(saved_cfg: dict[str, Any] | WMConfig, active_cfg: WMConfig) -> None:
    """Validate semantic parameter-interpretation fields before loading a checkpoint."""
    defaults = WMConfig().to_dict()
    saved_dict = saved_cfg.to_dict() if isinstance(saved_cfg, WMConfig) else dict(saved_cfg)
    active_dict = active_cfg.to_dict()
    mismatches: list[str] = []
    for field in SEMANTIC_RESUME_FIELDS:
        saved_val = saved_dict.get(field, defaults[field])
        active_val = active_dict[field]
        if saved_val != active_val:
            mismatches.append(f"{field}: checkpoint={saved_val!r} != active={active_val!r}")
    if mismatches:
        raise ValueError("Checkpoint config mismatch on semantic fields: " + "; ".join(mismatches))


def get_arm_config(arm: str, **overrides: Any) -> WMConfig:
    if arm not in ARM_PRESETS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {tuple(ARM_PRESETS)}")
    cfg = replace(WMConfig(), **ARM_PRESETS[arm])
    if overrides:
        cfg = replace(cfg, **overrides)
    return cfg
