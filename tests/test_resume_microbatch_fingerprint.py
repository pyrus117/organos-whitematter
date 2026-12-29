"""Guard & contract tests for story `fix-resume-microbatch-fingerprint` (STORIES.md).

Fault class guarded:
    The staged-training resume fingerprint in `staged_train.run_staged_pretrain` is overly strict:
    `micro_batch_size` only controls gradient accumulation / memory footprint (provided it still
    divides `batch_size`) and does not alter the training math, yet changing it blocks resume
    (e.g. OOM recovery `--micro-8k 2 -> 1`).

Criterion 1 / Contract (a):
    Resuming `run_staged_pretrain` when ONLY `micro_batch_size` differs (in Stage 1, Stage 2,
    Stage 3, or across multiple stages; both increasing and decreasing while still dividing
    `batch_size`; including chained multi-resume and legacy checkpoints carrying `micro_batch_size`
    in `ck["stages"]`) MUST succeed, execute resumed microbatches at the new `micro_batch_size`,
    finish with the same `total_steps` and finite positive losses, and match an uninterrupted
    reference run within float32 accumulation tolerance when `kv_evict_train_frac=0.0` (as well as
    succeeding cleanly with finite losses and final eval under default `kv_evict_train_frac=0.12`).

Criterion 2 / Contract (b):
    Resuming `run_staged_pretrain` when any math-affecting stage field (`name`, `seq_len`,
    `tokens`, `batch_size`, `rope_base`, `long_frac`), the number or order of stages, or `seed`
    differs (alone or combined with a `micro_batch_size` change) MUST still raise `ValueError`
    without modifying or deleting the rolling checkpoint.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import shutil
from typing import Any, Iterator

import numpy as np
import pytest
import torch

from organos_wm_torch.config import get_preset_config
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.staged_train import PretrainStage, run_staged_pretrain
from organos_wm_torch.train import DOMAINS

TINY_1B_OVERRIDES: dict[str, Any] = dict(
    vocab_size=64,
    eot_id=0,
    seq_len=16,
    d_model=32,
    n_head=4,
    n_kv_head=2,
    head_dim=8,
    n_local_prelude=1,
    local_window=4,
    n_global_mid=1,
    n_loop_layers=1,
    n_loop_passes=2,
    trunk_ffn_dim=64,
    bigram_buckets=32,
    bigram_dim=16,
    limbic_n_fast=16,
    limbic_n_slow=32,
    limbic_lat_rank=8,
    limbic_theme_dim=16,
    limbic_query_rank=8,
    wm_num_channels=4,
    n_wide_cortex=2,
    wide_n_experts=5,
    wide_top_k=2,
    wide_expert_dim=16,
    wide_shared_dim=32,
    moe_chunk_tokens=16,
    ce_chunk_tokens=16,
    compute_dtype="float32",
    grad_checkpoint=False,
)

TINY_1B_NO_EVICT_OVERRIDES: dict[str, Any] = {
    **TINY_1B_OVERRIDES,
    "kv_evict_train_frac": 0.0,
}

BASE_SEED = 17
PRESET = "organos_wm_1b"


def _make_stages(
    micros: tuple[int, int, int] = (2, 2, 2),
) -> list[PretrainStage]:
    """Build a 3-stage (16 -> 32 -> 64) tiny schedule where every stage has batch_size=4 (divisors 1, 2, 4).

    Step counts: Stage 1 = 3 steps (1..3), Stage 2 = 3 steps (4..6), Stage 3 = 2 steps (7..8); total = 8 steps.
    """
    m1, m2, m3 = micros
    return [
        PretrainStage(
            name="stage1_16",
            seq_len=16,
            tokens=192,
            batch_size=4,
            micro_batch_size=m1,
            rope_base=50_000.0,
            long_frac=0.0,
        ),
        PretrainStage(
            name="stage2_32",
            seq_len=32,
            tokens=384,
            batch_size=4,
            micro_batch_size=m2,
            rope_base=2_000_000.0,
            long_frac=0.60,
        ),
        PretrainStage(
            name="stage3_64",
            seq_len=64,
            tokens=512,
            batch_size=4,
            micro_batch_size=m3,
            rope_base=2_000_000.0,
            long_frac=0.60,
        ),
    ]


def _build_tiny_staged_corpus(data_dir: Path, *, seed: int = 401) -> Path:
    """Write tiny 3-shard uint16 train shards + 5-domain val files (vocab_size=64, long docs len=96)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    vocab_size = int(TINY_1B_OVERRIDES["vocab_size"])

    for s_idx in range(3):
        parts: list[np.ndarray] = []
        for _ in range(14):
            parts.append(rng.integers(1, vocab_size, size=20, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        for _ in range(4):
            parts.append(rng.integers(1, vocab_size, size=96, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        np.concatenate(parts).tofile(data_dir / f"shard_{s_idx:04d}.bin")

    for d_idx, dom in enumerate(DOMAINS):
        vrng = np.random.default_rng(seed + 100 + d_idx)
        vparts: list[np.ndarray] = []
        for _ in range(24):
            vparts.append(vrng.integers(1, vocab_size, size=96, dtype=np.uint16))
            vparts.append(np.array([0], dtype=np.uint16))
        np.concatenate(vparts).tofile(data_dir / f"val_{dom}.bin")

    return data_dir


def _common_run_kw(
    data_dir: Path,
    *,
    stages: list[PretrainStage],
    seed: int = BASE_SEED,
    cfg_overrides: dict[str, Any] = TINY_1B_NO_EVICT_OVERRIDES,
    run_final_eval: bool = False,
) -> dict[str, Any]:
    return dict(
        preset=PRESET,
        data_dir=data_dir,
        stages=stages,
        peak_lr=0.002,
        warmup_steps=2,
        seed=seed,
        log_every=1,
        ckpt_every=0,
        compile_trunk=False,
        cfg_overrides=cfg_overrides,
        run_final_eval=run_final_eval,
    )


def _expected_microbatch_shapes(
    stages: list[PretrainStage],
    start_step: int,
    end_step: int,
) -> list[tuple[int, int]]:
    """Derive exact `(micro_batch_size, seq_len)` sequence executed for 0-indexed global steps `[start_step, end_step)`."""
    per_step_stage: list[PretrainStage] = []
    for st in stages:
        per_step_stage.extend([st] * st.steps)
    shapes: list[tuple[int, int]] = []
    for g in range(start_step, end_step):
        st = per_step_stage[g]
        accum = st.batch_size // st.micro_batch_size
        shapes.extend([(st.micro_batch_size, st.seq_len)] * accum)
    return shapes


@contextmanager
def _spy_microbatch_shapes(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[int, int]]]:
    """Non-mocking pass-through spy recording `(micro_batch_size, seq_len)` for every training forward pass."""
    orig_compute = OrganosWMModel.compute_loss_and_diags
    seen: list[tuple[int, int]] = []

    def _spy(self: OrganosWMModel, x: torch.Tensor, y: torch.Tensor, **kwargs: Any):
        if self.training:
            seen.append((int(x.shape[0]), int(x.shape[1])))
        return orig_compute(self, x, y, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(OrganosWMModel, "compute_loss_and_diags", _spy)
        yield seen


def _assert_history_matches_reference(
    res_resumed: dict[str, Any],
    res_ref: dict[str, Any],
    *,
    stop_after_step: int,
    loss_atol: float = 5e-4,
    gnorm_atol: float = 1e-2,
    gnorm_rtol: float = 2e-3,
) -> None:
    """Assert every step in `res_resumed` matches the uninterrupted reference within fp32 accumulation tolerance."""
    assert res_resumed["total_steps"] == res_ref["total_steps"] == 8
    assert res_resumed["skips"] == 0
    assert len(res_resumed["history"]) == len(res_ref["history"]) == 8

    for g, (rec_res, rec_ref) in enumerate(zip(res_resumed["history"], res_ref["history"], strict=True)):
        assert rec_res["step"] == rec_ref["step"] == g + 1
        assert rec_res["stage"] == rec_ref["stage"]
        assert rec_res["seq_len"] == rec_ref["seq_len"]
        assert rec_res["rope_base"] == pytest.approx(rec_ref["rope_base"])
        assert rec_res["lr"] == pytest.approx(rec_ref["lr"], abs=1e-9)
        assert rec_res["evict_frac"] == pytest.approx(rec_ref["evict_frac"], abs=1e-9)

        loss_val = float(rec_res["train_loss"])
        ref_loss = float(rec_ref["train_loss"])
        assert math.isfinite(loss_val) and loss_val > 0.0
        tol = 1e-6 if g < stop_after_step else loss_atol
        assert loss_val == pytest.approx(ref_loss, abs=tol), (
            f"Step {g + 1} train_loss drifted after micro_batch_size resume: got {loss_val:.6f}, ref {ref_loss:.6f}"
        )

        gnorm_val = float(rec_res["gnorm"])
        ref_gnorm = float(rec_ref["gnorm"])
        assert math.isfinite(gnorm_val)
        if g < stop_after_step:
            assert gnorm_val == pytest.approx(ref_gnorm, abs=1e-5, rel=1e-5)
        else:
            assert gnorm_val == pytest.approx(ref_gnorm, abs=gnorm_atol, rel=gnorm_rtol), (
                f"Step {g + 1} gnorm drifted after micro_batch_size resume: got {gnorm_val:.6f}, ref {ref_gnorm:.6f}"
            )


@pytest.fixture(autouse=True)
def _force_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(scope="module")
def shared_corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Read-only tiny multi-shard corpus + 5-domain val bins shared across module tests."""
    return _build_tiny_staged_corpus(tmp_path_factory.mktemp("staged_micro_corpus"), seed=401)


@pytest.fixture(scope="module")
def uninterrupted_ref_no_evict(
    shared_corpus: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Uninterrupted 8-step baseline (`micro=(2, 2, 2)`, `kv_evict_train_frac=0.0`) run on CPU."""
    orig_cuda = torch.cuda.is_available
    torch.cuda.is_available = lambda: False  # type: ignore[method-assign]
    try:
        out_dir = tmp_path_factory.mktemp("ref_no_evict")
        return run_staged_pretrain(
            out_dir=out_dir,
            resume=False,
            stop_after_step=None,
            **_common_run_kw(
                shared_corpus,
                stages=_make_stages((2, 2, 2)),
                cfg_overrides=TINY_1B_NO_EVICT_OVERRIDES,
                run_final_eval=False,
            ),
        )
    finally:
        torch.cuda.is_available = orig_cuda  # type: ignore[method-assign]


@pytest.fixture(scope="module")
def stage2_step5_checkpoint(
    shared_corpus: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Read-only step-5 (mid-Stage-2) rolling checkpoint saved with baseline `micro=(2, 2, 2)`, `seed=17`."""
    orig_cuda = torch.cuda.is_available
    torch.cuda.is_available = lambda: False  # type: ignore[method-assign]
    try:
        out_dir = tmp_path_factory.mktemp("ckpt_step5")
        run_staged_pretrain(
            out_dir=out_dir,
            resume=False,
            stop_after_step=5,
            **_common_run_kw(
                shared_corpus,
                stages=_make_stages((2, 2, 2)),
                cfg_overrides=TINY_1B_NO_EVICT_OVERRIDES,
                run_final_eval=False,
            ),
        )
        ckpt = out_dir / f"latest_staged_{PRESET}.pt"
        assert ckpt.exists()
        return ckpt
    finally:
        torch.cuda.is_available = orig_cuda  # type: ignore[method-assign]


# --------------------------------------------------------------------------- Contract (a): micro_batch_size change allowed


@pytest.mark.parametrize(
    "stop_after_step, resumed_micros",
    [
        pytest.param(1, (1, 2, 2), id="stage1_decrease_2_to_1"),
        pytest.param(1, (4, 2, 2), id="stage1_increase_2_to_4"),
        pytest.param(4, (2, 1, 2), id="stage2_decrease_2_to_1"),
        pytest.param(4, (2, 4, 2), id="stage2_increase_2_to_4"),
        pytest.param(7, (2, 2, 1), id="stage3_decrease_2_to_1"),
        pytest.param(7, (2, 2, 4), id="stage3_increase_2_to_4"),
        pytest.param(2, (1, 4, 1), id="multi_stage_mixed_from_stage1"),
        pytest.param(4, (4, 1, 4), id="past_active_future_stages_from_stage2"),
    ],
)
def test_resume_allows_micro_batch_size_change_and_matches_reference_fp32(
    shared_corpus: Path,
    uninterrupted_ref_no_evict: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_after_step: int,
    resumed_micros: tuple[int, int, int],
) -> None:
    """Criterion 1 / (a): changing only `micro_batch_size` (up/down, any/all stages) resumes and matches uninterrupted fp32 reference."""
    out_dir = tmp_path / "out"
    rolling_ckpt = out_dir / f"latest_staged_{PRESET}.pt"
    final_ckpt = out_dir / f"final_staged_{PRESET}_bf16.pt"
    results_json = out_dir / f"results_staged_{PRESET}.json"

    base_stages = _make_stages((2, 2, 2))
    res_partial = run_staged_pretrain(
        out_dir=out_dir,
        resume=True,
        stop_after_step=stop_after_step,
        **_common_run_kw(shared_corpus, stages=base_stages, cfg_overrides=TINY_1B_NO_EVICT_OVERRIDES),
    )
    assert len(res_partial["history"]) == stop_after_step
    assert rolling_ckpt.exists()
    assert not final_ckpt.exists()
    assert not results_json.exists()

    resumed_stages = _make_stages(resumed_micros)
    with _spy_microbatch_shapes(monkeypatch) as seen_mb_shapes:
        res_resumed = run_staged_pretrain(
            out_dir=out_dir,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(shared_corpus, stages=resumed_stages, cfg_overrides=TINY_1B_NO_EVICT_OVERRIDES),
        )

    assert not rolling_ckpt.exists(), "Completed resumed run must remove rolling checkpoint"
    assert final_ckpt.exists(), "Completed resumed run must write final bf16 checkpoint"
    assert results_json.exists(), "Completed resumed run must write results JSON"

    # Confirm the resumed microbatches actually executed at the NEW micro_batch_size (not silently restored from ckpt).
    expected_shapes = _expected_microbatch_shapes(resumed_stages, stop_after_step, 8)
    assert seen_mb_shapes == expected_shapes

    for st in resumed_stages:
        assert res_resumed["stages"][st.name]["micro_batch_size"] == st.micro_batch_size

    _assert_history_matches_reference(
        res_resumed,
        uninterrupted_ref_no_evict,
        stop_after_step=stop_after_step,
    )


def test_resume_allows_micro_batch_size_change_with_default_kv_evict_mid_stage1(
    shared_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 1 / (a): under default `kv_evict_train_frac=0.12`, mid-Stage-1 micro_batch_size resume succeeds cleanly with finite losses & final_val."""
    base_cfg = get_preset_config(PRESET, **TINY_1B_OVERRIDES)
    assert base_cfg.kv_evict_train_frac == pytest.approx(0.12)

    base_stages = _make_stages((2, 2, 2))
    out_s1 = tmp_path / "out_s1"
    run_staged_pretrain(
        out_dir=out_s1,
        resume=True,
        stop_after_step=1,
        **_common_run_kw(
            shared_corpus,
            stages=base_stages,
            cfg_overrides=TINY_1B_OVERRIDES,
            run_final_eval=True,
        ),
    )

    stages_s1 = _make_stages((1, 1, 2))
    with _spy_microbatch_shapes(monkeypatch) as seen_s1:
        res_s1 = run_staged_pretrain(
            out_dir=out_s1,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(
                shared_corpus,
                stages=stages_s1,
                cfg_overrides=TINY_1B_OVERRIDES,
                run_final_eval=True,
            ),
        )

    assert seen_s1 == _expected_microbatch_shapes(stages_s1, 1, 8)
    assert res_s1["total_steps"] == 8 and res_s1["skips"] == 0 and len(res_s1["history"]) == 8
    assert not (out_s1 / f"latest_staged_{PRESET}.pt").exists()
    assert (out_s1 / f"final_staged_{PRESET}_bf16.pt").exists()
    assert (out_s1 / f"results_staged_{PRESET}.json").exists()
    assert res_s1["history"][0]["evict_frac"] == pytest.approx(0.12)
    assert res_s1["history"][3]["evict_frac"] == pytest.approx(0.0)
    for rec in res_s1["history"]:
        assert math.isfinite(float(rec["train_loss"])) and float(rec["train_loss"]) > 0.0
    for dom in (*DOMAINS, "mean_5dom"):
        val_loss = float(res_s1["final_val"][dom])
        assert math.isfinite(val_loss) and val_loss > 0.0


def test_resume_allows_micro_batch_size_change_with_default_kv_evict_mid_stage2_matches_reference(
    shared_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 1 / (a): under default `kv_evict_train_frac=0.12`, mid-Stage-2 OOM-recovery resume matches uninterrupted reference & final_val."""
    base_cfg = get_preset_config(PRESET, **TINY_1B_OVERRIDES)
    assert base_cfg.kv_evict_train_frac == pytest.approx(0.12)

    base_stages = _make_stages((2, 2, 2))
    res_ref = run_staged_pretrain(
        out_dir=tmp_path / "ref_evict",
        resume=False,
        stop_after_step=None,
        **_common_run_kw(
            shared_corpus,
            stages=base_stages,
            cfg_overrides=TINY_1B_OVERRIDES,
            run_final_eval=True,
        ),
    )

    out_s2 = tmp_path / "out_s2"
    run_staged_pretrain(
        out_dir=out_s2,
        resume=True,
        stop_after_step=4,
        **_common_run_kw(
            shared_corpus,
            stages=base_stages,
            cfg_overrides=TINY_1B_OVERRIDES,
            run_final_eval=True,
        ),
    )

    stages_s2 = _make_stages((2, 1, 1))
    with _spy_microbatch_shapes(monkeypatch) as seen_s2:
        res_s2 = run_staged_pretrain(
            out_dir=out_s2,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(
                shared_corpus,
                stages=stages_s2,
                cfg_overrides=TINY_1B_OVERRIDES,
                run_final_eval=True,
            ),
        )

    assert seen_s2 == _expected_microbatch_shapes(stages_s2, 4, 8)
    assert not (out_s2 / f"latest_staged_{PRESET}.pt").exists()
    assert (out_s2 / f"final_staged_{PRESET}_bf16.pt").exists()
    _assert_history_matches_reference(res_s2, res_ref, stop_after_step=4)
    for dom in (*DOMAINS, "mean_5dom"):
        val_loss = float(res_s2["final_val"][dom])
        assert math.isfinite(val_loss) and val_loss > 0.0
        assert val_loss == pytest.approx(float(res_ref["final_val"][dom]), abs=1e-3)

    saved_json = json.loads((out_s2 / f"results_staged_{PRESET}.json").read_text(encoding="utf-8"))
    assert saved_json["total_steps"] == 8
    assert saved_json["stages"]["stage2_32"]["micro_batch_size"] == 1
    assert saved_json["stages"]["stage3_64"]["micro_batch_size"] == 1


def test_chained_multi_resume_changing_micro_batch_size_across_stages_matches_reference(
    shared_corpus: Path,
    uninterrupted_ref_no_evict: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 1 / (a): multiple consecutive interrupts/resumes with different `micro_batch_size` values match reference."""
    out_dir = tmp_path / "out_chained"

    # Segment 1: steps 1..2 with micro=(2, 2, 2)
    run_staged_pretrain(
        out_dir=out_dir,
        resume=True,
        stop_after_step=2,
        **_common_run_kw(shared_corpus, stages=_make_stages((2, 2, 2))),
    )

    # Segment 2: steps 3..5 with micro=(1, 4, 2)
    seg2_stages = _make_stages((1, 4, 2))
    with _spy_microbatch_shapes(monkeypatch) as seen_seg2:
        run_staged_pretrain(
            out_dir=out_dir,
            resume=True,
            stop_after_step=5,
            **_common_run_kw(shared_corpus, stages=seg2_stages),
        )
    assert seen_seg2 == _expected_microbatch_shapes(seg2_stages, 2, 5)
    assert (out_dir / f"latest_staged_{PRESET}.pt").exists()

    # Segment 3: steps 6..8 with micro=(4, 1, 1)
    seg3_stages = _make_stages((4, 1, 1))
    with _spy_microbatch_shapes(monkeypatch) as seen_seg3:
        res_final = run_staged_pretrain(
            out_dir=out_dir,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(shared_corpus, stages=seg3_stages),
        )
    assert seen_seg3 == _expected_microbatch_shapes(seg3_stages, 5, 8)
    assert not (out_dir / f"latest_staged_{PRESET}.pt").exists()
    _assert_history_matches_reference(res_final, uninterrupted_ref_no_evict, stop_after_step=2)


def test_resume_accepts_trunk_format_checkpoint_with_micro_batch_size_in_saved_stages(
    shared_corpus: Path,
    stage2_step5_checkpoint: Path,
    uninterrupted_ref_no_evict: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Criterion 1 / (a): pre-fix rolling checkpoints storing `micro_batch_size` inside `ck['stages']` resume cleanly."""
    out_dir = tmp_path / "out_legacy_ck"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_copy = out_dir / f"latest_staged_{PRESET}.pt"

    # Explicitly write the exact trunk checkpoint stage schema (`[asdict(st) for st in base_stages]`).
    ck = torch.load(stage2_step5_checkpoint, map_location="cpu", weights_only=False)
    ck["stages"] = [asdict(st) for st in _make_stages((2, 2, 2))]
    torch.save(ck, ckpt_copy)

    resumed_stages = _make_stages((2, 1, 4))
    with _spy_microbatch_shapes(monkeypatch) as seen:
        res = run_staged_pretrain(
            out_dir=out_dir,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(shared_corpus, stages=resumed_stages),
        )
    assert seen == _expected_microbatch_shapes(resumed_stages, 5, 8)
    assert not ckpt_copy.exists()
    _assert_history_matches_reference(res, uninterrupted_ref_no_evict, stop_after_step=5)


# --------------------------------------------------------------------------- Contract (b): math-affecting diffs still rejected


def _build_mismatched_resume_cases() -> list[Any]:
    """Build parametrized `(stages, seed)` mutations from the baseline step-5 checkpoint.

    Every mutated schedule is independently valid for `PretrainStage` and the tiny corpus
    (so pre-resume checks pass and ONLY the resume stage-plan / seed check can raise `ValueError`).
    """
    s1, s2, s3 = _make_stages((2, 2, 2))
    s4 = PretrainStage(
        name="stage4_64",
        seq_len=64,
        tokens=256,
        batch_size=4,
        micro_batch_size=2,
        rope_base=2_000_000.0,
        long_frac=0.60,
    )
    return [
        # --- name differs ---
        pytest.param([replace(s1, name="stage1_renamed"), s2, s3], BASE_SEED, id="name_stage1"),
        pytest.param([s1, replace(s2, name="stage2_renamed"), s3], BASE_SEED, id="name_stage2"),
        pytest.param([s1, s2, replace(s3, name="stage3_renamed")], BASE_SEED, id="name_stage3"),
        # --- seq_len differs (all <= 64 so corpus long docs len=96 still satisfy pool validation) ---
        pytest.param([replace(s1, seq_len=32), s2, s3], BASE_SEED, id="seq_len_stage1"),
        pytest.param([s1, replace(s2, seq_len=48), s3], BASE_SEED, id="seq_len_stage2"),
        pytest.param([s1, s2, replace(s3, seq_len=32)], BASE_SEED, id="seq_len_stage3"),
        # --- tokens differs (both step-changing and same-rounded-steps boundary) ---
        pytest.param([replace(s1, tokens=256), s2, s3], BASE_SEED, id="tokens_stage1"),
        pytest.param([s1, replace(s2, tokens=512), s3], BASE_SEED, id="tokens_stage2"),
        pytest.param([s1, replace(s2, tokens=385), s3], BASE_SEED, id="tokens_stage2_same_rounded_steps"),
        pytest.param([s1, s2, replace(s3, tokens=768)], BASE_SEED, id="tokens_stage3"),
        # --- batch_size differs (micro_batch_size stays 2 so ONLY batch_size changes) ---
        pytest.param([replace(s1, batch_size=2), s2, s3], BASE_SEED, id="batch_size_stage1_down"),
        pytest.param([s1, replace(s2, batch_size=2), s3], BASE_SEED, id="batch_size_stage2_down"),
        pytest.param([s1, replace(s2, batch_size=8), s3], BASE_SEED, id="batch_size_stage2_up"),
        pytest.param([s1, s2, replace(s3, batch_size=2)], BASE_SEED, id="batch_size_stage3_down"),
        # --- rope_base differs ---
        pytest.param([replace(s1, rope_base=10_000.0), s2, s3], BASE_SEED, id="rope_base_stage1"),
        pytest.param([s1, replace(s2, rope_base=500_000.0), s3], BASE_SEED, id="rope_base_stage2"),
        pytest.param([s1, s2, replace(s3, rope_base=1_000_000.0)], BASE_SEED, id="rope_base_stage3"),
        # --- long_frac differs ---
        pytest.param([replace(s1, long_frac=0.50), s2, s3], BASE_SEED, id="long_frac_stage1"),
        pytest.param([s1, replace(s2, long_frac=0.40), s3], BASE_SEED, id="long_frac_stage2"),
        pytest.param([s1, s2, replace(s3, long_frac=0.0)], BASE_SEED, id="long_frac_stage3"),
        # --- number / order of stages differs ---
        pytest.param([s1, s2], BASE_SEED, id="fewer_stages_3_to_2"),
        pytest.param([s1, s2, s3, s4], BASE_SEED, id="more_stages_3_to_4"),
        pytest.param([s1, s3, s2], BASE_SEED, id="stage_order_swapped"),
        # --- seed differs ---
        pytest.param([s1, s2, s3], BASE_SEED + 1, id="seed_changed_plus_1"),
        pytest.param([s1, s2, s3], 0, id="seed_changed_to_0"),
        # --- simultaneous valid micro_batch_size change + math-affecting change ---
        pytest.param(
            [s1, replace(s2, micro_batch_size=1, rope_base=500_000.0), s3],
            BASE_SEED,
            id="micro_change_plus_rope_base_mismatch",
        ),
        pytest.param(
            [s1, replace(s2, micro_batch_size=1, batch_size=2), s3],
            BASE_SEED,
            id="micro_change_plus_batch_size_mismatch",
        ),
        pytest.param(
            [s1, replace(s2, micro_batch_size=1), s3],
            BASE_SEED + 1,
            id="micro_change_plus_seed_mismatch",
        ),
        pytest.param(
            [s1, replace(s2, micro_batch_size=1)],
            BASE_SEED,
            id="micro_change_plus_fewer_stages",
        ),
    ]


@pytest.mark.parametrize("mutated_stages, mutated_seed", _build_mismatched_resume_cases())
def test_resume_rejects_math_affecting_stage_or_seed_mismatch(
    shared_corpus: Path,
    stage2_step5_checkpoint: Path,
    tmp_path: Path,
    mutated_stages: list[PretrainStage],
    mutated_seed: int,
) -> None:
    """Criterion 2 / (b): any diff in math-affecting stage fields, stage count/order, or seed raises ValueError on resume."""
    out_dir = tmp_path / "out_reject"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_copy = out_dir / f"latest_staged_{PRESET}.pt"
    shutil.copy2(stage2_step5_checkpoint, ckpt_copy)
    ckpt_bytes_before = ckpt_copy.read_bytes()

    # Sanity check: mutated schedule is strictly longer than the checkpoint step (5) so it would not short-circuit.
    assert sum(st.steps for st in mutated_stages) > 5

    with pytest.raises(ValueError, match=r"(?i)resume") as exc_info:
        run_staged_pretrain(
            out_dir=out_dir,
            resume=True,
            stop_after_step=None,
            **_common_run_kw(shared_corpus, stages=mutated_stages, seed=mutated_seed),
        )

    msg = str(exc_info.value).lower()
    assert "stage" in msg or "seed" in msg, f"Unexpected ValueError message: {exc_info.value!r}"
    assert ckpt_copy.exists() and ckpt_copy.read_bytes() == ckpt_bytes_before, (
        "Failed resume must leave the rolling checkpoint untouched on disk"
    )
    assert not (out_dir / f"final_staged_{PRESET}_bf16.pt").exists()
    assert not (out_dir / f"results_staged_{PRESET}.json").exists()
