"""Acceptance tests for story `multishard-staged-trainer` (STORIES.md).

Criterion 1: `MultiShardStream` discovers sorted `shard_*.bin` uint16 files (1 or N shards),
    exposes total token length, per-shard metadata, and intra-/cross-shard `read_slice`,
    and raises `FileNotFoundError` / `ValueError` / `IndexError` on missing, empty, odd-byte,
    or out-of-bounds reads.
Criterion 2: `ReservedLongDocPool` scans EOT-delimited documents per shard (never gluing across
    shard boundaries), deterministically partitions documents into strictly disjoint `long` and
    `short` pools before Stage 1, packs short docs separated by `eot_id` with zero overlap against
    reserved long docs, samples long/mixed 60/40 batches coherently, and validates error paths.
Criterion 3: `PretrainStage`, `default_wm1b_stages`, `run_staged_pretrain`, and `main` implement
    the `18.5B @ 2K -> 1.0B @ 8K -> 0.5B @ 16K` (`524,288` tok/step, `60/40`, `50k -> 2M` RoPE)
    schedule on one continuous `lr_schedule_wsd` curve, switch `model.cfg` `seq_len` and `rope_base`
    at stage boundaries, anneal `kv_evict_train_frac` over `75%->100%` of Stage 1 (`0.0` later),
    freeze MoE bias at `80%` of Stage 1 (`0.0` later), and expose the full CLI.
Criterion 4: Tiny CPU end-to-end 3-stage (`16 -> 32 -> 64`) multi-shard pretraining run interrupts
    mid-Stage-2, resumes cleanly from rolling checkpoint to match the uninterrupted run, switches
    `rope_base` at the stage boundary, removes the rolling checkpoint on completion, and writes
    valid `results_staged_*_.json` + loadable `final_staged_*_bf16.pt`.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from organos_wm_torch import staged_train
from organos_wm_torch.config import get_preset_config
from organos_wm_torch.long_context import load_weights_from_final_bf16
from organos_wm_torch.model import OrganosWMModel
from organos_wm_torch.optim import lr_schedule_wsd
from organos_wm_torch.staged_train import (
    MultiShardStream,
    PretrainStage,
    ReservedLongDocPool,
    default_wm1b_stages,
    run_staged_pretrain,
)
from organos_wm_torch.train import DOMAINS, compute_kv_evict_frac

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
    wide_n_experts=5,  # 5 does not divide 128 routed slots/step -> moe_bias updates are guaranteed non-zero when active
    wide_top_k=2,
    wide_expert_dim=16,
    wide_shared_dim=32,
    moe_chunk_tokens=16,
    ce_chunk_tokens=16,
    compute_dtype="float32",
    grad_checkpoint=False,
)


def _write_uint16_shard(path: Path, tokens: list[int] | np.ndarray) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.uint16)
    arr.tofile(path)
    return arr


def _build_disjoint_id_multishard_dir(
    data_dir: Path,
    *,
    n_short_per_shard: int = 8,
    short_len: int = 12,
    n_long_per_shard: int = 2,
    long_len: int = 100,
    n_shards: int = 3,
    eot_id: int = 0,
) -> Path:
    """Write `n_shards` uint16 shards with disjoint contiguous token ID ranges per document.

    - Short doc `k` uses contiguous IDs `[10 + k*20, 10 + k*20 + short_len)` (all strictly `< 1000`).
    - Long doc `j` uses contiguous IDs `[1000 + j*200, 1000 + j*200 + long_len)` (all `>= 1000`).
    Any adjacent non-EOT tokens `(a, b)` inside a valid slice therefore satisfy `b == a + 1`, and
    short vs long document membership is unambiguously observable from token values alone.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    short_idx = 0
    long_idx = 0
    for s_idx in range(n_shards):
        parts: list[np.ndarray] = []
        for _ in range(n_short_per_shard):
            base = 10 + short_idx * 20
            parts.append(np.arange(base, base + short_len, dtype=np.uint16))
            parts.append(np.array([eot_id], dtype=np.uint16))
            short_idx += 1
        for _ in range(n_long_per_shard):
            base = 1000 + long_idx * 200
            parts.append(np.arange(base, base + long_len, dtype=np.uint16))
            parts.append(np.array([eot_id], dtype=np.uint16))
            long_idx += 1
        np.concatenate(parts).tofile(data_dir / f"shard_{s_idx:04d}.bin")
    return data_dir


def _build_tiny_vocab_staged_corpus(
    data_dir: Path,
    *,
    vocab_size: int = 64,
    n_shards: int = 3,
    short_docs_per_shard: int = 14,
    short_len: int = 20,
    long_docs_per_shard: int = 1,
    long_len: int = 72,
    disjoint_vocab_split: int | None = None,
    include_val: bool = True,
    seed: int = 101,
) -> Path:
    """Write tiny multi-shard uint16 train shards (and optional 5-domain val bins) within `vocab_size`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    s_lo, s_hi = (1, disjoint_vocab_split) if disjoint_vocab_split is not None else (1, vocab_size)
    l_lo, l_hi = (disjoint_vocab_split, vocab_size) if disjoint_vocab_split is not None else (1, vocab_size)

    for s_idx in range(n_shards):
        parts: list[np.ndarray] = []
        for _ in range(short_docs_per_shard):
            parts.append(rng.integers(s_lo, s_hi, size=short_len, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        for _ in range(long_docs_per_shard):
            parts.append(rng.integers(l_lo, l_hi, size=long_len, dtype=np.uint16))
            parts.append(np.array([0], dtype=np.uint16))
        np.concatenate(parts).tofile(data_dir / f"shard_{s_idx:04d}.bin")

    if include_val:
        for d_idx, dom in enumerate(DOMAINS):
            vrng = np.random.default_rng(seed + 100 + d_idx)
            vparts: list[np.ndarray] = []
            # 24 docs * 96 tokens + 24 EOTs = 2328 tokens (> 8 * 64 + 1 for load_val_windows at seq_len=64)
            for _ in range(24):
                vparts.append(vrng.integers(1, vocab_size, size=96, dtype=np.uint16))
                vparts.append(np.array([0], dtype=np.uint16))
            np.concatenate(vparts).tofile(data_dir / f"val_{dom}.bin")
    return data_dir


def _assert_adjacent_non_eot_contiguous(seq: np.ndarray, eot_id: int = 0) -> None:
    """Verify every adjacent non-EOT token pair `(a, b)` in a 1D sequence satisfies `b == a + 1`."""
    for idx in range(len(seq) - 1):
        a = int(seq[idx])
        b = int(seq[idx + 1])
        if a != eot_id and b != eot_id:
            assert b == a + 1, f"Non-contiguous non-EOT transition ({a} -> {b}) at pos {idx}: docs glued without EOT"


def _assert_intervals_disjoint(
    a_starts: np.ndarray,
    a_ends: np.ndarray,
    b_starts: np.ndarray,
    b_ends: np.ndarray,
) -> None:
    """Assert zero overlap between any `[as, ae)` in A and any `[bs, be)` in B."""
    for a_s, a_e in zip(a_starts.tolist(), a_ends.tolist()):
        for b_s, b_e in zip(b_starts.tolist(), b_ends.tolist()):
            assert a_e <= b_s or b_e <= a_s, f"Intervals [{a_s}, {a_e}) and [{b_s}, {b_e}) overlap!"


# --------------------------------------------------------------------------- Criterion 1: MultiShardStream


def test_multishard_stream_single_shard_metadata_and_slice_reads(tmp_path: Path) -> None:
    """Criterion 1: single uint16 shard preserves full uint16 range as int64 and supports boundary/empty slices."""
    tokens = np.array(
        [0, 1, 2, 100, 1000, 32767, 32768, 40000, 65534, 65535, 7, 8, 9, 10, 11, 12, 13],
        dtype=np.uint16,
    )
    shard0 = tmp_path / "shard_0000.bin"
    _write_uint16_shard(shard0, tokens)

    stream = MultiShardStream(tmp_path)
    assert stream.num_shards == 1
    assert stream.shard_paths == [shard0]
    assert stream.shard_lengths == [17]
    assert stream.shard_offsets == [0]
    assert len(stream) == 17

    full = stream.read_slice(0, 17)
    assert full.dtype == np.int64 and full.shape == (17,)
    assert np.array_equal(full, tokens.astype(np.int64))
    assert int(full[6]) == 32768 and int(full[9]) == 65535  # unsigned uint16, never sign-wrapped int16

    mid = stream.read_slice(5, 5)
    assert mid.dtype == np.int64 and mid.shape == (5,)
    assert np.array_equal(mid, np.array([32767, 32768, 40000, 65534, 65535], dtype=np.int64))

    last_tok = stream.read_slice(16, 1)
    assert last_tok.dtype == np.int64 and np.array_equal(last_tok, np.array([13], dtype=np.int64))

    for zero_start in (0, 8, 17):
        empty = stream.read_slice(zero_start, 0)
        assert empty.dtype == np.int64 and empty.shape == (0,)


def test_multishard_stream_discovers_sorted_shards_ignores_nonmatching_and_custom_pattern(tmp_path: Path) -> None:
    """Criterion 1: discovers sorted `shard_*.bin` ignoring unrelated files, and honors custom `pattern`."""
    # Intentionally write shards out of lexicographical order alongside non-matching files.
    s2 = _write_uint16_shard(tmp_path / "shard_0002.bin", [20, 21, 22, 23, 24])
    s0 = _write_uint16_shard(tmp_path / "shard_0000.bin", [0, 1, 2, 3, 4, 5, 6])
    s1 = _write_uint16_shard(tmp_path / "shard_0001.bin", list(range(7, 20)))
    _write_uint16_shard(tmp_path / "val_fineweb.bin", [99, 98, 97])
    (tmp_path / "notes.txt").write_text("not a shard", encoding="utf-8")
    custom = _write_uint16_shard(tmp_path / "custom_00.bin", [500, 501, 502, 503])

    stream = MultiShardStream(tmp_path)
    assert stream.num_shards == 3
    assert stream.shard_paths == [
        tmp_path / "shard_0000.bin",
        tmp_path / "shard_0001.bin",
        tmp_path / "shard_0002.bin",
    ]
    assert stream.shard_lengths == [7, 13, 5]
    assert stream.shard_offsets == [0, 7, 20]
    assert len(stream) == 25
    expected_all = np.concatenate([s0, s1, s2]).astype(np.int64)
    assert np.array_equal(stream.read_slice(0, 25), expected_all)

    custom_stream = MultiShardStream(tmp_path, pattern="custom_*.bin")
    assert custom_stream.num_shards == 1
    assert custom_stream.shard_paths == [tmp_path / "custom_00.bin"]
    assert len(custom_stream) == 4
    assert np.array_equal(custom_stream.read_slice(0, 4), custom.astype(np.int64))


def test_multishard_stream_reads_within_and_across_two_and_three_shard_boundaries(tmp_path: Path) -> None:
    """Criterion 1: `read_slice` returns exact `int64` slices within, at, and spanning 2 or 3 shards."""
    s0 = _write_uint16_shard(tmp_path / "shard_0000.bin", np.arange(0, 7, dtype=np.uint16))
    s1 = _write_uint16_shard(tmp_path / "shard_0001.bin", np.arange(7, 20, dtype=np.uint16))
    s2 = _write_uint16_shard(tmp_path / "shard_0002.bin", np.arange(20, 25, dtype=np.uint16))
    truth = np.concatenate([s0, s1, s2]).astype(np.int64)

    stream = MultiShardStream(tmp_path)
    cases = [
        (0, 4),    # inside shard 0
        (0, 7),    # exact shard 0
        (7, 13),   # exact shard 1
        (20, 5),   # exact shard 2
        (9, 6),    # inside shard 1
        (21, 3),   # inside shard 2
        (5, 5),    # straddles shard 0 -> shard 1
        (6, 2),    # exact 1+1 across shard 0 -> shard 1
        (18, 5),   # straddles shard 1 -> shard 2
        (19, 2),   # exact 1+1 across shard 1 -> shard 2
        (4, 19),   # spans all 3 shards (3 + 13 + 3)
        (0, 25),   # entire multi-shard stream
        (24, 1),   # exact last token
    ]
    for start, length in cases:
        got = stream.read_slice(start, length)
        assert got.dtype == np.int64 and got.shape == (length,), (start, length)
        assert np.array_equal(got, truth[start : start + length]), (start, length, got)


def test_multishard_stream_raises_file_not_found_when_no_matching_shards(tmp_path: Path) -> None:
    """Criterion 1: raises `FileNotFoundError` for empty dir, dir with only non-matching files, or missing dir."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        MultiShardStream(empty_dir)

    non_matching = tmp_path / "val_only"
    non_matching.mkdir()
    _write_uint16_shard(non_matching / "val_fineweb.bin", [1, 2, 3, 4])
    with pytest.raises(FileNotFoundError):
        MultiShardStream(non_matching)

    with pytest.raises(FileNotFoundError):
        MultiShardStream(tmp_path / "does_not_exist")


@pytest.mark.parametrize(
    "bad_bytes",
    [
        b"",         # 0 bytes (empty shard)
        b"\x01",     # 1 byte (odd, invalid uint16)
        b"\x01\x02\x03",  # 3 bytes (odd, invalid uint16)
        b"\x01\x02\x03\x04\x05",  # 5 bytes (odd, invalid uint16)
    ],
)
def test_multishard_stream_raises_value_error_on_empty_or_odd_byte_shard(tmp_path: Path, bad_bytes: bytes) -> None:
    """Criterion 1: raises `ValueError` if any matching shard is empty (0 bytes) or has odd byte length."""
    _write_uint16_shard(tmp_path / "shard_0000.bin", [10, 11, 12, 13])
    (tmp_path / "shard_0001.bin").write_bytes(bad_bytes)
    with pytest.raises(ValueError):
        MultiShardStream(tmp_path)


def test_multishard_stream_raises_value_error_when_only_shard_is_empty(tmp_path: Path) -> None:
    """Criterion 1: single 0-byte shard raises `ValueError` (not `FileNotFoundError`)."""
    (tmp_path / "shard_0000.bin").write_bytes(b"")
    with pytest.raises(ValueError):
        MultiShardStream(tmp_path)


@pytest.mark.parametrize(
    "start, length",
    [
        (-1, 1),
        (-5, 0),
        (0, -1),
        (5, -2),
        (0, 26),
        (25, 1),
        (24, 2),
        (26, 0),
        (20, 6),
    ],
)
def test_multishard_stream_read_slice_rejects_negative_and_out_of_bounds_ranges(
    tmp_path: Path, start: int, length: int
) -> None:
    """Criterion 1: `read_slice` raises `ValueError` or `IndexError` on negative or out-of-bounds ranges."""
    _write_uint16_shard(tmp_path / "shard_0000.bin", np.arange(0, 10, dtype=np.uint16))
    _write_uint16_shard(tmp_path / "shard_0001.bin", np.arange(10, 25, dtype=np.uint16))
    stream = MultiShardStream(tmp_path)

    with pytest.raises((ValueError, IndexError)):
        stream.read_slice(start, length)


# --------------------------------------------------------------------------- Criterion 2: ReservedLongDocPool


def test_reserved_pool_scans_per_shard_without_gluing_across_shard_boundaries(tmp_path: Path) -> None:
    """Criterion 2: per-shard EOT scanning never glues trailing/leading fragments across shards and honors `eot_id`."""
    # Shard 0 ends with 50 tokens (NO trailing EOT); Shard 1 begins with 50 tokens -> 100 if spuriously glued!
    shard0 = np.arange(10, 60, dtype=np.uint16)  # len 50, no EOT
    shard1 = np.concatenate([
        np.arange(100, 150, dtype=np.uint16),  # len 50
        np.array([0], dtype=np.uint16),        # EOT at global offset 100
        np.arange(200, 290, dtype=np.uint16),  # len 90 (global [101, 191))
        np.array([0], dtype=np.uint16),
    ])
    _write_uint16_shard(tmp_path / "shard_0000.bin", shard0)
    _write_uint16_shard(tmp_path / "shard_0001.bin", shard1)
    stream = MultiShardStream(tmp_path)

    pool = ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=500, seed=0)
    assert pool.long_starts.dtype == np.int64 and pool.long_ends.dtype == np.int64 and pool.long_lengths.dtype == np.int64
    assert pool.short_starts.dtype == np.int64 and pool.short_ends.dtype == np.int64 and pool.short_lengths.dtype == np.int64

    # Only the genuine 90-token doc [101, 191) qualifies; boundary fragments [0, 50) and [50, 100) stay separate in short!
    assert pool.long_starts.tolist() == [101]
    assert pool.long_ends.tolist() == [191]
    assert pool.long_lengths.tolist() == [90]

    short_nonempty = sorted(
        (int(s), int(e)) for s, e, ln in zip(pool.short_starts, pool.short_ends, pool.short_lengths) if ln > 0
    )
    assert short_nonempty == [(0, 50), (50, 100)]

    # Verify non-zero custom `eot_id=5` splits on 5 and does NOT split on 0.
    alt_dir = tmp_path / "alt_eot"
    alt_dir.mkdir()
    doc_with_zeros = np.full(40, 1, dtype=np.uint16)
    doc_with_zeros[15] = 0  # literal token 0, NOT an EOT when eot_id=5
    _write_uint16_shard(
        alt_dir / "shard_0000.bin",
        np.concatenate([doc_with_zeros, np.array([5], dtype=np.uint16), np.full(10, 2, dtype=np.uint16), np.array([5], dtype=np.uint16)]),
    )
    alt_pool = ReservedLongDocPool(MultiShardStream(alt_dir), eot_id=5, min_long_len=35, reserve_tokens=100, seed=0)
    assert alt_pool.long_starts.tolist() == [0]
    assert alt_pool.long_ends.tolist() == [40]
    assert alt_pool.long_lengths.tolist() == [40]


def test_reserved_pool_partitions_disjointly_respects_min_long_len_and_reserve_tokens_boundaries(tmp_path: Path) -> None:
    """Criterion 2: enforces `>= min_long_len` boundary, `>= reserve_tokens` stopping, excess-to-short conservation, and disjointness."""
    # Spread docs across 3 shards, including boundary lengths 49 (below), 50 (exact), and 60 (above), plus consecutive EOTs.
    s0 = np.concatenate([
        np.full(49, 1, dtype=np.uint16), np.array([0, 0], dtype=np.uint16),  # len 49 (< 50) + empty segment
        np.full(50, 2, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 50 (== 50)
        np.full(60, 3, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 60 (> 50)
    ])
    s1 = np.concatenate([
        np.full(20, 4, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 20
        np.full(50, 5, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 50
        np.full(60, 6, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 60
        np.full(50, 7, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 50
    ])
    s2 = np.concatenate([
        np.full(60, 8, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 60
        np.full(50, 9, dtype=np.uint16), np.array([0], dtype=np.uint16),     # len 50
        np.full(60, 10, dtype=np.uint16), np.array([0], dtype=np.uint16),    # len 60
        np.full(30, 11, dtype=np.uint16), np.array([0], dtype=np.uint16),    # len 30
    ])
    _write_uint16_shard(tmp_path / "shard_0000.bin", s0)
    _write_uint16_shard(tmp_path / "shard_0001.bin", s1)
    _write_uint16_shard(tmp_path / "shard_0002.bin", s2)
    stream = MultiShardStream(tmp_path)

    total_doc_tokens = 49 + 50 + 60 + 20 + 50 + 60 + 50 + 60 + 50 + 60 + 30  # 539 tokens (8 qualifying docs = 440 tok)

    # Case A: partial reservation (`reserve_tokens=160`) stops once >= 160 and sends excess qualifying docs to short.
    pool = ReservedLongDocPool(stream, eot_id=0, min_long_len=50, reserve_tokens=160, seed=7)
    assert np.array_equal(pool.long_ends - pool.long_starts, pool.long_lengths)
    assert np.array_equal(pool.short_ends - pool.short_starts, pool.short_lengths)
    assert len(pool.long_lengths) >= 3 and len(pool.long_lengths) < 8
    assert np.all(pool.long_lengths >= 50)
    assert int(pool.long_lengths.sum()) >= 160
    assert int(pool.long_lengths.sum()) - int(pool.long_lengths.max()) < 160
    assert int(pool.long_lengths.sum()) + int(pool.short_lengths.sum()) == total_doc_tokens
    _assert_intervals_disjoint(pool.long_starts, pool.long_ends, pool.short_starts, pool.short_ends)
    # The 49-token doc (just below min_long_len=50) must be in short, never in long.
    assert 49 in pool.short_lengths.tolist() and 49 not in pool.long_lengths.tolist()

    # Case B: `reserve_tokens` exceeding available qualifying supply caps cleanly at all 8 qualifying docs.
    pool_all = ReservedLongDocPool(stream, eot_id=0, min_long_len=50, reserve_tokens=100_000, seed=7)
    assert len(pool_all.long_lengths) == 8
    assert int(pool_all.long_lengths.sum()) == 440
    assert sorted(ln for ln in pool_all.short_lengths.tolist() if ln > 0) == [20, 30, 49]
    _assert_intervals_disjoint(pool_all.long_starts, pool_all.long_ends, pool_all.short_starts, pool_all.short_ends)

    # Case C: `reserve_tokens=0` reserves zero docs and places all docs in short.
    pool_none = ReservedLongDocPool(stream, eot_id=0, min_long_len=50, reserve_tokens=0, seed=7)
    assert pool_none.long_starts.shape == (0,) and pool_none.long_starts.dtype == np.int64
    assert int(pool_none.short_lengths.sum()) == total_doc_tokens


def test_reserved_pool_deterministic_seeding_reproduces_and_varies_across_seeds(tmp_path: Path) -> None:
    """Criterion 2: identical seed reproduces bit-identical partition; distinct seeds vary selection."""
    data_dir = _build_disjoint_id_multishard_dir(
        tmp_path / "data",
        n_short_per_shard=4,
        short_len=15,
        n_long_per_shard=7,  # 21 qualifying docs across 3 shards
        long_len=80,
        n_shards=3,
    )
    stream = MultiShardStream(data_dir)

    p1 = ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=400, seed=42)
    p2 = ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=400, seed=42)
    assert len(p1.long_starts) == 5
    for attr in ("long_starts", "long_ends", "long_lengths", "short_starts", "short_ends", "short_lengths"):
        assert np.array_equal(getattr(p1, attr), getattr(p2, attr)), attr

    reserved_sets = {
        frozenset(ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=400, seed=s).long_starts.tolist())
        for s in range(6)
    }
    assert len(reserved_sets) > 1, "Different seeds selected the exact same reserved long documents"


def test_reserved_pool_stage1_short_sampling_has_zero_overlap_with_reserved_long_docs_and_packs_with_eot(
    tmp_path: Path,
) -> None:
    """Criterion 2: Stage 1 (`long_frac=0.0`) packs short docs with EOT and never touches any reserved long doc."""
    data_dir = _build_disjoint_id_multishard_dir(
        tmp_path / "data",
        n_short_per_shard=8,
        short_len=12,
        n_long_per_shard=2,
        long_len=100,
        n_shards=3,
    )
    stream = MultiShardStream(data_dir)
    pool = ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=10_000, seed=11)
    assert len(pool.long_starts) == 6  # all 6 long docs reserved

    # seq_len=32 > short_len=12 forces packing of multiple short docs separated by EOT in every single row.
    seen_batches: list[np.ndarray] = []
    for step in range(16):
        x, y = pool.sample_stage_batch(step=step, batch_size=8, seq_len=32, seed=99, long_frac=0.0)
        assert x.shape == (8, 32) and y.shape == (8, 32)
        assert x.dtype == np.int64 and y.dtype == np.int64
        assert np.array_equal(x[:, 1:], y[:, :-1])
        # Strict disjointness: reserved long docs use token IDs >= 1000; zero overlap allowed!
        assert np.all(x < 1000) and np.all(y < 1000), "Stage 1 short batch leaked reserved long-doc tokens!"
        for row_idx in range(8):
            full_seq = np.concatenate([x[row_idx], y[row_idx, -1:]])
            assert 0 in full_seq, "Packed short-doc row must contain EOT separators when short_len < seq_len + 1"
            _assert_adjacent_non_eot_contiguous(full_seq, eot_id=0)
        seen_batches.append(x)

    # Determinism: same (step, seed) repeats bit-identically; different step/seed varies.
    x_rep, y_rep = pool.sample_stage_batch(step=0, batch_size=8, seq_len=32, seed=99, long_frac=0.0)
    assert np.array_equal(x_rep, seen_batches[0])
    assert np.array_equal(x_rep[:, 1:], y_rep[:, :-1])
    x_diff_seed, _ = pool.sample_stage_batch(step=0, batch_size=8, seq_len=32, seed=100, long_frac=0.0)
    assert not np.array_equal(x_diff_seed, seen_batches[0])
    assert not np.array_equal(seen_batches[1], seen_batches[0])


def test_reserved_pool_long_and_mixed_60_40_sampling_respects_ratio_and_document_coherence(tmp_path: Path) -> None:
    """Criterion 2: `long_frac=1.0` returns pure EOT-free long docs; `long_frac=0.60` yields ~60% pure long / ~40% pure short."""
    data_dir = _build_disjoint_id_multishard_dir(
        tmp_path / "data",
        n_short_per_shard=8,
        short_len=12,
        n_long_per_shard=3,
        long_len=100,
        n_shards=3,
    )
    stream = MultiShardStream(data_dir)
    pool = ReservedLongDocPool(stream, eot_id=0, min_long_len=80, reserve_tokens=10_000, seed=5)

    # Pure long mode (long_frac=1.0): every row is one coherent contiguous slice of a reserved long doc (no EOT, all >= 1000).
    xl, yl = pool.sample_stage_batch(step=0, batch_size=12, seq_len=64, seed=13, long_frac=1.0)
    assert xl.shape == (12, 64) and yl.shape == (12, 64)
    assert xl.dtype == np.int64 and yl.dtype == np.int64
    assert np.array_equal(xl[:, 1:], yl[:, :-1])
    assert np.all(xl >= 1000) and np.all(yl >= 1000)
    assert np.all(yl == xl + 1), "Long rows must be contiguous single-document slices without EOT breaks"

    # Mixed 60/40 mode across 400 rows (50 steps x batch_size 8): each row is strictly pure-long OR pure-short.
    long_rows = 0
    short_rows = 0
    for step in range(50):
        xm, ym = pool.sample_stage_batch(step=step, batch_size=8, seq_len=64, seed=27, long_frac=0.60)
        assert np.array_equal(xm[:, 1:], ym[:, :-1])
        for row_idx in range(8):
            seq = np.concatenate([xm[row_idx], ym[row_idx, -1:]])
            if np.all(seq >= 1000):
                assert np.all(seq[1:] == seq[:-1] + 1)
                long_rows += 1
            else:
                assert np.all(seq < 1000), "Row mixed reserved long-doc tokens with short-doc tokens!"
                _assert_adjacent_non_eot_contiguous(seq, eot_id=0)
                short_rows += 1

    total_rows = long_rows + short_rows
    assert total_rows == 400
    emp_long_frac = long_rows / total_rows
    # For N=400, p=0.60, sigma=0.0245 -> [0.48, 0.72] is +/-4.9 sigma (non-flaky, cleanly rejects 0.0, 0.40, 1.0).
    assert 0.48 <= emp_long_frac <= 0.72, f"Expected ~0.60 long rows, got {emp_long_frac:.3f} ({long_rows}/{total_rows})"


def test_reserved_pool_sample_stage_batch_boundaries_and_error_paths(tmp_path: Path) -> None:
    """Criterion 2: validates `long_frac` range, exact `seq_len + 1` long-doc boundary, and short-pool sufficiency."""
    # Corpus A: reserved long doc of exact length 32, plus plenty of short docs.
    dir_a = tmp_path / "a"
    dir_a.mkdir()
    doc_32 = np.arange(1000, 1032, dtype=np.uint16)
    short_part = np.concatenate(
        [
            seg
            for k in range(6)
            for seg in (np.arange(10 + k * 20, 22 + k * 20, dtype=np.uint16), np.array([0], dtype=np.uint16))
        ]
    )
    _write_uint16_shard(
        dir_a / "shard_0000.bin",
        np.concatenate([doc_32, np.array([0], dtype=np.uint16), short_part]),
    )
    pool_a = ReservedLongDocPool(MultiShardStream(dir_a), eot_id=0, min_long_len=32, reserve_tokens=32, seed=0)

    # Invalid long_frac values
    for bad_frac in (-0.01, -1.0, 1.01, 2.0):
        with pytest.raises(ValueError):
            pool_a.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=bad_frac)

    # Off-by-one boundary: doc len 32 cannot satisfy seq_len=32 (needs 33), MUST raise ValueError.
    with pytest.raises(ValueError):
        pool_a.sample_stage_batch(step=0, batch_size=2, seq_len=32, seed=0, long_frac=0.5)

    # Exact boundary: doc len 32 satisfies seq_len=31 (needs 32), returning exact (doc[:-1], doc[1:]).
    x31, y31 = pool_a.sample_stage_batch(step=0, batch_size=2, seq_len=31, seed=0, long_frac=1.0)
    assert x31.shape == (2, 31) and y31.shape == (2, 31)
    assert np.array_equal(x31[0], doc_32[:-1].astype(np.int64))
    assert np.array_equal(y31[0], doc_32[1:].astype(np.int64))

    # Empty reserved long pool raises ValueError when long_frac > 0.0.
    pool_no_long = ReservedLongDocPool(MultiShardStream(dir_a), eot_id=0, min_long_len=32, reserve_tokens=0, seed=0)
    with pytest.raises(ValueError):
        pool_no_long.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=0.5)

    # Corpus B: NO short docs (only 1 long doc of len 50, reserved).
    dir_b = tmp_path / "b"
    dir_b.mkdir()
    _write_uint16_shard(
        dir_b / "shard_0000.bin",
        np.concatenate([np.arange(1000, 1050, dtype=np.uint16), np.array([0], dtype=np.uint16)]),
    )
    pool_no_short = ReservedLongDocPool(MultiShardStream(dir_b), eot_id=0, min_long_len=40, reserve_tokens=100, seed=0)
    with pytest.raises(ValueError):
        pool_no_short.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=0.0)
    with pytest.raises(ValueError):
        pool_no_short.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=0.5)
    # When long_frac == 1.0, short docs are NOT needed, so sampling MUST succeed!
    xl_only, yl_only = pool_no_short.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=1.0)
    assert xl_only.shape == (2, 16) and np.array_equal(xl_only[:, 1:], yl_only[:, :-1])

    # Corpus C: Tiny non-empty short pool (5 tokens < seq_len + 1 = 17) raises ValueError when short docs are needed.
    dir_c = tmp_path / "c"
    dir_c.mkdir()
    _write_uint16_shard(
        dir_c / "shard_0000.bin",
        np.concatenate([
            np.arange(1000, 1050, dtype=np.uint16),
            np.array([0], dtype=np.uint16),
            np.arange(10, 15, dtype=np.uint16),  # only 5 short tokens (< 17)
            np.array([0], dtype=np.uint16),
        ]),
    )
    pool_tiny_short = ReservedLongDocPool(MultiShardStream(dir_c), eot_id=0, min_long_len=40, reserve_tokens=100, seed=0)
    with pytest.raises(ValueError):
        pool_tiny_short.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=0.0)
    with pytest.raises(ValueError):
        pool_tiny_short.sample_stage_batch(step=0, batch_size=2, seq_len=16, seed=0, long_frac=0.6)


# --------------------------------------------------------------------------- Criterion 3: PretrainStage, defaults, schedules & CLI


def test_pretrain_stage_validation_steps_and_immutability() -> None:
    """Criterion 3: `PretrainStage` is frozen, computes rounded `steps` (>= 1), and validates all constraints."""
    st = PretrainStage(name="s1", seq_len=16, tokens=1024, batch_size=4, micro_batch_size=2, rope_base=50000.0)
    assert st.long_frac == 0.0
    assert st.steps == 16  # 1024 / (4 * 16)

    # Rounding and floor at 1
    assert PretrainStage("down", seq_len=16, tokens=100, batch_size=2, micro_batch_size=1, rope_base=50000.0).steps == 3
    assert PretrainStage("up", seq_len=16, tokens=120, batch_size=2, micro_batch_size=1, rope_base=50000.0).steps == 4
    assert PretrainStage("floor", seq_len=16, tokens=1, batch_size=4, micro_batch_size=1, rope_base=50000.0).steps == 1
    assert PretrainStage("edge1", seq_len=16, tokens=64, batch_size=2, micro_batch_size=2, rope_base=50000.0, long_frac=1.0).steps == 2

    with pytest.raises((FrozenInstanceError, AttributeError)):
        st.seq_len = 32  # type: ignore[misc]

    bad_kwargs_list: list[dict[str, Any]] = [
        dict(seq_len=0),
        dict(seq_len=-16),
        dict(tokens=0),
        dict(tokens=-100),
        dict(batch_size=0),
        dict(batch_size=-4),
        dict(micro_batch_size=0),
        dict(micro_batch_size=-1),
        dict(rope_base=0.0),
        dict(rope_base=-50000.0),
        dict(long_frac=-0.01),
        dict(long_frac=1.01),
        dict(batch_size=6, micro_batch_size=4),  # non-divisible
        dict(batch_size=2, micro_batch_size=4),  # micro > batch
    ]
    base = dict(name="bad", seq_len=16, tokens=64, batch_size=4, micro_batch_size=2, rope_base=50000.0, long_frac=0.0)
    for bad in bad_kwargs_list:
        with pytest.raises(ValueError, match=r".*"):
            PretrainStage(**{**base, **bad})


def test_default_wm1b_stages_matches_1b_schedule_spec_and_validates_tokens_per_step() -> None:
    """Criterion 3: `default_wm1b_stages` returns 18.5B@2K -> 1.0B@8K -> 0.5B@16K at 524,288 tok/step and validates input."""
    stages = default_wm1b_stages()
    assert len(stages) == 3
    s1, s2, s3 = stages

    assert s1 == PretrainStage(
        name="stage1_2k",
        seq_len=2048,
        tokens=18_500_000_000,
        batch_size=256,
        micro_batch_size=8,
        rope_base=50000.0,
        long_frac=0.0,
    )
    assert s2 == PretrainStage(
        name="stage2_8k",
        seq_len=8192,
        tokens=1_000_000_000,
        batch_size=64,
        micro_batch_size=2,
        rope_base=2_000_000.0,
        long_frac=0.60,
    )
    assert s3 == PretrainStage(
        name="stage3_16k",
        seq_len=16384,
        tokens=500_000_000,
        batch_size=32,
        micro_batch_size=1,
        rope_base=2_000_000.0,
        long_frac=0.60,
    )
    assert [st.batch_size * st.seq_len for st in stages] == [524_288, 524_288, 524_288]
    assert sum(st.tokens for st in stages) == 20_000_000_000
    assert [st.steps for st in stages] == [35286, 1907, 954]

    # Custom valid tokens_per_step & micro-batch sizes
    custom = default_wm1b_stages(tokens_per_step=32_768, micro_2k=4, micro_8k=2, micro_16k=1)
    assert [st.batch_size for st in custom] == [16, 4, 2]
    assert [st.micro_batch_size for st in custom] == [4, 2, 1]
    assert [st.batch_size * st.seq_len for st in custom] == [32_768, 32_768, 32_768]

    for bad_tps in (0, -16384, 16383, 16385, 500_000):
        with pytest.raises(ValueError):
            default_wm1b_stages(tokens_per_step=bad_tps)
    with pytest.raises(ValueError):
        default_wm1b_stages(tokens_per_step=32_768, micro_8k=3)


def test_run_staged_pretrain_enforces_wsd_lr_evict_anneal_moe_freeze_rope_switch_and_pool_disjointness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3: verifies continuous WSD LR, 75%->100% Stage-1 evict anneal, 80% Stage-1 MoE freeze, cfg switch, and disjoint Stage-1 sampling."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    # Disjoint vocab split at 31: short docs (len 20, 42 docs) use [1..30]; long docs (len 72, 3 docs = 216 tok) use [31..63].
    # Stage 2+3 long demand = 0.6 * (384 + 128) = 307.2 > 216 -> ALL 3 long docs are guaranteed to be reserved!
    data_dir = _build_tiny_vocab_staged_corpus(
        tmp_path / "data",
        vocab_size=64,
        n_shards=3,
        short_docs_per_shard=14,
        short_len=20,
        long_docs_per_shard=1,
        long_len=72,
        disjoint_vocab_split=31,
        include_val=False,
        seed=201,
    )

    stages = [
        PretrainStage("stage1_16", seq_len=16, tokens=768, batch_size=4, micro_batch_size=2, rope_base=50000.0, long_frac=0.0),   # 12 steps, accum=2
        PretrainStage("stage2_32", seq_len=32, tokens=384, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # 6 steps, accum=2
        PretrainStage("stage3_64", seq_len=64, tokens=128, batch_size=1, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # 2 steps, accum=1
    ]
    total_steps = 20
    warmup_steps = 2
    decay_steps = 8  # Stage 2 (6) + Stage 3 (2)
    peak_lr = 0.002

    # Non-mocking pass-through spy: runs real compute_loss_and_diags and records actual runtime model.cfg, args, tokens, and moe_bias.
    orig_compute = OrganosWMModel.compute_loss_and_diags
    mb_records: list[dict[str, Any]] = []
    model_ref: list[OrganosWMModel] = []

    def _observe_compute(self: OrganosWMModel, x: torch.Tensor, y: torch.Tensor, **kwargs: Any):
        if not model_ref:
            model_ref.append(self)
        mb_records.append({
            "seq_len": self.cfg.seq_len,
            "x_shape": tuple(x.shape),
            "rope_base": float(self.cfg.rope_base),
            "evict_frac": float(kwargs.get("kv_evict_frac_active", 0.0)),
            "x_max_tok": int(x.max().item()),
            "y_max_tok": int(y.max().item()),
            "moe_biases": [blk.moe_bias.detach().clone() for blk in self.wide],
        })
        return orig_compute(self, x, y, **kwargs)

    monkeypatch.setattr(OrganosWMModel, "compute_loss_and_diags", _observe_compute)

    out_dir = tmp_path / "out"
    res = run_staged_pretrain(
        preset="organos_wm_1b",
        data_dir=data_dir,
        out_dir=out_dir,
        stages=stages,
        peak_lr=peak_lr,
        warmup_steps=warmup_steps,
        seed=7,
        log_every=1,
        ckpt_every=0,
        compile_trunk=False,
        resume=False,
        cfg_overrides=TINY_1B_OVERRIDES,
        run_final_eval=False,
    )

    assert res["preset"] == "organos_wm_1b"
    assert res["total_steps"] == total_steps
    assert res["skips"] == 0
    history = res["history"]
    assert len(history) == total_steps

    base_cfg = get_preset_config("organos_wm_1b", **TINY_1B_OVERRIDES)
    assert base_cfg.kv_evict_train_frac == pytest.approx(0.12)
    assert base_cfg.kv_evict_anneal_start == pytest.approx(0.75)

    # Expected per-step schedule derived directly from the spec.
    accum_per_step = [2] * 12 + [2] * 6 + [1] * 2
    assert len(mb_records) == sum(accum_per_step)
    stage_per_step = ([stages[0]] * 12) + ([stages[1]] * 6) + ([stages[2]] * 2)
    moe_freeze_step = int(round(0.80 * stages[0].steps))  # 10 (distinct from evict start = 9!)
    assert moe_freeze_step == 10

    step_first_mb_bias: list[list[torch.Tensor]] = []
    long_stage_saw_reserved = False
    mb_cursor = 0

    for g in range(total_steps):
        st = stage_per_step[g]
        rec = history[g]
        want_lr = lr_schedule_wsd(g, total_steps, warmup_steps, decay_steps, peak_lr, min_lr_ratio=0.0)
        want_evict = compute_kv_evict_frac(g, stages[0].steps, base_cfg) if g < stages[0].steps else 0.0

        assert rec["step"] == g + 1
        assert rec["stage"] == st.name
        assert rec["seq_len"] == st.seq_len
        assert rec["rope_base"] == pytest.approx(st.rope_base)
        assert rec["lr"] == pytest.approx(want_lr, abs=1e-9)
        assert rec["evict_frac"] == pytest.approx(want_evict, abs=1e-9)
        assert math.isfinite(float(rec["train_loss"])) and float(rec["train_loss"]) > 0.0

        step_mbs = mb_records[mb_cursor : mb_cursor + accum_per_step[g]]
        mb_cursor += accum_per_step[g]
        step_first_mb_bias.append(step_mbs[0]["moe_biases"])

        for mb in step_mbs:
            assert mb["seq_len"] == st.seq_len
            assert mb["x_shape"] == (st.micro_batch_size, st.seq_len)
            assert mb["rope_base"] == pytest.approx(st.rope_base)
            assert mb["evict_frac"] == pytest.approx(want_evict, abs=1e-9)
            if g < stages[0].steps:
                # Stage 1 MUST NEVER read any reserved long-doc token (>= 31).
                assert mb["x_max_tok"] < 31 and mb["y_max_tok"] < 31, f"Stage 1 step {g} leaked reserved long doc!"
            elif max(mb["x_max_tok"], mb["y_max_tok"]) >= 31:
                long_stage_saw_reserved = True

    # Confirm explicit kv_evict annealing inflection inside Stage 1: 0.12 at step 9 -> 0.08 at step 10 -> 0.04 at step 11 -> 0.0 at Stage 2.
    assert history[8]["evict_frac"] == pytest.approx(0.12)
    assert history[9]["evict_frac"] == pytest.approx(0.12)
    assert history[10]["evict_frac"] == pytest.approx(0.08)
    assert history[11]["evict_frac"] == pytest.approx(0.04)
    assert history[12]["evict_frac"] == pytest.approx(0.0)

    # Confirm Stages 2-3 actually sampled from the reserved long-doc pool.
    assert long_stage_saw_reserved, "Long stages (2-3) never sampled any token from reserved long documents!"

    # Confirm MoE bias actually updated on EVERY step 0..9 (< 80% of Stage 1) and stayed strictly frozen on EVERY step 10..17.
    final_biases = [blk.moe_bias.detach().clone() for blk in model_ref[0].wide]
    step_post_biases = step_first_mb_bias[1:] + [final_biases]
    for g in range(total_steps):
        for layer_i in range(len(final_biases)):
            changed = not torch.equal(step_post_biases[g][layer_i], step_first_mb_bias[g][layer_i])
            if g < moe_freeze_step:
                assert changed, f"MoE bias layer {layer_i} did not update on active Stage-1 step {g} (< {moe_freeze_step})"
            else:
                assert not changed, f"MoE bias layer {layer_i} mutated after freeze on global step {g} (>= {moe_freeze_step})"


def test_run_staged_pretrain_single_stage_uses_wsd_decay_over_remaining_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3: single-stage run sets `decay_steps = max(1, total_steps - warmup_steps)` on `lr_schedule_wsd`."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    data_dir = _build_tiny_vocab_staged_corpus(tmp_path / "data", n_shards=1, include_val=False, seed=202)
    stages = [
        PretrainStage("only_16", seq_len=16, tokens=384, batch_size=4, micro_batch_size=2, rope_base=50000.0, long_frac=0.0)
    ]  # 6 steps
    res = run_staged_pretrain(
        preset="organos_wm_1b",
        data_dir=data_dir,
        out_dir=tmp_path / "out",
        stages=stages,
        peak_lr=0.004,
        warmup_steps=2,
        seed=3,
        log_every=1,
        ckpt_every=0,
        resume=False,
        cfg_overrides=TINY_1B_OVERRIDES,
        run_final_eval=False,
    )
    assert res["total_steps"] == 6 and len(res["history"]) == 6
    for g in range(6):
        want_lr = lr_schedule_wsd(g, 6, 2, 4, 0.004, min_lr_ratio=0.0)
        assert res["history"][g]["lr"] == pytest.approx(want_lr, abs=1e-9)


def test_staged_train_cli_parses_defaults_and_all_flags_and_rejects_bad_tokens_per_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3: CLI `main(argv)` forwards defaults and all explicit flags to `run_staged_pretrain` and rejects invalid tokens/step."""
    calls: list[dict[str, Any]] = []

    def _capture_run(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"ok": True}

    monkeypatch.setattr(staged_train, "run_staged_pretrain", _capture_run)

    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"

    # Case 1: defaults
    staged_train.main(["--preset", "organos_wm_1b", "--data-dir", str(data_dir), "--out-dir", str(out_dir)])
    assert len(calls) == 1
    c0 = calls[0]
    assert c0["preset"] == "organos_wm_1b"
    assert Path(c0["data_dir"]) == data_dir
    assert Path(c0["out_dir"]) == out_dir
    assert c0["stages"] == default_wm1b_stages()
    assert c0["peak_lr"] == pytest.approx(0.002)
    assert c0["warmup_steps"] == 300
    assert c0["seed"] == 0
    assert c0["log_every"] == 100
    assert c0["ckpt_every"] == 500
    assert c0.get("compile_trunk", False) is False
    assert c0.get("resume", True) is True
    assert c0.get("run_final_eval", True) is True

    # Case 2: every explicit flag overridden
    staged_train.main([
        "--preset", "control_wm_1b",
        "--data-dir", str(data_dir),
        "--out-dir", str(out_dir),
        "--tokens-per-step", "32768",
        "--micro-2k", "4",
        "--micro-8k", "2",
        "--micro-16k", "1",
        "--peak-lr", "0.0015",
        "--warmup-steps", "40",
        "--seed", "9",
        "--log-every", "5",
        "--ckpt-every", "10",
        "--compile-trunk",
        "--no-resume",
        "--skip-final-eval",
    ])
    assert len(calls) == 2
    c1 = calls[1]
    assert c1["preset"] == "control_wm_1b"
    assert c1["stages"] == default_wm1b_stages(tokens_per_step=32_768, micro_2k=4, micro_8k=2, micro_16k=1)
    assert c1["peak_lr"] == pytest.approx(0.0015)
    assert c1["warmup_steps"] == 40
    assert c1["seed"] == 9
    assert c1["log_every"] == 5
    assert c1["ckpt_every"] == 10
    assert c1["compile_trunk"] is True
    assert c1["resume"] is False
    assert c1["run_final_eval"] is False

    # Case 3: invalid tokens-per-step (not divisible by 16384)
    with pytest.raises((ValueError, SystemExit)) as exc_info:
        staged_train.main([
            "--preset", "organos_wm_1b",
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--tokens-per-step", "50000",
        ])
    if isinstance(exc_info.value, SystemExit):
        assert exc_info.value.code != 0


# --------------------------------------------------------------------------- Criterion 4: E2E 3-stage interrupt & auto-resume


def test_e2e_three_stage_multishard_interrupt_and_exact_resume_mid_stage2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 4: 3-stage (16->32->64) multi-shard run interrupts mid-Stage-2 and resumes to match uninterrupted run."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    data_dir = _build_tiny_vocab_staged_corpus(
        tmp_path / "data",
        vocab_size=64,
        n_shards=3,
        short_docs_per_shard=14,
        short_len=20,
        long_docs_per_shard=4,
        long_len=96,
        include_val=True,
        seed=301,
    )

    stages = [
        PretrainStage("stage1_16", seq_len=16, tokens=256, batch_size=4, micro_batch_size=2, rope_base=50000.0, long_frac=0.0),      # steps 1..4
        PretrainStage("stage2_32", seq_len=32, tokens=256, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # steps 5..8
        PretrainStage("stage3_64", seq_len=64, tokens=128, batch_size=1, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # steps 9..10
    ]
    common_kw: dict[str, Any] = dict(
        preset="organos_wm_1b",
        data_dir=data_dir,
        stages=stages,
        peak_lr=0.002,
        warmup_steps=2,
        seed=17,
        log_every=1,
        ckpt_every=4,  # exercises periodic save at step 4 while NOT dividing stop_after_step=6
        compile_trunk=False,
        cfg_overrides=TINY_1B_OVERRIDES,
        run_final_eval=True,
    )

    # 1. Uninterrupted reference run (all 10 steps in one shot)
    out_ref = tmp_path / "out_ref"
    res_ref = run_staged_pretrain(out_dir=out_ref, resume=False, stop_after_step=None, **common_kw)

    # 2. Interrupted run: stop mid-Stage-2 (after global step 6 = 4 steps Stage 1 + 2 steps Stage 2)
    out_res = tmp_path / "out_resumed"
    rolling_ckpt = out_res / "latest_staged_organos_wm_1b.pt"
    final_ckpt = out_res / "final_staged_organos_wm_1b_bf16.pt"
    results_json = out_res / "results_staged_organos_wm_1b.json"

    res_partial = run_staged_pretrain(out_dir=out_res, resume=True, stop_after_step=6, **common_kw)
    assert isinstance(res_partial, dict)
    assert len(res_partial["history"]) == 6
    assert rolling_ckpt.exists(), "stop_after_step must save latest_staged_<preset>.pt"
    assert not final_ckpt.exists(), "stop_after_step must NOT write final checkpoint before completion"
    assert not results_json.exists(), "stop_after_step must NOT write final results JSON before completion"

    # 3. Auto-resume from rolling checkpoint through end of Stage 3
    res_resumed = run_staged_pretrain(out_dir=out_res, resume=True, stop_after_step=None, **common_kw)

    assert not rolling_ckpt.exists(), "Completed run must remove rolling latest_staged_<preset>.pt"
    assert final_ckpt.exists(), "Completed run must write final_staged_<preset>_bf16.pt"
    assert results_json.exists(), "Completed run must write results_staged_<preset>.json"

    # Verify results JSON structure and content
    saved_json = json.loads(results_json.read_text(encoding="utf-8"))
    for key in ("preset", "stages", "history", "total_steps", "skips", "final_val", "cfg"):
        assert key in res_resumed and key in saved_json, f"Missing required key {key!r}"
    assert saved_json["preset"] == "organos_wm_1b"
    assert saved_json["total_steps"] == 10
    assert saved_json["skips"] == 0
    assert len(saved_json["history"]) == 10

    stage_names = [s.name for s in stages]
    if isinstance(saved_json["stages"], dict):
        assert list(saved_json["stages"].keys()) == stage_names
    else:
        assert isinstance(saved_json["stages"], list) and [s["name"] for s in saved_json["stages"]] == stage_names

    # Verify final_val has finite positive losses across all 5 domains + mean_5dom
    for dom in (*DOMAINS, "mean_5dom"):
        assert dom in saved_json["final_val"], f"final_val missing {dom!r}"
        val_loss = float(saved_json["final_val"][dom])
        assert math.isfinite(val_loss) and val_loss > 0.0
        assert val_loss == pytest.approx(float(res_ref["final_val"][dom]), abs=1e-5)

    # Verify stage-boundary rope_base & seq_len switches and exact step-by-step match vs uninterrupted run
    for g in range(10):
        rec_res = res_resumed["history"][g]
        rec_ref = res_ref["history"][g]
        expected_rope = 50000.0 if g < 4 else 2_000_000.0
        expected_seq = 16 if g < 4 else (32 if g < 8 else 64)
        assert rec_res["step"] == g + 1
        assert rec_res["rope_base"] == pytest.approx(expected_rope)
        assert rec_res["seq_len"] == expected_seq
        assert math.isfinite(float(rec_res["train_loss"])) and float(rec_res["train_loss"]) > 0.0
        assert float(rec_res["train_loss"]) == pytest.approx(float(rec_ref["train_loss"]), abs=1e-5)
        assert float(rec_res["lr"]) == pytest.approx(float(rec_ref["lr"]), abs=1e-9)
        assert float(rec_res["evict_frac"]) == pytest.approx(float(rec_ref["evict_frac"]), abs=1e-9)

    # Verify final_staged_*_bf16.pt loads cleanly at final stage geometry and matches uninterrupted weights
    loaded_cfg, loaded_sd = load_weights_from_final_bf16(final_ckpt, torch.device("cpu"))
    ref_cfg, ref_sd = load_weights_from_final_bf16(out_ref / "final_staged_organos_wm_1b_bf16.pt", torch.device("cpu"))
    assert loaded_cfg.seq_len == 64 and loaded_cfg.rope_base == pytest.approx(2_000_000.0)
    assert loaded_cfg == ref_cfg
    assert set(loaded_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        if loaded_sd[k].is_floating_point():
            assert loaded_sd[k].dtype == torch.bfloat16, f"Expected bf16 tensor for {k}, got {loaded_sd[k].dtype}"
        assert torch.allclose(loaded_sd[k].float(), ref_sd[k].float(), atol=1e-4, rtol=1e-4), f"Weight drift after resume on {k}"

    reloaded = OrganosWMModel(loaded_cfg).eval()
    reloaded.load_state_dict(loaded_sd, strict=True)
    x64 = torch.randint(1, loaded_cfg.vocab_size, (1, 64))
    y64 = torch.roll(x64, shifts=-1, dims=1)
    with torch.no_grad():
        loss64, _, _ = reloaded.compute_loss_and_diags(x64, y64)
    assert math.isfinite(float(loss64.item())) and float(loss64.item()) > 0.0


def test_resume_across_exact_stage_boundary_and_no_resume_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Criterion 3/4: auto-resume across exact Stage 1 -> Stage 2 boundary switches cfg cleanly, and `resume=False` ignores rolling ckpt."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    data_dir = _build_tiny_vocab_staged_corpus(
        tmp_path / "data",
        vocab_size=64,
        n_shards=2,
        short_docs_per_shard=14,
        short_len=20,
        long_docs_per_shard=4,
        long_len=96,
        include_val=False,
        seed=302,
    )
    stages = [
        PretrainStage("stage1_16", seq_len=16, tokens=256, batch_size=4, micro_batch_size=2, rope_base=50000.0, long_frac=0.0),      # steps 1..4
        PretrainStage("stage2_32", seq_len=32, tokens=128, batch_size=2, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # steps 5..6
        PretrainStage("stage3_64", seq_len=64, tokens=128, batch_size=1, micro_batch_size=1, rope_base=2_000_000.0, long_frac=0.60),  # steps 7..8
    ]
    kw: dict[str, Any] = dict(
        preset="organos_wm_1b",
        data_dir=data_dir,
        stages=stages,
        peak_lr=0.002,
        warmup_steps=2,
        seed=23,
        log_every=1,
        ckpt_every=0,
        cfg_overrides=TINY_1B_OVERRIDES,
        run_final_eval=False,
    )

    # Stop right at the Stage 1 -> Stage 2 boundary (step 4), then resume into Stage 2.
    out_bnd = tmp_path / "out_bnd"
    run_staged_pretrain(out_dir=out_bnd, resume=True, stop_after_step=4, **kw)
    assert (out_bnd / "latest_staged_organos_wm_1b.pt").exists()
    res_bnd = run_staged_pretrain(out_dir=out_bnd, resume=True, stop_after_step=None, **kw)
    assert res_bnd["total_steps"] == 8 and len(res_bnd["history"]) == 8
    assert [r["stage"] for r in res_bnd["history"]] == ["stage1_16"] * 4 + ["stage2_32"] * 2 + ["stage3_64"] * 2
    assert [r["rope_base"] for r in res_bnd["history"]] == [50000.0] * 4 + [2_000_000.0] * 4
    assert [r["seq_len"] for r in res_bnd["history"]] == [16] * 4 + [32] * 2 + [64] * 2
    assert not (out_bnd / "latest_staged_organos_wm_1b.pt").exists()

    # With an existing step-5 rolling checkpoint on disk, `resume=False` must start fresh from step 1.
    out_fresh = tmp_path / "out_fresh"
    run_staged_pretrain(out_dir=out_fresh, resume=True, stop_after_step=5, **kw)
    assert (out_fresh / "latest_staged_organos_wm_1b.pt").exists()
    res_fresh = run_staged_pretrain(out_dir=out_fresh, resume=False, stop_after_step=2, **kw)
    assert len(res_fresh["history"]) == 2
    assert [r["step"] for r in res_fresh["history"]] == [1, 2]
