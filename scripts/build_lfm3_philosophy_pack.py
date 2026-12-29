"""Build native uint32 LFM3 Philosophy & Ethics training pack (16,000 x 2,049 streams)
and work-ID-tagged validation metadata with alignment-free 64-gram overlap verification.

Uses the exact whole-work SHA-256 train/val split from `scripts/build_philosophy_corpus.py`:
  - Pillar 1: Classic Philosophy & Ethics Canon (1/15 whole books -> val)
  - Pillar 2: OpenStax Philosophy & Business Ethics (1/10 whole chapters -> val)
  - Pillar 3: Modern Peer-Reviewed PhilPapers (1/50 whole papers -> val)

All streams are sliced strictly within a single work (zero cross-document concatenation)
and tokenized natively with LFM3-Omni-2B's 128k tokenizer (`uint32`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_philosophy_corpus as bpc  # noqa: E402
from check_corpus_disjoint import _hash_windows  # noqa: E402


def _slice_doc_streams(ids: list[int], stream_len: int) -> list[np.ndarray]:
    n = len(ids) // stream_len
    if n <= 0:
        return []
    arr = np.asarray(ids[: n * stream_len], dtype=np.uint32).reshape(n, stream_len)
    return [arr[i] for i in range(n)]


def build_val_work_ids(
    val_bin_path: Path,
    tok_8k_path: Path,
    lfm3_tok: Tokenizer,
    existing_val_npy: Path,
    out_work_ids_npy: Path,
    stream_len: int = 2049,
) -> dict[str, int]:
    """Recover exact per-stream `work_id` array matching `philosophy_ethics_val_2049.npy`."""
    tok_8k = Tokenizer.from_file(str(tok_8k_path))
    raw = np.fromfile(val_bin_path, dtype=np.uint16)
    eot_positions = np.nonzero(raw == 0)[0]
    prev = 0
    doc_ranges: list[tuple[int, int]] = []
    for s in eot_positions:
        si = int(s)
        if si > prev:
            doc_ranges.append((prev, si))
        prev = si + 1
    if prev < len(raw):
        doc_ranges.append((prev, len(raw)))

    streams: list[np.ndarray] = []
    work_ids: list[int] = []
    for wid, (s, e) in enumerate(doc_ranges):
        text = tok_8k.decode(raw[s:e].tolist())
        ids = lfm3_tok.encode(text).ids
        if len(ids) >= stream_len:
            streams.append(np.asarray(ids[:stream_len], dtype=np.uint32))
            work_ids.append(wid)

    built = np.stack(streams, axis=0)
    wid_arr = np.asarray(work_ids, dtype=np.int32)
    existing = np.load(existing_val_npy)
    if built.shape != existing.shape or not np.array_equal(built, existing):
        raise RuntimeError(
            f"Recovered val streams {built.shape} do not match existing {existing_val_npy} {existing.shape}! "
            f"Verify how {existing_val_npy.name} was created."
        )
    np.save(out_work_ids_npy, wid_arr)
    n_unique_works = int(np.unique(wid_arr).size)
    print(
        f"[val_work_ids] Verified exact match with {existing_val_npy.name}: "
        f"{len(wid_arr)} streams across {n_unique_works} unique works -> {out_work_ids_npy}",
        flush=True,
    )
    return {"val_streams": int(len(wid_arr)), "val_unique_works": n_unique_works}


def check_and_scrub_64gram(
    train_arr: np.ndarray,
    val_arr: np.ndarray,
    ngram: int = 64,
    stride: int = 16,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Alignment-free 64-gram overlap check in LFM3 tokens; drops any overlapping train streams."""
    # Hash all 64-grams in val (stride=1)
    v_hashes_list = [_hash_windows(val_arr[i], ngram, stride=1) for i in range(val_arr.shape[0])]
    vh = np.concatenate(v_hashes_list)
    svh = np.sort(vh)

    dirty_streams: list[int] = []
    total_windows = 0
    matched_windows = 0
    for i in range(train_arr.shape[0]):
        th = _hash_windows(train_arr[i], ngram, stride=stride)
        total_windows += int(th.size)
        idx = np.searchsorted(svh, th)
        in_bounds = idx < svh.size
        hits = np.zeros_like(in_bounds)
        hits[in_bounds] = svh[idx[in_bounds]] == th[in_bounds]
        n_hit = int(hits.sum())
        if n_hit > 0:
            matched_windows += n_hit
            dirty_streams.append(i)

    raw_overlap_pct = 100.0 * matched_windows / max(1, total_windows)
    raw_dirty_stream_pct = 100.0 * len(dirty_streams) / max(1, train_arr.shape[0])
    print(
        f"[64-gram check] raw matched windows={matched_windows}/{total_windows} ({raw_overlap_pct:.5f}%), "
        f"dirty train streams={len(dirty_streams)}/{train_arr.shape[0]} ({raw_dirty_stream_pct:.4f}%)",
        flush=True,
    )
    if dirty_streams:
        keep_mask = np.ones(train_arr.shape[0], dtype=bool)
        keep_mask[dirty_streams] = False
        clean_arr = train_arr[keep_mask]
    else:
        clean_arr = train_arr
    stats = {
        "ngram": ngram,
        "stride": stride,
        "total_windows": total_windows,
        "matched_windows": matched_windows,
        "raw_overlap_pct": raw_overlap_pct,
        "dirty_train_streams_dropped": len(dirty_streams),
        "raw_dirty_stream_pct": raw_dirty_stream_pct,
    }
    return clean_arr, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Build native uint32 LFM3 philosophy pack + val work_ids.")
    p.add_argument("--lfm3-tokenizer", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B/tokenizer.json"))
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/data"))
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0"))
    p.add_argument("--train-out", type=str, default="lfm3_phil_train_2049_16k.npy")
    p.add_argument("--target-streams", type=int, default=16000)
    p.add_argument("--stream-len", type=int, default=2049)
    p.add_argument("--max-shards", type=int, default=4, help="Max PhilPapers shards to stream")
    p.add_argument("--val-mod-philpapers", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lfm3_tok = Tokenizer.from_file(str(args.lfm3_tokenizer))
    vocab = lfm3_tok.get_vocab_size()
    print(f"[init] Loaded LFM3 tokenizer: vocab={vocab}", flush=True)

    # 1. Recover exact work_ids for existing philosophy_ethics_val_2049.npy
    val_npy = args.out_dir / "philosophy_ethics_val_2049.npy"
    val_work_ids_npy = args.out_dir / "philosophy_ethics_val_work_ids.npy"
    val_meta = build_val_work_ids(
        val_bin_path=args.data_dir / "val_philosophy_ethics.bin",
        tok_8k_path=args.data_dir / "tokenizer.json",
        lfm3_tok=lfm3_tok,
        existing_val_npy=val_npy,
        out_work_ids_npy=val_work_ids_npy,
        stream_len=args.stream_len,
    )
    val_arr = np.load(val_npy)

    # 2. Stream native texts using exact build_philosophy_corpus.py train split (with 1% buffer for 64-gram scrub)
    collect_target = args.target_streams + 256
    train_streams: list[np.ndarray] = []
    seen_hashes: set[str] = set()
    pillar_counts: dict[str, int] = {"classics": 0, "openstax": 0, "philpapers": 0}

    def add_train_doc(text: str, pillar: str) -> None:
        ids = lfm3_tok.encode(text, add_special_tokens=False).ids
        if not ids:
            return
        doc_streams = _slice_doc_streams(ids, args.stream_len)
        if doc_streams:
            train_streams.extend(doc_streams)
            pillar_counts[pillar] += len(doc_streams)

    # Pillar 1: Classics
    print("[pillar 1] Fetching classic philosophy & ethics canon...", flush=True)
    tree = json.loads(bpc.fetch_bytes(bpc.CLASSICS_TREE_URL).decode("utf-8"))
    classic_files = sorted(
        f["path"] for f in tree if f["path"].endswith(".txt") and f["path"] not in bpc.CLASSICS_SKIP
    )
    for rel_path in classic_files:
        raw = bpc.fetch_bytes(bpc.CLASSICS_RAW_TMPL.format(path=rel_path)).decode("utf-8", errors="replace")
        cleaned = bpc.clean_classic_book(raw)
        if not cleaned or bpc.EOT in cleaned:
            continue
        dedup = hashlib.sha256(cleaned[:4000].encode("utf-8")).hexdigest()
        seen_hashes.add(dedup)
        if bpc.hash_bucket(f"classic:{rel_path}", 15) != 0:
            add_train_doc(cleaned, "classics")
    print(f"[pillar 1] classics train streams={pillar_counts['classics']:,}", flush=True)

    # Pillar 2: OpenStax
    print("[pillar 2] Fetching OpenStax Philosophy & Business Ethics...", flush=True)
    os_raw = bpc.fetch_bytes(bpc.OPENSTAX_URL, timeout=120).decode("utf-8", errors="replace")
    for line in os_raw.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        title = obj.get("book_title", "")
        if obj.get("language", "en") != "en" or title not in bpc.OPENSTAX_BOOKS:
            continue
        for ch in obj.get("chapters", []):
            ch_title = (ch.get("title") or "").strip()
            if ch_title.lower() in bpc.OPENSTAX_SKIP_TITLES:
                continue
            parts = [f"{title} — {ch_title}"]
            if ch.get("abstract"):
                parts.append(str(ch["abstract"]).strip())
            for sec in ch.get("sections", []):
                st = (sec.get("title") or "").strip()
                sp = (sec.get("paragraph") or "").strip()
                if st.lower() in bpc.OPENSTAX_SKIP_TITLES or not sp:
                    continue
                parts.append(f"{st}\n{sp}" if st else sp)
            doc = unicodedata.normalize("NFKC", "\n\n".join(parts)).translate(bpc.LIGATURES)
            doc = bpc.CTRL_RE.sub("", doc).strip()
            if len(doc) < 500 or bpc.EOT in doc:
                continue
            if bpc.hash_bucket(f"openstax:{title}:{ch_title}", 10) != 0:
                add_train_doc(doc, "openstax")
    print(f"[pillar 2] openstax train streams={pillar_counts['openstax']:,}", flush=True)

    # Pillar 3: PhilPapers shards (stop once collect_target is met)
    import pyarrow.parquet as pq

    print(f"[pillar 3] Streaming up to {args.max_shards} PhilPapers shards (target={collect_target:,} streams)...", flush=True)
    shards_used = 0
    for idx in range(args.max_shards):
        if len(train_streams) >= collect_target:
            break
        pq_path = args.out_dir / f"_tmp_philpapers_{idx:05d}.parquet"
        url = bpc.PHILPAPERS_SHARD_TMPL.format(idx=idx)
        bpc.download_file(url, pq_path)
        shards_used += 1
        try:
            pf = pq.ParquetFile(pq_path)
            pending_texts: list[str] = []
            for batch in pf.iter_batches(batch_size=256, columns=["text"]):
                for raw in batch.column("text").to_pylist():
                    cleaned, status = bpc.clean_and_filter_philpaper(raw)
                    if cleaned is None:
                        continue
                    dedup_key = hashlib.sha256(
                        f"{cleaned[:4000]}|{len(cleaned)//500}".encode("utf-8")
                    ).hexdigest()
                    if dedup_key in seen_hashes:
                        continue
                    seen_hashes.add(dedup_key)
                    if bpc.hash_bucket(f"philpapers:{dedup_key}", args.val_mod_philpapers) == 0:
                        continue
                    pending_texts.append(cleaned)
                    if len(pending_texts) >= 256:
                        encs = lfm3_tok.encode_batch(pending_texts, add_special_tokens=False)
                        for enc in encs:
                            ds = _slice_doc_streams(enc.ids, args.stream_len)
                            if ds:
                                train_streams.extend(ds)
                                pillar_counts["philpapers"] += len(ds)
                        pending_texts.clear()
                        if len(train_streams) >= collect_target:
                            break
                if len(train_streams) >= collect_target:
                    break
            if pending_texts and len(train_streams) < collect_target:
                encs = lfm3_tok.encode_batch(pending_texts, add_special_tokens=False)
                for enc in encs:
                    ds = _slice_doc_streams(enc.ids, args.stream_len)
                    if ds:
                        train_streams.extend(ds)
                        pillar_counts["philpapers"] += len(ds)
        finally:
            if pq_path.exists():
                pq_path.unlink()
        print(f"  shard {idx}: cum train streams={len(train_streams):,}", flush=True)

    train_arr = np.stack(train_streams, axis=0)
    clean_arr, overlap_stats = check_and_scrub_64gram(train_arr, val_arr, ngram=64, stride=16)
    if clean_arr.shape[0] < args.target_streams:
        raise RuntimeError(
            f"Only collected {clean_arr.shape[0]} clean train streams < target {args.target_streams}. "
            f"Increase --max-shards."
        )

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(clean_arr.shape[0])[: args.target_streams]
    final_arr = clean_arr[perm].astype(np.uint32, copy=False)

    out_npy = args.out_dir / args.train_out
    tmp_npy = args.out_dir / (args.train_out + ".tmp.npy")
    np.save(tmp_npy, final_arr)
    tmp_npy.replace(out_npy)

    meta = {
        "train_file": out_npy.name,
        "shape": list(final_arr.shape),
        "dtype": str(final_arr.dtype),
        "total_tokens": int(final_arr.size),
        "calib_reserved_tail": 16,
        "train_usable_streams": int(final_arr.shape[0] - 16),
        "shards_used": shards_used,
        "pillar_streams_collected": pillar_counts,
        "val_meta": val_meta,
        "overlap_64gram": overlap_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path = args.out_dir / (out_npy.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[done] Saved {out_npy} {final_arr.shape} ({final_arr.nbytes/1e6:.1f} MB) in {meta['elapsed_sec']}s", flush=True)
    print(f"[done] Metadata -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
