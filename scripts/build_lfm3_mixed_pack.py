"""Build native uint32 LFM3 Mixed-Domain training pack (50% Philosophy + 50% FineWeb-Edu, 16,000 x 2,049).

Properties:
  - 8,000 single-work Philosophy streams from verified `lfm3_phil_train_2049_16k.npy`
  - 8,000 single-document FineWeb-Edu streams natively tokenized with LFM3-Omni-2B's 128k tokenizer
    from `HuggingFaceFW/fineweb-edu/sample/10BT/001_00000.parquet` (skipping val hash % 100 == 0,
    capped at 4 streams/doc for high document diversity, zero cross-document concatenation)
  - Alignment-free 64-gram overlap scrub against BOTH `philosophy_ethics_val_2049.npy` (211 docs)
    AND `fineweb_edu_val_2049.npy` (147 docs)
  - First 15,984 rows: deterministically shuffled 50/50 train mix (7,992 Phil + 7,992 FineWeb)
  - Last 16 rows: balanced calibration tail (8 Phil + 8 FineWeb), strictly disjoint from train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from build_lfm3_philosophy_pack import _slice_doc_streams, check_and_scrub_64gram  # noqa: E402

FINEWEB_SHARD_TMPL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{idx:03d}_00000.parquet"
)


def download_file(url: str, dst: Path, timeout: int = 300) -> None:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return
    print(f"[download] {url} -> {dst}", flush=True)
    tmp = dst.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "organos-lfm3-pack/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        total = 0
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    print(f"[download] Done: {total / 1e6:.1f} MB", flush=True)


def is_fineweb_val(doc_id: str) -> bool:
    h = int(hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 100) == 0


def main() -> None:
    p = argparse.ArgumentParser(description="Build 50/50 Philosophy + FineWeb-Edu native uint32 LFM3 pack.")
    p.add_argument("--lfm3-tokenizer", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B/tokenizer.json"))
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0"))
    p.add_argument("--phil-pack", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/lfm3_phil_train_2049_16k.npy"))
    p.add_argument("--phil-val", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_2049.npy"))
    p.add_argument("--fw-val", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/fineweb_edu_val_2049.npy"))
    p.add_argument("--out-name", type=str, default="lfm3_mixed_train_2049_16k.npy")
    p.add_argument("--target-streams", type=int, default=16000)
    p.add_argument("--stream-len", type=int, default=2049)
    p.add_argument("--max-streams-per-doc", type=int, default=4)
    p.add_argument("--start-shard", type=int, default=1)
    p.add_argument("--max-shards", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.target_streams % 2 != 0:
        raise ValueError(f"target_streams ({args.target_streams}) must be even for 50/50 split")
    half_target = args.target_streams // 2

    t0 = time.perf_counter()
    lfm3_tok = Tokenizer.from_file(str(args.lfm3_tokenizer))
    print(f"[init] Loaded LFM3 tokenizer: vocab={lfm3_tok.get_vocab_size()}", flush=True)

    phil_val = np.load(args.phil_val)
    fw_val = np.load(args.fw_val)
    combined_val = np.concatenate([phil_val, fw_val], axis=0)
    print(
        f"[val] Combined val for 64-gram scrub: phil={phil_val.shape[0]} + fw={fw_val.shape[0]} = {combined_val.shape[0]} streams",
        flush=True,
    )

    # 1. Load Philosophy half from already-verified single-work pack
    phil_all = np.load(args.phil_pack)
    rng = np.random.default_rng(args.seed)
    phil_perm = rng.permutation(phil_all.shape[0])
    # Take half_target + 64 buffer in case any stream ever overlaps fw_val
    phil_cand = phil_all[phil_perm[: min(phil_all.shape[0], half_target + 64)]]
    phil_clean, phil_scrub = check_and_scrub_64gram(phil_cand, combined_val, ngram=64, stride=16)
    if phil_clean.shape[0] < half_target:
        raise RuntimeError(f"Insufficient clean Phil streams: {phil_clean.shape[0]} < {half_target}")
    phil_selected = phil_clean[:half_target]
    print(f"[phil] Selected {phil_selected.shape[0]:,} clean Philosophy streams", flush=True)

    # 2. Stream FineWeb-Edu single-doc streams from shard(s) >= start_shard
    fw_collect_target = half_target + 256
    fw_streams: list[np.ndarray] = []
    fw_docs_used = 0
    fw_rows_scanned = 0
    fw_val_skipped = 0
    shards_used = 0

    for shard_idx in range(args.start_shard, args.start_shard + args.max_shards):
        if len(fw_streams) >= fw_collect_target:
            break
        pq_path = args.out_dir / f"_tmp_fw_{shard_idx:03d}.parquet"
        url = FINEWEB_SHARD_TMPL.format(idx=shard_idx)
        download_file(url, pq_path)
        shards_used += 1
        try:
            pf = pq.ParquetFile(pq_path)
            cols = [c for c in ["id", "text"] if c in pf.schema.names]
            if "text" not in cols:
                raise RuntimeError(f"Missing 'text' column in {pq_path}: {pf.schema.names}")
            has_id = "id" in cols
            for batch in pf.iter_batches(batch_size=512, columns=cols):
                texts = batch.column("text").to_pylist()
                ids_col = batch.column("id").to_pylist() if has_id else [None] * len(texts)
                pending: list[str] = []
                for doc_id, txt in zip(ids_col, texts):
                    fw_rows_scanned += 1
                    if not txt or len(txt) < 6000:
                        # Fast char-length prefilter: 2049 LFM3 tokens is typically ~8k-11k chars
                        continue
                    key = str(doc_id) if doc_id is not None else txt[:256]
                    if is_fineweb_val(key):
                        fw_val_skipped += 1
                        continue
                    pending.append(txt)
                if not pending:
                    continue
                encs = lfm3_tok.encode_batch(pending, add_special_tokens=False)
                for enc in encs:
                    doc_streams = _slice_doc_streams(enc.ids, args.stream_len)
                    if not doc_streams:
                        continue
                    if args.max_streams_per_doc > 0:
                        doc_streams = doc_streams[: args.max_streams_per_doc]
                    fw_streams.extend(doc_streams)
                    fw_docs_used += 1
                    if len(fw_streams) >= fw_collect_target:
                        break
                if len(fw_streams) >= fw_collect_target:
                    break
        finally:
            if pq_path.exists():
                pq_path.unlink()
                print(f"[cleanup] Removed temp shard {pq_path.name}", flush=True)

    print(
        f"[fineweb] Collected {len(fw_streams):,} candidate streams from {fw_docs_used:,} docs "
        f"(scanned={fw_rows_scanned:,}, val_skipped={fw_val_skipped:,}, shards={shards_used})",
        flush=True,
    )
    if len(fw_streams) < half_target:
        raise RuntimeError(f"Insufficient FineWeb streams: {len(fw_streams)} < {half_target}")

    fw_arr = np.stack(fw_streams, axis=0)
    fw_clean, fw_scrub = check_and_scrub_64gram(fw_arr, combined_val, ngram=64, stride=16)
    if fw_clean.shape[0] < half_target:
        raise RuntimeError(f"Insufficient clean FineWeb streams after scrub: {fw_clean.shape[0]} < {half_target}")
    fw_perm = rng.permutation(fw_clean.shape[0])
    fw_selected = fw_clean[fw_perm[:half_target]]

    # 3. Assemble 15,984 shuffled train rows + 16 balanced calib tail (8 Phil + 8 FineWeb)
    n_calib_half = 8
    calib_arr = np.concatenate([phil_selected[-n_calib_half:], fw_selected[-n_calib_half:]], axis=0)
    train_pool = np.concatenate([phil_selected[:-n_calib_half], fw_selected[:-n_calib_half]], axis=0)
    train_perm = rng.permutation(train_pool.shape[0])
    train_shuffled = train_pool[train_perm]
    final_arr = np.concatenate([train_shuffled, calib_arr], axis=0).astype(np.uint32, copy=False)

    # 4. Final end-to-end 64-gram verification on the exact saved array
    _, final_scrub = check_and_scrub_64gram(final_arr, combined_val, ngram=64, stride=16)
    if final_scrub["matched_windows"] != 0:
        raise RuntimeError(f"Final array still had {final_scrub['matched_windows']} matched 64-grams!")

    out_npy = args.out_dir / args.out_name
    np.save(out_npy, final_arr)
    meta = {
        "file": str(out_npy),
        "shape": list(final_arr.shape),
        "dtype": str(final_arr.dtype),
        "tokens": int(final_arr.size),
        "train_streams": int(train_shuffled.shape[0]),
        "calib_streams": int(calib_arr.shape[0]),
        "mix": {
            "philosophy_streams": int(half_target),
            "fineweb_edu_streams": int(half_target),
            "calib_phil": n_calib_half,
            "calib_fineweb": n_calib_half,
        },
        "fineweb_collection": {
            "docs_used": fw_docs_used,
            "rows_scanned": fw_rows_scanned,
            "val_skipped": fw_val_skipped,
            "max_streams_per_doc": args.max_streams_per_doc,
            "start_shard": args.start_shard,
            "shards_used": shards_used,
        },
        "scrub_phil_vs_combined_val": phil_scrub,
        "scrub_fw_vs_combined_val": fw_scrub,
        "final_verify_vs_combined_val": final_scrub,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path = out_npy.with_name(out_npy.stem + "_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[DONE] Saved {out_npy} shape={final_arr.shape} ({out_npy.stat().st_size / 1e6:.1f} MB) in {meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
