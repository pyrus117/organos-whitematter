#!/usr/bin/env python3
"""Build a ~4.4B-token FineWeb-Edu uint16 training corpus (Shards 000..004) matching Organos val.bin.

Starts by copying existing verified `count_corpus.bin` (Shard 000, 881,048,239 tokens) as the exact
prefix, then downloads Shards 001..004 from HuggingFaceFW/fineweb-edu (sample/10BT) ONE shard at a
time, applies the exact same doc-ID hash split (excluding 1% val-hashed docs) and BPE tokenizer
(`sha256: 6c93afdcbcb776d890f8460607cc0739f7206b7d4b7e048e4d638ed5eec1cc46`), appends uint16 token
IDs directly to `train_4b.bin`, and deletes each raw .parquet file immediately to keep disk usage
under ~11 GB peak.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

EOT = "<|eot|>"
EXPECTED_TOKENIZER_SHA256 = "6c93afdcbcb776d890f8460607cc0739f7206b7d4b7e048e4d638ed5eec1cc46"
SHARD_URL_TMPL = (
    "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/{idx:03d}_00000.parquet"
)
BATCH_SIZE = 1024


def split_of(doc_id: str) -> str:
    """Exact Organos / connectome-lm 1% doc-hash holdout rule."""
    return "val" if int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16) % 100 == 0 else "train"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".dl")
    t0 = time.perf_counter()
    print(f"[download] {url} -> {dst.name}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "organos-corpus-builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        done = 0
        last_print = t0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            now = time.perf_counter()
            if now - last_print >= 15.0:
                mb = done / (1024 * 1024)
                rate = mb / max(now - t0, 1e-6)
                pct = f" ({100.0 * done / total:.1f}%)" if total > 0 else ""
                print(f"  downloaded {mb:.1f} MiB{pct} at {rate:.1f} MiB/s", flush=True)
                last_print = now
    tmp.replace(dst)
    dt = time.perf_counter() - t0
    print(f"[download] finished {dst.name} ({dst.stat().st_size / (1024**3):.2f} GiB in {dt:.1f}s)", flush=True)


def tokenize_parquet_to_fh(parquet_path: Path, tok: Tokenizer, eot_id: int, out_fh, vocab: int) -> dict[str, int]:
    pf = pq.ParquetFile(parquet_path)
    missing = {"id", "text"} - set(pf.schema_arrow.names)
    if missing:
        raise RuntimeError(f"{parquet_path.name} missing columns {missing}")

    docs = val_skipped = eot_skipped = tokens = 0
    pending: list[str] = []
    t0 = time.perf_counter()

    def flush() -> None:
        nonlocal docs, tokens
        if not pending:
            return
        encs = tok.encode_batch(pending)
        buf = []
        for enc in encs:
            ids = enc.ids
            buf.extend(ids)
            buf.append(eot_id)
            docs += 1
        arr = np.asarray(buf, dtype=np.int64)
        if arr.size:
            max_id = int(arr.max())
            if max_id >= vocab:
                raise ValueError(f"token id {max_id} >= vocab {vocab}")
            arr.astype(np.uint16).tofile(out_fh)
            tokens += int(arr.size)
        pending.clear()

    for batch in pf.iter_batches(batch_size=BATCH_SIZE, columns=["id", "text"]):
        for doc_id, text in zip(batch.column("id").to_pylist(), batch.column("text").to_pylist()):
            if split_of(doc_id) != "train":
                val_skipped += 1
                continue
            if EOT in text:
                eot_skipped += 1
                continue
            pending.append(text)
            if len(pending) >= BATCH_SIZE:
                flush()
                if docs % (50 * BATCH_SIZE) == 0:
                    dt = time.perf_counter() - t0
                    print(
                        f"  tokenized {docs:,} docs, {tokens/1e6:.1f}M tokens ({tokens/max(dt,1e-6)/1e6:.2f}M tok/s)",
                        flush=True,
                    )
    flush()
    dt = time.perf_counter() - t0
    print(
        f"[tokenize] {parquet_path.name}: {docs:,} train docs ({val_skipped:,} val-skipped, "
        f"{eot_skipped:,} eot-skipped) -> {tokens:,} tokens in {dt:.1f}s",
        flush=True,
    )
    return {
        "train_docs": docs,
        "val_docs_skipped": val_skipped,
        "eot_docs_skipped": eot_skipped,
        "tokens": tokens,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build ~4.4B-token FineWeb-Edu uint16 corpus from shards 000..004.")
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/data"))
    p.add_argument("--prefix-bin", type=str, default="count_corpus.bin")
    p.add_argument("--prefix-manifest", type=str, default="count_corpus.json")
    p.add_argument("--out-name", type=str, default="train_4b.bin")
    p.add_argument("--shards", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--keep-parquet", action="store_true", help="Keep downloaded raw parquet shards")
    args = p.parse_args()

    data_dir = args.data_dir
    tok_path = data_dir / "tokenizer.json"
    out_path = data_dir / args.out_name
    manifest_out = out_path.with_suffix(".json")
    part_path = out_path.with_suffix(".bin.part")
    tmp_dir = data_dir / "_tmp_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if out_path.exists():
        sys.exit(f"Refusing to overwrite existing {out_path}")

    tok_sha = file_sha256(tok_path)
    if tok_sha != EXPECTED_TOKENIZER_SHA256:
        sys.exit(f"tokenizer.json sha256 mismatch: got {tok_sha}, expected {EXPECTED_TOKENIZER_SHA256}")
    tok = Tokenizer.from_file(str(tok_path))
    eot_id = tok.token_to_id(EOT)
    if eot_id is None:
        sys.exit(f"tokenizer missing EOT token {EOT!r}")

    prefix_path = data_dir / args.prefix_bin
    if not prefix_path.exists():
        sys.exit(f"Missing prefix corpus: {prefix_path}")

    shard_records: list[dict[str, object]] = []
    prefix_meta = json.loads((data_dir / args.prefix_manifest).read_text()) if (data_dir / args.prefix_manifest).exists() else {}
    prefix_tokens = prefix_path.stat().st_size // 2
    if prefix_meta and prefix_meta.get("tokens") != prefix_tokens:
        sys.exit(f"Prefix token count mismatch: file={prefix_tokens} vs manifest={prefix_meta.get('tokens')}")

    print(f"[init] Copying verified Shard 000 prefix ({prefix_tokens:,} tokens) -> {part_path.name}", flush=True)
    shutil.copyfile(prefix_path, part_path)
    shard_records.append(
        {
            "shard": "000_00000.parquet",
            "source": args.prefix_bin,
            "tokens": prefix_tokens,
            "train_docs": prefix_meta.get("docs"),
            "shard_sha256": prefix_meta.get("shard_sha256"),
        }
    )
    total_tokens = prefix_tokens

    with part_path.open("ab") as out_fh:
        for idx in args.shards:
            fname = f"{idx:03d}_00000.parquet"
            url = SHARD_URL_TMPL.format(idx=idx)
            pq_path = tmp_dir / fname
            if not pq_path.exists():
                download_file(url, pq_path)
            pq_sha = file_sha256(pq_path)
            stats = tokenize_parquet_to_fh(pq_path, tok, int(eot_id), out_fh, args.vocab)
            out_fh.flush()
            total_tokens += stats["tokens"]
            shard_records.append(
                {
                    "shard": fname,
                    "url": url,
                    "shard_sha256": pq_sha,
                    **stats,
                }
            )
            if not args.keep_parquet:
                pq_path.unlink(missing_ok=True)
            print(f"[progress] cumulative tokens = {total_tokens:,} ({total_tokens/1e9:.3f}B)", flush=True)

    actual_tokens = part_path.stat().st_size // 2
    if actual_tokens != total_tokens:
        sys.exit(f"Final file size mismatch: {actual_tokens} tokens on disk vs {total_tokens} counted")

    part_path.replace(out_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    info = {
        "file": out_path.name,
        "tokens": total_tokens,
        "dtype": "uint16",
        "vocab": args.vocab,
        "eot_id": int(eot_id),
        "tokenizer_sha256": tok_sha,
        "split": "train documents only (val iff int(sha256(id)[:8], 16) % 100 == 0)",
        "prefix_equals_count_corpus_tokens": prefix_tokens,
        "shards": shard_records,
    }
    manifest_out.write_text(json.dumps(info, indent=2) + "\n")
    print(f"[DONE] Wrote {out_path} ({total_tokens:,} tokens, {out_path.stat().st_size / (1024**3):.2f} GiB)", flush=True)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
