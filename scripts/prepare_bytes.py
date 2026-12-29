#!/usr/bin/env python3
"""Decode FineWeb-Edu uint16 BPE train.bin / val.bin into exact matched uint8 UTF-8 byte streams for H-Net."""
from __future__ import annotations

import argparse
from pathlib import Path

from organos.data import decode_tokens_to_bytes_file


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare UTF-8 byte streams for H-Net from BPE token files.")
    p.add_argument("--data-dir", required=True, help="Directory holding train.bin, val.bin, tokenizer.json")
    p.add_argument("--max-train-tokens", type=int, default=50_000_000, help="Tokens to decode into train_bytes.bin (~194 MB @ 50M)")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    tok_path = data_dir / "tokenizer.json"

    # Full val.bin -> val_bytes.bin (~8.1 MB)
    n_val = decode_tokens_to_bytes_file(data_dir / "val.bin", tok_path, data_dir / "val_bytes.bin")
    print(f"Wrote val_bytes.bin: {n_val:,} bytes ({n_val / 1e6:.2f} MB)")

    # Prefix of train.bin -> train_bytes.bin
    import numpy as np
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    stream = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    limit = min(len(stream), args.max_train_tokens)
    out_path = data_dir / "train_bytes.bin"
    total = 0
    chunk = 1_000_000
    with out_path.open("wb") as fh:
        for start in range(0, limit, chunk):
            end = min(limit, start + chunk)
            ids = np.asarray(stream[start:end], dtype=np.int64).tolist()
            raw = tok.decode(ids, skip_special_tokens=False).encode("utf-8")
            fh.write(raw)
            total += len(raw)
    print(f"Wrote train_bytes.bin: {total:,} bytes ({total / 1e6:.2f} MB) from {limit:,} BPE tokens")


if __name__ == "__main__":
    main()
