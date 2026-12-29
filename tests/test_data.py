"""Unit tests for memmap token/byte loaders and BPB conversion."""
import math

import numpy as np

from organos.data import eval_starts, nats_to_bpb, open_stream, sample_batch


def test_open_stream_and_sample_batch_uint16_and_uint8(tmp_path):
    for dtype_name, np_dtype in (("uint16", np.uint16), ("uint8", np.uint8)):
        arr = np.arange(200, dtype=np_dtype)
        p = tmp_path / f"stream_{dtype_name}.bin"
        arr.tofile(p)
        mm = open_stream(p, dtype=dtype_name)
        assert len(mm) == 200
        starts = np.array([0, 10, 50], dtype=np.int64)
        x, y = sample_batch(mm, starts, ctx=8)
        assert x.shape == (3, 8) and y.shape == (3, 8)
        assert (y - x == 1).all()


def test_eval_starts_and_bpb():
    starts = eval_starts(stream_len=1000, ctx=64, eval_tokens=256)
    assert list(starts) == [0, 64, 128, 192]
    # Byte stream (1 byte/token): 1 nat = 1/ln(2) bits per byte
    bpb = nats_to_bpb(math.log(2.0), bpt=1.0)
    assert bpb is not None and abs(bpb - 1.0) < 1e-9
    # 4 bytes/token -> 4x lower BPB for same nats/token
    bpb4 = nats_to_bpb(4.0 * math.log(2.0), bpt=4.0)
    assert bpb4 is not None and abs(bpb4 - 1.0) < 1e-9
