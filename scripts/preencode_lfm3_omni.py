"""Phase 2 Offline Multimodal Pre-Encoder for Frozen LiquidAI/LFM3-Omni-2B (Homelab RX 9060 XT, 0 CU).

Produces compact, strictly train/val-disjoint, memory-safe pre-encoded shards under
`/mnt/organos/runs/lfm3_omni_p2/shards/` (~1.8 GB total, <1.5 GiB VRAM, <1.6 GiB host RAM):

  1. Audio-In -> Text (`openslr/librispeech_asr`):
       - Train: 320 continuous intact-turn 4x512 streams from `train.clean.100` (shards 0000..0003)
       - Val:   40 speaker-disjoint intact-turn 4x512 streams from `test.clean`
       - Bar 7: 64 single-turn ASR clips with ground-truth transcripts (NLL + greedy WER)
  2. Speech-In <-> Speech-Out (`ylacombe/expresso` 48->24kHz + `parler-tts/mls_eng_10k` 16->24kHz):
       - Train: 320 intact-turn 4x512 streams (Expresso ex01..ex03 + MLS train 0000..0001), mixing
                TTS (`Read aloud`) and Speech-In -> Speech-Out continuation turns
       - Val:   40 speaker-disjoint intact-turn 4x512 streams (Expresso ex04 + MLS test)
       - Bar 7: 64 single-turn TTS clips (deterministic MaskGIT `audio_loss`)
  3. Long Video + Audio -> Text (`lmms-lab/LLaVA-Video-178K`, `1_2_m_academic_v0_1`):
       - Streamed on-the-fly via HTTP tar.gz (ZERO 5.3 GB tar written to disk!)
       - Deterministic SHA-256 video-ID split (`% 8 == 0` -> Val): 280 Train + 40 Val streams (4x512)
  4. ChartQA VQA Bar 7 (`lmms-lab/ChartQA`, test):
       - 64 real chart VQA turns with concise-answer prompt + exact ground-truth strings

All turns in Audio-In and Speech-Out are intact-turn aligned inside 512-token segments so no single
`(prompt -> answer)` pair is cut in half across a 512-token boundary (guaranteeing carry bars measure
pure cross-turn speaker/topic/discourse memory, not mid-turn truncation).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from lfm3_omni_preflight_p0_mm import (  # noqa: E402
    _pad_or_trim_stream,
    _tok_ids,
    decode_audio_bytes,
    decode_mp4_video_and_audio,
)
from organos.lfm3_omni import (  # noqa: E402
    MODALITY_AUDIO_IN,
    MODALITY_AUDIO_OUT,
    MODALITY_TEXT,
    MODALITY_VISION,
    Lfm3OmniPreEncoder,
)

PAD_ID = 124893


def download_temp(url: str, dst: Path, timeout: int = 300) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    tmp = dst.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "organos-p2-preencode/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dst)
    return dst


def save_sharded(samples: list[dict[str, Any]], out_dir: Path, shard_size: int = 32) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = 0
    for s in range(0, len(samples), shard_size):
        chunk = samples[s : s + shard_size]
        p = out_dir / f"shard_{n_shards:04d}.pt"
        tmp = p.with_suffix(".pt.tmp")
        torch.save(chunk, tmp)
        tmp.replace(p)
        n_shards += 1
    meta = {"n_samples": len(samples), "n_shards": n_shards, "shard_size": shard_size}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_sharded_count(out_dir: Path) -> int:
    mp = out_dir / "meta.json"
    if not mp.exists():
        return 0
    return int(json.loads(mp.read_text()).get("n_samples", 0))


def _align_turn_to_segment(
    ids: list[int],
    lbl: list[int],
    mods: list[int],
    valid: list[int],
    turn_len: int,
    *,
    seg_len: int = 512,
    stream_len: int = 2048,
) -> bool:
    """If `turn_len` would cross the current `seg_len` boundary, pad to the next segment start.

    Returns False if the turn cannot fit in the remaining stream (or exceeds `seg_len`).
    """
    if turn_len > seg_len:
        return False
    pos = len(ids)
    rem_in_seg = seg_len - (pos % seg_len)
    if turn_len > rem_in_seg:
        # Pad remainder of current segment with PAD_ID (valid=0, label=-100) so the turn stays 100% intact!
        if pos + rem_in_seg + turn_len > stream_len:
            return False
        ids.extend([PAD_ID] * rem_in_seg)
        lbl.extend([-100] * rem_in_seg)
        mods.extend([MODALITY_TEXT] * rem_in_seg)
        valid.extend([0] * rem_in_seg)
    return len(ids) + turn_len <= stream_len


def _finalize_aligned_stream(
    ids: list[int],
    lbl: list[int],
    mods: list[int],
    valid: list[int],
    *,
    stream_len: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift text labels by 1 cleanly within valid spans and pad tail to `stream_len`."""
    n = len(ids)
    # Within each segment, pos t predicts lbl[t+1] (unless pos t is the last token of a segment or next token is pad!)
    tgt = [-100] * n
    for i in range(n - 1):
        if valid[i] == 1 and valid[i + 1] == 1 and ((i + 1) % 512 != 0):
            tgt[i] = lbl[i + 1]
    if n < stream_len:
        pad_n = stream_len - n
        ids = ids + [PAD_ID] * pad_n
        tgt = tgt + [-100] * pad_n
        mods = mods + [MODALITY_TEXT] * pad_n
        valid = valid + [0] * pad_n
    return (
        np.asarray(ids[:stream_len], dtype=np.uint32),
        np.asarray(tgt[:stream_len], dtype=np.int32),
        np.asarray(mods[:stream_len], dtype=np.uint8),
        np.asarray(valid[:stream_len], dtype=np.uint8),
    )


def build_audio_in_dataset(
    pre: Lfm3OmniPreEncoder,
    out_root: Path,
    tmp_dir: Path,
    *,
    n_train: int = 320,
    n_val: int = 40,
    n_bar7_asr: int = 64,
    stream_len: int = 2048,
) -> dict[str, Any]:
    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    aud_tok = int(pre.omni_cfg.audio_token_id)
    user_pre = _tok_ids(tok, "<|im_start|>user\n")
    user_post = _tok_ids(tok, "\nTranscribe.<|im_end|>\n<|im_start|>assistant\n")
    turn_end = _tok_ids(tok, "<|im_end|>\n")

    def encode_chapters_from_urls(urls: list[str], target: int, bar7_limit: int = 0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        samples: list[dict[str, Any]] = []
        bar7_items: list[dict[str, Any]] = []
        for url in urls:
            if len(samples) >= target and len(bar7_items) >= bar7_limit:
                break
            pq_path = tmp_dir / f"_tmp_ls_{Path(url).parent.name}_{Path(url).name}"
            download_temp(url, pq_path)
            try:
                pf = pq.ParquetFile(pq_path)
                chapters: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
                for batch in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "chapter_id", "id"]):
                    for row in batch.to_pylist():
                        chapters[(int(row["speaker_id"]), int(row["chapter_id"]))].append(row)
                for (spk, chap), rows in sorted(chapters.items(), key=lambda kv: len(kv[1]), reverse=True):
                    if len(samples) >= target and len(bar7_items) >= bar7_limit:
                        break
                    rows.sort(key=lambda r: str(r["id"]))
                    # Collect Bar 7 single-turn ASR items (1-2 utterances per speaker)
                    if len(bar7_items) < bar7_limit:
                        for r in rows[:2]:
                            if len(bar7_items) >= bar7_limit:
                                break
                            wav16 = decode_audio_bytes(r["audio"]["bytes"], target_sr=16_000)
                            if wav16.size < 1600 or wav16.size > 16_000 * 25:
                                continue
                            ain_pre, n_a = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
                            txt_clean = str(r["text"]).strip()
                            txt_ids = _tok_ids(tok, txt_clean)
                            t_ids = user_pre + [vis_start] + [aud_tok] * n_a + [vis_end] + user_post + txt_ids + turn_end
                            if n_a == 0 or len(t_ids) > 512:
                                continue
                            t_lbl = [-100] * (len(user_pre) + 1 + n_a + 1 + len(user_post)) + txt_ids + turn_end
                            t_mods = (
                                [MODALITY_TEXT] * (len(user_pre) + 1)
                                + [MODALITY_AUDIO_IN] * n_a
                                + [MODALITY_TEXT] * (1 + len(user_post) + len(txt_ids) + len(turn_end))
                            )
                            in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(t_ids, t_lbl, t_mods, stream_len=512)
                            bar7_items.append(
                                {
                                    "kind": "asr_bar7",
                                    "meta": {"speaker_id": spk, "chapter_id": chap, "ref_text": txt_clean},
                                    "input_ids": in_ids,
                                    "text_labels": tgt_lbl,
                                    "modality_ids": in_mods,
                                    "valid_mask": valid,
                                    "audio_in_pre": ain_pre,
                                }
                            )

                    if len(samples) >= target:
                        continue
                    cursor = 0
                    while cursor < len(rows) and len(samples) < target:
                        ids: list[int] = []
                        lbl: list[int] = []
                        mods: list[int] = []
                        valid: list[int] = []
                        ain_chunks: list[torch.Tensor] = []
                        n_turns = 0
                        while cursor < len(rows):
                            r = rows[cursor]
                            wav16 = decode_audio_bytes(r["audio"]["bytes"], target_sr=16_000)
                            if wav16.size < 1600:
                                cursor += 1
                                continue
                            ain_pre, n_a = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
                            if n_a == 0:
                                cursor += 1
                                continue
                            txt_clean = str(r["text"]).strip()
                            txt_ids = _tok_ids(tok, txt_clean)
                            t_ids = user_pre + [vis_start] + [aud_tok] * n_a + [vis_end] + user_post + txt_ids + turn_end
                            if len(t_ids) > 512:
                                cursor += 1
                                continue
                            if not _align_turn_to_segment(ids, lbl, mods, valid, len(t_ids), seg_len=512, stream_len=stream_len):
                                break
                            t_lbl = [-100] * (len(user_pre) + 1 + n_a + 1 + len(user_post)) + txt_ids + turn_end
                            t_mods = (
                                [MODALITY_TEXT] * (len(user_pre) + 1)
                                + [MODALITY_AUDIO_IN] * n_a
                                + [MODALITY_TEXT] * (1 + len(user_post) + len(txt_ids) + len(turn_end))
                            )
                            ids.extend(t_ids)
                            lbl.extend(t_lbl)
                            mods.extend(t_mods)
                            valid.extend([1] * len(t_ids))
                            ain_chunks.append(ain_pre)
                            n_turns += 1
                            cursor += 1
                        if n_turns < 4 or len(ids) < 1100 or not ain_chunks:
                            break
                        in_ids, tgt_lbl, in_mods, val_arr = _finalize_aligned_stream(ids, lbl, mods, valid, stream_len=stream_len)
                        n_aud_kept = int((in_ids == aud_tok).sum())
                        ain_cat = torch.cat(ain_chunks, dim=0)
                        assert ain_cat.shape[0] == n_aud_kept, f"{ain_cat.shape[0]} != {n_aud_kept}"
                        samples.append(
                            {
                                "kind": "audio_in",
                                "meta": {"speaker_id": spk, "chapter_id": chap, "turns": n_turns, "valid_tokens": int(val_arr.sum())},
                                "input_ids": in_ids,
                                "text_labels": tgt_lbl,
                                "modality_ids": in_mods,
                                "valid_mask": val_arr,
                                "audio_in_pre": ain_cat,
                            }
                        )
            finally:
                if pq_path.exists():
                    pq_path.unlink()
            print(f"  [audio_in] progress samples={len(samples)}/{target} bar7={len(bar7_items)}/{bar7_limit}", flush=True)
        return samples, bar7_items

    stats: dict[str, Any] = {}
    val_dir = out_root / "audio_in" / "val"
    bar7_path = out_root / "bar7" / "asr_bar7_64.pt"
    if load_sharded_count(val_dir) >= n_val and bar7_path.exists():
        print(f"[audio_in] Reusing val ({load_sharded_count(val_dir)}) & bar7 ASR", flush=True)
    else:
        val_urls = [
            "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all/test.clean/0000.parquet",
            "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all/test.other/0000.parquet",
        ]
        val_s, b7_s = encode_chapters_from_urls(val_urls, target=n_val, bar7_limit=n_bar7_asr)
        stats["val"] = save_sharded(val_s, val_dir, shard_size=32)
        bar7_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(b7_s, bar7_path)
        print(f"[audio_in] Saved val={len(val_s)} streams, bar7_asr={len(b7_s)} items", flush=True)

    train_dir = out_root / "audio_in" / "train"
    if load_sharded_count(train_dir) >= n_train:
        print(f"[audio_in] Reusing train ({load_sharded_count(train_dir)})", flush=True)
    else:
        tr_urls = [
            f"https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all/train.clean.100/{i:04d}.parquet"
            for i in range(6)
        ]
        tr_s, _ = encode_chapters_from_urls(tr_urls, target=n_train, bar7_limit=0)
        stats["train"] = save_sharded(tr_s, train_dir, shard_size=32)
        print(f"[audio_in] Saved train={len(tr_s)} streams", flush=True)
    return stats


def build_speech_out_dataset(
    pre: Lfm3OmniPreEncoder,
    out_root: Path,
    tmp_dir: Path,
    *,
    n_train: int = 320,
    n_val: int = 40,
    n_bar7_tts: int = 64,
    stream_len: int = 2048,
) -> dict[str, Any]:
    """Build speaker-disjoint Speech-In <-> Speech-Out & TTS streams from Expresso (48->24kHz) + MLS-10k (16->24kHz)."""
    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    aud_tok = int(pre.omni_cfg.audio_token_id)
    aud_start = int(pre.omni_cfg.audio_start_token_id)
    ao_tok = int(pre.omni_cfg.audio_out_token_id)

    u_tts_pre = _tok_ids(tok, "<|im_start|>user\nRead aloud: ")
    u_tts_post = _tok_ids(tok, "<|im_end|>\n<|im_start|>assistant\n")
    u_cont_pre = _tok_ids(tok, "<|im_start|>user\n")
    u_cont_post = _tok_ids(tok, "\nContinue speaking: ")
    turn_end = _tok_ids(tok, "<|im_end|>\n")

    def encode_groups(
        groups: list[tuple[str, list[dict[str, Any]]]],
        target: int,
        *,
        speech_in_prob: float = 0.5,
        bar7_limit: int = 0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        samples: list[dict[str, Any]] = []
        bar7_items: list[dict[str, Any]] = []

        for g_key, rows in groups:
            if len(samples) >= target and len(bar7_items) >= bar7_limit:
                break
            if len(bar7_items) < bar7_limit:
                for r in rows[:4]:
                    if len(bar7_items) >= bar7_limit:
                        break
                    wav24 = decode_audio_bytes(r["audio"]["bytes"], target_sr=24_000)
                    if wav24.size < 4800 or wav24.size > 24_000 * 20:
                        continue
                    codes = pre.encode_audio_out_codes(wav24, chunk_sec=30.0, append_eos=True)
                    n_f = int(codes.shape[0])
                    txt_ids = _tok_ids(tok, str(r["text"]).strip())
                    t_ids = u_tts_pre + txt_ids + u_tts_post + [aud_start] + [ao_tok] * n_f + turn_end
                    if len(t_ids) > 512:
                        continue
                    t_lbl = [-100] * (len(t_ids) - len(turn_end)) + turn_end
                    t_mods = (
                        [MODALITY_TEXT] * (len(u_tts_pre) + len(txt_ids) + len(u_tts_post) + 1)
                        + [MODALITY_AUDIO_OUT] * n_f
                        + [MODALITY_TEXT] * len(turn_end)
                    )
                    in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(t_ids, t_lbl, t_mods, stream_len=512)
                    n_ao = int((in_ids == ao_tok).sum())
                    bar7_items.append(
                        {
                            "kind": "tts_bar7",
                            "meta": {"group": g_key},
                            "input_ids": in_ids,
                            "text_labels": tgt_lbl,
                            "modality_ids": in_mods,
                            "valid_mask": valid,
                            "audio_out_codes": codes[:n_ao],
                            "audio_out_supervised": np.ones(n_ao, dtype=np.uint8),
                        }
                    )

            if len(samples) >= target:
                continue
            cursor = 0
            while cursor < len(rows) and len(samples) < target:
                ids: list[int] = []
                lbl: list[int] = []
                mods: list[int] = []
                valid: list[int] = []
                ain_chunks: list[torch.Tensor] = []
                code_chunks: list[torch.Tensor] = []
                use_s2s = (len(samples) % 2 == 1) and (speech_in_prob > 0.0)
                n_turns = 0
                while cursor < len(rows):
                    if use_s2s and cursor + 1 < len(rows):
                        r_in, r_out = rows[cursor], rows[cursor + 1]
                        wav16 = decode_audio_bytes(r_in["audio"]["bytes"], target_sr=16_000)
                        wav24 = decode_audio_bytes(r_out["audio"]["bytes"], target_sr=24_000)
                        if wav16.size < 1600 or wav24.size < 4800:
                            cursor += 1
                            continue
                        ain_pre, n_a = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
                        codes = pre.encode_audio_out_codes(wav24, chunk_sec=30.0, append_eos=True)
                        n_f = int(codes.shape[0])
                        txt_out = _tok_ids(tok, str(r_out["text"]).strip())
                        t_ids = (
                            u_cont_pre + [vis_start] + [aud_tok] * n_a + [vis_end]
                            + u_cont_post + txt_out + u_tts_post
                            + [aud_start] + [ao_tok] * n_f + turn_end
                        )
                        if n_a == 0 or len(t_ids) > 512:
                            cursor += 1
                            continue
                        if not _align_turn_to_segment(ids, lbl, mods, valid, len(t_ids), seg_len=512, stream_len=stream_len):
                            break
                        t_lbl = [-100] * (len(t_ids) - len(turn_end)) + turn_end
                        t_mods = (
                            [MODALITY_TEXT] * (len(u_cont_pre) + 1)
                            + [MODALITY_AUDIO_IN] * n_a
                            + [MODALITY_TEXT] * (1 + len(u_cont_post) + len(txt_out) + len(u_tts_post) + 1)
                            + [MODALITY_AUDIO_OUT] * n_f
                            + [MODALITY_TEXT] * len(turn_end)
                        )
                        ids.extend(t_ids)
                        lbl.extend(t_lbl)
                        mods.extend(t_mods)
                        valid.extend([1] * len(t_ids))
                        ain_chunks.append(ain_pre)
                        code_chunks.append(codes)
                        n_turns += 1
                        cursor += 2
                    else:
                        r = rows[cursor]
                        wav24 = decode_audio_bytes(r["audio"]["bytes"], target_sr=24_000)
                        if wav24.size < 4800:
                            cursor += 1
                            continue
                        codes = pre.encode_audio_out_codes(wav24, chunk_sec=30.0, append_eos=True)
                        n_f = int(codes.shape[0])
                        txt_ids = _tok_ids(tok, str(r["text"]).strip())
                        t_ids = u_tts_pre + txt_ids + u_tts_post + [aud_start] + [ao_tok] * n_f + turn_end
                        if len(t_ids) > 512:
                            cursor += 1
                            continue
                        if not _align_turn_to_segment(ids, lbl, mods, valid, len(t_ids), seg_len=512, stream_len=stream_len):
                            break
                        t_lbl = [-100] * (len(t_ids) - len(turn_end)) + turn_end
                        t_mods = (
                            [MODALITY_TEXT] * (len(u_tts_pre) + len(txt_ids) + len(u_tts_post) + 1)
                            + [MODALITY_AUDIO_OUT] * n_f
                            + [MODALITY_TEXT] * len(turn_end)
                        )
                        ids.extend(t_ids)
                        lbl.extend(t_lbl)
                        mods.extend(t_mods)
                        valid.extend([1] * len(t_ids))
                        code_chunks.append(codes)
                        n_turns += 1
                        cursor += 1
                if n_turns < 4 or len(ids) < 1100 or not code_chunks:
                    break
                in_ids, tgt_lbl, in_mods, val_arr = _finalize_aligned_stream(ids, lbl, mods, valid, stream_len=stream_len)
                n_ao_kept = int((in_ids == ao_tok).sum())
                n_ain_kept = int((in_ids == aud_tok).sum())
                codes_cat = torch.cat(code_chunks, dim=0)
                ain_cat = torch.cat(ain_chunks, dim=0) if ain_chunks else torch.empty((0, 768), dtype=torch.bfloat16)
                assert codes_cat.shape[0] == n_ao_kept and ain_cat.shape[0] == n_ain_kept
                samples.append(
                    {
                        "kind": "speech_out",
                        "meta": {"group": g_key, "s2s": use_s2s, "turns": n_turns, "n_frames": n_ao_kept, "valid_tokens": int(val_arr.sum())},
                        "input_ids": in_ids,
                        "text_labels": tgt_lbl,
                        "modality_ids": in_mods,
                        "valid_mask": val_arr,
                        "audio_in_pre": ain_cat,
                        "audio_out_codes": codes_cat,
                        "audio_out_supervised": np.ones(n_ao_kept, dtype=np.uint8),
                    }
                )
        return samples, bar7_items

    stats: dict[str, Any] = {}
    val_dir = out_root / "speech_out" / "val"
    bar7_path = out_root / "bar7" / "tts_bar7_64.pt"

    if load_sharded_count(val_dir) >= n_val and bar7_path.exists():
        print(f"[speech_out] Reusing val ({load_sharded_count(val_dir)}) & bar7 TTS", flush=True)
    else:
        val_groups: list[tuple[str, list[dict[str, Any]]]] = []
        # Part 1: Expresso held-out speaker ex04 (shards 9..11 are pure ex04; 48->24kHz studio)
        ex_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx in (10, 11):
            url = f"https://huggingface.co/datasets/ylacombe/expresso/resolve/main/read/train-{idx:05d}-of-00012.parquet"
            pq_p = tmp_dir / f"_tmp_ex_{idx:05d}.parquet"
            download_temp(url, pq_p)
            try:
                pf = pq.ParquetFile(pq_p)
                for b in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "style", "id"]):
                    for row in b.to_pylist():
                        if str(row["speaker_id"]) == "ex04":
                            ex_groups[f"ex04_{row['style']}"].append(row)
            finally:
                if pq_p.exists():
                    pq_p.unlink()
        for k, rows in sorted(ex_groups.items(), key=lambda kv: len(kv[1]), reverse=True):
            rows.sort(key=lambda r: str(r["id"]))
            val_groups.append((k, rows))

        # Part 2: MLS-10k test split (strictly disjoint speakers!)
        mls_test_url = "https://huggingface.co/datasets/parler-tts/mls_eng_10k/resolve/main/data/test-00000-of-00001.parquet"
        pq_mls = tmp_dir / "_tmp_mls_test.parquet"
        download_temp(mls_test_url, pq_mls)
        try:
            pf = pq.ParquetFile(pq_mls)
            top_cols = set(pf.schema_arrow.names)
            cols = [c for c in ["audio", "transcript", "text", "speaker_id", "book_id"] if c in top_cols]
            tcol = "transcript" if "transcript" in cols else "text"
            mls_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for b in pf.iter_batches(batch_size=256, columns=cols):
                for row in b.to_pylist():
                    row["text"] = row[tcol]
                    mls_g[f"mls_{row.get('speaker_id', 's')}_{row.get('book_id', 'b')}"].append(row)
            for k, rows in sorted(mls_g.items(), key=lambda kv: len(kv[1]), reverse=True):
                val_groups.append((k, rows))
        finally:
            if pq_mls.exists():
                pq_mls.unlink()

        val_s, b7_s = encode_groups(val_groups, target=n_val, speech_in_prob=0.5, bar7_limit=n_bar7_tts)
        stats["val"] = save_sharded(val_s, val_dir, shard_size=32)
        bar7_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(b7_s, bar7_path)
        print(f"[speech_out] Saved val={len(val_s)} streams, bar7_tts={len(b7_s)} items", flush=True)

    train_dir = out_root / "speech_out" / "train"
    if load_sharded_count(train_dir) >= n_train:
        print(f"[speech_out] Reusing train ({load_sharded_count(train_dir)})", flush=True)
    else:
        tr_samples: list[dict[str, Any]] = []
        # Part 1: Expresso ex01 (0,1), ex02 (3,4), ex03 (6,7) — strictly excluding ex04!
        ex_target = n_train // 2
        for idx in (0, 3, 6, 1, 4, 7):
            if len(tr_samples) >= ex_target:
                break
            url = f"https://huggingface.co/datasets/ylacombe/expresso/resolve/main/read/train-{idx:05d}-of-00012.parquet"
            pq_p = tmp_dir / f"_tmp_ex_{idx:05d}.parquet"
            download_temp(url, pq_p)
            try:
                pf = pq.ParquetFile(pq_p)
                ex_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for b in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "style", "id"]):
                    for row in b.to_pylist():
                        if str(row["speaker_id"]) != "ex04":
                            ex_g[f"{row['speaker_id']}_{row['style']}"].append(row)
                ex_list = [(k, sorted(v, key=lambda r: str(r["id"]))) for k, v in sorted(ex_g.items(), key=lambda kv: len(kv[1]), reverse=True)]
                s_ex, _ = encode_groups(ex_list, target=ex_target - len(tr_samples), speech_in_prob=0.5, bar7_limit=0)
                tr_samples.extend(s_ex)
                print(f"  [speech_out] Expresso shard {idx} -> total={len(tr_samples)}/{ex_target}", flush=True)
            finally:
                if pq_p.exists():
                    pq_p.unlink()

        # Part 2: MLS-10k train shards 0..3 (~160 multi-speaker streams)
        for idx in range(6):
            if len(tr_samples) >= n_train:
                break
            url = f"https://huggingface.co/datasets/parler-tts/mls_eng_10k/resolve/main/data/train-{idx:05d}-of-00317.parquet"
            pq_p = tmp_dir / f"_tmp_mls_tr_{idx:05d}.parquet"
            download_temp(url, pq_p)
            try:
                pf = pq.ParquetFile(pq_p)
                top_cols = set(pf.schema_arrow.names)
                cols = [c for c in ["audio", "transcript", "text", "speaker_id", "book_id"] if c in top_cols]
                tcol = "transcript" if "transcript" in cols else "text"
                mg: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for b in pf.iter_batches(batch_size=256, columns=cols):
                    for row in b.to_pylist():
                        row["text"] = row[tcol]
                        mg[f"mls_{row.get('speaker_id', 's')}_{row.get('book_id', 'b')}"].append(row)
                mlist = sorted(mg.items(), key=lambda kv: len(kv[1]), reverse=True)
                s_m, _ = encode_groups(mlist, target=n_train - len(tr_samples), speech_in_prob=0.5, bar7_limit=0)
                tr_samples.extend(s_m)
                print(f"  [speech_out] MLS shard {idx} -> total train={len(tr_samples)}/{n_train}", flush=True)
            finally:
                if pq_p.exists():
                    pq_p.unlink()
        stats["train"] = save_sharded(tr_samples, train_dir, shard_size=32)
        print(f"[speech_out] Saved train={len(tr_samples)} streams", flush=True)
    return stats


def build_video_audio_dataset(
    pre: Lfm3OmniPreEncoder,
    out_root: Path,
    tmp_dir: Path,
    *,
    n_train: int = 280,
    n_val: int = 40,
    stream_len: int = 2048,
) -> dict[str, Any]:
    """Stream real 1-2 min videos on-the-fly from `LLaVA-Video-178K` with deterministic SHA-256 train/val split."""
    tr_dir = out_root / "video_audio" / "train"
    va_dir = out_root / "video_audio" / "val"
    if load_sharded_count(tr_dir) >= n_train and load_sharded_count(va_dir) >= n_val:
        print(f"[video_audio] Reusing train={load_sharded_count(tr_dir)} val={load_sharded_count(va_dir)}", flush=True)
        return {}

    from huggingface_hub import hf_hub_download

    cap_path = hf_hub_download(
        "lmms-lab/LLaVA-Video-178K", "1_2_m_academic_v0_1/1_2_m_academic_v0_1_cap_processed.json", repo_type="dataset"
    )
    oe_path = hf_hub_download(
        "lmms-lab/LLaVA-Video-178K", "1_2_m_academic_v0_1/1_2_m_academic_oe_v0_1_qa_processed.json", repo_type="dataset"
    )
    caps = json.load(open(cap_path))
    oes = json.load(open(oe_path))
    vid_turns: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item in caps + oes:
        v_key = Path(str(item.get("video", item.get("id", "")))).stem
        conv = item.get("conversations", [])
        for i in range(0, len(conv) - 1, 2):
            u_txt = str(conv[i].get("value", "")).replace("<image>\n", "").replace("<image>", "").strip()
            a_txt = str(conv[i + 1].get("value", "")).strip()
            if u_txt and a_txt:
                vid_turns[v_key].append((u_txt, a_txt))

    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    vid_tok = int(pre.omni_cfg.video_token_id)
    aud_tok = int(pre.omni_cfg.audio_token_id)
    temporal_patch = int(pre.processor.video_processor.temporal_patch_size)
    merge_size = int(pre.processor.video_processor.merge_size)
    sec_per_aud_tok = 0.08

    tr_samples: list[dict[str, Any]] = []
    va_samples: list[dict[str, Any]] = []
    seen_stems: set[str] = set()

    for tar_idx in range(1, 5):
        if len(tr_samples) >= n_train and len(va_samples) >= n_val:
            break
        tar_url = (
            "https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K/resolve/main/"
            f"1_2_m_academic_v0_1/1_2_m_academic_v0_1_videos_{tar_idx}.tar.gz"
        )
        print(f"[video_audio] Streaming shard {tar_idx} on-the-fly ({len(tr_samples)}/{n_train} tr, {len(va_samples)}/{n_val} val)...", flush=True)
        req = urllib.request.Request(tar_url, headers={"User-Agent": "organos-p2-preencode/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                for member in tf:
                    if len(tr_samples) >= n_train and len(va_samples) >= n_val:
                        break
                    if not member.isfile() or not member.name.lower().endswith((".mp4", ".mkv", ".webm")):
                        continue
                    stem = Path(member.name).stem
                    if stem in seen_stems:
                        continue
                    turns = vid_turns.get(stem)
                    if not turns:
                        continue
                    is_val = (int(hashlib.sha256(stem.encode("utf-8")).hexdigest()[:8], 16) % 8) == 0
                    if is_val and len(va_samples) >= n_val:
                        continue
                    if not is_val and len(tr_samples) >= n_train:
                        continue

                    fobj = tf.extractfile(member)
                    if fobj is None:
                        continue
                    mp4_bytes = fobj.read()
                    if len(mp4_bytes) < 50_000 or len(mp4_bytes) > 60_000_000:
                        continue
                    try:
                        frames_rgb, ts_list, wav16, dur = decode_mp4_video_and_audio(
                            mp4_bytes, target_fps=0.5, resize_hw=256, max_frames=36, audio_sr=16_000
                        )
                    except Exception:
                        continue
                    if len(frames_rgb) < 8:
                        continue
                    if len(frames_rgb) % temporal_patch != 0:
                        frames_rgb.append(frames_rgb[-1])
                        ts_list.append(ts_list[-1])

                    vid_np = np.stack(frames_rgb, axis=0)
                    vp_out = pre.processor.video_processor(videos=[vid_np], do_sample_frames=False, return_tensors="pt")
                    grid = vp_out["video_grid_thw"]
                    t_groups = int(grid[0, 0])
                    patch_toks = int(grid[0, 1] * grid[0, 2] // (merge_size**2))
                    vis_embeds = pre.encode_vision_chunked(vp_out["pixel_values_videos"], grid).cpu()

                    ain_pre = torch.empty((0, 768), dtype=torch.bfloat16)
                    bounds = None
                    if wav16.size >= 16_000:
                        ain_pre, n_a_tot = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
                        if n_a_tot > 0:
                            starts = [ts_list[i] for i in range(0, len(ts_list), temporal_patch)][:t_groups]
                            raw_b = [0] + [min(n_a_tot, round(st / sec_per_aud_tok)) for st in starts[1:]] + [n_a_tot]
                            bounds = [max(raw_b[: i + 1]) for i in range(len(raw_b))]

                    max_media_budget = stream_len - 560
                    ids: list[int] = _tok_ids(tok, "<|im_start|>user\n") + [vis_start]
                    lbl: list[int] = [-100] * len(ids)
                    mods: list[int] = [MODALITY_TEXT] * len(ids)

                    vis_used = 0
                    for g_idx in range(t_groups):
                        t_mid = 0.5 * (ts_list[g_idx * temporal_patch] + ts_list[g_idx * temporal_patch + temporal_patch - 1])
                        ts_toks = _tok_ids(tok, f"<{t_mid:.1f} seconds>")
                        n_ag = (bounds[g_idx + 1] - bounds[g_idx]) if bounds is not None else 0
                        step_len = len(ts_toks) + 1 + patch_toks + 1 + n_ag
                        if len(ids) + step_len + 2 > max_media_budget:
                            break
                        ids.extend(ts_toks + [vis_start] + [vid_tok] * patch_toks + [vis_end] + [aud_tok] * n_ag)
                        lbl.extend([-100] * step_len)
                        mods.extend(
                            [MODALITY_TEXT] * (len(ts_toks) + 1)
                            + [MODALITY_VISION] * patch_toks
                            + [MODALITY_TEXT]
                            + [MODALITY_AUDIO_IN] * n_ag
                        )
                        vis_used += patch_toks
                    if vis_used < 128:
                        continue
                    ids.append(vis_end)
                    lbl.append(-100)
                    mods.append(MODALITY_TEXT)

                    n_turns_added = 0
                    for t_i, (u_txt, a_txt) in enumerate(turns):
                        u_pre = (
                            _tok_ids(tok, "\n" + u_txt + "<|im_end|>\n<|im_start|>assistant\n")
                            if t_i == 0
                            else _tok_ids(tok, "<|im_start|>user\n" + u_txt + "<|im_end|>\n<|im_start|>assistant\n")
                        )
                        a_toks = _tok_ids(tok, a_txt)
                        end_toks = _tok_ids(tok, "<|im_end|>\n")
                        if len(ids) + len(u_pre) + len(a_toks) + len(end_toks) > stream_len + 1:
                            rem = (stream_len + 1) - len(ids) - len(u_pre) - len(end_toks)
                            if t_i == 0 and rem >= 80:
                                a_toks = a_toks[:rem]
                            else:
                                break
                        ids.extend(u_pre + a_toks + end_toks)
                        lbl.extend([-100] * len(u_pre) + a_toks + end_toks)
                        mods.extend([MODALITY_TEXT] * (len(u_pre) + len(a_toks) + len(end_toks)))
                        n_turns_added += 1

                    if n_turns_added == 0:
                        continue
                    in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(ids, lbl, mods, stream_len=stream_len)
                    n_v_kept = int((in_ids == vid_tok).sum())
                    n_a_kept = int((in_ids == aud_tok).sum())
                    rec = {
                        "kind": "video_audio",
                        "meta": {"video": stem, "duration_sec": round(dur, 1), "vis_tokens": n_v_kept, "aud_tokens": n_a_kept, "turns": n_turns_added},
                        "input_ids": in_ids,
                        "text_labels": tgt_lbl,
                        "modality_ids": in_mods,
                        "valid_mask": valid,
                        "vision_embeds": vis_embeds[:n_v_kept],
                        "audio_in_pre": ain_pre[:n_a_kept] if n_a_kept > 0 else torch.empty((0, 768), dtype=torch.bfloat16),
                    }
                    seen_stems.add(stem)
                    if is_val:
                        va_samples.append(rec)
                    else:
                        tr_samples.append(rec)
                    tot_v = len(tr_samples) + len(va_samples)
                    if tot_v % 20 == 0:
                        print(f"  [video_audio] encoded train={len(tr_samples)}/{n_train} val={len(va_samples)}/{n_val}", flush=True)

    return {
        "train": save_sharded(tr_samples, tr_dir, shard_size=16),
        "val": save_sharded(va_samples, va_dir, shard_size=16),
    }


def build_vqa_bar7(pre: Lfm3OmniPreEncoder, out_root: Path, *, n_items: int = 64) -> int:
    bar7_path = out_root / "bar7" / "vqa_chartqa_64.pt"
    if bar7_path.exists():
        print(f"[vqa_bar7] Reusing {bar7_path}", flush=True)
        return len(torch.load(bar7_path, map_location="cpu", weights_only=False))

    from huggingface_hub import hf_hub_download

    pq_file = hf_hub_download("lmms-lab/ChartQA", "data/test-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(pq_file)
    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    img_tok = int(pre.omni_cfg.image_token_id)

    items: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if len(items) >= n_items:
                break
            img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            if max(img.size) > 512:
                img.thumbnail((512, 512), Image.Resampling.BICUBIC)
            vf = pre.processor.image_processor(images=[img], return_tensors="pt")
            vis_emb = pre.encode_vision_chunked(vf["pixel_values"], vf["image_grid_thw"]).cpu()
            n_v = int(vis_emb.shape[0])
            u_pre = _tok_ids(tok, "<|im_start|>user\n")
            q_toks = _tok_ids(tok, f"\n{row['question']}\nAnswer concisely with a single word or number.<|im_end|>\n<|im_start|>assistant\n")
            ans_str = str(row["answer"]).strip()
            a_toks = _tok_ids(tok, ans_str)
            end_toks = _tok_ids(tok, "<|im_end|>\n")
            ids = u_pre + [vis_start] + [img_tok] * n_v + [vis_end] + q_toks + a_toks + end_toks
            if len(ids) > 512:
                continue
            lbl = [-100] * (len(u_pre) + 1 + n_v + 1 + len(q_toks)) + a_toks + end_toks
            mods = [MODALITY_TEXT] * (len(u_pre) + 1) + [MODALITY_VISION] * n_v + [MODALITY_TEXT] * (1 + len(q_toks) + len(a_toks) + len(end_toks))
            in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(ids, lbl, mods, stream_len=512)
            items.append(
                {
                    "kind": "vqa_bar7",
                    "meta": {"question": str(row["question"]), "answer": ans_str},
                    "input_ids": in_ids,
                    "text_labels": tgt_lbl,
                    "modality_ids": in_mods,
                    "valid_mask": valid,
                    "vision_embeds": vis_emb,
                }
            )
        if len(items) >= n_items:
            break
    bar7_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(items, bar7_path)
    print(f"[vqa_bar7] Saved {len(items)} ChartQA items -> {bar7_path}", flush=True)
    return len(items)


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-encode Phase 2 Multimodal Train/Val/Bar7 shards for LFM3-Omni-2B.")
    p.add_argument("--model-dir", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B"))
    p.add_argument("--out-root", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p2/shards"))
    p.add_argument("--n-audio-in-train", type=int, default=320)
    p.add_argument("--n-audio-in-val", type=int, default=40)
    p.add_argument("--n-speech-out-train", type=int, default=320)
    p.add_argument("--n-speech-out-val", type=int, default=40)
    p.add_argument("--n-video-train", type=int, default=280)
    p.add_argument("--n-video-val", type=int, default=40)
    args = p.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tmp_dir = args.out_root.parent / "_tmp_downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    pre = Lfm3OmniPreEncoder(args.model_dir, device=dev, dtype=torch.bfloat16)
    summary: dict[str, Any] = {}
    summary["audio_in"] = build_audio_in_dataset(
        pre, args.out_root, tmp_dir, n_train=args.n_audio_in_train, n_val=args.n_audio_in_val
    )
    summary["speech_out"] = build_speech_out_dataset(
        pre, args.out_root, tmp_dir, n_train=args.n_speech_out_train, n_val=args.n_speech_out_val
    )
    summary["video_audio"] = build_video_audio_dataset(
        pre, args.out_root, tmp_dir, n_train=args.n_video_train, n_val=args.n_video_val
    )
    summary["vqa_bar7_items"] = build_vqa_bar7(pre, args.out_root, n_items=64)
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    summary["max_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    (args.out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Phase 2 multimodal shards complete in {summary['elapsed_sec']}s -> {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
