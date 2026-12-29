"""Phase 2 Pre-Flight P0-MM Diagnostics on Frozen LiquidAI/LFM3-Omni-2B (Homelab RX 9060 XT, 0 CU).

Executes Task 2.2 BEFORE any Phase 2 training:
  1. Pre-encodes real diagnostic probes across all 4 modalities (saving compact ~100 MB packs to
     `/mnt/organos/runs/lfm3_omni_p2/p0_mm_probes/`):
       - Audio-In -> Text: 16 continuous chapters (4x512) from `openslr/librispeech_asr` (test.clean)
       - Speech-Out (audio_loss): 16 speaker+style multi-turn streams (4x512) from `ylacombe/expresso` (48->24 kHz)
       - Video + Audio -> Text: 16 real 1-2 min videos (4x512) streamed on-the-fly from `lmms-lab/LLaVA-Video-178K`
         (zero 5.3 GB tar written to disk!)
       - VQA Bar 7 probe: 48 real chart VQA turns from `lmms-lab/ChartQA` (test)
  2. Measures per-modality residual stream stats (`rms`, `top8_outlier_share`, `L10_mean_cos_vs_text`)
     at `L10`, `L11`, `L14`, and `L18` separately for `text`, `vision`, `audio_in`, and `audio_out`.
  3. Measures beyond-window multimodal gap `G_mm = CE_seg512 - CE_full2048` on stock frozen `LFM3-Omni-2B`
     for Audio-In, Speech-Out (deterministic stratified MaskGIT mask), and Video+Audio (bar: >= 0.04 nats).
  4. Evaluates Phase 1 text winner (`A_dual_carried_s0`) ZERO-SHOT on all multimodal probes & Bar 7 baselines.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import tarfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from scipy.signal import resample_poly

from organos.config import ModelConfig
from organos.lfm3 import Lfm3Backbone
from organos.lfm3_omni import (
    MODALITY_AUDIO_IN,
    MODALITY_AUDIO_OUT,
    MODALITY_NAMES,
    MODALITY_TEXT,
    MODALITY_VISION,
    Lfm3OmniOrganosLM,
    Lfm3OmniPreEncoder,
    load_lfm3_omni_heads,
)
from organos.limbic import build_limbic


def decode_audio_bytes(raw_bytes: bytes, target_sr: int) -> np.ndarray:
    """Decode FLAC/WAV/MP3/MP4 audio bytes via PyAV and resample to mono float32 at `target_sr`."""
    chunks: list[np.ndarray] = []
    src_sr = None
    with av.open(io.BytesIO(raw_bytes)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        stream = container.streams.audio[0]
        src_sr = int(stream.rate)
        for frame in container.decode(stream):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                # PyAV planar is (channels, samples), packed is (1, samples*channels)
                if frame.format.is_planar:
                    arr = arr.mean(axis=0)
                else:
                    ch = frame.layout.nb_channels
                    arr = arr.reshape(-1, ch).mean(axis=1)
            if np.issubdtype(arr.dtype, np.integer):
                info = np.iinfo(arr.dtype)
                arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
            else:
                arr = arr.astype(np.float32)
            chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    wav = np.concatenate(chunks, axis=0).astype(np.float32)
    if src_sr is not None and src_sr != target_sr and wav.size > 0:
        g = math.gcd(int(src_sr), int(target_sr))
        wav = resample_poly(wav, target_sr // g, src_sr // g).astype(np.float32)
    return np.clip(wav, -0.999, 0.999)


def decode_mp4_video_and_audio(
    mp4_bytes: bytes,
    *,
    target_fps: float = 0.5,
    resize_hw: int = 256,
    max_frames: int = 44,
    audio_sr: int = 16_000,
) -> tuple[list[np.ndarray], list[float], np.ndarray, float]:
    """Decode MP4 bytes in-memory via PyAV: low-RAM resized RGB frames at `target_fps` + mono 16 kHz audio."""
    frames_rgb: list[np.ndarray] = []
    timestamps: list[float] = []
    audio_chunks: list[np.ndarray] = []
    audio_src_sr = None
    duration_sec = 0.0

    with av.open(io.BytesIO(mp4_bytes)) as container:
        if container.streams.video:
            vstream = container.streams.video[0]
            if vstream.duration is not None and vstream.time_base is not None:
                duration_sec = float(vstream.duration * vstream.time_base)
            next_t = 0.0
            step_t = 1.0 / max(1e-4, target_fps)
            for frame in container.decode(vstream):
                t_sec = float(frame.pts * vstream.time_base) if (frame.pts is not None and vstream.time_base is not None) else (len(frames_rgb) * step_t)
                duration_sec = max(duration_sec, t_sec)
                if t_sec + 1e-3 >= next_t:
                    rgb = frame.to_ndarray(format="rgb24")
                    img = Image.fromarray(rgb).resize((resize_hw, resize_hw), Image.Resampling.BICUBIC)
                    frames_rgb.append(np.asarray(img, dtype=np.uint8))
                    timestamps.append(t_sec)
                    next_t = t_sec + step_t
                    if len(frames_rgb) >= max_frames:
                        break
        if container.streams.audio:
            astream = container.streams.audio[0]
            audio_src_sr = int(astream.rate)
            # Rewind audio stream cleanly
            container.seek(0)
            max_src_samples = int((duration_sec + 2.0) * audio_src_sr) if duration_sec > 0 else audio_src_sr * 150
            cur_samples = 0
            for frame in container.decode(astream):
                arr = frame.to_ndarray()
                if arr.ndim == 2:
                    if frame.format.is_planar:
                        arr = arr.mean(axis=0)
                    else:
                        arr = arr.reshape(-1, frame.layout.nb_channels).mean(axis=1)
                if np.issubdtype(arr.dtype, np.integer):
                    info = np.iinfo(arr.dtype)
                    arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
                else:
                    arr = arr.astype(np.float32)
                audio_chunks.append(arr)
                cur_samples += arr.size
                if cur_samples >= max_src_samples:
                    break

    if audio_chunks:
        wav = np.concatenate(audio_chunks, axis=0).astype(np.float32)
        if audio_src_sr is not None and audio_src_sr != audio_sr:
            g = math.gcd(int(audio_src_sr), int(audio_sr))
            wav = resample_poly(wav, audio_sr // g, audio_src_sr // g).astype(np.float32)
        wav = np.clip(wav, -0.999, 0.999)
    else:
        wav = np.zeros(0, dtype=np.float32)
    return frames_rgb, timestamps, wav, duration_sec


def _tok_ids(tok, text: str) -> list[int]:
    return tok.encode(text, add_special_tokens=False)


def _pad_or_trim_stream(
    ids: list[int],
    lbl: list[int],
    mods: list[int],
    *,
    stream_len: int = 2048,
    pad_id: int = 124893,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact `(stream_len,)` `(input_ids, text_labels, modality_ids, valid_mask)` with shifted labels."""
    n = min(len(ids), stream_len + 1)
    ids_c = ids[:n]
    lbl_c = lbl[:n]
    mods_c = mods[:n]
    # Shift labels by 1 so text_labels[t] is the target token predicted by hidden state h[t]
    in_ids = ids_c[:-1] if len(ids_c) > 1 else ids_c
    tgt_lbl = lbl_c[1:] if len(lbl_c) > 1 else [-100] * len(in_ids)
    in_mods = mods_c[: len(in_ids)]
    valid = [1] * len(in_ids)
    if len(in_ids) < stream_len:
        pad_n = stream_len - len(in_ids)
        in_ids = in_ids + [pad_id] * pad_n
        tgt_lbl = tgt_lbl + [-100] * pad_n
        in_mods = in_mods + [MODALITY_TEXT] * pad_n
        valid = valid + [0] * pad_n
    else:
        in_ids = in_ids[:stream_len]
        tgt_lbl = tgt_lbl[:stream_len]
        in_mods = in_mods[:stream_len]
        valid = valid[:stream_len]
    return (
        np.asarray(in_ids, dtype=np.uint32),
        np.asarray(tgt_lbl, dtype=np.int32),
        np.asarray(in_mods, dtype=np.uint8),
        np.asarray(valid, dtype=np.uint8),
    )


def build_audio_in_probe(
    pre: Lfm3OmniPreEncoder,
    out_path: Path,
    *,
    target_streams: int = 16,
    stream_len: int = 2048,
) -> list[dict[str, Any]]:
    """Build 16 continuous 4x512 Audio-In -> Text streams from `openslr/librispeech_asr` (test.clean)."""
    if out_path.exists():
        print(f"[p0-mm] Reusing {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)

    pq_file = hf_hub_download("openslr/librispeech_asr", "all/test.clean/0000.parquet", repo_type="dataset")
    pf = pq.ParquetFile(pq_file)
    chapters: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for batch in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "chapter_id", "id"]):
        for row in batch.to_pylist():
            chapters[(int(row["speaker_id"]), int(row["chapter_id"]))].append(row)

    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    aud_tok = int(pre.omni_cfg.audio_token_id)
    user_pre = _tok_ids(tok, "<|im_start|>user\n")
    user_post = _tok_ids(tok, "\nTranscribe.<|im_end|>\n<|im_start|>assistant\n")
    turn_end = _tok_ids(tok, "<|im_end|>\n")

    samples: list[dict[str, Any]] = []
    # Pick longest chapters first so each stream spans continuous utterances from one book chapter
    sorted_chaps = sorted(chapters.items(), key=lambda kv: len(kv[1]), reverse=True)
    for (spk, chap), rows in sorted_chaps:
        if len(samples) >= target_streams:
            break
        rows.sort(key=lambda r: str(r["id"]))
        ids: list[int] = []
        lbl: list[int] = []
        mods: list[int] = []
        ain_chunks: list[torch.Tensor] = []

        for r in rows:
            wav16 = decode_audio_bytes(r["audio"]["bytes"], target_sr=16_000)
            if wav16.size < 1600:
                continue
            ain_pre, n_a = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
            if n_a == 0:
                continue
            txt_clean = str(r["text"]).strip()
            txt_ids = _tok_ids(tok, txt_clean)
            turn_ids = user_pre + [vis_start] + [aud_tok] * n_a + [vis_end] + user_post + txt_ids + turn_end
            if len(ids) + len(turn_ids) > stream_len + 1 and len(ids) >= int(stream_len * 0.85):
                break
            if len(ids) + len(turn_ids) > stream_len + 1:
                # Truncate only if turn would overflow; keep audio token count exact!
                break
            ids.extend(turn_ids)
            lbl.extend([-100] * (len(user_pre) + 1 + n_a + 1 + len(user_post)) + txt_ids + turn_end)
            mods.extend(
                [MODALITY_TEXT] * (len(user_pre) + 1)
                + [MODALITY_AUDIO_IN] * n_a
                + [MODALITY_TEXT] * (1 + len(user_post) + len(txt_ids) + len(turn_end))
            )
            ain_chunks.append(ain_pre)
            if len(ids) >= stream_len - 40:
                break

        if len(ids) < 1200 or not ain_chunks:
            continue
        in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(ids, lbl, mods, stream_len=stream_len)
        n_aud_kept = int((in_ids == aud_tok).sum())
        ain_cat = torch.cat(ain_chunks, dim=0)[:n_aud_kept]
        samples.append(
            {
                "kind": "audio_in",
                "meta": {"speaker_id": spk, "chapter_id": chap, "valid_tokens": int(valid.sum())},
                "input_ids": in_ids,
                "text_labels": tgt_lbl,
                "modality_ids": in_mods,
                "valid_mask": valid,
                "audio_in_pre": ain_cat,
            }
        )

    torch.save(samples, out_path)
    print(f"[p0-mm] Saved {len(samples)} Audio-In streams -> {out_path}", flush=True)
    return samples


def build_speech_out_probe(
    pre: Lfm3OmniPreEncoder,
    out_path: Path,
    *,
    target_streams: int = 16,
    stream_len: int = 2048,
) -> list[dict[str, Any]]:
    """Build 16 continuous 4x512 Speech-Out streams from `ylacombe/expresso` (48->24 kHz studio speech)."""
    if out_path.exists():
        print(f"[p0-mm] Reusing {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)

    pq_file = hf_hub_download("ylacombe/expresso", "read/train-00000-of-00012.parquet", repo_type="dataset")
    pf = pq.ParquetFile(pq_file)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for batch in pf.iter_batches(batch_size=256, columns=["audio", "text", "speaker_id", "style", "id"]):
        for row in batch.to_pylist():
            groups[(str(row["speaker_id"]), str(row["style"]))].append(row)

    tok = pre.processor.tokenizer
    aud_start = int(pre.omni_cfg.audio_start_token_id)
    ao_tok = int(pre.omni_cfg.audio_out_token_id)
    user_pre = _tok_ids(tok, "<|im_start|>user\nRead aloud: ")
    user_post = _tok_ids(tok, "<|im_end|>\n<|im_start|>assistant\n")
    turn_end = _tok_ids(tok, "<|im_end|>\n")

    samples: list[dict[str, Any]] = []
    sorted_groups = sorted(groups.items(), key=lambda kv: len(kv[1]), reverse=True)
    for (spk, style), rows in sorted_groups:
        rows.sort(key=lambda r: str(r["id"]))
        cursor = 0
        while cursor < len(rows) and len(samples) < target_streams:
            ids: list[int] = []
            lbl: list[int] = []
            mods: list[int] = []
            code_chunks: list[torch.Tensor] = []
            while cursor < len(rows):
                r = rows[cursor]
                wav24 = decode_audio_bytes(r["audio"]["bytes"], target_sr=24_000)
                if wav24.size < 4800:
                    cursor += 1
                    continue
                codes = pre.encode_audio_out_codes(wav24, chunk_sec=30.0, append_eos=True)
                n_f = int(codes.shape[0])
                txt_ids = _tok_ids(tok, str(r["text"]).strip())
                turn_ids = user_pre + txt_ids + user_post + [aud_start] + [ao_tok] * n_f + turn_end
                if len(ids) + len(turn_ids) > stream_len + 1:
                    if not ids:
                        cursor += 1
                    break
                ids.extend(turn_ids)
                # Supervise only speech frames (audio_loss) + end-of-turn token after audio
                lbl.extend([-100] * (len(turn_ids) - len(turn_end)) + turn_end)
                mods.extend(
                    [MODALITY_TEXT] * (len(user_pre) + len(txt_ids) + len(user_post) + 1)
                    + [MODALITY_AUDIO_OUT] * n_f
                    + [MODALITY_TEXT] * len(turn_end)
                )
                code_chunks.append(codes)
                cursor += 1
                if len(ids) >= stream_len - 50:
                    break
            if len(ids) < 1200 or not code_chunks:
                break
            in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(ids, lbl, mods, stream_len=stream_len)
            n_ao_kept = int((in_ids == ao_tok).sum())
            codes_cat = torch.cat(code_chunks, dim=0)[:n_ao_kept]
            samples.append(
                {
                    "kind": "speech_out",
                    "meta": {"speaker_id": spk, "style": style, "valid_tokens": int(valid.sum()), "n_frames": n_ao_kept},
                    "input_ids": in_ids,
                    "text_labels": tgt_lbl,
                    "modality_ids": in_mods,
                    "valid_mask": valid,
                    "audio_out_codes": codes_cat,
                    "audio_out_supervised": np.ones(n_ao_kept, dtype=np.uint8),
                }
            )
        if len(samples) >= target_streams:
            break

    torch.save(samples, out_path)
    print(f"[p0-mm] Saved {len(samples)} Speech-Out streams -> {out_path}", flush=True)
    return samples


def build_video_audio_probe(
    pre: Lfm3OmniPreEncoder,
    out_path: Path,
    *,
    target_streams: int = 16,
    stream_len: int = 2048,
) -> list[dict[str, Any]]:
    """Stream real 1-2 min videos on-the-fly from `LLaVA-Video-178K` (zero 5.3 GB tar on disk!)."""
    if out_path.exists():
        print(f"[p0-mm] Reusing {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)

    cap_path = hf_hub_download(
        "lmms-lab/LLaVA-Video-178K", "1_2_m_academic_v0_1/1_2_m_academic_v0_1_cap_processed.json", repo_type="dataset"
    )
    oe_path = hf_hub_download(
        "lmms-lab/LLaVA-Video-178K", "1_2_m_academic_v0_1/1_2_m_academic_oe_v0_1_qa_processed.json", repo_type="dataset"
    )
    caps = json.load(open(cap_path))
    oes = json.load(open(oe_path))

    # Index captions and QA turns by video stem (e.g. "v_nw8MpBwL508" or filename stem)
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
    temporal_patch = int(pre.processor.video_processor.temporal_patch_size)  # 2
    merge_size = int(pre.processor.video_processor.merge_size)  # 2
    sec_per_aud_tok = 0.08  # 160 * 8 / 16000 = 0.08s = 12.5 Hz

    tar_url = (
        "https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K/resolve/main/"
        "1_2_m_academic_v0_1/1_2_m_academic_v0_1_videos_1.tar.gz"
    )
    print(f"[p0-mm] Streaming MP4s on-the-fly from {tar_url}...", flush=True)
    samples: list[dict[str, Any]] = []
    n_with_audio = 0

    req = urllib.request.Request(tar_url, headers={"User-Agent": "organos-p0mm/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if len(samples) >= target_streams:
                    break
                if not member.isfile() or not member.name.lower().endswith((".mp4", ".mkv", ".webm")):
                    continue
                stem = Path(member.name).stem
                turns = vid_turns.get(stem)
                if not turns:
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
                # Pad to even frame count for temporal_patch_size=2
                if len(frames_rgb) % temporal_patch != 0:
                    frames_rgb.append(frames_rgb[-1])
                    ts_list.append(ts_list[-1])

                # Encode video frames via official video_processor + chunked vision_tower (gfx1200 guarded!)
                vid_np = np.stack(frames_rgb, axis=0)  # (T, H, W, 3)
                vp_out = pre.processor.video_processor(
                    videos=[vid_np],
                    do_sample_frames=False,
                    return_tensors="pt",
                )
                grid = vp_out["video_grid_thw"]  # (1, 3): [t_groups, h_p, w_p]
                t_groups = int(grid[0, 0])
                patch_toks = int(grid[0, 1] * grid[0, 2] // (merge_size**2))
                vis_embeds = pre.encode_vision_chunked(vp_out["pixel_values_videos"], grid).cpu()

                # Encode soundtrack if present
                ain_pre = torch.empty((0, 768), dtype=torch.bfloat16)
                bounds = None
                if wav16.size >= 16_000:
                    ain_pre, n_a_tot = pre.encode_audio_in_pre(wav16, chunk_sec=30.0)
                    if n_a_tot > 0:
                        starts = [ts_list[i] for i in range(0, len(ts_list), temporal_patch)][:t_groups]
                        raw_b = [0] + [min(n_a_tot, round(st / sec_per_aud_tok)) for st in starts[1:]] + [n_a_tot]
                        bounds = [max(raw_b[: i + 1]) for i in range(len(raw_b))]
                        n_with_audio += 1

                # Build native LFM3-Omni timestamped interleaved video+audio sequence + multi-turn QA!
                # Reserve >= 520 tokens at the end for multi-turn QA/description so assistant text lands in segs 3-4!
                max_media_budget = stream_len - 560
                ids: list[int] = _tok_ids(tok, "<|im_start|>user\n") + [vis_start]
                lbl: list[int] = [-100] * len(ids)
                mods: list[int] = [MODALITY_TEXT] * len(ids)

                vis_used = 0
                ain_used = 0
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
                    ain_used += n_ag

                if vis_used < 128:
                    continue
                ids.append(vis_end)
                lbl.append(-100)
                mods.append(MODALITY_TEXT)

                # Attach multi-turn user/assistant QA & captioning turns (all assistant tokens supervised!)
                n_turns_added = 0
                for t_i, (u_txt, a_txt) in enumerate(turns):
                    u_pre = _tok_ids(tok, "\n" + u_txt + "<|im_end|>\n<|im_start|>assistant\n") if t_i == 0 else _tok_ids(
                        tok, "<|im_start|>user\n" + u_txt + "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    a_toks = _tok_ids(tok, a_txt)
                    end_toks = _tok_ids(tok, "<|im_end|>\n")
                    if len(ids) + len(u_pre) + len(a_toks) + len(end_toks) > stream_len + 1:
                        # Allow truncating final long caption neatly if first turn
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
                samples.append(
                    {
                        "kind": "video_audio",
                        "meta": {
                            "video": stem,
                            "duration_sec": round(dur, 1),
                            "vis_tokens": n_v_kept,
                            "aud_tokens": n_a_kept,
                            "turns": n_turns_added,
                            "valid_tokens": int(valid.sum()),
                        },
                        "input_ids": in_ids,
                        "text_labels": tgt_lbl,
                        "modality_ids": in_mods,
                        "valid_mask": valid,
                        "vision_embeds": vis_embeds[:n_v_kept],
                        "audio_in_pre": ain_pre[:n_a_kept] if n_a_kept > 0 else torch.empty((0, 768), dtype=torch.bfloat16),
                    }
                )
                print(
                    f"  [video {len(samples):2d}/{target_streams}] {stem} dur={dur:.0f}s vis={n_v_kept} aud={n_a_kept} "
                    f"sup_txt={int((tgt_lbl != -100).sum())} valid={int(valid.sum())}",
                    flush=True,
                )

    torch.save(samples, out_path)
    print(f"[p0-mm] Saved {len(samples)} Video+Audio streams ({n_with_audio} with soundtrack) -> {out_path}", flush=True)
    return samples


def build_chartqa_probe(
    pre: Lfm3OmniPreEncoder,
    out_path: Path,
    *,
    target_items: int = 48,
) -> list[dict[str, Any]]:
    """Build 48 real ChartQA VQA items (single-segment <= 512) for Bar 7 VQA non-regression."""
    if out_path.exists():
        print(f"[p0-mm] Reusing {out_path}", flush=True)
        return torch.load(out_path, map_location="cpu", weights_only=False)

    pq_file = hf_hub_download("lmms-lab/ChartQA", "data/test-00000-of-00001.parquet", repo_type="dataset")
    pf = pq.ParquetFile(pq_file)
    tok = pre.processor.tokenizer
    vis_start = int(tok.convert_tokens_to_ids("<|vision_start|>"))
    vis_end = int(tok.convert_tokens_to_ids("<|vision_end|>"))
    img_tok = int(pre.omni_cfg.image_token_id)

    items: list[dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if len(items) >= target_items:
                break
            img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            # Resize moderately if huge so single VQA item fits cleanly in <= 512 tokens
            if max(img.size) > 512:
                img.thumbnail((512, 512), Image.Resampling.BICUBIC)
            vf = pre.processor.image_processor(images=[img], return_tensors="pt")
            vis_emb = pre.encode_vision_chunked(vf["pixel_values"], vf["image_grid_thw"]).cpu()
            n_v = int(vis_emb.shape[0])
            u_pre = _tok_ids(tok, "<|im_start|>user\n")
            q_toks = _tok_ids(tok, f"\n{row['question']}<|im_end|>\n<|im_start|>assistant\n")
            a_toks = _tok_ids(tok, str(row["answer"]).strip())
            end_toks = _tok_ids(tok, "<|im_end|>\n")
            ids = u_pre + [vis_start] + [img_tok] * n_v + [vis_end] + q_toks + a_toks + end_toks
            if len(ids) > 512:
                continue
            lbl = [-100] * (len(u_pre) + 1 + n_v + 1 + len(q_toks)) + a_toks + end_toks
            mods = [MODALITY_TEXT] * (len(u_pre) + 1) + [MODALITY_VISION] * n_v + [MODALITY_TEXT] * (1 + len(q_toks) + len(a_toks) + len(end_toks))
            in_ids, tgt_lbl, in_mods, valid = _pad_or_trim_stream(ids, lbl, mods, stream_len=512)
            items.append(
                {
                    "kind": "chartqa",
                    "input_ids": in_ids,
                    "text_labels": tgt_lbl,
                    "modality_ids": in_mods,
                    "valid_mask": valid,
                    "vision_embeds": vis_emb,
                }
            )
        if len(items) >= target_items:
            break

    torch.save(items, out_path)
    print(f"[p0-mm] Saved {len(items)} ChartQA VQA items -> {out_path}", flush=True)
    return items


@torch.no_grad()
def run_p0_mm_analysis(
    model: Lfm3OmniOrganosLM,
    probes: dict[str, list[dict[str, Any]]],
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Run all P0-MM diagnostics: per-modality RMS/outlier/L10-shift, G_mm gap, and zero-shot Phase 1 probe."""
    model.eval()
    target_layers = (10, 11, 14, 18)

    # 1) Per-modality residual stats at L10, L11, L14, L18 (accumulated across all real multimodal streams!)
    # Note: post_layer_states[k] is output AFTER layer k; injection before layer k sees post_layer_states[k-1]!
    # So tap L10 = post_layer_states[10], and pre-layer L11/L14/L18 = post_layer_states[10, 13, 17]!
    tap_idx_map = {"L10_post": 10, "L11_pre": 10, "L14_pre": 13, "L18_pre": 17, "L11_post": 11, "L14_post": 14, "L18_post": 18}
    mod_sq_sum: dict[str, dict[int, float]] = {k: {m: 0.0 for m in range(4)} for k in tap_idx_map}
    mod_top8_sum: dict[str, dict[int, float]] = {k: {m: 0.0 for m in range(4)} for k in tap_idx_map}
    mod_tok_cnt: dict[str, dict[int, int]] = {k: {m: 0 for m in range(4)} for k in tap_idx_map}
    l10_norm_vec_sum: dict[int, torch.Tensor] = {m: torch.zeros(model.d_model, dtype=torch.float64) for m in range(4)}
    l10_norm_cnt: dict[int, int] = {m: 0 for m in range(4)}

    def sample_to_tensors(s: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        ids = torch.from_numpy(s["input_ids"].astype(np.int64)).unsqueeze(0).to(device)
        lbl = torch.from_numpy(s["text_labels"].astype(np.int64)).unsqueeze(0).to(device)
        mods = torch.from_numpy(s["modality_ids"].astype(np.int64)).unsqueeze(0).to(device)
        vm = torch.from_numpy(s["valid_mask"].astype(np.bool_)).unsqueeze(0).to(device)
        vis = s["vision_embeds"].to(device) if "vision_embeds" in s and s["vision_embeds"].numel() > 0 else None
        ain = s["audio_in_pre"].to(device) if "audio_in_pre" in s and s["audio_in_pre"].numel() > 0 else None
        aoc = s["audio_out_codes"].to(device) if "audio_out_codes" in s and s["audio_out_codes"].numel() > 0 else None
        aos = (
            torch.from_numpy(s["audio_out_supervised"].astype(np.bool_)).to(device)
            if "audio_out_supervised" in s
            else None
        )
        emb = model.build_multimodal_embeds(ids, vision_embeds=vis, audio_in_pre=ain, audio_out_codes=aoc)
        return emb, ids, lbl, mods, vm, aoc, aos

    # Collect per-modality layer stats on BOS-pinned 512-token segments (exact operating regime!)
    for kind in ("audio_in", "speech_out", "video_audio"):
        for s in probes[kind]:
            emb, ids, lbl, mods, vm, aoc, aos = sample_to_tensors(s)
            t_len = emb.shape[1]
            n_seg = t_len // 512
            emb_seg = emb.reshape(n_seg, 512, model.d_model)
            bos_id = torch.full((n_seg, 1), model.backbone.bos_token_id, device=device, dtype=torch.long)
            bos_emb = model.backbone.embed_tokens(bos_id).to(emb_seg.dtype)
            emb_in = torch.cat([bos_emb, emb_seg], dim=1)  # (n_seg, 513, D)
            _, states = model.backbone.forward_embeds_with_layer_states(emb_in)

            m_flat = mods.reshape(-1)
            v_flat = vm.reshape(-1)
            for name, l_idx in tap_idx_map.items():
                h_l = states[l_idx][:, 1:, :].reshape(-1, model.d_model).float()
                for m_id in range(4):
                    sel = (m_flat == m_id) & v_flat
                    cnt = int(sel.sum().item())
                    if cnt == 0:
                        continue
                    hm = h_l[sel]
                    sq = hm.square()
                    mod_sq_sum[name][m_id] += float(sq.sum().item())
                    tot_e = sq.sum(dim=-1).clamp_min(1e-12)
                    top8_e = sq.topk(8, dim=-1).values.sum(dim=-1)
                    mod_top8_sum[name][m_id] += float((top8_e / tot_e).sum().item())
                    mod_tok_cnt[name][m_id] += cnt
                    if name == "L10_post":
                        hm_n = hm * torch.rsqrt(hm.square().mean(dim=-1, keepdim=True) + 1e-6)
                        l10_norm_vec_sum[m_id] += hm_n.double().sum(dim=0).cpu()
                        l10_norm_cnt[m_id] += cnt

    modality_stats: dict[str, Any] = {}
    for name in ("L10_post", "L11_pre", "L14_pre", "L18_pre"):
        modality_stats[name] = {}
        text_rms = math.sqrt(mod_sq_sum[name][0] / max(1, mod_tok_cnt[name][0] * model.d_model))
        for m_id, m_name in enumerate(MODALITY_NAMES):
            cnt = mod_tok_cnt[name][m_id]
            if cnt == 0:
                continue
            rms = math.sqrt(mod_sq_sum[name][m_id] / max(1, cnt * model.d_model))
            top8 = mod_top8_sum[name][m_id] / cnt
            modality_stats[name][m_name] = {
                "tokens": cnt,
                "rms": round(rms, 5),
                "ratio_vs_text": round(rms / max(1e-8, text_rms), 3),
                "top8_outlier_share": round(top8, 4),
            }

    # L10 normalized-mean cosine similarity & L2 distance between each modality and text
    l10_means = {
        m_id: (l10_norm_vec_sum[m_id] / max(1, l10_norm_cnt[m_id]))
        for m_id in range(4)
        if l10_norm_cnt[m_id] > 0
    }
    l10_shift: dict[str, Any] = {}
    if 0 in l10_means:
        t_mu = l10_means[0]
        for m_id, m_name in enumerate(MODALITY_NAMES):
            if m_id not in l10_means:
                continue
            mu = l10_means[m_id]
            cos = float(F.cosine_similarity(t_mu.unsqueeze(0), mu.unsqueeze(0)).item())
            l2 = float((mu - t_mu).norm().item())
            l10_shift[m_name] = {"cos_vs_text": round(cos, 4), "l2_vs_text": round(l2, 4), "mean_norm": round(float(mu.norm().item()), 4)}

    # 2) Beyond-window Gap G_mm (stock full-2048 vs seg-512) + Zero-shot Phase 1 A_dual_carried_s0 probe!
    def eval_stream_loss_full(emb, ids, lbl, aoc, aos) -> tuple[float, float, float, float]:
        """Stock LFM3-Omni-2B continuous full-2048 (single BOS at pos 0) text_loss & audio_loss (segs 2..4 AND all)."""
        bos_emb = model.backbone.embed_tokens(torch.tensor([[model.backbone.bos_token_id]], device=device)).to(emb.dtype)
        emb_full = torch.cat([bos_emb, emb], dim=1)  # (1, 2049, D)
        h_full = model.backbone.run_layers(emb_full, 0, model.backbone.num_hidden_layers, apply_final_norm=True)[:, 1:, :]
        # Text CE
        txt_all = txt_s24 = float("nan")
        valid_t = lbl[0] != -100
        if valid_t.any():
            # Chunked lm_head over valid positions only
            v_idx = torch.nonzero(valid_t, as_tuple=False).squeeze(-1)
            logits = model.backbone.lm_head(h_full[0, v_idx]).float()
            ce = F.cross_entropy(logits, lbl[0, v_idx], reduction="none")
            txt_all = float(ce.mean().item())
            s24_mask = v_idx >= 512
            if s24_mask.any():
                txt_s24 = float(ce[s24_mask].mean().item())
        # Audio CE (deterministic stratified MaskGIT mask matching segmented eval!)
        aud_all = aud_s24 = float("nan")
        if aoc is not None and aoc.numel() > 0:
            ao_pos = ids[0] == model.audio_out_token_id
            # Match segmented pred positions strictly: exclude pos 0 of EACH 512-token segment for 100% paired apples-to-apples!
            pos_idx = torch.arange(ids.shape[1], device=device)
            has_pred = ao_pos & ((pos_idx % 512) != 0)
            pred_in_ao = has_pred[ao_pos]
            sup = aos if aos is not None else torch.ones(aoc.shape[0], device=device, dtype=torch.bool)
            keep_ao = pred_in_ao & sup
            if keep_ao.any():
                lat_idx = torch.nonzero(has_pred, as_tuple=False).squeeze(-1)[sup[pred_in_ao]] - 1
                lat = h_full[0, lat_idx]
                codes_sup = aoc[keep_ao]
                frame_offsets = torch.nonzero(keep_ao, as_tuple=False).squeeze(-1)
                _, f_sums, f_cnts = model.depth_decoder.compute_audio_loss(
                    lat, codes_sup, deterministic=True, frame_offsets=frame_offsets, seed=0
                )
                aud_all = float((f_sums.sum() / f_cnts.sum().clamp_min(1.0)).item())
                s24_f = (lat_idx + 1) >= 512
                if s24_f.any():
                    aud_s24 = float((f_sums[s24_f].sum() / f_cnts[s24_f].sum().clamp_min(1.0)).item())
        return txt_all, txt_s24, aud_all, aud_s24

    modality_gaps: dict[str, Any] = {}
    for kind in ("audio_in", "speech_out", "video_audio"):
        is_audio_target = kind == "speech_out"
        full_s24_list, zero_s24_list, reset_s24_list, self_s24_list = [], [], [], []
        full_all_list, zero_all_list, self_all_list = [], [], []
        slow_shares = []

        for s in probes[kind]:
            emb, ids, lbl, mods, vm, aoc, aos = sample_to_tensors(s)
            fa_t, fs_t, fa_a, fs_a = eval_stream_loss_full(emb, ids, lbl, aoc, aos)

            _, _, az = model.forward_multimodal_segments(
                emb, ids, text_labels=lbl, audio_out_codes=aoc, audio_out_supervised=aos,
                seg_len=512, valid_mask=vm, carry_mode="zero", deterministic_audio_mask=True, compute_aux=True,
            )
            _, _, ar = model.forward_multimodal_segments(
                emb, ids, text_labels=lbl, audio_out_codes=aoc, audio_out_supervised=aos,
                seg_len=512, valid_mask=vm, carry_mode="reset", deterministic_audio_mask=True, compute_aux=True,
            )
            _, _, aself = model.forward_multimodal_segments(
                emb, ids, text_labels=lbl, audio_out_codes=aoc, audio_out_supervised=aos,
                seg_len=512, valid_mask=vm, carry_mode="default", deterministic_audio_mask=True, compute_aux=True,
            )
            if "slow_share" in aself:
                slow_shares.append(float(aself["slow_share"]))

            def extract_s24_and_all(aux_d: dict[str, Any]) -> tuple[float, float]:
                if is_audio_target:
                    ls = aux_d["doc_seg_audio_loss_sum"][0]
                    ct = aux_d["doc_seg_audio_mask_count"][0]
                else:
                    ls = aux_d["doc_seg_text_loss_sum"][0]
                    ct = aux_d["doc_seg_text_count"][0]
                a_all = float((ls.sum() / ct.sum().clamp_min(1.0)).item()) if ct.sum() > 0 else float("nan")
                a_s24 = float((ls[1:].sum() / ct[1:].sum().clamp_min(1.0)).item()) if ct[1:].sum() > 0 else float("nan")
                return a_all, a_s24

            za, zs = extract_s24_and_all(az)
            ra, rs = extract_s24_and_all(ar)
            sa, ss = extract_s24_and_all(aself)
            fa = fa_a if is_audio_target else fa_t
            fs = fs_a if is_audio_target else fs_t
            if math.isfinite(fs) and math.isfinite(zs) and math.isfinite(rs) and math.isfinite(ss):
                full_s24_list.append(fs)
                zero_s24_list.append(zs)
                reset_s24_list.append(rs)
                self_s24_list.append(ss)
                full_all_list.append(fa)
                zero_all_list.append(za)
                self_all_list.append(sa)

        f_s24 = float(np.mean(full_s24_list))
        z_s24 = float(np.mean(zero_s24_list))
        r_s24 = float(np.mean(reset_s24_list))
        s_s24 = float(np.mean(self_s24_list))
        modality_gaps[kind] = {
            "n_streams": len(full_s24_list),
            "target_metric": "audio_loss_maskgit_det" if is_audio_target else "text_ce",
            "ce_full_2048_s24": round(f_s24, 5),
            "ce_seg_512_zero_s24": round(z_s24, 5),
            "G_mm_gap_s24": round(z_s24 - f_s24, 5),
            "G_mm_gap_all": round(float(np.mean(zero_all_list) - np.mean(full_all_list)), 5),
            "zeroshot_p1_ce_reset_s24": round(r_s24, 5),
            "zeroshot_p1_ce_self_s24": round(s_s24, 5),
            "zeroshot_p1_gain_vs_zero_s24": round(z_s24 - s_s24, 5),
            "zeroshot_p1_eval_carry_s24": round(r_s24 - s_s24, 5),
            "zeroshot_p1_slow_share": round(float(np.mean(slow_shares)), 4) if slow_shares else 0.0,
        }

    # 3) ChartQA VQA Bar 7 non-regression probe (stock vs Phase 1 zero-shot!)
    cqa_z_sum = cqa_s_sum = cqa_cnt = 0.0
    for s in probes["chartqa"]:
        emb, ids, lbl, mods, vm, aoc, aos = sample_to_tensors(s)
        _, _, az = model.forward_multimodal_segments(emb, ids, text_labels=lbl, seg_len=512, valid_mask=vm, carry_mode="zero", compute_aux=True)
        _, _, aself = model.forward_multimodal_segments(emb, ids, text_labels=lbl, seg_len=512, valid_mask=vm, carry_mode="default", compute_aux=True)
        cqa_z_sum += float(az["doc_seg_text_loss_sum"].sum().item())
        cqa_s_sum += float(aself["doc_seg_text_loss_sum"].sum().item())
        cqa_cnt += float(az["doc_seg_text_count"].sum().item())
    chartqa_bar7 = {
        "n_items": len(probes["chartqa"]),
        "answer_tokens": int(cqa_cnt),
        "nll_zero": round(cqa_z_sum / max(1.0, cqa_cnt), 5),
        "nll_p1_zeroshot": round(cqa_s_sum / max(1.0, cqa_cnt), 5),
        "delta": round((cqa_s_sum - cqa_z_sum) / max(1.0, cqa_cnt), 5),
    }

    return {
        "modality_residual_stats": modality_stats,
        "l10_modality_shift": l10_shift,
        "beyond_window_G_mm_and_zeroshot_p1": modality_gaps,
        "chartqa_vqa_bar7_zeroshot": chartqa_bar7,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Pre-Flight P0-MM Diagnostics on Frozen LFM3-Omni-2B.")
    p.add_argument("--model-dir", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B"))
    p.add_argument("--p1-ckpt", type=Path, default=Path("/mnt/organos/runs/lfm3_p1_optA_25m/A_dual_carried_s0/ckpt_latest.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p2"))
    p.add_argument("--n-streams", type=int, default=16)
    p.add_argument("--n-chartqa", type=int, default=48)
    args = p.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probe_dir = args.out_dir / "p0_mm_probes"
    probe_dir.mkdir(parents=True, exist_ok=True)

    # Stage A: Pre-encode real multimodal probes (<1 GiB VRAM)
    p_ain = probe_dir / "audio_in_16x2048.pt"
    p_sout = probe_dir / "speech_out_16x2048.pt"
    p_vid = probe_dir / "video_audio_16x2048.pt"
    p_cqa = probe_dir / "chartqa_48.pt"
    need_pre = not all(x.exists() for x in (p_ain, p_sout, p_vid, p_cqa))
    if need_pre:
        pre = Lfm3OmniPreEncoder(args.model_dir, device=dev, dtype=torch.bfloat16)
        s_ain = build_audio_in_probe(pre, p_ain, target_streams=args.n_streams)
        s_sout = build_speech_out_probe(pre, p_sout, target_streams=args.n_streams)
        s_vid = build_video_audio_probe(pre, p_vid, target_streams=args.n_streams)
        s_cqa = build_chartqa_probe(pre, p_cqa, target_items=args.n_chartqa)
        del pre
        gc.collect()
        torch.cuda.empty_cache()
    else:
        s_ain = torch.load(p_ain, map_location="cpu", weights_only=False)
        s_sout = torch.load(p_sout, map_location="cpu", weights_only=False)
        s_vid = torch.load(p_vid, map_location="cpu", weights_only=False)
        s_cqa = torch.load(p_cqa, map_location="cpu", weights_only=False)

    # Stage B: Load frozen LFM3-Omni-2B + Phase 1 winning DualPathLeakyLimbic and run full P0-MM diagnostics
    bb = Lfm3Backbone.from_pretrained(args.model_dir, device=dev, dtype=torch.bfloat16)
    ap, cb, dd, raw_cfg = load_lfm3_omni_heads(args.model_dir, device=dev, dtype=torch.bfloat16)
    ck = torch.load(args.p1_ckpt, map_location=dev, weights_only=False)
    mcfg = ModelConfig(
        arch="dual_leaky",
        d_model=bb.hidden_size,
        theme_dim=128,
        limbic_nodes=960,
        limbic_fast_nodes=320,
        limbic_query_rank=64,
        limbic_decay_param="log",
        limbic_decay_min=0.80,
        limbic_decay_max=0.9993,
    )
    model = Lfm3OmniOrganosLM(
        bb,
        build_limbic(mcfg).to(dev),
        audio_projector=ap,
        codebook_embedding=cb,
        depth_decoder=dd,
        omni_cfg=raw_cfg,
        tap_layer=10,
        inject_layers=(11, 14, 18),
        site_res_rms=(0.0626, 0.0819, 0.1360),
        theme_dim=128,
        grad_checkpoint=False,
        prepend_bos=True,
    ).to(dev)
    model.load_trainable_state_dict(ck["model"])

    res = run_p0_mm_analysis(
        model,
        {"audio_in": s_ain, "speech_out": s_sout, "video_audio": s_vid, "chartqa": s_cqa},
        device=dev,
    )
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res["max_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    out_json = args.out_dir / "p0_mm_results.json"
    out_json.write_text(json.dumps(res, indent=2))
    print("\n=== P0-MM RESULTS ===", flush=True)
    print(json.dumps(res, indent=2), flush=True)
    print(f"\n[DONE] Saved P0-MM results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
