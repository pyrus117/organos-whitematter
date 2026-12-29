"""Phase 2 Unified Multimodal Trainer & 4-Bar Evaluator for Organos Limbic on Frozen LFM3-Omni-2B.

Trains & evaluates the three strictly parameter-matched Phase 2 arms (warm-started from Phase 1 Option A):
  - `dual_leaky`           (`A_mm_carried`,   reset_every=0,   stateless=False)
  - `dual_leaky_reset`     (`C2_mm_reset`,    reset_every=512, stateless=False)
  - `dual_leaky_stateless` (`C1_mm_stateless`,reset_every=0,   stateless=True)

Unified Training Mix (exact 20-stream deterministic cycle, streaming 1 shard/modality in host RAM < 150 MB):
  - 40% Text (Philosophy + FineWeb-Edu, mmap)
  - 15% Audio-In -> Text (LibriSpeech train.clean.100 intact-turn 4x512 streams)
  - 15% Speech-In <-> Speech-Out (Expresso ex01..03 + MLS-10k train, deterministic/random MaskGIT audio_loss)
  - 30% Long Video + Audio -> Text (LLaVA-Video-178K 1-2m academic, SHA-256 disjoint train split)

Scores ALL 4 Phase 2 Hard-Stop Bars with 1,000x bootstrap 95% CIs:
  - Bar 1: Per-Modality Carry (`eval_carry` + `gain_raw` on Text Phil/FW/ArXiv, Audio-In, Speech-Out, Video+Audio)
  - Bar 2: Modality-Matched Cross-Modal Swap (`swap - self` using same-modality donor Limbic state)
  - Bar 3: Trained-Gate Non-Regression (Chat NLL, LibriSpeech ASR WER, Expresso/MLS TTS audio_loss, ChartQA VQA Acc)
  - Bar 4: Streaming Bounded-KV Verification (`Lfm3BoundedKVStreamer`, StreamingLLM BOS+512 pre-RoPE K cache)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from organos.config import ModelConfig
from organos.lfm3 import Lfm3Backbone
from organos.lfm3_omni import (
    MODALITY_AUDIO_IN,
    MODALITY_AUDIO_OUT,
    MODALITY_TEXT,
    MODALITY_VISION,
    Lfm3OmniOrganosLM,
    load_lfm3_omni_heads,
)
from organos.lfm3_streaming import Lfm3BoundedKVStreamer
from organos.limbic import DualPathLeakyLimbic, build_limbic

# Exact 40% Text / 15% Audio-In / 15% Speech-Out / 30% Video+Audio deterministic 20-stream cycle
MIX_CYCLE_20 = (
    "text", "video_audio", "text", "audio_in", "video_audio",
    "text", "speech_out", "video_audio", "text", "video_audio",
    "text", "audio_in", "video_audio", "text", "speech_out",
    "video_audio", "text", "audio_in", "speech_out", "text",
)


def bootstrap_ci(vals: np.ndarray, work_ids: np.ndarray | None = None, n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    mean = float(arr.mean())
    if work_ids is None or len(work_ids) != len(vals):
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = arr[idx].mean(axis=1)
    else:
        w = np.asarray(work_ids)[np.isfinite(vals)]
        uniq = np.unique(w)
        groups = [arr[w == u] for u in uniq]
        if all(len(g) == 1 for g in groups):
            idx = rng.integers(0, n, size=(n_boot, n))
            boots = arr[idx].mean(axis=1)
        else:
            n_w = len(groups)
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                pick = rng.integers(0, n_w, size=n_w)
                boots[b] = np.concatenate([groups[p] for p in pick]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


class StreamingShardSampler:
    """Memory-safe shard sampler: holds AT MOST ONE `.pt` shard (~30-60 MB) in host RAM at a time."""

    def __init__(self, split_dir: Path, seed: int = 0) -> None:
        self.split_dir = Path(split_dir)
        self.shard_paths = sorted(self.split_dir.glob("shard_*.pt"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No shard_*.pt found in {self.split_dir}")
        self.rng = np.random.default_rng(seed)
        self.shard_order: list[Path] = []
        self.shard_pos = 0
        self.cur_items: list[dict[str, Any]] = []
        self.item_order: list[int] = []
        self.item_pos = 0
        self.epoch = 0

    def _load_next_shard(self) -> None:
        self.cur_items = []
        gc.collect()
        if self.shard_pos >= len(self.shard_order):
            self.shard_order = list(self.shard_paths)
            self.rng.shuffle(self.shard_order)
            self.shard_pos = 0
            self.epoch += 1
        path = self.shard_order[self.shard_pos]
        self.shard_pos += 1
        self.cur_items = torch.load(path, map_location="cpu", weights_only=False)
        self.item_order = list(range(len(self.cur_items)))
        self.rng.shuffle(self.item_order)
        self.item_pos = 0

    def next_item(self) -> dict[str, Any]:
        while self.item_pos >= len(self.item_order):
            self._load_next_shard()
        idx = self.item_order[self.item_pos]
        self.item_pos += 1
        return self.cur_items[idx]

    def sample_fixed_prefix(self, max_items: int) -> list[dict[str, Any]]:
        """Read first `max_items` deterministically (for train-side modality centering calibration)."""
        out: list[dict[str, Any]] = []
        for p in self.shard_paths:
            items = torch.load(p, map_location="cpu", weights_only=False)
            for it in items:
                out.append(it)
                if len(out) >= max_items:
                    return out
        return out


def load_all_val_items(split_dir: Path, limit: int = 0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in sorted(Path(split_dir).glob("shard_*.pt")):
        items = torch.load(p, map_location="cpu", weights_only=False)
        out.extend(items)
        if limit > 0 and len(out) >= limit:
            return out[:limit]
    return out


def item_to_device_tensors(
    model: Lfm3OmniOrganosLM,
    item: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    """Convert one pre-encoded multimodal dict into `(1, T, ...)` GPU tensors & `inputs_embeds`."""
    in_ids = torch.as_tensor(np.asarray(item["input_ids"], dtype=np.int64), device=device).unsqueeze(0)
    txt_lbl = torch.as_tensor(np.asarray(item["text_labels"], dtype=np.int64), device=device).unsqueeze(0)
    mod_ids = torch.as_tensor(np.asarray(item["modality_ids"], dtype=np.int64), device=device).unsqueeze(0)
    val_m = torch.as_tensor(np.asarray(item["valid_mask"], dtype=np.bool_), device=device).unsqueeze(0)

    vis_emb = item.get("vision_embeds")
    if vis_emb is not None and vis_emb.numel() == 0:
        vis_emb = None
    ain_pre = item.get("audio_in_pre")
    if ain_pre is not None and ain_pre.numel() == 0:
        ain_pre = None
    ao_codes = item.get("audio_out_codes")
    if ao_codes is not None and ao_codes.numel() == 0:
        ao_codes = None
    ao_sup = item.get("audio_out_supervised")
    if ao_sup is not None:
        ao_sup = torch.as_tensor(np.asarray(ao_sup, dtype=np.bool_), device=device)

    embeds = model.build_multimodal_embeds(
        in_ids,
        vision_embeds=vis_emb,
        audio_in_pre=ain_pre,
        audio_out_codes=ao_codes,
    )
    return {
        "input_ids": in_ids,
        "inputs_embeds": embeds,
        "text_labels": txt_lbl,
        "modality_ids": mod_ids,
        "valid_mask": val_m,
        "audio_out_codes": ao_codes.to(device) if ao_codes is not None else None,
        "audio_out_supervised": ao_sup,
    }


def text_row_to_device_tensors(
    model: Lfm3OmniOrganosLM,
    row_2049: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    seq = torch.from_numpy(np.asarray(row_2049, dtype=np.int64)).to(device).unsqueeze(0)
    in_ids = seq[:, :-1]
    tgt = seq[:, 1:]
    embeds = model.backbone.embed_tokens(in_ids)
    mod_ids = torch.full_like(in_ids, MODALITY_TEXT)
    val_m = torch.ones_like(in_ids, dtype=torch.bool)
    return {
        "input_ids": in_ids,
        "inputs_embeds": embeds,
        "text_labels": tgt,
        "modality_ids": mod_ids,
        "valid_mask": val_m,
        "audio_out_codes": None,
        "audio_out_supervised": None,
    }


def _strip_think(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = s.replace("<think>", "").replace("</think>", "")
    return s.strip()


def _normalize_asr_text(s: str) -> list[str]:
    s = _strip_think(s).lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def _word_edit_distance(ref: list[str], hyp: list[str]) -> int:
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if ri == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _chartqa_match(pred: str, ref: str) -> tuple[bool, bool]:
    """Return `(exact_match, relaxed_5pct_match)` for ChartQA."""
    def norm(x: str) -> str:
        x = _strip_think(x).strip().lower()
        x = x.splitlines()[0].strip() if x else ""
        x = x.rstrip(".").strip()
        return x

    p, r = norm(pred), norm(ref)
    if p == r:
        return True, True
    # Strip trailing % or commas for numeric tolerance check
    def to_num(x: str) -> float | None:
        cleaned = x.replace(",", "").replace("$", "").strip()
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1].strip()
        try:
            return float(cleaned)
        except ValueError:
            return None

    pn, rn = to_num(p), to_num(r)
    if pn is not None and rn is not None:
        if rn == 0.0:
            ok = abs(pn) <= 1e-6
        else:
            ok = abs(pn - rn) / abs(rn) <= 0.05
        return False, ok
    return False, False


@torch.no_grad()
def calibrate_multimodal_means_from_train(
    model: Lfm3OmniOrganosLM,
    samplers: dict[str, StreamingShardSampler],
    *,
    device: torch.device,
    seg_len: int = 512,
    items_per_mod: int = 12,
    preserve_text_mean: bool = True,
) -> dict[str, Any]:
    """Calibrate per-modality causal centering `in_mean_mod[1..3]` strictly on TRAIN shards."""
    assert isinstance(model.limbic, DualPathLeakyLimbic)
    was_training = model.training
    model.eval()
    try:
        saved_text_mean = model.limbic.in_mean_mod[MODALITY_TEXT].clone()
        saved_text_ready = int(model.limbic.in_mean_mod_ready[MODALITY_TEXT].item())

        h_list: list[torch.Tensor] = []
        m_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for mod_name, samp in samplers.items():
            for it in samp.sample_fixed_prefix(items_per_mod):
                td = item_to_device_tensors(model, it, device)
                _, hs_doc = model.extract_segmented_tap_embeds(td["inputs_embeds"], seg_len=seg_len)
                h_list.append(hs_doc.cpu())
                m_list.append(td["modality_ids"].cpu())
                v_list.append(td["valid_mask"].cpu())

        counts = model.limbic.calibrate_modality_means(h_list, m_list, v_list)
        if preserve_text_mean and saved_text_ready > 0:
            model.limbic.in_mean_mod[MODALITY_TEXT].copy_(saved_text_mean)
            model.limbic.in_mean_mod_ready[MODALITY_TEXT] = 1
        return {
            "counts": counts,
            "in_mean_mod_ready": [int(x) for x in model.limbic.in_mean_mod_ready.tolist()],
            "preserved_p1_text_mean": bool(preserve_text_mean and saved_text_ready > 0),
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_text_corpus(
    model: Lfm3OmniOrganosLM,
    arr: np.ndarray,
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    batch_docs: int = 4,
    device: torch.device,
    work_ids: np.ndarray | None = None,
    run_swap: bool = True,
) -> dict[str, Any]:
    """Exact Phase 1 text Bar 1 & Bar 2 evaluation (with `modality_ids = MODALITY_TEXT`)."""
    was_training = model.training
    model.eval()
    try:
        n_docs = arr.shape[0]
        stream_len = seg_len * n_seg
        can_carry = not getattr(model.limbic, "stateless", False)

        seg_zero = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_reset = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_self = np.zeros((n_docs, n_seg), dtype=np.float64)
        seg_swap = np.zeros((n_docs, n_seg), dtype=np.float64)

        for start in range(0, n_docs, batch_docs):
            end = min(n_docs, start + batch_docs)
            batch = torch.from_numpy(arr[start:end, : stream_len + 1].astype(np.int64)).to(device)
            inp, tgt = batch[:, :-1], batch[:, 1:]
            b_cur = inp.shape[0]
            tgt_seg = tgt.reshape(b_cur * n_seg, seg_len)
            bos_off = 1 if model.prepend_bos else 0
            m_txt = torch.full_like(inp, MODALITY_TEXT)

            hs_raw, hs_doc = model.extract_segmented_tap(inp, seg_len=seg_len)

            def score_theme(theme_t: torch.Tensor | None) -> np.ndarray:
                if theme_t is None:
                    proj_seg = torch.zeros((b_cur * n_seg, seg_len, model.d_model), device=device, dtype=torch.float32)
                else:
                    proj_seg = model.theme_proj(theme_t.to(model.theme_proj.weight.dtype)).reshape(
                        b_cur * n_seg, seg_len, model.d_model
                    )
                h_doc, _ = model._run_suffix(hs_raw, proj_seg, bos_off=bos_off, compute_aux=False)
                per_tok = model.backbone.segment_cross_entropy_fp32(h_doc, tgt_seg).reshape(b_cur, n_seg, seg_len)
                return per_tok.mean(dim=2).detach().cpu().numpy()

            seg_zero[start:end] = score_theme(None)
            th_r = [
                model.limbic(
                    hs_doc[:, s * seg_len : (s + 1) * seg_len, :],
                    compute_aux=False,
                    state=None,
                    modality_ids=m_txt[:, s * seg_len : (s + 1) * seg_len],
                )[0]
                for s in range(n_seg)
            ]
            seg_reset[start:end] = score_theme(torch.cat(th_r, dim=1))

            if can_carry:
                th_s0, aux_s0 = model.limbic(
                    hs_doc[:, :seg_len, :],
                    compute_aux=False,
                    state=None,
                    return_state=True,
                    modality_ids=m_txt[:, :seg_len],
                )
                st0 = aux_s0["state"]
                th_s13, _ = model.limbic(
                    hs_doc[:, seg_len:, :],
                    compute_aux=False,
                    state=st0,
                    return_state=False,
                    modality_ids=m_txt[:, seg_len:],
                )
                seg_self[start:end] = score_theme(torch.cat([th_s0, th_s13], dim=1))
                if run_swap and b_cur > 1:
                    st0_sw = {k: torch.roll(v, shifts=1, dims=0) for k, v in st0.items()}
                    th_sw, _ = model.limbic(
                        hs_doc[:, seg_len:, :],
                        compute_aux=False,
                        state=st0_sw,
                        return_state=False,
                        modality_ids=m_txt[:, seg_len:],
                    )
                    seg_swap[start:end] = score_theme(torch.cat([th_s0, th_sw], dim=1))
                else:
                    seg_swap[start:end] = seg_self[start:end]
            else:
                seg_self[start:end] = seg_reset[start:end]
                seg_swap[start:end] = seg_reset[start:end]

        s24_zero = seg_zero[:, 1:].mean(axis=1)
        s24_reset = seg_reset[:, 1:].mean(axis=1)
        s24_self = seg_self[:, 1:].mean(axis=1)
        s24_swap = seg_swap[:, 1:].mean(axis=1)
        return {
            "n_docs": int(n_docs),
            "ce_zero_s24": float(s24_zero.mean()),
            "ce_reset_s24": float(s24_reset.mean()),
            "ce_self_s24": float(s24_self.mean()),
            "gain_raw_s24": bootstrap_ci(s24_zero - s24_self, work_ids),
            "eval_carry_s24": bootstrap_ci(s24_reset - s24_self, work_ids),
            "swap_penalty_s24": bootstrap_ci(s24_swap - s24_self, work_ids),
            "per_doc_loss_zero": s24_zero.tolist(),
            "per_doc_loss_reset": s24_reset.tolist(),
            "per_doc_loss_self": s24_self.tolist(),
            "per_doc_loss_swap": s24_swap.tolist(),
            "per_doc_eval_carry": (s24_reset - s24_self).tolist(),
            "per_doc_gain_raw": (s24_zero - s24_self).tolist(),
            "per_doc_swap": (s24_swap - s24_self).tolist(),
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_multimodal_val(
    model: Lfm3OmniOrganosLM,
    items: list[dict[str, Any]],
    *,
    metric_type: str,  # "text" | "audio"
    device: torch.device,
    seg_len: int = 512,
    audio_mask_seed: int = 12345,
) -> dict[str, Any]:
    """Evaluate Bar 1 (carry & gain) and Bar 2 (modality-matched swap) on a multimodal val split.

    For `audio` (Speech-Out), uses deterministic stratified MaskGIT `audio_loss` so `zero`, `reset`,
    `self`, and `swap` evaluate the EXACT same masked codebook slots with zero Monte-Carlo noise.
    For `video_audio`, additionally logs `swap_at_1024` (swapping first 2 segments of video before QA).
    """
    was_training = model.training
    model.eval()
    try:
        n_items = len(items)
        can_carry = not getattr(model.limbic, "stateless", False)

        # Precompute Segment 0 (and Segment 0..1 for video_audio) Limbic states for clean circular modality-matched donors
        st0_list: list[dict[str, torch.Tensor] | None] = [None] * n_items
        st01_list: list[dict[str, torch.Tensor] | None] = [None] * n_items
        td_cache: list[dict[str, Any]] = []

        for i, it in enumerate(items):
            td = item_to_device_tensors(model, it, device)
            hs_raw, hs_doc = model.extract_segmented_tap_embeds(td["inputs_embeds"], seg_len=seg_len)
            if can_carry:
                _, aux0 = model.limbic(
                    hs_doc[:, :seg_len, :],
                    valid_mask=td["valid_mask"][:, :seg_len],
                    modality_ids=td["modality_ids"][:, :seg_len],
                    compute_aux=False,
                    state=None,
                    return_state=True,
                )
                st0_list[i] = {k: v.detach().cpu() for k, v in aux0["state"].items()}
                _, aux01 = model.limbic(
                    hs_doc[:, : 2 * seg_len, :],
                    valid_mask=td["valid_mask"][:, : 2 * seg_len],
                    modality_ids=td["modality_ids"][:, : 2 * seg_len],
                    compute_aux=False,
                    state=None,
                    return_state=True,
                )
                st01_list[i] = {k: v.detach().cpu() for k, v in aux01["state"].items()}
            # Keep only compact indices/metadata; re-run item_to_device_tensors on demand so GPU RAM stays tiny
            td_cache.append({"kind": it.get("kind", "")})
            del td, hs_raw, hs_doc

        zero_s24: list[float] = []
        reset_s24: list[float] = []
        self_s24: list[float] = []
        swap_s24: list[float] = []
        swap2_s24: list[float] = []

        def score_with_theme(td: dict[str, Any], hs_raw: torch.Tensor, theme: torch.Tensor | None) -> float:
            b_doc, t_tot, _ = td["inputs_embeds"].shape
            n_seg = t_tot // seg_len
            bos_off = 1 if model.prepend_bos else 0
            if theme is None:
                proj_seg = torch.zeros((b_doc * n_seg, seg_len, model.d_model), device=device, dtype=torch.float32)
            else:
                proj_seg = model.theme_proj(theme.to(model.theme_proj.weight.dtype)).reshape(
                    b_doc * n_seg, seg_len, model.d_model
                )
            h_doc_seg, _ = model._run_suffix(hs_raw, proj_seg, bos_off=bos_off, compute_aux=False)
            if metric_type == "audio":
                ids_seg = td["input_ids"].reshape(b_doc * n_seg, seg_len)
                ao_pos = ids_seg == model.audio_out_token_id
                has_pred = ao_pos.clone()
                has_pred[:, 0] = False
                pred_in_ao = has_pred[ao_pos]
                sup = td["audio_out_supervised"]
                keep_ao = pred_in_ao & sup
                if not bool(keep_ao.any().item()):
                    return float("nan")
                latents = h_doc_seg[has_pred.roll(-1, dims=1)][sup[pred_in_ao]]
                codes_sup = td["audio_out_codes"][keep_ao]
                frame_offsets = torch.nonzero(keep_ao, as_tuple=False).squeeze(-1)
                _, f_sums, f_cnts = model.depth_decoder.compute_audio_loss(
                    latents, codes_sup, deterministic=True, frame_offsets=frame_offsets, seed=audio_mask_seed
                )
                seg_rows = torch.nonzero(has_pred, as_tuple=False)[:, 0][sup[pred_in_ao]]
                in_s24 = seg_rows >= 1
                den = float(f_cnts[in_s24].sum().item())
                return float(f_sums[in_s24].sum().item()) / den if den > 0 else float("nan")
            else:
                tgt_seg = td["text_labels"].reshape(b_doc * n_seg, seg_len).long()
                tot_l = 0.0
                tot_c = 0.0
                for s in range(1, n_seg):
                    vr = tgt_seg[s] != -100
                    if vr.any():
                        logits_r = model.backbone.lm_head(h_doc_seg[s, vr]).float()
                        ce_r = torch.nn.functional.cross_entropy(logits_r, tgt_seg[s, vr], reduction="sum")
                        tot_l += float(ce_r.item())
                        tot_c += float(vr.sum().item())
                return tot_l / tot_c if tot_c > 0 else float("nan")

        for i, it in enumerate(items):
            td = item_to_device_tensors(model, it, device)
            hs_raw, hs_doc = model.extract_segmented_tap_embeds(td["inputs_embeds"], seg_len=seg_len)
            n_seg = hs_doc.shape[1] // seg_len

            z_val = score_with_theme(td, hs_raw, None)
            th_r = [
                model.limbic(
                    hs_doc[:, s * seg_len : (s + 1) * seg_len, :],
                    valid_mask=td["valid_mask"][:, s * seg_len : (s + 1) * seg_len],
                    modality_ids=td["modality_ids"][:, s * seg_len : (s + 1) * seg_len],
                    compute_aux=False,
                    state=None,
                )[0]
                for s in range(n_seg)
            ]
            r_val = score_with_theme(td, hs_raw, torch.cat(th_r, dim=1))

            if can_carry and st0_list[i] is not None:
                th_s0, aux_s0 = model.limbic(
                    hs_doc[:, :seg_len, :],
                    valid_mask=td["valid_mask"][:, :seg_len],
                    modality_ids=td["modality_ids"][:, :seg_len],
                    compute_aux=False,
                    state=None,
                    return_state=True,
                )
                st0 = aux_s0["state"]
                th_s13, _ = model.limbic(
                    hs_doc[:, seg_len:, :],
                    valid_mask=td["valid_mask"][:, seg_len:],
                    modality_ids=td["modality_ids"][:, seg_len:],
                    compute_aux=False,
                    state=st0,
                    return_state=False,
                )
                self_val = score_with_theme(td, hs_raw, torch.cat([th_s0, th_s13], dim=1))

                # Modality-matched donor from a different item (circular shift by half the val set)
                donor_idx = (i + max(1, n_items // 2)) % n_items
                donor_st0 = {k: v.to(device) for k, v in st0_list[donor_idx].items()}
                th_sw13, _ = model.limbic(
                    hs_doc[:, seg_len:, :],
                    valid_mask=td["valid_mask"][:, seg_len:],
                    modality_ids=td["modality_ids"][:, seg_len:],
                    compute_aux=False,
                    state=donor_st0,
                    return_state=False,
                )
                sw_val = score_with_theme(td, hs_raw, torch.cat([th_s0, th_sw13], dim=1))

                # Also score swap at t=1024 (2nd boundary — key diagnostic for long video_audio where QA sits in Seg 3)
                donor_st01 = {k: v.to(device) for k, v in st01_list[donor_idx].items()}
                th_s01, _ = model.limbic(
                    hs_doc[:, : 2 * seg_len, :],
                    valid_mask=td["valid_mask"][:, : 2 * seg_len],
                    modality_ids=td["modality_ids"][:, : 2 * seg_len],
                    compute_aux=False,
                    state=None,
                )
                th_sw23, _ = model.limbic(
                    hs_doc[:, 2 * seg_len :, :],
                    valid_mask=td["valid_mask"][:, 2 * seg_len :],
                    modality_ids=td["modality_ids"][:, 2 * seg_len :],
                    compute_aux=False,
                    state=donor_st01,
                )
                sw2_val = score_with_theme(td, hs_raw, torch.cat([th_s01, th_sw23], dim=1))
            else:
                self_val = r_val
                sw_val = r_val
                sw2_val = r_val

            zero_s24.append(z_val)
            reset_s24.append(r_val)
            self_s24.append(self_val)
            swap_s24.append(sw_val)
            swap2_s24.append(sw2_val)

        z_a = np.asarray(zero_s24, dtype=np.float64)
        r_a = np.asarray(reset_s24, dtype=np.float64)
        s_a = np.asarray(self_s24, dtype=np.float64)
        sw_a = np.asarray(swap_s24, dtype=np.float64)
        sw2_a = np.asarray(swap2_s24, dtype=np.float64)
        valid = np.isfinite(z_a) & np.isfinite(r_a) & np.isfinite(s_a)
        return {
            "n_items": int(valid.sum()),
            "metric": "audio_loss" if metric_type == "audio" else "text_nll",
            "loss_zero_s24": float(z_a[valid].mean()) if valid.any() else float("nan"),
            "loss_reset_s24": float(r_a[valid].mean()) if valid.any() else float("nan"),
            "loss_self_s24": float(s_a[valid].mean()) if valid.any() else float("nan"),
            "gain_raw_s24": bootstrap_ci(z_a[valid] - s_a[valid]),
            "eval_carry_s24": bootstrap_ci(r_a[valid] - s_a[valid]),
            "swap_penalty_s24": bootstrap_ci(sw_a[valid] - s_a[valid]),
            "swap_at_1024_penalty_s24": bootstrap_ci(sw2_a[valid] - s_a[valid]),
            "per_doc_loss_zero": z_a[valid].tolist(),
            "per_doc_loss_reset": r_a[valid].tolist(),
            "per_doc_loss_self": s_a[valid].tolist(),
            "per_doc_loss_swap": sw_a[valid].tolist(),
            "per_doc_eval_carry": (r_a[valid] - s_a[valid]).tolist(),
            "per_doc_gain_raw": (z_a[valid] - s_a[valid]).tolist(),
            "per_doc_swap": (sw_a[valid] - s_a[valid]).tolist(),
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_bar3_non_regression(
    model: Lfm3OmniOrganosLM,
    *,
    tokenizer: Any,
    chat_path: Path,
    asr_path: Path,
    tts_path: Path,
    vqa_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Bar 3 (Trained-Gate Non-Regression): Chat NLL, ASR WER + NLL, TTS audio_loss, ChartQA VQA Acc + NLL."""
    was_training = model.training
    model.eval()
    try:
        out: dict[str, Any] = {}
        streamer = Lfm3BoundedKVStreamer(model, full_window_size=512)
        # Official LFM3-Omni no-think generation prefix (`enable_thinking=False` appends `<think></think>`)
        nothink_ids = tokenizer.encode("<think></think>", add_special_tokens=False)
        nothink_emb = model.backbone.embed_tokens(
            torch.tensor([nothink_ids], device=device, dtype=torch.long)
        )
        nothink_mod = torch.full((1, len(nothink_ids)), MODALITY_TEXT, device=device, dtype=torch.long)

        # 1. No-think Chat NLL (50 turns, exact Phase 1 Bar 7 npz format)
        if chat_path.exists():
            d = np.load(chat_path)
            ids_all = torch.from_numpy(d["input_ids"].astype(np.int64)).to(device)
            msk_all = torch.from_numpy(d["loss_mask"].astype(np.float32)).to(device)
            z_loss = z_tok = t_loss = t_tok = 0.0
            for i in range(0, ids_all.shape[0], 10):
                xb = ids_all[i : i + 10]
                mb = msk_all[i : i + 10]
                zl, zt = model.forward_chat_with_bos(xb[:, :-1], xb[:, 1:], mb, disable_limbic=True)
                tl, tt = model.forward_chat_with_bos(xb[:, :-1], xb[:, 1:], mb, disable_limbic=False)
                z_loss += zl
                z_tok += zt
                t_loss += tl
                t_tok += tt
            nll_z = z_loss / max(1.0, z_tok)
            nll_t = t_loss / max(1.0, t_tok)
            out["chat"] = {
                "n_turns": int(ids_all.shape[0]),
                "assistant_tokens": int(t_tok),
                "nll_zero": nll_z,
                "nll_trained": nll_t,
                "delta": nll_t - nll_z,
                "pass_bar_le_0_05": bool((nll_t - nll_z) <= 0.05),
            }

        # 2. LibriSpeech ASR (NLL + exact greedy WER using explicit verbatim no-think prompt)
        if asr_path.exists():
            asr_items = torch.load(asr_path, map_location="cpu", weights_only=False)
            vis_start = int(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
            vis_end = int(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
            u_asr_pre = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
            u_asr_post = tokenizer.encode(
                "Transcribe this audio verbatim.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                add_special_tokens=False,
            )
            z_nll_sum = t_nll_sum = tok_sum = 0.0
            z_edits = t_edits = ref_words_tot = 0
            for it in asr_items:
                td = item_to_device_tensors(model, it, device)
                _, _, az = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"], text_labels=td["text_labels"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="zero", compute_aux=True,
                )
                _, _, at = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"], text_labels=td["text_labels"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="default", compute_aux=True,
                )
                z_nll_sum += float(az["doc_seg_text_loss_sum"].sum().item())
                t_nll_sum += float(at["doc_seg_text_loss_sum"].sum().item())
                tok_sum += float(az["doc_seg_text_count"].sum().item())

                ain_pre = it["audio_in_pre"]
                n_a = int(ain_pre.shape[0])
                p_ids_list = u_asr_pre + [vis_start] + [model.audio_token_id] * n_a + [vis_end] + u_asr_post
                p_ids = torch.tensor([p_ids_list], device=device, dtype=torch.long)
                p_mod_list = (
                    [MODALITY_TEXT] * (len(u_asr_pre) + 1)
                    + [MODALITY_AUDIO_IN] * n_a
                    + [MODALITY_TEXT] * (1 + len(u_asr_post))
                )
                p_mod = torch.tensor([p_mod_list], device=device, dtype=torch.long)
                p_emb = model.build_multimodal_embeds(p_ids, audio_in_pre=ain_pre)
                ref_words = _normalize_asr_text(str(it["meta"]["ref_text"]))
                max_new = min(112, max(28, len(ref_words) * 3))
                gen_z = streamer.generate_greedy(
                    p_emb, prompt_modality_ids=p_mod, prompt_has_bos=False, max_new_tokens=max_new, limbic_mode="zero"
                )
                gen_t = streamer.generate_greedy(
                    p_emb, prompt_modality_ids=p_mod, prompt_has_bos=False, max_new_tokens=max_new, limbic_mode="carried"
                )
                hyp_z = _normalize_asr_text(tokenizer.decode(gen_z, skip_special_tokens=True))
                hyp_t = _normalize_asr_text(tokenizer.decode(gen_t, skip_special_tokens=True))
                z_edits += _word_edit_distance(ref_words, hyp_z)
                t_edits += _word_edit_distance(ref_words, hyp_t)
                ref_words_tot += len(ref_words)

            wer_z = z_edits / max(1, ref_words_tot)
            wer_t = t_edits / max(1, ref_words_tot)
            out["asr"] = {
                "n_items": len(asr_items),
                "nll_zero": z_nll_sum / max(1.0, tok_sum),
                "nll_trained": t_nll_sum / max(1.0, tok_sum),
                "nll_delta": (t_nll_sum - z_nll_sum) / max(1.0, tok_sum),
                "wer_zero": wer_z,
                "wer_trained": wer_t,
                "wer_delta": wer_t - wer_z,
                "ref_words": ref_words_tot,
                "pass_bar_wer_le_0_005": bool((wer_t - wer_z) <= 0.005),
            }

        # 3. Expresso/MLS TTS (deterministic MaskGIT audio_loss)
        if tts_path.exists():
            tts_items = torch.load(tts_path, map_location="cpu", weights_only=False)
            z_sum = t_sum = cnt_sum = 0.0
            for i, it in enumerate(tts_items):
                td = item_to_device_tensors(model, it, device)
                _, _, az = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"],
                    audio_out_codes=td["audio_out_codes"], audio_out_supervised=td["audio_out_supervised"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="zero", deterministic_audio_mask=True, audio_mask_seed=9000 + i, compute_aux=True,
                )
                _, _, at = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"],
                    audio_out_codes=td["audio_out_codes"], audio_out_supervised=td["audio_out_supervised"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="default", deterministic_audio_mask=True, audio_mask_seed=9000 + i, compute_aux=True,
                )
                z_sum += float(az["doc_seg_audio_loss_sum"].sum().item())
                t_sum += float(at["doc_seg_audio_loss_sum"].sum().item())
                cnt_sum += float(az["doc_seg_audio_mask_count"].sum().item())
            al_z = z_sum / max(1.0, cnt_sum)
            al_t = t_sum / max(1.0, cnt_sum)
            out["tts"] = {
                "n_items": len(tts_items),
                "audio_loss_zero": al_z,
                "audio_loss_trained": al_t,
                "delta": al_t - al_z,
                "pass_bar_le_0_02": bool((al_t - al_z) <= 0.02),
            }

        # 4. ChartQA VQA (NLL + exact/relaxed greedy accuracy)
        if vqa_path.exists():
            vqa_items = torch.load(vqa_path, map_location="cpu", weights_only=False)
            z_nll_sum = t_nll_sum = tok_sum = 0.0
            z_em = t_em = z_rel = t_rel = n_scored = 0
            for it in vqa_items:
                td = item_to_device_tensors(model, it, device)
                _, _, az = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"], text_labels=td["text_labels"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="zero", compute_aux=True,
                )
                _, _, at = model.forward_multimodal_segments(
                    td["inputs_embeds"], td["input_ids"], text_labels=td["text_labels"],
                    seg_len=512, valid_mask=td["valid_mask"], modality_ids=td["modality_ids"],
                    carry_mode="default", compute_aux=True,
                )
                z_nll_sum += float(az["doc_seg_text_loss_sum"].sum().item())
                t_nll_sum += float(at["doc_seg_text_loss_sum"].sum().item())
                tok_sum += float(az["doc_seg_text_count"].sum().item())

                lbl_1d = td["text_labels"][0]
                sup_pos = torch.nonzero(lbl_1d != -100, as_tuple=False)
                if sup_pos.numel() > 0:
                    p_len = int(sup_pos[0].item()) + 1
                    p_emb = torch.cat([td["inputs_embeds"][:, :p_len, :], nothink_emb.to(td["inputs_embeds"].dtype)], dim=1)
                    p_mod = torch.cat([td["modality_ids"][:, :p_len], nothink_mod], dim=1)
                    gen_z = streamer.generate_greedy(
                        p_emb, prompt_modality_ids=p_mod, prompt_has_bos=False, max_new_tokens=24, limbic_mode="zero"
                    )
                    gen_t = streamer.generate_greedy(
                        p_emb, prompt_modality_ids=p_mod, prompt_has_bos=False, max_new_tokens=24, limbic_mode="carried"
                    )
                    ans = str(it["meta"]["answer"])
                    em_z, rel_z = _chartqa_match(tokenizer.decode(gen_z, skip_special_tokens=True), ans)
                    em_t, rel_t = _chartqa_match(tokenizer.decode(gen_t, skip_special_tokens=True), ans)
                    z_em += int(em_z)
                    t_em += int(em_t)
                    z_rel += int(rel_z)
                    t_rel += int(rel_t)
                    n_scored += 1
            acc_z = z_rel / max(1, n_scored)
            acc_t = t_rel / max(1, n_scored)
            out["vqa"] = {
                "n_items": n_scored,
                "nll_zero": z_nll_sum / max(1.0, tok_sum),
                "nll_trained": t_nll_sum / max(1.0, tok_sum),
                "nll_delta": (t_nll_sum - z_nll_sum) / max(1.0, tok_sum),
                "exact_zero": z_em / max(1, n_scored),
                "exact_trained": t_em / max(1, n_scored),
                "relaxed_acc_zero": acc_z,
                "relaxed_acc_trained": acc_t,
                "relaxed_acc_delta_pp": (acc_t - acc_z) * 100.0,
                "pass_bar_ge_neg1pp": bool((acc_t - acc_z) * 100.0 >= -1.0),
            }
        return out
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_bar4_streaming_kv(
    model: Lfm3OmniOrganosLM,
    *,
    text_arrays: dict[str, np.ndarray],
    mm_val: dict[str, tuple[list[dict[str, Any]], str]],
    device: torch.device,
    chunk_size: int = 64,
    audio_mask_seed: int = 12345,
) -> dict[str, Any]:
    """Bar 4 (Q4 Streaming Bounded-KV Verification): re-score carry/gain under live StreamingLLM BOS+512 KV."""
    was_training = model.training
    model.eval()
    try:
        streamer = Lfm3BoundedKVStreamer(model, full_window_size=512)
        results: dict[str, Any] = {"chunk_size": chunk_size, "full_window_size": 512}
        can_carry = not getattr(model.limbic, "stateless", False)

        def eval_stream_list(tds_iter, metric_type: str) -> dict[str, Any]:
            z_s13, r_s13, c_s13 = [], [], []
            z_s23, r_s23, c_s23 = [], [], []
            kv_caps_seen: dict[str, int] = {}

            def agg(res: dict[str, Any], seg_slice: slice) -> float:
                if metric_type == "audio":
                    ls, cn = res["doc_seg_audio_loss_sum"], res["doc_seg_audio_mask_count"]
                else:
                    ls, cn = res["doc_seg_text_loss_sum"], res["doc_seg_text_count"]
                num = float(ls[0, seg_slice].sum().item())
                den = float(cn[0, seg_slice].sum().item())
                return num / den if den > 0 else float("nan")

            for td in tds_iter:
                kw = dict(
                    text_labels=td["text_labels"] if metric_type == "text" else None,
                    audio_out_codes=td["audio_out_codes"] if metric_type == "audio" else None,
                    audio_out_supervised=td["audio_out_supervised"] if metric_type == "audio" else None,
                    seg_len=512,
                    chunk_size=chunk_size,
                    modality_ids=td["modality_ids"],
                    valid_mask=td["valid_mask"],
                    deterministic_audio_mask=True,
                    audio_mask_seed=audio_mask_seed,
                )
                rz = streamer.score_multimodal_stream(td["inputs_embeds"], td["input_ids"], limbic_mode="zero", **kw)
                rr = streamer.score_multimodal_stream(td["inputs_embeds"], td["input_ids"], limbic_mode="reset", **kw)
                if can_carry:
                    rc = streamer.score_multimodal_stream(td["inputs_embeds"], td["input_ids"], limbic_mode="carried", **kw)
                else:
                    rc = rr
                kv_caps_seen = rc["max_cached_kv_len"]
                z_s13.append(agg(rz, slice(1, None)))
                r_s13.append(agg(rr, slice(1, None)))
                c_s13.append(agg(rc, slice(1, None)))
                z_s23.append(agg(rz, slice(2, None)))
                r_s23.append(agg(rr, slice(2, None)))
                c_s23.append(agg(rc, slice(2, None)))

            za, ra, ca = np.asarray(z_s13), np.asarray(r_s13), np.asarray(c_s13)
            v13 = np.isfinite(za) & np.isfinite(ra) & np.isfinite(ca)
            z2, r2, c2 = np.asarray(z_s23), np.asarray(r_s23), np.asarray(c_s23)
            v23 = np.isfinite(z2) & np.isfinite(r2) & np.isfinite(c2)
            return {
                "n_streams": int(v13.sum()),
                "kv_caps": kv_caps_seen,
                "s13_zero": float(za[v13].mean()) if v13.any() else float("nan"),
                "s13_reset": float(ra[v13].mean()) if v13.any() else float("nan"),
                "s13_carried": float(ca[v13].mean()) if v13.any() else float("nan"),
                "s13_gain": bootstrap_ci(za[v13] - ca[v13]),
                "s13_carry": bootstrap_ci(ra[v13] - ca[v13]),
                "s23_evicted_gain": bootstrap_ci(z2[v23] - c2[v23]),
                "s23_evicted_carry": bootstrap_ci(r2[v23] - c2[v23]),
                "per_doc_s13_zero": za[v13].tolist(),
                "per_doc_s13_reset": ra[v13].tolist(),
                "per_doc_s13_carried": ca[v13].tolist(),
                "per_doc_s23_reset": r2[v23].tolist(),
                "per_doc_s23_carried": c2[v23].tolist(),
            }

        for name, arr in text_arrays.items():
            tds = (text_row_to_device_tensors(model, arr[i, :2049], device) for i in range(arr.shape[0]))
            results[name] = eval_stream_list(tds, "text")

        for name, (items, mtype) in mm_val.items():
            tds = (item_to_device_tensors(model, it, device) for it in items)
            results[name] = eval_stream_list(tds, mtype)

        # Quick token-by-token (chunk_size=1) vs chunk_size=64 parity sanity check on 2 short streams (T=512+64)
        first_arr = next(iter(text_arrays.values()))
        td0 = text_row_to_device_tensors(model, first_arr[0, :2049], device)
        h_c64, _ = streamer.forward_stream_embeds(
            td0["inputs_embeds"][:, :576, :], chunk_size=64, limbic_mode="carried", modality_ids=td0["modality_ids"][:, :576]
        )
        h_c1, _ = streamer.forward_stream_embeds(
            td0["inputs_embeds"][:, :576, :], chunk_size=1, limbic_mode="carried", modality_ids=td0["modality_ids"][:, :576]
        )
        results["chunk1_vs_chunk64_t512_max_diff"] = float((h_c64[:, :512] - h_c1[:, :512]).abs().max().item())
        results["chunk1_vs_chunk64_post512_mean_diff"] = float((h_c64[:, 512:] - h_c1[:, 512:]).abs().mean().item())
        return results
    finally:
        model.train(was_training)


def build_phase2_model(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[Lfm3OmniOrganosLM, dict[str, Any]]:
    backbone = Lfm3Backbone.from_pretrained(args.model_dir, device=device, dtype=torch.bfloat16)
    audio_proj, cb_embed, depth_dec, raw_cfg = load_lfm3_omni_heads(args.model_dir, device=device, dtype=torch.bfloat16)

    reset_every = 512 if args.arm == "dual_leaky_reset" else 0
    stateless = args.arm == "dual_leaky_stateless"
    mcfg = ModelConfig(
        arch="dual_leaky",
        d_model=backbone.hidden_size,
        theme_dim=128,
        limbic_nodes=960,
        limbic_fast_nodes=320,
        limbic_query_rank=64,
        limbic_decay_param="log",
        limbic_decay_min=0.80,
        limbic_decay_max=0.9993,
        limbic_reset_every=reset_every,
        limbic_stateless=stateless,
        limbic_center=0.99,
    )
    limbic = build_limbic(mcfg)
    assert limbic is not None
    model = Lfm3OmniOrganosLM(
        backbone,
        limbic,
        audio_projector=audio_proj,
        codebook_embedding=cb_embed,
        depth_decoder=depth_dec,
        omni_cfg=raw_cfg,
        tap_layer=10,
        inject_layers=(11, 14, 18),
        site_res_rms=(0.0626, 0.0819, 0.1360),
        theme_dim=128,
        gate_cap=0.25,
        grad_checkpoint=True,
        prepend_bos=True,
    ).to(device)
    return model, raw_cfg


def save_atomic_ckpt(
    path: Path,
    model: Lfm3OmniOrganosLM,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    tokens_seen: int,
    mod_tokens: dict[str, int],
    meta: dict[str, Any],
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "mod_tokens": mod_tokens,
            "model_trainable": model.trainable_state_dict(),
            "optimizer": optimizer.state_dict(),
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 2 Unified Multimodal Organos Trainer & 4-Bar Evaluator.")
    p.add_argument("--arm", choices=["dual_leaky", "dual_leaky_reset", "dual_leaky_stateless"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--init-ckpt", type=Path, required=True, help="Matched Phase 1 Option A ckpt_latest.pt")
    p.add_argument("--model-dir", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B"))
    p.add_argument("--shards-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p2/shards"))
    p.add_argument("--text-train-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/lfm3_mixed_train_2049_16k.npy"))
    p.add_argument("--phil-val-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_2049.npy"))
    p.add_argument("--phil-work-ids", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_work_ids.npy"))
    p.add_argument("--fineweb-val-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/fineweb_edu_val_2049.npy"))
    p.add_argument("--arxiv-val-npy", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/arxiv_ood_val_2049.npy"))
    p.add_argument("--chat-eval-pt", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/val_chat_nothink.npz"))
    p.add_argument("--tokens", type=int, default=10_000_000)
    p.add_argument("--grad-accum", type=int, default=8, help="Streams per step (8 x 2048 = 16,384 tokens/step)")
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lr-gates", type=float, default=1.5e-4)
    p.add_argument("--lr-decay", type=float, default=4.0e-5)
    p.add_argument("--min-lr", type=float, default=1.5e-5)
    p.add_argument("--warmup-steps", type=int, default=40)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--mid-eval", action="store_true", help="Run Bar 1+2 val at 50%% of tokens")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--skip-bar4", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bar4-text-limit", type=int, default=48)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "ckpt_latest.pt"

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir), trust_remote_code=True)
    model, _ = build_phase2_model(args, dev)
    n_trainable = model.trainable_params()
    print(f"[Phase2] arm={args.arm} trainable_params={n_trainable:,} device={dev}", flush=True)

    # Parameter groups (matching Phase 1 decay/gate/main separation)
    gate_params, decay_params, main_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "site_gate_raw" in name:
            gate_params.append(param)
        elif "decay_log" in name:
            decay_params.append(param)
        else:
            main_params.append(param)

    param_groups = [
        {"params": main_params, "lr": args.lr, "weight_decay": args.weight_decay, "base_lr": args.lr},
        {"params": gate_params, "lr": args.lr_gates, "weight_decay": 0.0, "base_lr": args.lr_gates},
    ]
    if decay_params:
        param_groups.append({"params": decay_params, "lr": args.lr_decay, "weight_decay": 0.0, "base_lr": args.lr_decay})
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    # Initialize memory-safe shard samplers (1 shard per modality in RAM)
    samplers = {
        "audio_in": StreamingShardSampler(args.shards_dir / "audio_in" / "train", seed=args.seed + 101),
        "speech_out": StreamingShardSampler(args.shards_dir / "speech_out" / "train", seed=args.seed + 202),
        "video_audio": StreamingShardSampler(args.shards_dir / "video_audio" / "train", seed=args.seed + 303),
    }
    text_mmap = np.load(args.text_train_npy, mmap_mode="r")
    # Exclude last 16 reserved Phase 1 calibration rows cleanly
    n_text_rows = max(1, int(text_mmap.shape[0]) - 16)
    text_rng = np.random.default_rng(args.seed + 404)
    text_order = text_rng.permutation(n_text_rows)
    text_cursor = 0

    start_step = 0
    tokens_seen = 0
    mod_tokens = {"text": 0, "audio_in": 0, "speech_out": 0, "video_audio": 0}
    cal_info: dict[str, Any] = {}

    if (args.resume or args.eval_only) and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck["model_trainable"])
        if not args.eval_only and "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))
        tokens_seen = int(ck.get("tokens_seen", 0))
        mod_tokens = dict(ck.get("mod_tokens", mod_tokens))
        cal_info = dict(ck.get("meta", {}).get("cal_info", {}))
        print(f"[Phase2] Resumed from {ckpt_path} at step={start_step} tokens={tokens_seen:,}", flush=True)
    else:
        init_ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        if "model_trainable" in init_ck:
            sd = init_ck["model_trainable"]
        elif "model" in init_ck:
            sd = init_ck["model"]
        else:
            sd = init_ck
        model.load_trainable_state_dict(sd)
        print(f"[Phase2] Warm-started from Phase 1 ancestor: {args.init_ckpt}", flush=True)
        # Calibrate per-modality centering in_mean_mod[1..3] strictly from train shards (preserve P1 text mean!)
        cal_info = calibrate_multimodal_means_from_train(
            model, samplers, device=dev, seg_len=512, items_per_mod=12, preserve_text_mean=True
        )
        print(f"[Phase2] Calibrated modality means (train-only): {cal_info}", flush=True)

        # Gate=0 identity assertion & F10 handover check on first audio_in item
        model.eval()
        with torch.no_grad():
            saved_g = model.site_gate_raw.clone()
            model.site_gate_raw.zero_()
            probe_td = item_to_device_tensors(model, samplers["audio_in"].sample_fixed_prefix(1)[0], dev)
            hz, _, _ = model.forward_multimodal_segments(
                probe_td["inputs_embeds"], probe_td["input_ids"], seg_len=512,
                valid_mask=probe_td["valid_mask"], modality_ids=probe_td["modality_ids"],
                carry_mode="zero", compute_aux=False,
            )
            hd, _, _ = model.forward_multimodal_segments(
                probe_td["inputs_embeds"], probe_td["input_ids"], seg_len=512,
                valid_mask=probe_td["valid_mask"], modality_ids=probe_td["modality_ids"],
                carry_mode="default", compute_aux=False,
            )
            assert hz is not None and hd is not None and torch.equal(hz, hd), "Step-0 gate=0 identity violated!"
            model.site_gate_raw.copy_(saved_g)

            if args.arm == "dual_leaky":
                _, hs_doc = model.extract_segmented_tap_embeds(probe_td["inputs_embeds"], seg_len=512)
                th_full, _ = model.limbic(
                    hs_doc, valid_mask=probe_td["valid_mask"], modality_ids=probe_td["modality_ids"], compute_aux=False
                )
                th0, a0 = model.limbic(
                    hs_doc[:, :512], valid_mask=probe_td["valid_mask"][:, :512],
                    modality_ids=probe_td["modality_ids"][:, :512], compute_aux=False, return_state=True
                )
                th13, _ = model.limbic(
                    hs_doc[:, 512:], valid_mask=probe_td["valid_mask"][:, 512:],
                    modality_ids=probe_td["modality_ids"][:, 512:], compute_aux=False, state=a0["state"]
                )
                f10_diff = float((th_full - torch.cat([th0, th13], dim=1)).abs().max().item())
                assert f10_diff < 1e-4, f"F10 multimodal handover diff {f10_diff:.3e} >= 1e-4"
                print(f"[Phase2] Guards OK: gate=0 bit-exact, F10 handover max_diff={f10_diff:.2e}", flush=True)

    tokens_per_step = args.grad_accum * 2048
    total_steps = max(1, math.ceil(args.tokens / tokens_per_step))
    mid_step = total_steps // 2 if args.mid_eval and total_steps >= 20 else -1

    def get_lr_mult(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        prog = min(1.0, max(0.0, prog))
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))

    train_log: list[dict[str, Any]] = []
    stream_counter = start_step * args.grad_accum
    skipped_steps = 0
    t_start = time.perf_counter()

    if not args.eval_only:
        model.train()
        for step in range(start_step, total_steps):
            lr_mult = get_lr_mult(step)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            optimizer.zero_grad(set_to_none=True)
            step_losses: dict[str, list[float]] = {"text": [], "audio_in": [], "speech_out": [], "video_audio": []}
            step_audio_losses: list[float] = []
            step_t0 = time.perf_counter()
            bad_micro = False

            for _ in range(args.grad_accum):
                mod_kind = MIX_CYCLE_20[stream_counter % len(MIX_CYCLE_20)]
                stream_counter += 1

                if mod_kind == "text":
                    if text_cursor >= n_text_rows:
                        text_order = text_rng.permutation(n_text_rows)
                        text_cursor = 0
                    row = text_mmap[int(text_order[text_cursor])]
                    text_cursor += 1
                    td = text_row_to_device_tensors(model, row, dev)
                else:
                    it = samplers[mod_kind].next_item()
                    td = item_to_device_tensors(model, it, dev)

                _, loss, aux = model.forward_multimodal_segments(
                    td["inputs_embeds"],
                    td["input_ids"],
                    text_labels=td["text_labels"],
                    audio_out_codes=td["audio_out_codes"],
                    audio_out_supervised=td["audio_out_supervised"],
                    seg_len=512,
                    valid_mask=td["valid_mask"],
                    modality_ids=td["modality_ids"],
                    carry_mode="default",
                    deterministic_audio_mask=False,
                    compute_aux=True,
                )
                if loss is None or not torch.isfinite(loss):
                    bad_micro = True
                    continue
                (loss / float(args.grad_accum)).backward()
                step_losses[mod_kind].append(float(loss.item()))
                if "audio_loss" in aux:
                    step_audio_losses.append(float(aux["audio_loss"]))
                mod_tokens[mod_kind] += 2048

            if bad_micro:
                optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad and p.grad is not None], args.grad_clip
                ).item()
            )
            if not math.isfinite(grad_norm):
                optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                continue

            optimizer.step()
            if hasattr(model.limbic, "post_step_update"):
                model.limbic.post_step_update()

            tokens_seen += tokens_per_step
            dt = time.perf_counter() - step_t0
            if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps:
                gates = [round(float(g.item()), 4) for g in model.site_gates().detach()]
                rec = {
                    "step": step + 1,
                    "tokens": tokens_seen,
                    "lr": round(args.lr * lr_mult, 7),
                    "grad_norm": round(grad_norm, 4),
                    "gates": gates,
                    "tok_s": round(tokens_per_step / max(dt, 1e-4), 1),
                    "vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if dev.type == "cuda" else 0.0,
                    "loss_text": round(float(np.mean(step_losses["text"])), 4) if step_losses["text"] else None,
                    "loss_ain": round(float(np.mean(step_losses["audio_in"])), 4) if step_losses["audio_in"] else None,
                    "loss_sout": round(float(np.mean(step_audio_losses)), 4) if step_audio_losses else None,
                    "loss_vid": round(float(np.mean(step_losses["video_audio"])), 4) if step_losses["video_audio"] else None,
                }
                train_log.append(rec)
                print(
                    f"[{args.arm}] step {step+1}/{total_steps} ({tokens_seen/1e6:.2f}M) "
                    f"txt={rec['loss_text']} ain={rec['loss_ain']} sout={rec['loss_sout']} vid={rec['loss_vid']} "
                    f"gn={rec['grad_norm']} gates={gates} {rec['tok_s']:.0f} tok/s vram={rec['vram_mib']:.0f}MiB",
                    flush=True,
                )

            if (step + 1) % args.ckpt_every == 0 or (step + 1) == total_steps:
                save_atomic_ckpt(
                    ckpt_path,
                    model,
                    optimizer,
                    step=step + 1,
                    tokens_seen=tokens_seen,
                    mod_tokens=mod_tokens,
                    meta={"arm": args.arm, "cal_info": cal_info, "skipped_steps": skipped_steps},
                )

            if (step + 1) == mid_step:
                print(f"[{args.arm}] Running mid-run multimodal val at step {step+1} ({tokens_seen/1e6:.2f}M)...", flush=True)
                mid_res = {
                    "step": step + 1,
                    "tokens": tokens_seen,
                    "audio_in": evaluate_multimodal_val(
                        model, load_all_val_items(args.shards_dir / "audio_in" / "val"), metric_type="text", device=dev
                    ),
                    "speech_out": evaluate_multimodal_val(
                        model, load_all_val_items(args.shards_dir / "speech_out" / "val"), metric_type="audio", device=dev
                    ),
                    "video_audio": evaluate_multimodal_val(
                        model, load_all_val_items(args.shards_dir / "video_audio" / "val"), metric_type="text", device=dev
                    ),
                }
                (args.out_dir / "mid_eval.json").write_text(json.dumps(mid_res, indent=2))
                for k in ("audio_in", "speech_out", "video_audio"):
                    print(
                        f"  [MID {k}] carry={mid_res[k]['eval_carry_s24']['mean']:+.5f} "
                        f"gain={mid_res[k]['gain_raw_s24']['mean']:+.5f} "
                        f"swap={mid_res[k]['swap_penalty_s24']['mean']:+.5f}",
                        flush=True,
                    )
                model.train()

    # =========================================================================
    # FULL 4-BAR FINAL EVALUATION
    # =========================================================================
    print(f"\n[{args.arm}] Starting FULL 4-Bar Evaluation...", flush=True)
    eval_t0 = time.perf_counter()

    phil_arr = np.load(args.phil_val_npy)
    phil_wids = np.load(args.phil_work_ids) if args.phil_work_ids.exists() else None
    fw_arr = np.load(args.fineweb_val_npy)
    arxiv_arr = np.load(args.arxiv_val_npy)

    ain_val = load_all_val_items(args.shards_dir / "audio_in" / "val")
    sout_val = load_all_val_items(args.shards_dir / "speech_out" / "val")
    vid_val = load_all_val_items(args.shards_dir / "video_audio" / "val")

    bar12 = {
        "text_philosophy": evaluate_text_corpus(model, phil_arr, device=dev, work_ids=phil_wids),
        "text_fineweb": evaluate_text_corpus(model, fw_arr, device=dev),
        "text_arxiv_ood": evaluate_text_corpus(model, arxiv_arr, device=dev),
        "audio_in": evaluate_multimodal_val(model, ain_val, metric_type="text", device=dev),
        "speech_out": evaluate_multimodal_val(model, sout_val, metric_type="audio", device=dev),
        "video_audio": evaluate_multimodal_val(model, vid_val, metric_type="text", device=dev),
    }

    print(f"[{args.arm}] Running Bar 3 (Trained-Gate Non-Regression: Chat / ASR WER / TTS / ChartQA VQA)...", flush=True)
    bar3 = evaluate_bar3_non_regression(
        model,
        tokenizer=tokenizer,
        chat_path=args.chat_eval_pt,
        asr_path=args.shards_dir / "bar7" / "asr_bar7_64.pt",
        tts_path=args.shards_dir / "bar7" / "tts_bar7_64.pt",
        vqa_path=args.shards_dir / "bar7" / "vqa_chartqa_64.pt",
        device=dev,
    )

    bar4: dict[str, Any] = {}
    if not args.skip_bar4:
        print(f"[{args.arm}] Running Bar 4 (Q4 Streaming Bounded-KV Verification, BOS+512)...", flush=True)
        bar4 = evaluate_bar4_streaming_kv(
            model,
            text_arrays={
                "text_philosophy": phil_arr[: args.bar4_text_limit],
                "text_arxiv_ood": arxiv_arr[: args.bar4_text_limit],
            },
            mm_val={
                "audio_in": (ain_val, "text"),
                "speech_out": (sout_val, "audio"),
                "video_audio": (vid_val, "text"),
            },
            device=dev,
            chunk_size=64,
        )

    final_report = {
        "arm": args.arm,
        "trainable_params": n_trainable,
        "tokens_seen": tokens_seen,
        "mod_tokens": mod_tokens,
        "skipped_steps": skipped_steps,
        "site_gates": [float(g.item()) for g in model.site_gates().detach()],
        "cal_info": cal_info,
        "train_elapsed_sec": round(eval_t0 - t_start, 1),
        "eval_elapsed_sec": round(time.perf_counter() - eval_t0, 1),
        "max_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if dev.type == "cuda" else 0.0,
        "bar1_bar2": bar12,
        "bar3_non_regression": bar3,
        "bar4_streaming_kv": bar4,
        "train_log": train_log,
    }
    res_path = args.out_dir / "results.json"
    res_path.write_text(json.dumps(final_report, indent=2))
    print(f"\n[{args.arm}] COMPLETE -> {res_path}", flush=True)
    for k, v in bar12.items():
        ec = v["eval_carry_s24"]
        gn = v["gain_raw_s24"]
        sw = v["swap_penalty_s24"]
        print(
            f"  [Bar1/2 {k:16s}] carry={ec['mean']:+.5f} [{ec['ci_lo']:+.5f},{ec['ci_hi']:+.5f}] "
            f"gain={gn['mean']:+.5f} swap={sw['mean']:+.5f} [{sw['ci_lo']:+.5f},{sw['ci_hi']:+.5f}]",
            flush=True,
        )
    print(f"  [Bar3] {json.dumps(bar3)}", flush=True)


if __name__ == "__main__":
    main()
