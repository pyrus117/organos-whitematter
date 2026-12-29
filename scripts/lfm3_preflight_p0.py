#!/usr/bin/env python3
"""Pre-Flight P0 for LFM3-Organos (mirroring scripts/ouro_preflight_p0.py).

Forward-only diagnostic on frozen LiquidAI/LFM3-Omni-2B or LiquidAI/LFM3-1.7B-Base:
  1. Re-tokenizes held-out long documents (>= 2,049 LFM3 tokens) from Organos val corpora
     (`val.bin` FineWeb-Edu and `val_philosophy_ethics.bin`) using the checkpoint's tokenizer
     (stored as `uint32` because LFM3 vocab=128,000 > 65,535).
  2. Computes paired per-token fp32 CE on 4 x 512 segments vs. full 2,048-token context.
  3. Measures G = CE(512-window) - CE(full 2,048) on segments 2-4 with 1,000x doc bootstrap CI.
  4. Logs exact `rms(embed)`, `rms(pre_layer_0..23)`, `rms(final_norm)`, and centered
     outlier-channel energy (top-8 / top-16) at candidate tap layers (L02, L06, L10, L14).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from organos.lfm3 import Lfm3Backbone


def extract_long_docs_lfm3(
    bin_path: Path,
    organos_tok: Tokenizer,
    lfm3_tok: Tokenizer,
    min_tokens: int = 2049,
) -> list[np.ndarray]:
    """Decode EOT-delimited docs from Organos uint16 bin and re-tokenize with LFM3 (uint32)."""
    eot_id = organos_tok.token_to_id("<|eot|>")
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    splits = np.where(arr == eot_id)[0]
    raw_docs = []
    prev = 0
    for s in splits:
        si = int(s)
        if si > prev:
            raw_docs.append(arr[prev:si])
        prev = si + 1
    if prev < len(arr):
        raw_docs.append(arr[prev:])

    texts = [organos_tok.decode(d.tolist()) for d in raw_docs]
    encs = lfm3_tok.encode_batch(texts)
    long_docs: list[np.ndarray] = []
    for enc in encs:
        if len(enc.ids) >= min_tokens:
            long_docs.append(np.asarray(enc.ids, dtype=np.uint32))
    return long_docs


def bootstrap_ci(doc_deltas: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(doc_deltas)
    mean = float(doc_deltas.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = doc_deltas[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


@torch.no_grad()
def evaluate_corpus_p0(
    backbone: Lfm3Backbone,
    docs: list[np.ndarray],
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    tap_probe_layers: tuple[int, ...] = (2, 6, 10, 14),
    max_docs: int | None = None,
    prepend_bos: bool = True,
    device: torch.device,
) -> dict[str, Any]:
    stream_len = seg_len * n_seg
    use_docs = docs[:max_docs] if max_docs is not None else docs
    n_docs = len(use_docs)
    n_layers = backbone.num_hidden_layers
    d_model = backbone.hidden_size
    bos_off = 1 if prepend_bos else 0
    if prepend_bos and backbone.bos_token_id is None:
        raise ValueError("prepend_bos=True requires backbone.bos_token_id")

    ce_win_seg = np.zeros((n_docs, n_seg), dtype=np.float64)
    ce_full_seg = np.zeros((n_docs, n_seg), dtype=np.float64)

    embed_sq_sum = 0.0
    embed_elems = 0
    post_layer_sq_sum = np.zeros(n_layers, dtype=np.float64)
    post_layer_elems = np.zeros(n_layers, dtype=np.int64)
    final_sq_sum = 0.0
    final_elems = 0

    probe_layers = [l for l in tap_probe_layers if 0 <= l < n_layers]
    tap_sum = {l: torch.zeros(d_model, device=device, dtype=torch.float64) for l in probe_layers}
    tap_sq_sum = {l: torch.zeros(d_model, device=device, dtype=torch.float64) for l in probe_layers}
    tap_toks = 0

    t0 = time.perf_counter()
    for di, doc in enumerate(use_docs):
        seq = torch.from_numpy(doc[: stream_len + 1].astype(np.int64)).to(device)
        inp = seq[:-1].unsqueeze(0)  # (1, 2048)
        tgt = seq[1:].unsqueeze(0)   # (1, 2048)

        # 1) 512-window run (4 independent segments of 512, pinning BOS sink at pos 0 if enabled)
        inp_seg = inp.reshape(n_seg, seg_len)
        tgt_seg = tgt.reshape(n_seg, seg_len)
        if prepend_bos:
            assert backbone.bos_token_id is not None
            bos_seg = torch.full((n_seg, 1), backbone.bos_token_id, device=device, dtype=torch.long)
            inp_seg_in = torch.cat([bos_seg, inp_seg], dim=1)
        else:
            inp_seg_in = inp_seg
        emb, final_win, states = backbone.forward_with_layer_states(inp_seg_in)

        emb_doc = emb[:, bos_off:, :]
        final_win_doc = final_win[:, bos_off:, :]
        embed_sq_sum += float(emb_doc.float().square().sum().item())
        embed_elems += int(emb_doc.numel())
        for l_idx, st in enumerate(states):
            stf = st[:, bos_off:, :].float()
            post_layer_sq_sum[l_idx] += float(stf.square().sum().item())
            post_layer_elems[l_idx] += int(stf.numel())
        final_sq_sum += float(final_win_doc.float().square().sum().item())
        final_elems += int(final_win_doc.numel())

        ce_w = backbone.segment_cross_entropy_fp32(final_win_doc, tgt_seg)  # (n_seg, seg_len)
        ce_win_seg[di] = ce_w.mean(dim=1).cpu().numpy()

        # Outlier-channel statistics on RMS-normed candidate tap layers (doc tokens only)
        for l_idx in probe_layers:
            raw = states[l_idx][:, bos_off:, :].float().reshape(-1, d_model)
            normed = raw * torch.rsqrt(raw.square().mean(dim=-1, keepdim=True) + 1e-6)
            tap_sum[l_idx] += normed.double().sum(dim=0)
            tap_sq_sum[l_idx] += normed.double().square().sum(dim=0)
        tap_toks += int(stream_len)

        # 2) Full 2,048-token context run (pinning BOS sink at pos 0 if enabled)
        if prepend_bos:
            assert backbone.bos_token_id is not None
            bos_full = torch.full((1, 1), backbone.bos_token_id, device=device, dtype=torch.long)
            inp_full_in = torch.cat([bos_full, inp], dim=1)
        else:
            inp_full_in = inp
        final_full = backbone.forward_hidden(inp_full_in)[:, bos_off:, :].reshape(n_seg, seg_len, d_model)
        ce_f = backbone.segment_cross_entropy_fp32(final_full, tgt_seg)
        ce_full_seg[di] = ce_f.mean(dim=1).cpu().numpy()

        if (di + 1) % 25 == 0 or (di + 1) == n_docs:
            dt = time.perf_counter() - t0
            print(
                f"  [{di + 1:3d}/{n_docs}] win_24={ce_win_seg[: di + 1, 1:].mean():.4f} "
                f"full_24={ce_full_seg[: di + 1, 1:].mean():.4f} "
                f"G={(ce_win_seg[: di + 1, 1:] - ce_full_seg[: di + 1, 1:]).mean():+.5f} ({dt:.1f}s)",
                flush=True,
            )

    doc_g24 = (ce_win_seg[:, 1:] - ce_full_seg[:, 1:]).mean(axis=1)
    g_mean, g_lo, g_hi = bootstrap_ci(doc_g24, n_boot=1000, seed=0)

    seg_stats = []
    for s in range(n_seg):
        d_s = ce_win_seg[:, s] - ce_full_seg[:, s]
        m_s, lo_s, hi_s = bootstrap_ci(d_s, n_boot=1000, seed=s + 1)
        seg_stats.append(
            {
                "segment": s + 1,
                "ce_win512": float(ce_win_seg[:, s].mean()),
                "ce_full2048": float(ce_full_seg[:, s].mean()),
                "gap": m_s,
                "ci95": [lo_s, hi_s],
            }
        )

    rms_embed = math.sqrt(embed_sq_sum / max(1, embed_elems))
    rms_post_layers = [math.sqrt(post_layer_sq_sum[i] / max(1, int(post_layer_elems[i]))) for i in range(n_layers)]
    # Input RMS before layer i is rms_embed for i=0 and rms_post_layers[i-1] for i>0
    rms_pre_layers = [rms_embed] + rms_post_layers[:-1]
    rms_final = math.sqrt(final_sq_sum / max(1, final_elems))

    tap_outliers: dict[str, Any] = {}
    for l_idx in probe_layers:
        mean = tap_sum[l_idx] / max(1, tap_toks)
        var = (tap_sq_sum[l_idx] / max(1, tap_toks) - mean.square()).clamp_min(0.0)
        sorted_var, top_idx = torch.sort(var, descending=True)
        tot_var = float(sorted_var.sum().item())
        top8 = float(sorted_var[:8].sum().item() / max(tot_var, 1e-12))
        top16 = float(sorted_var[:16].sum().item() / max(tot_var, 1e-12))
        tap_outliers[f"L{l_idx:02d}"] = {
            "top8_energy_share": top8,
            "top16_energy_share": top16,
            "top8_channels": [int(i) for i in top_idx[:8].cpu().tolist()],
            "channel_norm_recommended": bool(top8 > 0.25),
        }

    return {
        "n_docs": n_docs,
        "stream_len": stream_len,
        "seg_len": seg_len,
        "ce_win512_all": float(ce_win_seg.mean()),
        "ce_full2048_all": float(ce_full_seg.mean()),
        "ce_win512_seg2_4": float(ce_win_seg[:, 1:].mean()),
        "ce_full2048_seg2_4": float(ce_full_seg[:, 1:].mean()),
        "G_seg2_4": g_mean,
        "G_seg2_4_ci95": [g_lo, g_hi],
        "gate_pass_004": bool(g_mean >= 0.04 and g_lo > 0.0),
        "segments": seg_stats,
        "rms_embed": rms_embed,
        "rms_pre_layers": rms_pre_layers,
        "rms_post_layers": rms_post_layers,
        "rms_final_norm": rms_final,
        "tap_outliers": tap_outliers,
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--data-dir", default="/mnt/organos/data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--no-prepend-bos", action="store_true")
    args = ap.parse_args()
    prepend_bos = not args.no_prepend_bos

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print(f"[LFM3 P0] Loading {args.model_dir} on {dev_name}...", flush=True)
    backbone = Lfm3Backbone.from_pretrained(args.model_dir, device=dev, dtype=torch.bfloat16)
    backbone.eval()
    if dev.type == "cuda":
        print(f"[LFM3 P0] Loaded backbone VRAM={torch.cuda.memory_allocated(dev)/1024**2:.0f} MiB", flush=True)

    otok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    ltok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))

    results: dict[str, Any] = {
        "model_dir": args.model_dir,
        "prepend_bos": prepend_bos,
        "layer_types": backbone.layer_types,
        "corpora": {},
    }
    for label, fname in (
        ("fineweb_edu_val", "val.bin"),
        ("philosophy_ethics_val", "val_philosophy_ethics.bin"),
    ):
        print(f"\n[LFM3 P0] === Extracting & evaluating {label} ({fname}, prepend_bos={prepend_bos}) ===", flush=True)
        docs = extract_long_docs_lfm3(data_dir / fname, otok, ltok, min_tokens=2049)
        print(f"[LFM3 P0] {label}: {len(docs)} held-out docs >= 2,049 LFM3 tokens", flush=True)
        packed = np.stack([d[:2049] for d in docs], axis=0)
        np.save(out_dir / f"{label}_2049.npy", packed)

        res = evaluate_corpus_p0(backbone, docs, max_docs=args.max_docs, prepend_bos=prepend_bos, device=dev)
        results["corpora"][label] = res
        print(
            f"[LFM3 P0 RESULT] {label}: G(seg2-4) = {res['G_seg2_4']:+.5f} nats "
            f"(95% CI [{res['G_seg2_4_ci95'][0]:+.5f}, {res['G_seg2_4_ci95'][1]:+.5f}]) "
            f"| gate(>=0.04)={'PASS' if res['gate_pass_004'] else 'FAIL'}",
            flush=True,
        )
        print(
            f"  rms(embed)={res['rms_embed']:.4f} | rms(L06_post)={res['rms_post_layers'][6]:.4f} "
            f"| rms(L10_post)={res['rms_post_layers'][10]:.4f} | rms(final)={res['rms_final_norm']:.4f}",
            flush=True,
        )
        for tname, tout in res["tap_outliers"].items():
            print(
                f"  outlier {tname}: top8={100*tout['top8_energy_share']:.2f}% "
                f"top16={100*tout['top16_energy_share']:.2f}% "
                f"channel_norm={tout['channel_norm_recommended']}",
                flush=True,
            )
        for seg in res["segments"]:
            print(
                f"  Seg {seg['segment']}: win512={seg['ce_win512']:.5f} full2048={seg['ce_full2048']:.5f} "
                f"gap={seg['gap']:+.5f} CI=[{seg['ci95'][0]:+.5f}, {seg['ci95'][1]:+.5f}]",
                flush=True,
            )

    best_name, best_res = max(results["corpora"].items(), key=lambda kv: kv[1]["G_seg2_4"])
    results["winner"] = best_name
    results["overall_gate_pass"] = bool(best_res["gate_pass_004"])
    (out_dir / "p0_results.json").write_text(json.dumps(results, indent=2))
    print(
        f"\n[LFM3 P0 SUMMARY] Winner: {best_name} (G={best_res['G_seg2_4']:+.5f} nats) "
        f"| GATE={'PASS' if results['overall_gate_pass'] else 'FAIL'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
