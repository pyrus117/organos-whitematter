#!/usr/bin/env python3
"""Pre-Flight P0 for Ouro-Organos (Opus Audit 2026-11-26).

Forward-only diagnostic on frozen ByteDance/Ouro-1.4B:
  1. Re-tokenizes held-out long documents (>= 2,049 Ouro tokens) from Organos val corpora
     (`val.bin` FineWeb-Edu and `val_philosophy_ethics.bin`) using Ouro's native tokenizer.
  2. Computes paired per-token CE on 4 x 512 segments vs. full 2,048-token context using
     explicit final pass `h_3` in fp32 (never bf16 `threshold=1.0` cumsum).
  3. Measures G = CE(512-window) - CE(full 2,048) on segments 2-4 with 1,000x doc bootstrap CI.
  4. Logs exact `rms(embed)`, `rms(h_0..h_3)`, pass-by-pass CEs, diagnostic fp32 `expected_logits` CE,
     and centered `h_0` outlier-channel energy (top-8 / top-16 channels % of variance).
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
import torch.nn.functional as F
from tokenizers import Tokenizer

from organos.ouro import OuroBackbone


def extract_long_docs_ouro(
    bin_path: Path,
    organos_tok: Tokenizer,
    ouro_tok: Tokenizer,
    min_tokens: int = 2049,
) -> list[np.ndarray]:
    """Decode EOT-delimited docs from Organos uint16 bin and re-tokenize with Ouro's tokenizer."""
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
    encs = ouro_tok.encode_batch(texts)
    long_docs: list[np.ndarray] = []
    for enc in encs:
        if len(enc.ids) >= min_tokens:
            long_docs.append(np.asarray(enc.ids, dtype=np.uint16))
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
    backbone: OuroBackbone,
    docs: list[np.ndarray],
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    max_docs: int | None = None,
    device: torch.device,
) -> dict[str, Any]:
    stream_len = seg_len * n_seg
    use_docs = docs[:max_docs] if max_docs is not None else docs
    n_docs = len(use_docs)

    ce_win_seg = np.zeros((n_docs, n_seg), dtype=np.float64)
    ce_full_seg = np.zeros((n_docs, n_seg), dtype=np.float64)
    ce_win_passes = np.zeros((n_docs, backbone.total_ut_steps), dtype=np.float64)
    ce_win_expected = np.zeros(n_docs, dtype=np.float64)

    # Running exact moments for rms(embed), rms(h_0..h_3), and h_0 outlier channels
    embed_sq_sum = 0.0
    embed_elems = 0
    pass_sq_sum = np.zeros(backbone.total_ut_steps, dtype=np.float64)
    pass_elems = np.zeros(backbone.total_ut_steps, dtype=np.int64)

    d_model = backbone.hidden_size
    h0_sum = torch.zeros(d_model, device=device, dtype=torch.float64)
    h0_sq_sum = torch.zeros(d_model, device=device, dtype=torch.float64)
    h0_toks = 0

    t0 = time.perf_counter()
    for di, doc in enumerate(use_docs):
        seq = torch.from_numpy(doc[: stream_len + 1].astype(np.int64)).to(device)
        inp = seq[:-1].unsqueeze(0)  # (1, 2048)
        tgt = seq[1:].unsqueeze(0)   # (1, 2048)

        # 1) 512-window run (4 independent segments of 512)
        inp_seg = inp.reshape(n_seg, seg_len)
        emb = backbone.embed_tokens(inp_seg)
        embed_sq_sum += float(emb.float().square().sum().item())
        embed_elems += int(emb.numel())

        h_list_win, g_list_win = backbone.forward_passes(inp_seg)
        for p_idx, hk in enumerate(h_list_win):
            hkf = hk.float()
            pass_sq_sum[p_idx] += float(hkf.square().sum().item())
            pass_elems[p_idx] += int(hkf.numel())
            logits_p = backbone.lm_head(hk).float()
            ce_p = F.cross_entropy(logits_p.reshape(-1, backbone.vocab_size), tgt.reshape(-1), reduction="none")
            ce_win_passes[di, p_idx] = float(ce_p.mean().item())
            if p_idx == backbone.total_ut_steps - 1:
                ce_win_seg[di] = ce_p.reshape(n_seg, seg_len).mean(dim=1).cpu().numpy()

        # Diagnostic fp32 expected_logits CE
        exp_logits = backbone.expected_logits_fp32(h_list_win, g_list_win)
        ce_win_expected[di] = float(
            F.cross_entropy(exp_logits.reshape(-1, backbone.vocab_size), tgt.reshape(-1)).item()
        )

        # Track h_0 channel statistics (on RMS-normed h_0, matching limbic router input!)
        h0_raw = h_list_win[0].float().reshape(-1, d_model)
        h0_norm = h0_raw * torch.rsqrt(h0_raw.square().mean(dim=-1, keepdim=True) + 1e-6)
        h0_sum += h0_norm.double().sum(dim=0)
        h0_sq_sum += h0_norm.double().square().sum(dim=0)
        h0_toks += int(h0_norm.shape[0])

        # 2) Full 2,048-token context run (explicit pass 3)
        h_list_full, _ = backbone.forward_passes(inp)
        logits_full = backbone.lm_head(h_list_full[-1]).float()
        ce_f = F.cross_entropy(logits_full.reshape(-1, backbone.vocab_size), tgt.reshape(-1), reduction="none")
        ce_full_seg[di] = ce_f.reshape(n_seg, seg_len).mean(dim=1).cpu().numpy()

        if (di + 1) % 25 == 0 or (di + 1) == n_docs:
            dt = time.perf_counter() - t0
            print(
                f"  [{di + 1:3d}/{n_docs}] win_24={ce_win_seg[: di + 1, 1:].mean():.4f} "
                f"full_24={ce_full_seg[: di + 1, 1:].mean():.4f} "
                f"G={(ce_win_seg[: di + 1, 1:] - ce_full_seg[: di + 1, 1:]).mean():+.5f} ({dt:.1f}s)",
                flush=True,
            )

    # Gap G on segments 2..4 (indices 1, 2, 3) with doc-level 1,000x bootstrap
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

    # Centered h_0 variance distribution across channels (Opus outlier-channel check)
    h0_mean = h0_sum / max(1, h0_toks)
    h0_var = (h0_sq_sum / max(1, h0_toks) - h0_mean.square()).clamp_min(0.0)
    sorted_var, top_idx = torch.sort(h0_var, descending=True)
    tot_var = float(sorted_var.sum().item())
    top8_share = float(sorted_var[:8].sum().item() / max(tot_var, 1e-12))
    top16_share = float(sorted_var[:16].sum().item() / max(tot_var, 1e-12))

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
        "win_pass_ces": [float(ce_win_passes[:, k].mean()) for k in range(backbone.total_ut_steps)],
        "win_expected_logits_ce": float(ce_win_expected.mean()),
        "rms_embed": math.sqrt(embed_sq_sum / max(1, embed_elems)),
        "rms_passes": [math.sqrt(pass_sq_sum[k] / max(1, int(pass_elems[k]))) for k in range(backbone.total_ut_steps)],
        "h0_centered_top8_energy_share": top8_share,
        "h0_centered_top16_energy_share": top16_share,
        "h0_top8_channels": [int(i) for i in top_idx[:8].cpu().tolist()],
        "h0_channel_norm_recommended": bool(top8_share > 0.25),
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/mnt/organos/models/Ouro-1.4B")
    ap.add_argument("--data-dir", default="/mnt/organos/data")
    ap.add_argument("--out-dir", default="/mnt/organos/runs/ouro_p0")
    ap.add_argument("--max-docs", type=int, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[P0] Loading pure-PyTorch Ouro-1.4B on {torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}...", flush=True)
    backbone = OuroBackbone.from_pretrained(args.model_dir, device=dev, dtype=torch.bfloat16)
    backbone.eval()

    otok = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    utok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))

    results: dict[str, Any] = {"model_dir": args.model_dir, "corpora": {}}
    for label, fname in (
        ("fineweb_edu_val", "val.bin"),
        ("philosophy_ethics_val", "val_philosophy_ethics.bin"),
    ):
        print(f"\n[P0] === Extracting & evaluating {label} ({fname}) ===", flush=True)
        docs = extract_long_docs_ouro(data_dir / fname, otok, utok, min_tokens=2049)
        print(f"[P0] {label}: {len(docs)} held-out docs >= 2,049 Ouro tokens", flush=True)
        # Save packed (N_docs, 2049) first-window eval tensor for reproducible P1/Pilot-1 scoring
        packed = np.stack([d[:2049] for d in docs], axis=0)
        np.save(out_dir / f"{label}_2049.npy", packed)

        res = evaluate_corpus_p0(backbone, docs, max_docs=args.max_docs, device=dev)
        results["corpora"][label] = res
        print(
            f"[P0 RESULT] {label}: G(seg2-4) = {res['G_seg2_4']:+.5f} nats "
            f"(95% CI [{res['G_seg2_4_ci95'][0]:+.5f}, {res['G_seg2_4_ci95'][1]:+.5f}]) "
            f"| gate(>=0.04)={'PASS' if res['gate_pass_004'] else 'FAIL'}",
            flush=True,
        )
        print(
            f"  rms(embed)={res['rms_embed']:.4f} | rms(h_0..3)={[round(v, 4) for v in res['rms_passes']]} "
            f"| h0 top8={100*res['h0_centered_top8_energy_share']:.2f}% top16={100*res['h0_centered_top16_energy_share']:.2f}%",
            flush=True,
        )
        print(
            f"  win pass CEs (h0..h3)={[round(v, 4) for v in res['win_pass_ces']]} | fp32 expected_logits={res['win_expected_logits_ce']:.4f}",
            flush=True,
        )
        for seg in res["segments"]:
            print(
                f"  Seg {seg['segment']}: win512={seg['ce_win512']:.5f} full2048={seg['ce_full2048']:.5f} "
                f"gap={seg['gap']:+.5f} CI=[{seg['ci95'][0]:+.5f}, {seg['ci95'][1]:+.5f}]",
                flush=True,
            )

    # Pick winning corpus
    best_name, best_res = max(results["corpora"].items(), key=lambda kv: kv[1]["G_seg2_4"])
    results["winner"] = best_name
    results["overall_gate_pass"] = bool(best_res["gate_pass_004"])
    (out_dir / "p0_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[P0 SUMMARY] Winner: {best_name} (G={best_res['G_seg2_4']:+.5f} nats) | GATE={'PASS' if results['overall_gate_pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
