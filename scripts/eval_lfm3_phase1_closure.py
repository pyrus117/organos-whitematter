"""Phase 1 Closure Evaluator: Paired Bootstrap CIs (Seed 0 + Seed 1) & Untouched OOD ArXiv Evaluation.

Loads frozen `LFM3-Omni-2B` and all 5 tiny (~10 MB) Option A checkpoints once, then iterates
batch-by-batch over Philosophy (211 works), FineWeb-Edu (147 docs), and Untouched OOD ArXiv
(128 papers) so the frozen prefix (L0..L10) and stock zero-baseline suffix (L11..L21) run ONCE
per batch instead of 5x, keeping host RAM tiny and cutting total runtime to ~6 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from check_corpus_disjoint import _hash_windows  # noqa: E402
from train_lfm3_organos import (  # noqa: E402
    build_model_config,
    cluster_bootstrap_ci,
)
from organos.lfm3 import Lfm3Backbone, Lfm3OrganosLM  # noqa: E402
from organos.limbic import DualPathLeakyLimbic, build_limbic  # noqa: E402


def build_arxiv_ood_pack(
    out_npy: Path,
    lfm3_tok_path: Path,
    train_npy: Path,
    *,
    target_docs: int = 128,
    stream_len: int = 2049,
) -> tuple[np.ndarray, dict[str, Any]]:
    meta_path = out_npy.with_name(out_npy.stem + "_meta.json")
    if out_npy.exists() and meta_path.exists():
        arr = np.load(out_npy)
        meta = json.loads(meta_path.read_text())
        if arr.shape == (target_docs, stream_len):
            print(f"[arxiv-ood] Reusing verified pack {out_npy} shape={arr.shape}", flush=True)
            return arr, meta

    tok = Tokenizer.from_file(str(lfm3_tok_path))
    streams: list[np.ndarray] = []
    offset = 0
    fetched = 0
    while len(streams) < target_docs + 16 and offset < 2000:
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=ccdv/arxiv-summarization&config=section&split=test&offset={offset}&length=50"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "organos-ood/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            d = json.loads(r.read().decode("utf-8"))
        rows = d.get("rows", [])
        if not rows:
            break
        offset += len(rows)
        fetched += len(rows)
        texts = [str(row["row"].get("article", "")).strip() for row in rows]
        texts = [t for t in texts if len(t) >= 8000]
        if not texts:
            continue
        for enc in tok.encode_batch(texts, add_special_tokens=False):
            if len(enc.ids) >= stream_len:
                streams.append(np.asarray(enc.ids[:stream_len], dtype=np.uint32))
                if len(streams) >= target_docs + 16:
                    break

    if len(streams) < target_docs:
        raise RuntimeError(f"Only collected {len(streams)} ArXiv OOD docs < {target_docs}")
    cand = np.stack(streams, axis=0)

    train_arr = np.load(train_npy, mmap_mode="r")
    val_hashes = np.concatenate([_hash_windows(cand[i], 64, stride=1) for i in range(cand.shape[0])])
    svh = np.sort(val_hashes)
    total_hits = 0
    total_win = 0
    for i in range(train_arr.shape[0]):
        th = _hash_windows(np.asarray(train_arr[i]), 64, stride=16)
        total_win += int(th.size)
        idx = np.searchsorted(svh, th)
        in_b = idx < svh.size
        hits = np.zeros_like(in_b)
        hits[in_b] = svh[idx[in_b]] == th[in_b]
        total_hits += int(hits.sum())

    if total_hits > 0:
        train_h_list = [_hash_windows(np.asarray(train_arr[i]), 64, stride=16) for i in range(train_arr.shape[0])]
        sth = np.sort(np.concatenate(train_h_list))
        clean = []
        for i in range(cand.shape[0]):
            vh_i = _hash_windows(cand[i], 64, stride=1)
            idx = np.searchsorted(sth, vh_i)
            in_b = idx < sth.size
            if not np.any(sth[idx[in_b]] == vh_i[in_b]):
                clean.append(cand[i])
        final_arr = np.stack(clean[:target_docs], axis=0)
    else:
        final_arr = cand[:target_docs]

    np.save(out_npy, final_arr)
    meta = {
        "source": "ccdv/arxiv-summarization (section/test)",
        "shape": list(final_arr.shape),
        "dtype": str(final_arr.dtype),
        "rows_fetched": fetched,
        "raw_64gram_hits_vs_mixed_train": total_hits,
        "train_windows_checked": total_win,
        "overlap_pct": 100.0 * total_hits / max(1, total_win),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[arxiv-ood] Saved {out_npy} shape={final_arr.shape}, hits={total_hits}/{total_win}", flush=True)
    return final_arr, meta


def load_arm_model(backbone: Lfm3Backbone, ckpt_path: Path, device: torch.device) -> Lfm3OrganosLM:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = argparse.Namespace(**ck["args"])
    a.limbic_nodes = int(a.limbic_nodes)
    a.limbic_nuclei = int(a.limbic_nuclei)
    a.theme_dim = int(a.theme_dim)
    a.seg_len = int(a.seg_len)
    a.fast_nodes = int(a.fast_nodes)
    a.query_rank = int(a.query_rank)
    a.fast_every = int(a.fast_every)
    a.decay_min = float(a.decay_min)
    a.decay_max = float(a.decay_max)
    a.target_rate = float(a.target_rate)
    a.homeo_lr = float(a.homeo_lr)
    a.persist_mode = bool(a.persist_mode)

    cfg = build_model_config(a, d_model=backbone.hidden_size)
    limbic = build_limbic(cfg)
    assert limbic is not None
    model = Lfm3OrganosLM(
        backbone,
        limbic.to(device),
        tap_layer=10,
        inject_layers=(11, 14, 18),
        site_res_rms=(0.0626, 0.0819, 0.1360),
        theme_dim=a.theme_dim,
        gate_cap=0.25,
        grad_checkpoint=False,
        prepend_bos=True,
    ).to(device)
    model.load_trainable_state_dict(ck["model"])
    model.eval()
    return model


@torch.no_grad()
def eval_all_arms_on_corpus(
    models: dict[str, Lfm3OrganosLM],
    arr: np.ndarray,
    cname: str,
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    batch_docs: int = 4,
    device: torch.device,
    work_ids: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    n_docs = arr.shape[0]
    stream_len = seg_len * n_seg
    arm_names = list(models.keys())
    ref_model = models[arm_names[0]]
    bos_off = 1 if ref_model.prepend_bos else 0

    seg_zero = np.zeros((n_docs, n_seg), dtype=np.float64)
    buf: dict[str, dict[str, np.ndarray]] = {}
    f10_max: dict[str, float] = {a: 0.0 for a in arm_names}
    for a in arm_names:
        buf[a] = {
            "reset": np.zeros((n_docs, n_seg), dtype=np.float64),
            "self": np.zeros((n_docs, n_seg), dtype=np.float64),
            "swap": np.zeros((n_docs, n_seg), dtype=np.float64),
            "no_slow": np.zeros((n_docs, n_seg), dtype=np.float64),
            "no_fast": np.zeros((n_docs, n_seg), dtype=np.float64),
            "no_query": np.zeros((n_docs, n_seg), dtype=np.float64),
        }

    for start in range(0, n_docs, batch_docs):
        end = min(n_docs, start + batch_docs)
        batch = torch.from_numpy(arr[start:end, : stream_len + 1].astype(np.int64)).to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]
        b_cur = inp.shape[0]
        tgt_seg = tgt.reshape(b_cur * n_seg, seg_len)

        # Extract frozen prefix ONCE for all 5 arms
        hs_raw, hs_doc = ref_model.extract_segmented_tap(inp, seg_len=seg_len)

        # Stock zero-baseline suffix ONCE for all 5 arms
        zero_proj = torch.zeros((b_cur * n_seg, seg_len, ref_model.d_model), device=device, dtype=torch.float32)
        h_z, _ = ref_model._run_suffix(hs_raw, zero_proj, bos_off=bos_off, compute_aux=False)
        seg_zero[start:end] = (
            ref_model.backbone.segment_cross_entropy_fp32(h_z, tgt_seg).reshape(b_cur, n_seg, seg_len).mean(dim=2).cpu().numpy()
        )

        for a, m in models.items():
            can_carry = not getattr(m.limbic, "stateless", False)
            is_reset_arm = getattr(m.limbic, "reset_every", 0) > 0
            run_abl = cname == "arxiv_ood" and a.startswith("A_dual")

            def score(th: torch.Tensor) -> np.ndarray:
                proj = m.theme_proj(th.to(m.theme_proj.weight.dtype)).reshape(b_cur * n_seg, seg_len, m.d_model)
                h_doc, _ = m._run_suffix(hs_raw, proj, bos_off=bos_off, compute_aux=False)
                return m.backbone.segment_cross_entropy_fp32(h_doc, tgt_seg).reshape(b_cur, n_seg, seg_len).mean(dim=2).cpu().numpy()

            # Reset pass (exact native pass for C2_reset and C1_stateless!)
            th_r = [m.limbic(hs_doc[:, s * seg_len : (s + 1) * seg_len, :], compute_aux=False, state=None)[0] for s in range(n_seg)]
            buf[a]["reset"][start:end] = score(torch.cat(th_r, dim=1))

            if can_carry and not is_reset_arm:
                th_s0, aux0 = m.limbic(hs_doc[:, :seg_len, :], compute_aux=False, state=None, return_state=True)
                st0 = aux0["state"]
                th_s13, _ = m.limbic(hs_doc[:, seg_len:, :], compute_aux=False, state=st0, return_state=False)
                th_self = torch.cat([th_s0, th_s13], dim=1)
                buf[a]["self"][start:end] = score(th_self)

                if start == 0:
                    th_full, _ = m.limbic(hs_doc, compute_aux=False, return_state=True)
                    f10_max[a] = max(f10_max[a], float((th_full - th_self).abs().max().item()))

                if b_cur > 1:
                    st0_sw = {k: torch.roll(v, shifts=1, dims=0) for k, v in st0.items()}
                    th_sw13, _ = m.limbic(hs_doc[:, seg_len:, :], compute_aux=False, state=st0_sw, return_state=False)
                    buf[a]["swap"][start:end] = score(torch.cat([th_s0, th_sw13], dim=1))
                else:
                    buf[a]["swap"][start:end] = buf[a]["self"][start:end]
            else:
                # For C2_reset and C1_stateless, native prediction IS segment-reset; skip redundant carried/swap passes
                buf[a]["self"][start:end] = buf[a]["reset"][start:end]
                buf[a]["swap"][start:end] = buf[a]["reset"][start:end]

            if run_abl and isinstance(m.limbic, DualPathLeakyLimbic):
                buf[a]["no_slow"][start:end] = score(m.limbic(hs_doc, compute_aux=False, disable_slow=True)[0])
                buf[a]["no_fast"][start:end] = score(m.limbic(hs_doc, compute_aux=False, disable_fast=True)[0])
                buf[a]["no_query"][start:end] = score(m.limbic(hs_doc, compute_aux=False, disable_query=True)[0])

    s24_zero = seg_zero[:, 1:].mean(axis=1)
    out_c: dict[str, dict[str, Any]] = {}
    for a, m in models.items():
        s24_reset = buf[a]["reset"][:, 1:].mean(axis=1)
        s24_self = buf[a]["self"][:, 1:].mean(axis=1)
        s24_swap = buf[a]["swap"][:, 1:].mean(axis=1)
        is_reset_arm = getattr(m.limbic, "reset_every", 0) > 0
        s24_native = s24_reset if is_reset_arm else s24_self
        res: dict[str, Any] = {
            "n_docs": int(n_docs),
            "ce_zero_s24": float(s24_zero.mean()),
            "ce_reset_s24": float(s24_reset.mean()),
            "ce_self_s24": float(s24_self.mean()),
            "ce_native_s24": float(s24_native.mean()),
            "gain_native_s24": cluster_bootstrap_ci(s24_zero - s24_native, work_ids),
            "eval_carry_s24": cluster_bootstrap_ci(s24_reset - s24_self, work_ids),
            "seg1_delta": cluster_bootstrap_ci(seg_zero[:, 0] - buf[a]["self"][:, 0], work_ids),
            "swap_penalty_s24": cluster_bootstrap_ci(s24_swap - s24_self, work_ids),
            "per_seg_carry": [round(float((buf[a]["reset"][:, s] - buf[a]["self"][:, s]).mean()), 6) for s in range(n_seg)],
            "f10_max_diff": f10_max[a],
            "_doc_s24_native": s24_native,
            "_doc_s1_self": buf[a]["self"][:, 0],
        }
        if cname == "arxiv_ood" and a.startswith("A_dual"):
            res["ablation_no_slow_s24"] = float((buf[a]["no_slow"][:, 1:].mean(axis=1) - s24_self).mean())
            res["ablation_no_fast_s24"] = float((buf[a]["no_fast"][:, 1:].mean(axis=1) - s24_self).mean())
            res["ablation_no_query_s24"] = float((buf[a]["no_query"][:, 1:].mean(axis=1) - s24_self).mean())
            res["ablation_no_slow_s1"] = float((buf[a]["no_slow"][:, 0] - buf[a]["self"][:, 0]).mean())
        out_c[a] = res
        print(
            f"  {cname:9s} | {a:22s}: gain={res['gain_native_s24']['mean']:+.5f} "
            f"carry={res['eval_carry_s24']['mean']:+.5f} [{res['eval_carry_s24']['ci_lo']:+.5f},{res['eval_carry_s24']['ci_hi']:+.5f}] "
            f"swap={res['swap_penalty_s24']['mean']:+.5f} [{res['swap_penalty_s24']['ci_lo']:+.5f},{res['swap_penalty_s24']['ci_hi']:+.5f}]",
            flush=True,
        )
    return out_c


def main() -> None:
    p = argparse.ArgumentParser(description="Fast Phase 1 closure: paired CIs + untouched OOD ArXiv eval.")
    p.add_argument("--model-dir", type=Path, default=Path("/root/lfm3_models/LFM3-Omni-2B"))
    p.add_argument("--run-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_p1_optA_25m"))
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0"))
    args = p.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arxiv_arr, arxiv_meta = build_arxiv_ood_pack(
        args.data_dir / "arxiv_ood_val_2049.npy",
        args.model_dir / "tokenizer.json",
        args.data_dir / "lfm3_mixed_train_2049_16k.npy",
        target_docs=128,
        stream_len=2049,
    )
    phil_arr = np.load(args.data_dir / "philosophy_ethics_val_2049.npy")
    phil_wids = np.load(args.data_dir / "philosophy_ethics_val_work_ids.npy")
    fw_arr = np.load(args.data_dir / "fineweb_edu_val_2049.npy")

    arm_names = [
        "A_dual_carried_s0",
        "C2_dual_reset_s0",
        "C1_dual_stateless_s0",
        "A_dual_carried_s1",
        "C2_dual_reset_s1",
    ]
    backbone = Lfm3Backbone.from_pretrained(args.model_dir, device=device, dtype=torch.bfloat16)
    models = {a: load_arm_model(backbone, args.run_dir / a / "ckpt_latest.pt", device) for a in arm_names}
    print(f"[init] Loaded backbone + {len(models)} checkpoints in {time.perf_counter()-t0:.1f}s", flush=True)

    corpora = [
        ("phil", phil_arr, phil_wids),
        ("fineweb", fw_arr, None),
        ("arxiv_ood", arxiv_arr, None),
    ]
    raw_by_corpus: dict[str, dict[str, dict[str, Any]]] = {}
    for cname, carr, wids in corpora:
        tc = time.perf_counter()
        print(f"[corpus] Scoring {cname} ({carr.shape[0]} docs) across all 5 arms...", flush=True)
        raw_by_corpus[cname] = eval_all_arms_on_corpus(models, carr, cname, device=device, work_ids=wids)
        print(f"[corpus] {cname} done in {time.perf_counter()-tc:.1f}s", flush=True)

    # Exact paired work-clustered 1,000x bootstrap CIs
    paired: dict[str, dict[str, Any]] = {}
    pairs = [
        ("s0_A_vs_C2", "A_dual_carried_s0", "C2_dual_reset_s0"),
        ("s1_A_vs_C2", "A_dual_carried_s1", "C2_dual_reset_s1"),
        ("s0_A_vs_C1", "A_dual_carried_s0", "C1_dual_stateless_s0"),
        ("s1_A_vs_C1", "A_dual_carried_s1", "C1_dual_stateless_s0"),
    ]
    for cname, _, wids in corpora:
        paired[cname] = {}
        rc = raw_by_corpus[cname]
        for label, arm_a, arm_b in pairs:
            d_s24 = rc[arm_b]["_doc_s24_native"] - rc[arm_a]["_doc_s24_native"]
            d_s1 = rc[arm_b]["_doc_s1_self"] - rc[arm_a]["_doc_s1_self"]
            paired[cname][label] = {
                "delta_s24": cluster_bootstrap_ci(d_s24, wids),
                "delta_s1": cluster_bootstrap_ci(d_s1, wids),
            }
        d_s0 = rc["C2_dual_reset_s0"]["_doc_s24_native"] - rc["A_dual_carried_s0"]["_doc_s24_native"]
        d_s1 = rc["C2_dual_reset_s1"]["_doc_s24_native"] - rc["A_dual_carried_s1"]["_doc_s24_native"]
        paired[cname]["pooled_s01_A_vs_C2"] = {
            "delta_s24": cluster_bootstrap_ci(0.5 * (d_s0 + d_s1), wids),
        }
        d_c1_0 = rc["C1_dual_stateless_s0"]["_doc_s24_native"] - rc["A_dual_carried_s0"]["_doc_s24_native"]
        d_c1_1 = rc["C1_dual_stateless_s0"]["_doc_s24_native"] - rc["A_dual_carried_s1"]["_doc_s24_native"]
        paired[cname]["pooled_s01_A_vs_C1"] = {
            "delta_s24": cluster_bootstrap_ci(0.5 * (d_c1_0 + d_c1_1), wids),
        }

    clean_arms: dict[str, dict[str, Any]] = {a: {} for a in arm_names}
    for cname, rc in raw_by_corpus.items():
        for a, vals in rc.items():
            clean_arms[a][cname] = {k: v for k, v in vals.items() if not k.startswith("_")}

    out = {
        "arxiv_ood_meta": arxiv_meta,
        "arms": clean_arms,
        "paired_bootstrap": paired,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path = args.run_dir / "phase1_closure_eval.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved closure eval -> {out_path} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
