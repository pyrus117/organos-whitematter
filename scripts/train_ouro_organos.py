#!/usr/bin/env python3
"""Train & evaluate Ouro-Organos (Frozen ByteDance/Ouro-1.4B + Scaled Multi-Nucleus Limbic).

Implements Opus's Ouro-Organos Pilot 1 & Pre-Flight P1 specification
(notes/ouro_organos_design_audit_opus_2026-11-26.md):
  - Arm L  (--arm carried):       16 x 64 Mode A Limbic carried across 4 x 512 segments (2,048 stream)
  - Arm C1 (--arm stateless):     Matched-param stateless adapter (u_t = inp_t, no recurrence/lateral)
  - Arm C2 (--arm segment_reset): Identical to L, resetting all Limbic state every 512 tokens
  - Zero-shock init verification (gate=0 bit-exact C0 parity) + 3-iter quantile theta & port calibration
  - Colab A100 ready: batched `--micro-docs`, optional `--no-grad-checkpoint`, TF32, batched eval,
    atomic disconnect-proof `ckpt_resume.pt` auto-resume, `--max-steps` probe, and per-doc `.npy`
    exports for exact paired bootstrap comparisons across arms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from organos.config import ModelConfig, TrainConfig
from organos.limbic import HybridAssociativeLimbic, build_limbic
from organos.optim import build_optimizers
from organos.ouro import OuroBackbone, OuroOrganosLM


def prepare_ouro_train_pack(
    src_bin: Path,
    organos_tok_path: Path,
    ouro_tok_path: Path,
    out_npy: Path,
    *,
    stream_len: int = 2048,
    max_streams: int = 16000,
    seed: int = 0,
) -> Path:
    """Decode EOT-delimited Organos train bin, re-tokenize with Ouro, pack non-overlapping 2049-tok doc streams."""
    if out_npy.exists():
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape[1] == stream_len + 1 and arr.shape[0] >= max_streams:
            print(f"[DATA] Reusing cached {out_npy} ({arr.shape[0]} streams x {arr.shape[1]})", flush=True)
            return out_npy

    t0 = time.perf_counter()
    otok = Tokenizer.from_file(str(organos_tok_path))
    utok = Tokenizer.from_file(str(ouro_tok_path))
    eot_id = otok.token_to_id("<|eot|>")
    raw = np.memmap(src_bin, dtype=np.uint16, mode="r")
    splits = np.where(raw == eot_id)[0]

    spans: list[tuple[int, int]] = []
    prev = 0
    for s in splits:
        si = int(s)
        if si - prev >= 1800:
            spans.append((prev, si))
        prev = si + 1
    if len(raw) - prev >= 1800:
        spans.append((prev, len(raw)))

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(spans))

    chunk_size = stream_len + 1
    streams: list[np.ndarray] = []
    batch_texts: list[str] = []
    docs_seen = 0

    def flush_batch() -> None:
        nonlocal streams
        if not batch_texts:
            return
        encs = utok.encode_batch(batch_texts)
        for enc in encs:
            ids = enc.ids
            if len(ids) < chunk_size:
                continue
            n_chunks = len(ids) // chunk_size
            for c in range(n_chunks):
                streams.append(np.asarray(ids[c * chunk_size : (c + 1) * chunk_size], dtype=np.uint16))
                if len(streams) >= max_streams:
                    break
            if len(streams) >= max_streams:
                break
        batch_texts.clear()

    for idx in order:
        a, b = spans[int(idx)]
        batch_texts.append(otok.decode(raw[a:b].tolist()))
        docs_seen += 1
        if len(batch_texts) >= 256:
            flush_batch()
            if len(streams) >= max_streams:
                break
    if len(streams) < max_streams:
        flush_batch()

    if not streams:
        raise RuntimeError(f"No documents >= {chunk_size} Ouro tokens found in {src_bin}")

    packed = np.stack(streams, axis=0)
    packed = packed[rng.permutation(len(packed))]
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, packed)
    print(
        f"[DATA] Built {out_npy}: {packed.shape[0]} streams ({packed.shape[0]*stream_len/1e6:.2f}M tok) "
        f"from {docs_seen} long docs in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out_npy


def bootstrap_ci(deltas: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(deltas)
    mean = float(deltas.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = deltas[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return 1.0 - prog


def compute_proto_abs_cos(w_in_weight: torch.Tensor) -> float:
    with torch.no_grad():
        w = F.normalize(w_in_weight.detach().float(), dim=-1)
        gram = w @ w.T
        n = gram.shape[0]
        mask = ~torch.eye(n, device=gram.device, dtype=torch.bool)
        return float(gram[mask].abs().mean().item())


def atomic_torch_save(obj: Any, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, dst)


@torch.no_grad()
def evaluate_pack(
    model: OuroOrganosLM,
    val_pack: np.ndarray,
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    device: torch.device,
    eval_batch_docs: int = 1,
    zero_theme: bool = False,
    disable_fast_lat: bool = False,
    disable_w_lat: bool = False,
    force_reset_every: int | None = None,
    wrong_doc_swap: bool = False,
    self_donor_swap: bool = False,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    limbic = model.limbic
    assert isinstance(limbic, HybridAssociativeLimbic)
    orig_reset = limbic.reset_every
    if force_reset_every is not None:
        limbic.reset_every = force_reset_every

    n_docs = val_pack.shape[0]
    stream_len = seg_len * n_seg
    doc_seg_ce = np.zeros((n_docs, n_seg), dtype=np.float64)

    fire_weighted = 0.0
    lat_weighted = 0.0
    slow_weighted = 0.0
    inj_weighted = 0.0
    node_counts_tot = torch.zeros(limbic.n_nodes, device=device, dtype=torch.float64)
    docs_counted = 0
    bsz_eval = max(1, int(eval_batch_docs))
    use_donor = wrong_doc_swap or self_donor_swap
    donor_shift = 0 if self_donor_swap else max(1, n_docs // 2)  # Opus F9: N//2 avoids adjacent doc similarity

    try:
        seg0_states: list[dict[str, torch.Tensor]] = []
        if use_donor:
            for di in range(n_docs):
                seq = torch.from_numpy(val_pack[di, : stream_len + 1].astype(np.int64)).to(device)
                inp0 = seq[:seg_len].unsqueeze(0)
                h0 = model.extract_tap_stream(inp0, seg_len)
                _, aux0 = limbic(h0, inp0, compute_aux=False, return_state=True)
                seg0_states.append({k: v.cpu() for k, v in aux0["state"].items()})

        if use_donor:
            for di in range(n_docs):
                seq = torch.from_numpy(val_pack[di, : stream_len + 1].astype(np.int64)).to(device)
                inp = seq[:-1].unsqueeze(0)
                tgt = seq[1:].unsqueeze(0)
                donor = seg0_states[(di + donor_shift) % n_docs]
                _, _, aux_s0 = model.forward_segments(
                    inp[:, :seg_len], tgt[:, :seg_len], seg_len=seg_len, compute_aux=True, return_logits=False
                )
                _, _, aux_s13 = model.forward_segments(
                    inp[:, seg_len:],
                    tgt[:, seg_len:],
                    seg_len=seg_len,
                    compute_aux=True,
                    return_logits=False,
                    limbic_state=donor,
                )
                doc_seg_ce[di, 0] = aux_s0["seg_losses"][0]
                doc_seg_ce[di, 1:] = aux_s13["seg_losses"]
                if "fire_rate" in aux_s13:
                    fire_weighted += aux_s13["fire_rate"]
                    lat_weighted += aux_s13["lateral_share"]
                    slow_weighted += aux_s13.get("slow_fire_share", 0.0)
                    inj_weighted += aux_s13.get("inj_rms_ratio_mean", 0.0)
                    node_counts_tot += aux_s13["node_counts"].double()
                    docs_counted += 1
        else:
            for i0 in range(0, n_docs, bsz_eval):
                i1 = min(n_docs, i0 + bsz_eval)
                batch_np = np.asarray(val_pack[i0:i1, : stream_len + 1], dtype=np.int64)
                seq = torch.from_numpy(batch_np).to(device)
                inp = seq[:, :-1]
                tgt = seq[:, 1:]
                _, _, aux = model.forward_segments(
                    inp,
                    tgt,
                    seg_len=seg_len,
                    compute_aux=True,
                    return_logits=False,
                    zero_theme=zero_theme,
                    disable_fast_lat=disable_fast_lat,
                    disable_w_lat=disable_w_lat,
                )
                doc_seg_ce[i0:i1] = aux["doc_seg_losses"].numpy()
                nb = i1 - i0
                if not zero_theme and "fire_rate" in aux:
                    fire_weighted += aux["fire_rate"] * nb
                    lat_weighted += aux["lateral_share"] * nb
                    slow_weighted += aux.get("slow_fire_share", 0.0) * nb
                    inj_weighted += aux.get("inj_rms_ratio_mean", 0.0) * nb
                    node_counts_tot += aux["node_counts"].double()
                    docs_counted += nb
    finally:
        limbic.reset_every = orig_reset
        model.train(was_training)

    th = limbic.theta.detach().float()
    beta = limbic.current_beta().detach().float()
    res: dict[str, Any] = {
        "n_docs": n_docs,
        "ce_all": float(doc_seg_ce.mean()),
        "ce_seg1": float(doc_seg_ce[:, 0].mean()),
        "ce_seg2_4": float(doc_seg_ce[:, 1:].mean()),
        "ce_per_seg": [float(doc_seg_ce[:, s].mean()) for s in range(n_seg)],
        "doc_seg_ce": doc_seg_ce,
        "doc_seg2_4": doc_seg_ce[:, 1:].mean(axis=1),
        "doc_seg1": doc_seg_ce[:, 0],
    }
    if docs_counted > 0:
        res.update(
            {
                "live_node_share": float((node_counts_tot > 0).float().mean().item()),
                "fire_rate": fire_weighted / docs_counted,
                "lateral_share": lat_weighted / docs_counted,
                "slow_fire_share": slow_weighted / docs_counted,
                "inj_rms_ratio_mean": inj_weighted / docs_counted,
                "theta_min": float(th.min().item()),
                "theta_mean": float(th.mean().item()),
                "theta_max": float(th.max().item()),
                "theta_clamp_share": float(((th <= 0.051) | (th >= 49.9)).float().mean().item()),
                "beta_min": float(beta.min().item()),
                "beta_max": float(beta.max().item()),
                "proto_abs_cos": compute_proto_abs_cos(limbic.w_in.weight),
                "pass_gates": [float(g.item()) for g in model.pass_gates().detach()],
            }
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("carried", "stateless", "segment_reset"), default="carried")
    ap.add_argument("--corpus", choices=("philosophy_ethics", "fineweb_edu"), default="philosophy_ethics")
    ap.add_argument("--model-dir", default="/mnt/organos/models/Ouro-1.4B")
    ap.add_argument("--data-dir", default="/mnt/organos/data")
    ap.add_argument("--p0-json", default="/mnt/organos/runs/ouro_p0/p0_results.json")
    ap.add_argument("--train-npy", default=None, help="Optional explicit path to cached train *_2049.npy pack")
    ap.add_argument("--val-npy", default=None, help="Optional explicit path to held-out val *_2049.npy pack")
    ap.add_argument("--ood-npy", default=None, help="Optional explicit path to OOD val *_2049.npy pack")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=25_001_984)
    ap.add_argument("--micro-docs", type=int, default=1, help="Documents per micro-batch (each doc = 4 x 512 = 2,048 tok)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per optimizer step (micro_docs * grad_accum = 8 -> 16,384 tok/step)")
    ap.add_argument("--eval-batch-docs", type=int, default=1, help="Documents batched per eval forward pass")
    ap.add_argument("--no-grad-checkpoint", action="store_true", help="Disable per-layer activation checkpointing (faster on A100 40/80GB)")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--ckpt-every", type=int, default=100, help="Atomic disconnect-proof resume checkpoint interval (0 disables)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, stop early after N steps and write speed.json (speed probe)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--channel-norm", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--jspace-init", default=None, help="Optional path to J_tap0 .npy matrix for top-K SVD theme_proj init")
    ap.add_argument("--max-val-docs", type=int, default=None)
    ap.add_argument("--skip-final-ablations", action="store_true")
    args = ap.parse_args()

    # Keep exact fp32 matmuls (Opus F6: prevents TF32 threshold-crossing noise in PyTorch fallback ablations vs Triton)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    p0 = json.loads(Path(args.p0_json).read_text())

    p0_key = "philosophy_ethics_val" if args.corpus == "philosophy_ethics" else "fineweb_edu_val"
    ood_key = "fineweb_edu_val" if args.corpus == "philosophy_ethics" else "philosophy_ethics_val"
    src_bin_name = "philosophy_ethics.bin" if args.corpus == "philosophy_ethics" else "train_4b.bin"

    p0_corpus = p0["corpora"][p0_key]
    pass_res_rms = p0_corpus["rms_passes"][:3]  # [rms(h_0), rms(h_1), rms(h_2)] for Passes 1, 2, 3
    use_channel_norm = (
        bool(p0_corpus["h0_channel_norm_recommended"])
        if args.channel_norm == "auto"
        else (args.channel_norm == "on")
    )

    seg_len = 512
    n_seg = 4
    stream_len = seg_len * n_seg
    docs_per_step = args.micro_docs * args.grad_accum
    tokens_per_step = stream_len * docs_per_step
    total_steps = max(1, args.tokens // tokens_per_step)
    run_steps = min(total_steps, args.max_steps) if args.max_steps > 0 else total_steps
    needed_streams = max(total_steps * docs_per_step + 64, 16000)

    if args.train_npy is not None:
        train_npy = Path(args.train_npy)
        assert train_npy.exists(), f"Missing --train-npy {train_npy}"
    else:
        train_npy = prepare_ouro_train_pack(
            data_dir / src_bin_name,
            data_dir / "tokenizer.json",
            Path(args.model_dir) / "tokenizer.json",
            data_dir / f"ouro_{args.corpus}_train_2049.npy",
            stream_len=stream_len,
            max_streams=needed_streams,
            seed=0,
        )
    train_pack = np.load(train_npy, mmap_mode="r")
    val_path = Path(args.val_npy) if args.val_npy is not None else Path(args.p0_json).parent / f"{p0_key}_2049.npy"
    ood_path = Path(args.ood_npy) if args.ood_npy is not None else Path(args.p0_json).parent / f"{ood_key}_2049.npy"
    val_pack = np.load(val_path)
    ood_pack = np.load(ood_path)
    if args.max_val_docs is not None:
        val_pack = val_pack[: args.max_val_docs]
        ood_pack = ood_pack[: args.max_val_docs]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(
        f"[OURO-ORGANOS] arm={args.arm} corpus={args.corpus} tokens={args.tokens/1e6:.2f}M "
        f"({total_steps} steps, micro_docs={args.micro_docs} x accum={args.grad_accum} = {tokens_per_step} tok/step, "
        f"grad_ckpt={not args.no_grad_checkpoint}) | pass_res_rms={[round(v, 4) for v in pass_res_rms]} "
        f"| channel_norm={use_channel_norm}",
        flush=True,
    )

    backbone = OuroBackbone.from_pretrained(args.model_dir, device=dev, dtype=torch.bfloat16)
    mcfg = ModelConfig(
        arch="hybrid",
        vocab=backbone.vocab_size,
        ctx=stream_len,
        d_model=backbone.hidden_size,
        n_layer=backbone.num_hidden_layers,
        n_head=backbone.num_attention_heads,
        theme_dim=256,
        limbic_nodes=1024,
        limbic_nuclei=16,
        limbic_mode="mode_a",
        limbic_decay_param="log",
        limbic_decay_min=0.71,
        limbic_decay_max=0.999,
        limbic_threshold=1.5,
        limbic_target_rate=0.04,
        limbic_lateral_scale=0.5,
        limbic_reset_scale=0.5,
        limbic_homeo_lr=0.20,
        limbic_hebb_lr=0.05,
        limbic_fast_decay=0.998,
        limbic_fast_scale=0.25,
        limbic_fast_every=8,
        limbic_center=0.99,
        limbic_stateless=(args.arm == "stateless"),
        limbic_reset_every=(seg_len if args.arm == "segment_reset" else 0),
        limbic_channel_norm=use_channel_norm,
    )
    limbic = build_limbic(mcfg).to(dev)
    assert isinstance(limbic, HybridAssociativeLimbic)
    model = OuroOrganosLM(
        backbone,
        limbic,
        tap_pass=0,
        pass_res_rms=pass_res_rms,
        grad_checkpoint=(not args.no_grad_checkpoint),
        gate_cap=0.5,
    ).to(dev)
    model.backbone.to(dtype=torch.bfloat16)
    model.limbic.to(dtype=torch.float32)
    model.theme_proj.to(dtype=torch.float32)
    model.pass_gate_raw.data = model.pass_gate_raw.data.float()
    jspace_init_stats: dict[str, float] = {}
    if args.jspace_init is not None:
        j_path = Path(args.jspace_init)
        assert j_path.exists(), f"Missing --jspace-init file: {j_path}"
        jspace_init_stats = model.init_theme_proj_from_jspace(np.load(j_path))
        print(f"[JSPACE-INIT] {j_path} -> {jspace_init_stats}", flush=True)
    print(f"[OURO-ORGANOS] trainable_params={model.trainable_params():,}", flush=True)

    tcfg = TrainConfig(
        optimizer="muon",
        lr=args.lr,
        min_lr_ratio=0.0,
        lr_schedule="wsd",
        decay_ratio=1.0,
        adam_mult=1.0,
        limbic_lr_mult=1.0,
        weight_decay=0.0,
        grad_clip=1.0,
        warmup_steps=args.warmup_steps,
    )
    opts = build_optimizers(model, tcfg)
    trainable = [p for p in model.parameters() if p.requires_grad]

    calib_offset = len(train_pack) - 16
    resume_path = out_dir / "ckpt_resume.pt"
    start_step = 0
    stream_cursor = 0
    nonfinite_skips = 0
    prior_wall_s = 0.0
    val_history: list[dict[str, Any]] = []
    cal_stats: dict[str, Any] = {}

    # Snapshot initial weights on CPU for relative displacement diagnostics ||W - W0|| / ||W0|| (Opus R3.1)
    tracked_keys = ("limbic.w_in.weight", "limbic.w_out.weight", "theme_proj.weight", "limbic.w_lat")
    w0_snap: dict[str, torch.Tensor] = {
        k: dict(model.named_parameters())[k].detach().float().cpu().clone() for k in tracked_keys
    }

    if resume_path.exists() and args.max_steps == 0:
        print(f"[RESUME] Loading disconnect-proof checkpoint from {resume_path}...", flush=True)
        ck = torch.load(resume_path, map_location=dev, weights_only=False)
        cur_sd = model.state_dict()
        for k, v in ck["trainable_state_dict"].items():
            cur_sd[k].copy_(v.to(device=cur_sd[k].device, dtype=cur_sd[k].dtype))
        for opt, opt_sd in zip(opts, ck["optimizer_states"]):
            opt.load_state_dict(opt_sd)
        start_step = int(ck["next_step"])
        stream_cursor = int(ck["stream_cursor"])
        nonfinite_skips = int(ck.get("nonfinite_grad_skips", 0))
        prior_wall_s = float(ck.get("wall_s", 0.0))
        val_history = list(ck.get("val_history", []))
        cal_stats = dict(ck.get("calibration", {}))
        print(
            f"[RESUME] Resuming at step {start_step}/{total_steps} (cursor={stream_cursor}, prior_wall={prior_wall_s/60:.1f}m)",
            flush=True,
        )
    else:
        # 1) Verify gate=0 bit-exact C0 parity strictly in eval mode (Opus F7: zero val->train leak!)
        model.eval()
        sample_doc = torch.from_numpy(val_pack[0, : stream_len + 1].astype(np.int64)).to(dev)
        with torch.no_grad():
            l_graft, _, _ = model.forward_segments(sample_doc[:-1].unsqueeze(0), seg_len=seg_len, compute_aux=False)
            h_stock, _ = backbone.forward_passes(sample_doc[:-1].reshape(n_seg, seg_len))
            l_stock = backbone.lm_head(h_stock[-1]).reshape(1, stream_len, backbone.vocab_size)
        assert l_graft is not None and torch.equal(l_graft, l_stock), "FAIL: gate=0 did not reproduce frozen Ouro bit-for-bit!"
        print("[CHECK] gate=0 bit-exact parity with frozen C0: PASS", flush=True)

        # 2) Calibrate in_mean, theta quantiles (3 iters on 16 held-out train docs), and port_scale buffer (Opus F4)
        calib_docs = [
            torch.from_numpy(np.asarray(train_pack[calib_offset + i, :stream_len], dtype=np.int64)).to(dev).unsqueeze(0)
            for i in range(16)
        ]
        cal_stats = model.calibrate_port_and_theta(calib_docs, seg_len=seg_len, n_iters=3)
        print(f"[CALIB] {cal_stats}", flush=True)

    # Baseline C0 eval on val_pack (for exact paired doc-level deltas)
    c0_val = evaluate_pack(
        model,
        val_pack,
        seg_len=seg_len,
        n_seg=n_seg,
        device=dev,
        eval_batch_docs=args.eval_batch_docs,
        zero_theme=True,
    )
    print(
        f"[EVAL C0] seg1={c0_val['ce_seg1']:.5f} seg2-4={c0_val['ce_seg2_4']:.5f} "
        f"per_seg={[round(v, 5) for v in c0_val['ce_per_seg']]}",
        flush=True,
    )

    torch.cuda.reset_peak_memory_stats(dev)
    log_mode = "a" if start_step > 0 else "w"
    log_fh = (out_dir / "train.jsonl").open(log_mode)
    max_train_idx = calib_offset
    t_start = time.perf_counter()

    model.train()
    for step in range(start_step, run_steps):
        mult = lr_multiplier(step, total_steps, args.warmup_steps)
        for opt in opts:
            for grp in opt.param_groups:
                grp["lr"] = args.lr * grp["lr_mult"] * mult
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_aux: dict[str, Any] = {}
        is_log_step = ((step + 1) % args.log_every == 0) or (step == start_step) or ((step + 1) == run_steps)

        for mb in range(args.grad_accum):
            idxs = [(stream_cursor + j) % max_train_idx for j in range(args.micro_docs)]
            stream_cursor += args.micro_docs
            batch_np = np.stack([train_pack[si, : stream_len + 1] for si in idxs], axis=0).astype(np.int64)
            seq = torch.from_numpy(batch_np).to(dev)
            inp = seq[:, :-1]
            tgt = seq[:, 1:]

            want_aux = (mb == args.grad_accum - 1) and is_log_step
            _, loss, aux = model.forward_segments(inp, tgt, seg_len=seg_len, compute_aux=want_aux, return_logits=False)
            assert loss is not None
            (loss / float(args.grad_accum)).backward()
            step_loss += float(loss.item()) / float(args.grad_accum)
            if want_aux:
                step_aux = aux

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, tcfg.grad_clip).item())
        if not math.isfinite(grad_norm) or not math.isfinite(step_loss):
            nonfinite_skips += 1
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            limbic._pending_fire_sum = None
            limbic._pending_tokens = 0
            limbic._pend_in_sum = None
            limbic._pend_in_sq_sum = None
            limbic._pend_in_count = 0
            continue

        for opt in opts:
            opt.step()
        limbic.post_step_update()

        tokens_seen = (step + 1) * tokens_per_step
        session_tokens = (step + 1 - start_step) * tokens_per_step
        if is_log_step:
            dt = time.perf_counter() - t_start
            tps = session_tokens / max(dt, 1e-6)
            vram = torch.cuda.max_memory_allocated(dev) / (1024**2)
            rec = {
                "step": step + 1,
                "tokens": tokens_seen,
                "lr": args.lr * mult,
                "loss": step_loss,
                "grad_norm": grad_norm,
                "tok_s": tps,
                "vram_mib": vram,
                "fire_rate": step_aux.get("fire_rate", 0.0),
                "live": step_aux.get("live_node_share", 0.0),
                "lat_share": step_aux.get("lateral_share", 0.0),
                "slow_share": step_aux.get("slow_fire_share", 0.0),
                "theta_clamp": step_aux.get("theta_clamp_share", 0.0),
                "inj_ratio": step_aux.get("inj_rms_ratio_mean", 0.0),
                "gates": step_aux.get("pass_gates", []),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()
            print(
                f"step={step+1:4d}/{total_steps} tok={tokens_seen/1e6:5.2f}M loss={step_loss:.4f} "
                f"lr={args.lr*mult:.2e} fire={rec['fire_rate']:.4f} live={rec['live']:.2f} "
                f"lat={rec['lat_share']:.3f} slow={rec['slow_share']:.3f} inj={rec['inj_ratio']:.3f} "
                f"gates={[round(g, 3) for g in rec['gates']]} {tps:.0f} tok/s {vram:.0f}MiB",
                flush=True,
            )

        if args.max_steps == 0 and (((step + 1) % args.eval_every == 0) or ((step + 1) == total_steps)):
            ev = evaluate_pack(
                model,
                val_pack,
                seg_len=seg_len,
                n_seg=n_seg,
                device=dev,
                eval_batch_docs=args.eval_batch_docs,
            )
            d24_mean, d24_lo, d24_hi = bootstrap_ci(c0_val["doc_seg2_4"] - ev["doc_seg2_4"])
            d1_mean, d1_lo, d1_hi = bootstrap_ci(c0_val["doc_seg1"] - ev["doc_seg1"])
            rel_disp = {}
            cur_params = dict(model.named_parameters())
            for tk in tracked_keys:
                w_cur = cur_params[tk].detach().float().cpu()
                rel_disp[tk] = float(((w_cur - w0_snap[tk]).norm() / w0_snap[tk].norm().clamp_min(1e-8)).item())
            entry = {k: v for k, v in ev.items() if not isinstance(v, np.ndarray)}
            entry.update(
                {
                    "step": step + 1,
                    "tokens": tokens_seen,
                    "gain_vs_c0_seg2_4": d24_mean,
                    "gain_vs_c0_seg2_4_ci95": [d24_lo, d24_hi],
                    "gain_vs_c0_seg1": d1_mean,
                    "gain_vs_c0_seg1_ci95": [d1_lo, d1_hi],
                    "rel_weight_disp": rel_disp,
                }
            )
            val_history.append(entry)
            print(
                f"[VAL step={step+1}] seg1={ev['ce_seg1']:.5f} (ΔC0={d1_mean:+.5f}) | "
                f"seg2-4={ev['ce_seg2_4']:.5f} (ΔC0={d24_mean:+.5f} CI=[{d24_lo:+.5f},{d24_hi:+.5f}]) | "
                f"live={ev['live_node_share']:.3f} fire={ev['fire_rate']:.4f} clamp={ev['theta_clamp_share']:.3f} "
                f"pcos={ev['proto_abs_cos']:.4f} lat={ev['lateral_share']:.4f} slow={ev['slow_fire_share']:.4f} "
                f"inj={ev['inj_rms_ratio_mean']:.4f} | disp(in/out/proj/lat)="
                f"{rel_disp['limbic.w_in.weight']:.2f}/{rel_disp['limbic.w_out.weight']:.2f}/"
                f"{rel_disp['theme_proj.weight']:.2f}/{rel_disp['limbic.w_lat']:.2f}",
                flush=True,
            )

        if args.max_steps == 0 and args.ckpt_every > 0 and (((step + 1) % args.ckpt_every == 0) or ((step + 1) == total_steps)):
            trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
            atomic_torch_save(
                {
                    "next_step": step + 1,
                    "stream_cursor": stream_cursor,
                    "nonfinite_grad_skips": nonfinite_skips,
                    "wall_s": prior_wall_s + (time.perf_counter() - t_start),
                    "val_history": val_history,
                    "calibration": cal_stats,
                    "mcfg": mcfg.__dict__,
                    "args": vars(args),
                    "trainable_state_dict": trainable_sd,
                    "optimizer_states": [opt.state_dict() for opt in opts],
                },
                resume_path,
            )

    log_fh.close()
    if torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    session_wall_s = time.perf_counter() - t_start
    total_wall_s = prior_wall_s + session_wall_s
    session_tokens = max(1, (run_steps - start_step) * tokens_per_step)
    tps = session_tokens / max(session_wall_s, 1e-6)
    peak_vram = torch.cuda.max_memory_allocated(dev) / (1024**2) if torch.cuda.is_available() else 0.0

    if args.max_steps > 0:
        speed_info = {
            "steps": run_steps,
            "tokens_seen": run_steps * tokens_per_step,
            "tokens_per_sec": tps,
            "peak_vram_mib": peak_vram,
            "micro_docs": args.micro_docs,
            "grad_accum": args.grad_accum,
            "grad_checkpoint": not args.no_grad_checkpoint,
        }
        (out_dir / "speed.json").write_text(json.dumps(speed_info, indent=2))
        print(f"[SPEED PROBE] {tps:,.0f} tok/s | peak VRAM={peak_vram:.0f} MiB", flush=True)
        return

    # Final eval & per-document CE export for paired cross-arm bootstrap in Cell 5
    ev_final = evaluate_pack(
        model,
        val_pack,
        seg_len=seg_len,
        n_seg=n_seg,
        device=dev,
        eval_batch_docs=args.eval_batch_docs,
    )
    np.save(out_dir / "val_doc_seg_ce.npy", ev_final["doc_seg_ce"])
    np.save(out_dir / "c0_doc_seg_ce.npy", c0_val["doc_seg_ce"])

    # Final diagnostic ablations (Opus F1 / F9 / F10 / Bars #5, #6, #7)
    abls: dict[str, Any] = {}
    if args.arm == "carried" and not args.skip_final_ablations:
        print("\n[FINAL ABLATIONS] Running Opus Bars #2c, #5 (Seg-2 swap-L & swap-self), #6, #7 + F10 sanity...", flush=True)
        # F10a: Exact Limbic state-handover invariance on identical h_tap_stream (zero bf16 batch/GEMM confound)
        with torch.no_grad():
            model.eval()
            s0_tok = torch.from_numpy(val_pack[0:1, :stream_len].astype(np.int64)).to(dev)
            h_f10 = model.extract_tap_stream(s0_tok, seg_len)
            _, hr_f10 = limbic._prepare_router_input(h_f10, vm=None, update_stats=False)
            inp_f10 = limbic.w_in(hr_f10.to(limbic.w_in.weight.dtype)).float()
            beta_f10 = limbic.current_beta()
            inp_g_f10 = (inp_f10 * torch.sqrt((1.0 - beta_f10 * beta_f10).clamp_min(1e-5))).view(
                1, stream_len, limbic.n_nuclei, limbic.nodes_per_nucleus
            ).transpose(1, 2)
            w_lat_f10 = (limbic.w_lat.float() * limbic.diag_mask) * (
                limbic.lateral_scale / math.sqrt(limbic.nodes_per_nucleus)
            )
            b_g_f10 = beta_f10.view(limbic.n_nuclei, limbic.nodes_per_nucleus)
            th_g_f10 = limbic.theta.float().view(limbic.n_nuclei, limbic.nodes_per_nucleus)
            act_full, _, _, _ = limbic._run_pytorch_recurrence(
                inp_g_f10, w_lat_f10, b_g_f10, th_g_f10, reset_every=0, state=None,
                return_state=False, disable_fast_lat=False, disable_w_lat=False,
            )
            act_p0, _, st_p0, _ = limbic._run_pytorch_recurrence(
                inp_g_f10[:, :, :seg_len], w_lat_f10, b_g_f10, th_g_f10, reset_every=0, state=None,
                return_state=True, disable_fast_lat=False, disable_w_lat=False,
            )
            act_p13, _, _, _ = limbic._run_pytorch_recurrence(
                inp_g_f10[:, :, seg_len:], w_lat_f10, b_g_f10, th_g_f10, reset_every=0, state=st_p0,
                return_state=False, disable_fast_lat=False, disable_w_lat=False,
            )
            state_handover_max_diff = float((act_full - torch.cat([act_p0, act_p13], dim=2)).abs().max().item())
        print(f"  [F10a exact state handover] max|act_full - act_split| = {state_handover_max_diff:.2e}", flush=True)
        assert state_handover_max_diff < 1e-5, f"State handover bug: max_diff={state_handover_max_diff:.2e}"

        # F10b: Full-pack matched self-donor baseline (batch=1 split 1+3 PyTorch) so Bar 5 swap-self has ZERO bf16/kernel confound
        ev_self = evaluate_pack(
            model,
            val_pack,
            seg_len=seg_len,
            n_seg=n_seg,
            device=dev,
            eval_batch_docs=1,
            self_donor_swap=True,
        )
        self_donor_diff = ev_self["doc_seg_ce"] - ev_final["doc_seg_ce"]
        self_donor_mean_bias = float(self_donor_diff.mean())
        self_donor_max_diff = float(np.abs(self_donor_diff).max())
        print(
            f"  [F10b self-donor vs batched-Triton] mean_bias={self_donor_mean_bias:+.2e} "
            f"max|CE_self - CE_L|={self_donor_max_diff:.2e} over {len(val_pack)} docs",
            flush=True,
        )
        assert abs(self_donor_mean_bias) < 5e-3, f"Self-donor systematic bias: mean={self_donor_mean_bias:+.2e}"

        ev_reset = evaluate_pack(
            model,
            val_pack,
            seg_len=seg_len,
            n_seg=n_seg,
            device=dev,
            eval_batch_docs=args.eval_batch_docs,
            force_reset_every=seg_len,
        )
        ev_swap = evaluate_pack(
            model,
            val_pack,
            seg_len=seg_len,
            n_seg=n_seg,
            device=dev,
            eval_batch_docs=1,
            wrong_doc_swap=True,
        )
        ev_nofast = evaluate_pack(
            model,
            val_pack,
            seg_len=seg_len,
            n_seg=n_seg,
            device=dev,
            eval_batch_docs=args.eval_batch_docs,
            disable_fast_lat=True,
        )
        ev_nowlat = evaluate_pack(
            model,
            val_pack,
            seg_len=seg_len,
            n_seg=n_seg,
            device=dev,
            eval_batch_docs=args.eval_batch_docs,
            disable_w_lat=True,
        )

        # Save per-doc arrays for Cell 5 exact paired analysis (Opus F1)
        np.save(out_dir / "val_reset_doc_seg_ce.npy", ev_reset["doc_seg_ce"])
        np.save(out_dir / "val_swap_doc_seg_ce.npy", ev_swap["doc_seg_ce"])
        np.save(out_dir / "val_self_doc_seg_ce.npy", ev_self["doc_seg_ce"])

        # Bar 2c: within-model carry on segments 2-4
        carry_m, carry_lo, carry_hi = bootstrap_ci(ev_reset["doc_seg2_4"] - ev_final["doc_seg2_4"])
        # Bar 5 (Opus F1 fix): Segment-2 ONLY swap vs self-donor (100% matched batch=1 split-1+3 PyTorch) and vs L
        swap_s2 = ev_swap["doc_seg_ce"][:, 1]
        self_s2 = ev_self["doc_seg_ce"][:, 1]
        l_s2 = ev_final["doc_seg_ce"][:, 1]
        reset_s2 = ev_reset["doc_seg_ce"][:, 1]
        swap_vs_self_s2_m, swap_s_lo, swap_s_hi = bootstrap_ci(swap_s2 - self_s2)
        swap_vs_l_s2_m, swap_l_lo, swap_l_hi = bootstrap_ci(swap_s2 - l_s2)
        swap_vs_reset_s2_m, swap_r_lo, swap_r_hi = bootstrap_ci(swap_s2 - reset_s2)
        nofast_cost = float((ev_nofast["doc_seg2_4"] - ev_final["doc_seg2_4"]).mean())
        nowlat_cost = float((ev_nowlat["doc_seg2_4"] - ev_final["doc_seg2_4"]).mean())

        abls = {
            "state_handover_max_diff": state_handover_max_diff,
            "self_donor_mean_bias": self_donor_mean_bias,
            "self_donor_max_diff": self_donor_max_diff,
            "eval_reset_ce_seg2_4": ev_reset["ce_seg2_4"],
            "eval_carry_gain_reset_minus_carried": carry_m,
            "eval_carry_gain_ci95": [carry_lo, carry_hi],
            "wrong_doc_swap_ce_seg2": float(swap_s2.mean()),
            "wrong_doc_swap_cost_vs_self_seg2": swap_vs_self_s2_m,
            "wrong_doc_swap_cost_vs_self_seg2_ci95": [swap_s_lo, swap_s_hi],
            "wrong_doc_swap_cost_vs_L_seg2": swap_vs_l_s2_m,
            "wrong_doc_swap_cost_vs_L_seg2_ci95": [swap_l_lo, swap_l_hi],
            "wrong_doc_swap_cost_vs_reset_seg2": swap_vs_reset_s2_m,
            "wrong_doc_swap_cost_vs_reset_seg2_ci95": [swap_r_lo, swap_r_hi],
            "disable_fast_lat_cost_seg2_4": nofast_cost,
            "disable_w_lat_cost_seg2_4": nowlat_cost,
        }
        print(
            f"  [Bar 2c] eval_carry(reset-L, seg2-4)={carry_m:+.5f} CI=[{carry_lo:+.5f},{carry_hi:+.5f}] | "
            f"[Bar 5] swap-self(seg2)={swap_vs_self_s2_m:+.5f} CI=[{swap_s_lo:+.5f},{swap_s_hi:+.5f}] "
            f"(swap-L={swap_vs_l_s2_m:+.5f}) | "
            f"warm_effect swap-reset(seg2)={swap_vs_reset_s2_m:+.5f} CI=[{swap_r_lo:+.5f},{swap_r_hi:+.5f}] | "
            f"no_fast_lat={nofast_cost:+.5f} | no_w_lat={nowlat_cost:+.5f}",
            flush=True,
        )

    # OOD no-damage check (Bar #7)
    ood_c0 = evaluate_pack(
        model, ood_pack, seg_len=seg_len, n_seg=n_seg, device=dev, eval_batch_docs=args.eval_batch_docs, zero_theme=True
    )
    ood_ev = evaluate_pack(
        model, ood_pack, seg_len=seg_len, n_seg=n_seg, device=dev, eval_batch_docs=args.eval_batch_docs
    )
    np.save(out_dir / "ood_doc_seg_ce.npy", ood_ev["doc_seg_ce"])
    ood_summary = {
        "corpus": ood_key,
        "c0_seg1": ood_c0["ce_seg1"],
        "model_seg1": ood_ev["ce_seg1"],
        "seg1_delta_vs_c0": ood_ev["ce_seg1"] - ood_c0["ce_seg1"],
        "c0_seg2_4": ood_c0["ce_seg2_4"],
        "model_seg2_4": ood_ev["ce_seg2_4"],
        "seg2_4_gain_vs_c0": ood_c0["ce_seg2_4"] - ood_ev["ce_seg2_4"],
    }
    print(
        f"[OOD {ood_key}] seg1 Δ={ood_summary['seg1_delta_vs_c0']:+.5f} (bar <= +0.005) | "
        f"seg2-4 gain vs C0={ood_summary['seg2_4_gain_vs_c0']:+.5f}",
        flush=True,
    )

    trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    atomic_torch_save(
        {
            "args": vars(args),
            "mcfg": mcfg.__dict__,
            "trainable_state_dict": trainable_sd,
            "calibration": cal_stats,
        },
        out_dir / "ckpt_graft.pt",
    )

    final_val_clean = {k: v for k, v in ev_final.items() if not isinstance(v, np.ndarray)}
    if val_history:
        final_val_clean["gain_vs_c0_seg2_4"] = val_history[-1]["gain_vs_c0_seg2_4"]
        final_val_clean["gain_vs_c0_seg2_4_ci95"] = val_history[-1]["gain_vs_c0_seg2_4_ci95"]
        final_val_clean["gain_vs_c0_seg1"] = val_history[-1]["gain_vs_c0_seg1"]
        final_val_clean["gain_vs_c0_seg1_ci95"] = val_history[-1]["gain_vs_c0_seg1_ci95"]

    summary = {
        "args": vars(args),
        "trainable_params": model.trainable_params(),
        "tokens_seen": total_steps * tokens_per_step,
        "steps_completed": total_steps,
        "wall_s": total_wall_s,
        "tokens_per_sec": (total_steps * tokens_per_step) / max(total_wall_s, 1e-6),
        "peak_vram_mib": peak_vram,
        "nonfinite_grad_skips": nonfinite_skips,
        "jspace_init": jspace_init_stats,
        "calibration": cal_stats,
        "c0_val": {k: v for k, v in c0_val.items() if not isinstance(v, np.ndarray)},
        "final_val": final_val_clean,
        "val_history": val_history,
        "ablations": abls,
        "ood": ood_summary,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"[DONE] Saved results + graft ckpt + per-doc CEs to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
