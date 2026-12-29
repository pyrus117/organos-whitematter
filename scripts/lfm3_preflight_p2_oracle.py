#!/usr/bin/env python3
"""Pre-Flight P2: Oracle Port test for frozen LFM3-Omni-2B / LFM3-1.7B-Base.

Directly mirrors `scripts/ouro_preflight_p2_oracle.py` so results are apples-to-apples with Ouro-1.4B:
  - Builds a clean single-doc uint32 training pack (`>= 2,049` LFM3 tokens per doc, zero cross-doc seams)
    by decoding `ouro_philosophy_ethics_train_2049.npy` with Ouro's tokenizer and re-encoding with LFM3.
  - Trains the exact same 2.88M-param stateless oracle adapter (`2048 -> 1024 -> 256 -> 2048`) fed
    `h_tap_full` (under full 2,048-token context) and injected into 512-window suffix layers via
    residual-relative bounded gates `delta_k = 0.5 * tanh(a_k) * s_k * port_scale * theme_proj(z)`.
  - Reports:
      * R_O_raw  = (CE_C0 - CE_O_full) / G           (Opus raw gate >= 25%)
      * R_O_pure = (CE_O_seg - CE_O_full) / G        (pure beyond-window recovery, stripping domain shift!)
      * wrong_doc_swap cost (donor full h_tap on segments 2..4)
      * Zero-shot OOD FineWeb-Edu recovery (`CE_O_seg - CE_O_full`)
      * Throughput (`tok/s`) and peak VRAM (`MiB`) on RX 9060 XT
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from organos.config import TrainConfig
from organos.lfm3 import Lfm3Backbone, Lfm3OraclePortLM
from organos.optim import build_optimizers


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


def ensure_lfm3_train_pack(
    ouro_train_npy: Path,
    ouro_tok_path: Path,
    lfm3_tok_path: Path,
    out_npy: Path,
    *,
    stream_len: int = 2048,
    min_streams: int = 2500,
    seed: int = 0,
) -> Path:
    """Re-tokenize Ouro single-doc train pack into single-doc uint32 LFM3 streams (no cross-doc seams)."""
    chunk_size = stream_len + 1
    if out_npy.exists():
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape[1] == chunk_size and arr.shape[0] >= min_streams:
            print(f"[DATA] Reusing cached {out_npy} ({arr.shape[0]} streams x {arr.shape[1]})", flush=True)
            return out_npy

    t0 = time.perf_counter()
    utok = Tokenizer.from_file(str(ouro_tok_path))
    ltok = Tokenizer.from_file(str(lfm3_tok_path))
    src = np.load(ouro_train_npy, mmap_mode="r")
    n_src = src.shape[0]

    kept: list[np.ndarray] = []
    batch_size = 512
    for start in range(0, n_src, batch_size):
        end = min(n_src, start + batch_size)
        texts = [utok.decode(src[i].tolist()) for i in range(start, end)]
        encs = ltok.encode_batch(texts)
        for enc in encs:
            if len(enc.ids) >= chunk_size:
                kept.append(np.asarray(enc.ids[:chunk_size], dtype=np.uint32))

    if len(kept) < min_streams:
        raise RuntimeError(
            f"Only found {len(kept)} single-doc streams >= {chunk_size} LFM3 tokens (need >= {min_streams})"
        )
    rng = np.random.default_rng(seed)
    packed = np.stack(kept, axis=0)
    packed = packed[rng.permutation(len(packed))]
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, packed)
    print(
        f"[DATA] Built {out_npy}: {packed.shape[0]} single-doc uint32 streams "
        f"({packed.shape[0]*stream_len/1e6:.2f}M tok, kept {100*len(kept)/n_src:.1f}% of {n_src}) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out_npy


@torch.no_grad()
def evaluate_oracle(
    model: Lfm3OraclePortLM,
    val_pack: np.ndarray,
    *,
    seg_len: int = 512,
    n_seg: int = 4,
    device: torch.device,
    source_mode: str = "full",
    wrong_doc_swap: bool = False,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    n_docs = val_pack.shape[0]
    stream_len = seg_len * n_seg
    doc_seg_ce = np.zeros((n_docs, n_seg), dtype=np.float64)
    inj_sum = 0.0

    try:
        for di in range(n_docs):
            seq = torch.from_numpy(val_pack[di, : stream_len + 1].astype(np.int64)).to(device)
            inp = seq[:-1].unsqueeze(0)
            tgt = seq[1:].unsqueeze(0)

            override = None
            mode = source_mode
            if wrong_doc_swap:
                donor_seq = torch.from_numpy(val_pack[(di + 1) % n_docs, : stream_len + 1].astype(np.int64)).to(device)
                donor_inp = donor_seq[:-1].unsqueeze(0)
                h_own_seg, _ = model.extract_tap_pair(inp, seg_len)
                _, h_donor_full = model.extract_tap_pair(donor_inp, seg_len)
                override = torch.cat([h_own_seg[:, :seg_len], h_donor_full[:, seg_len:]], dim=1)
                mode = "seg"

            _, _, aux = model.forward_segments(
                inp,
                tgt,
                seg_len=seg_len,
                source_mode=mode,
                override_h_src=override,
                compute_aux=True,
            )
            doc_seg_ce[di] = aux["seg_losses"]
            inj_sum += aux.get("inj_rms_ratio_mean", 0.0)
    finally:
        model.train(was_training)

    return {
        "n_docs": n_docs,
        "ce_all": float(doc_seg_ce.mean()),
        "ce_seg1": float(doc_seg_ce[:, 0].mean()),
        "ce_seg2_4": float(doc_seg_ce[:, 1:].mean()),
        "ce_per_seg": [float(doc_seg_ce[:, s].mean()) for s in range(n_seg)],
        "doc_seg1": doc_seg_ce[:, 0],
        "doc_seg2_4": doc_seg_ce[:, 1:].mean(axis=1),
        "inj_rms_ratio_mean": inj_sum / max(1, n_docs),
        "site_gates": [float(g.item()) for g in model.site_gates().detach()],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--p0-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ouro-train-npy", default="/mnt/organos/ouro_data/ouro_philosophy_ethics_train_2049.npy")
    ap.add_argument("--ouro-tokenizer", default="")
    ap.add_argument("--train-pack-out", default="")
    ap.add_argument("--tap-layer", type=int, default=6)
    ap.add_argument("--inject-layers", default="7,10,14,18")
    ap.add_argument("--tokens", type=int, default=5_000_000)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prepend-bos", action="store_true")
    args = ap.parse_args()
    prepend_bos = not args.no_prepend_bos

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p0_path = Path(args.p0_json)
    p0 = json.loads(p0_path.read_text())

    p0_key = "philosophy_ethics_val"
    ood_key = "fineweb_edu_val"
    p0_corpus = p0["corpora"][p0_key]
    p0_ood = p0["corpora"][ood_key]
    G_id = float(p0_corpus["G_seg2_4"])
    G_ood = float(p0_ood["G_seg2_4"])

    inject_layers = tuple(int(x.strip()) for x in args.inject_layers.split(",") if x.strip())
    rms_pre_layers = p0_corpus["rms_pre_layers"]
    site_res_rms = [float(rms_pre_layers[i]) for i in inject_layers]

    seg_len = 512
    n_seg = 4
    stream_len = seg_len * n_seg
    tokens_per_step = stream_len * args.grad_accum
    total_steps = max(1, args.tokens // tokens_per_step)

    ouro_tok = args.ouro_tokenizer
    if not ouro_tok:
        matches = glob.glob("/mnt/organos/.hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots/*/tokenizer.json")
        if not matches:
            raise FileNotFoundError("Could not auto-locate Ouro tokenizer.json; pass --ouro-tokenizer")
        ouro_tok = matches[0]

    train_pack_path = (
        Path(args.train_pack_out) if args.train_pack_out else p0_path.parent / "lfm3_philosophy_ethics_train_2049.npy"
    )
    ensure_lfm3_train_pack(
        Path(args.ouro_train_npy),
        Path(ouro_tok),
        Path(args.model_dir) / "tokenizer.json",
        train_pack_path,
        stream_len=stream_len,
        min_streams=total_steps * args.grad_accum + 16,
        seed=0,
    )

    train_pack = np.load(train_pack_path, mmap_mode="r")
    val_pack = np.load(p0_path.parent / f"{p0_key}_2049.npy")
    ood_pack = np.load(p0_path.parent / f"{ood_key}_2049.npy")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(
        f"[LFM3 P2 ORACLE] model={Path(args.model_dir).name} tap=L{args.tap_layer:02d} "
        f"inject={inject_layers} G={G_id:+.5f} tokens={args.tokens/1e6:.2f}M "
        f"({total_steps} steps @ {tokens_per_step} tok/step) | site_res_rms={[round(v, 4) for v in site_res_rms]}",
        flush=True,
    )

    backbone = Lfm3Backbone.from_pretrained(args.model_dir, device=dev, dtype=torch.bfloat16)
    model = Lfm3OraclePortLM(
        backbone,
        tap_layer=args.tap_layer,
        inject_layers=inject_layers,
        hidden_dim=1024,
        theme_dim=256,
        site_res_rms=site_res_rms,
        grad_checkpoint=True,
        gate_cap=0.5,
        prepend_bos=prepend_bos,
    ).to(dev)
    model.backbone.to(dtype=torch.bfloat16)
    for mod in (model.w1, model.w2, model.theme_proj):
        mod.to(dtype=torch.float32)
    model.site_gate_raw.data = model.site_gate_raw.data.float()
    print(f"[LFM3 P2 ORACLE] trainable_params={model.trainable_params():,}", flush=True)

    # 1) Verify gate=0 bit-exact C0 parity
    sample = torch.from_numpy(val_pack[0, : stream_len + 1].astype(np.int64)).to(dev)
    with torch.no_grad():
        h_full, _, _ = model.forward_segments(sample[:-1].unsqueeze(0), seg_len=seg_len, source_mode="full", compute_aux=False)
        h_zero, _, _ = model.forward_segments(sample[:-1].unsqueeze(0), seg_len=seg_len, source_mode="zero", compute_aux=False)
    assert h_full is not None and h_zero is not None and torch.equal(h_full, h_zero), (
        "FAIL: gate=0 oracle did not match frozen C0 bit-for-bit!"
    )
    print("[CHECK] gate=0 bit-exact C0 parity: PASS", flush=True)

    # 2) Calibrate in_mean and port_scale on last 16 held-out calibration streams
    calib_offset = len(train_pack) - 16
    calib_docs = [
        torch.from_numpy(train_pack[calib_offset + i, :stream_len].astype(np.int64)).to(dev).unsqueeze(0)
        for i in range(16)
    ]
    cal_stats = model.calibrate_port(calib_docs, seg_len=seg_len)
    print(f"[CALIB] {cal_stats}", flush=True)

    # 3) C0 baseline on val_pack
    c0_val = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="zero")
    print(f"[EVAL C0] seg1={c0_val['ce_seg1']:.5f} seg2-4={c0_val['ce_seg2_4']:.5f}", flush=True)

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

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    log_fh = (out_dir / "train.jsonl").open("w")
    val_history: list[dict[str, Any]] = []
    nonfinite_skips = 0
    stream_cursor = 0
    t_start = time.perf_counter()

    model.train()
    for step in range(total_steps):
        mult = lr_multiplier(step, total_steps, args.warmup_steps)
        for opt in opts:
            for grp in opt.param_groups:
                grp["lr"] = args.lr * grp["lr_mult"] * mult
            opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_aux: dict[str, Any] = {}
        for mb in range(args.grad_accum):
            si = stream_cursor % calib_offset
            stream_cursor += 1
            seq = torch.from_numpy(train_pack[si, : stream_len + 1].astype(np.int64)).to(dev)
            inp = seq[:-1].unsqueeze(0)
            tgt = seq[1:].unsqueeze(0)

            want_aux = (mb == args.grad_accum - 1) and ((step + 1) % args.log_every == 0 or step == 0)
            _, loss, aux = model.forward_segments(inp, tgt, seg_len=seg_len, source_mode="full", compute_aux=want_aux)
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
            continue

        for opt in opts:
            opt.step()

        tokens_seen = (step + 1) * tokens_per_step
        if (step + 1) % args.log_every == 0 or step == 0 or (step + 1) == total_steps:
            dt = time.perf_counter() - t_start
            tps = tokens_seen / max(dt, 1e-6)
            vram = torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else 0.0
            rec = {
                "step": step + 1,
                "tokens": tokens_seen,
                "lr": args.lr * mult,
                "loss": step_loss,
                "grad_norm": grad_norm,
                "tok_s": tps,
                "vram_mib": vram,
                "inj_ratio": step_aux.get("inj_rms_ratio_mean", 0.0),
                "gates": step_aux.get("site_gates", []),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()
            print(
                f"step={step+1:4d}/{total_steps} tok={tokens_seen/1e6:5.2f}M loss={step_loss:.4f} "
                f"lr={args.lr*mult:.2e} inj={rec['inj_ratio']:.3f} "
                f"gates={[round(g, 3) for g in rec['gates']]} {tps:.0f} tok/s {vram:.0f}MiB",
                flush=True,
            )

        if ((step + 1) % args.eval_every == 0) or ((step + 1) == total_steps):
            ev_full = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="full")
            ev_seg = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="seg")

            raw_m, raw_lo, raw_hi = bootstrap_ci(c0_val["doc_seg2_4"] - ev_full["doc_seg2_4"])
            pure_m, pure_lo, pure_hi = bootstrap_ci(ev_seg["doc_seg2_4"] - ev_full["doc_seg2_4"])
            seg1_m, _, _ = bootstrap_ci(c0_val["doc_seg1"] - ev_full["doc_seg1"])

            r_raw = raw_m / G_id
            r_pure = pure_m / G_id
            r_adj = (raw_m - seg1_m) / G_id

            entry = {
                "step": step + 1,
                "tokens": tokens_seen,
                "ce_full_seg1": ev_full["ce_seg1"],
                "ce_full_seg2_4": ev_full["ce_seg2_4"],
                "ce_full_per_seg": ev_full["ce_per_seg"],
                "ce_seg_seg2_4": ev_seg["ce_seg2_4"],
                "gain_raw_vs_c0_seg2_4": raw_m,
                "gain_raw_ci95": [raw_lo, raw_hi],
                "gain_pure_full_vs_seg_seg2_4": pure_m,
                "gain_pure_ci95": [pure_lo, pure_hi],
                "gain_seg1_vs_c0": seg1_m,
                "R_O_raw": r_raw,
                "R_O_pure": r_pure,
                "R_O_seg1_adj": r_adj,
                "inj_rms_ratio_mean": ev_full["inj_rms_ratio_mean"],
                "site_gates": ev_full["site_gates"],
            }
            val_history.append(entry)
            print(
                f"[VAL step={step+1}] full_24={ev_full['ce_seg2_4']:.5f} seg_24={ev_seg['ce_seg2_4']:.5f} | "
                f"rawΔ={raw_m:+.5f} (R_O_raw={100*r_raw:.1f}%) | "
                f"pureΔ(seg-full)={pure_m:+.5f} CI=[{pure_lo:+.5f},{pure_hi:+.5f}] (R_O_pure={100*r_pure:.1f}%) | "
                f"seg1Δ={seg1_m:+.5f} (R_O_adj={100*r_adj:.1f}%) | inj={ev_full['inj_rms_ratio_mean']:.4f}",
                flush=True,
            )

    log_fh.close()
    wall_s = time.perf_counter() - t_start

    print("\n[FINAL LFM3 P2 CHECKS] Wrong-doc swap + OOD FineWeb-Edu transfer...", flush=True)
    ev_full = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="full")
    ev_seg = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="seg")
    ev_swap = evaluate_oracle(model, val_pack, seg_len=seg_len, n_seg=n_seg, device=dev, wrong_doc_swap=True)
    swap_vs_seg_m, swap_lo, swap_hi = bootstrap_ci(ev_swap["doc_seg2_4"] - ev_seg["doc_seg2_4"])
    swap_vs_full_m, _, _ = bootstrap_ci(ev_swap["doc_seg2_4"] - ev_full["doc_seg2_4"])
    print(
        f"  wrong_doc_swap_24={ev_swap['ce_seg2_4']:.5f} | "
        f"swap-seg={swap_vs_seg_m:+.5f} CI=[{swap_lo:+.5f},{swap_hi:+.5f}] | swap-full={swap_vs_full_m:+.5f}",
        flush=True,
    )

    ood_c0 = evaluate_oracle(model, ood_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="zero")
    ood_seg = evaluate_oracle(model, ood_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="seg")
    ood_full = evaluate_oracle(model, ood_pack, seg_len=seg_len, n_seg=n_seg, device=dev, source_mode="full")
    ood_pure_m, ood_pure_lo, ood_pure_hi = bootstrap_ci(ood_seg["doc_seg2_4"] - ood_full["doc_seg2_4"])
    ood_raw_m = float((ood_c0["doc_seg2_4"] - ood_full["doc_seg2_4"]).mean())
    print(
        f"  [OOD {ood_key}] c0_24={ood_c0['ce_seg2_4']:.5f} seg_24={ood_seg['ce_seg2_4']:.5f} full_24={ood_full['ce_seg2_4']:.5f} | "
        f"OOD pureΔ(seg-full)={ood_pure_m:+.5f} CI=[{ood_pure_lo:+.5f},{ood_pure_hi:+.5f}] "
        f"({100*ood_pure_m/G_ood:.1f}% of OOD G={G_ood:.4f}) | seg1 Δ={ood_full['ce_seg1']-ood_c0['ce_seg1']:+.5f}",
        flush=True,
    )

    final_v = val_history[-1]
    gate_raw_pass = bool(final_v["R_O_raw"] >= 0.25)
    gate_pure_pass = bool(final_v["R_O_pure"] >= 0.25)

    trainable_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("backbone.")}
    torch.save({"args": vars(args), "trainable_state_dict": trainable_sd, "calibration": cal_stats}, out_dir / "ckpt_oracle.pt")

    summary = {
        "args": vars(args),
        "model_name": Path(args.model_dir).name,
        "tap_layer": args.tap_layer,
        "inject_layers": list(inject_layers),
        "G_id": G_id,
        "G_ood": G_ood,
        "trainable_params": model.trainable_params(),
        "tokens_seen": total_steps * tokens_per_step,
        "steps_completed": total_steps,
        "wall_s": wall_s,
        "tokens_per_sec": (total_steps * tokens_per_step) / max(wall_s, 1e-6),
        "peak_vram_mib": torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else 0.0,
        "nonfinite_grad_skips": nonfinite_skips,
        "calibration": cal_stats,
        "final_val": final_v,
        "val_history": val_history,
        "wrong_doc_swap": {
            "ce_swap_seg2_4": ev_swap["ce_seg2_4"],
            "swap_minus_seg": swap_vs_seg_m,
            "swap_minus_seg_ci95": [swap_lo, swap_hi],
            "swap_minus_full": swap_vs_full_m,
        },
        "ood": {
            "corpus": ood_key,
            "c0_seg1": ood_c0["ce_seg1"],
            "full_seg1": ood_full["ce_seg1"],
            "seg1_delta_vs_c0": ood_full["ce_seg1"] - ood_c0["ce_seg1"],
            "c0_seg2_4": ood_c0["ce_seg2_4"],
            "seg_seg2_4": ood_seg["ce_seg2_4"],
            "full_seg2_4": ood_full["ce_seg2_4"],
            "raw_gain_vs_c0": ood_raw_m,
            "pure_gain_seg_minus_full": ood_pure_m,
            "pure_gain_ci95": [ood_pure_lo, ood_pure_hi],
            "R_O_ood_pure": ood_pure_m / G_ood,
        },
        "gate_raw_ge_25pct": gate_raw_pass,
        "gate_pure_ge_25pct": gate_pure_pass,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n[LFM3 P2 VERDICT] model={Path(args.model_dir).name} tap=L{args.tap_layer:02d} "
        f"R_O_raw={100*final_v['R_O_raw']:.1f}% ({'PASS' if gate_raw_pass else 'FAIL'}) | "
        f"R_O_pure={100*final_v['R_O_pure']:.1f}% ({'PASS' if gate_pure_pass else 'FAIL'}) | "
        f"OOD_pure={100*ood_pure_m/G_ood:.1f}% | {summary['tokens_per_sec']:.0f} tok/s",
        flush=True,
    )


if __name__ == "__main__":
    main()
