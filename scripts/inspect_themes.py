#!/usr/bin/env python3
"""Inspect what trained Organos limbic theme nodes actually fire on — and their lateral chains.

Usage:
  PYTHONPATH=src python scripts/inspect_themes.py \
      --ckpt /mnt/organos/runs/step1_hebbian_muon_20m/ckpt.pt \
      --data-dir /mnt/organos/data \
      --tokens 131072 --top-nodes 12 --top-chains 10
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.data import eval_starts, open_stream, sample_batch
from organos.model import build_model, rms_norm


def load_checkpoint_model(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    cfg = ExperimentConfig(
        name=raw_cfg.get("name", "loaded"),
        model=ModelConfig(**raw_cfg["model"]),
        train=TrainConfig(**raw_cfg["train"]),
    )
    model = build_model(cfg.model, seed=int(ckpt.get("seed", 0))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def format_snippet(tok: Tokenizer, ids: np.ndarray, pos: int, lead: int = 12) -> str:
    start = max(0, pos - lead)
    pre = tok.decode(ids[start:pos].tolist(), skip_special_tokens=False).replace("\n", "⏎")
    cur = tok.decode([int(ids[pos])], skip_special_tokens=False).replace("\n", "⏎")
    nxt = tok.decode([int(ids[pos + 1])], skip_special_tokens=False).replace("\n", "⏎") if pos + 1 < len(ids) else ""
    return f"{pre}[[{cur}]] → {nxt}"


@torch.no_grad()
def collect_theme_evidence(
    model,
    val_stream: np.memmap,
    tok: Tokenizer,
    n_tokens: int,
    device: torch.device,
    top_k_snippets: int = 5,
):
    """Run validation text through the limbic layer and capture top firing contexts per node."""
    assert model.limbic is not None, "Checkpoint has no limbic layer (flat model)"
    mcfg = model.cfg
    n_nodes = mcfg.limbic_nodes
    starts = eval_starts(len(val_stream), mcfg.ctx, n_tokens)

    # Hook into limbic forward by reading node activations cleanly
    heaps: list[list[tuple[float, int, str]]] = [[] for _ in range(n_nodes)]
    fire_counts = np.zeros(n_nodes, dtype=np.int64)
    total_pos = 0
    seq_uid = 0

    for i in range(0, len(starts), 16):
        batch_starts = starts[i : i + 16]
        x, _ = sample_batch(val_stream, batch_starts, mcfg.ctx, device)
        x_cpu = x.cpu().numpy()
        limbic_in = model.extract_limbic_input(x) if hasattr(model, "extract_limbic_input") else rms_norm(model.embed(x))
        # Recompute per-token firing strengths using limbic's exact forward hook via aux or monkey-free capture
        act_seq = capture_limbic_activations(model.limbic, limbic_in)  # (B, T, M)
        act_np = act_seq.cpu().numpy()
        fire_counts += (act_np > 0.0).sum(axis=(0, 1))
        total_pos += act_np.shape[0] * act_np.shape[1]

        # Track top-k firing snippets per node
        b_size, t_len, _ = act_np.shape
        for m in range(n_nodes):
            col = act_np[:, :, m]
            if col.max() <= 0.0:
                continue
            flat_idx = np.argpartition(col.ravel(), -min(top_k_snippets, col.size))[-top_k_snippets:]
            for idx_f in flat_idx:
                val = float(col.ravel()[idx_f])
                if val <= 0.0:
                    continue
                bi, ti = divmod(int(idx_f), t_len)
                h = heaps[m]
                if len(h) < top_k_snippets or val > h[0][0]:
                    snip = format_snippet(tok, x_cpu[bi], ti)
                    seq_uid += 1
                    item = (val, seq_uid, snip)
                    if len(h) < top_k_snippets:
                        heapq.heappush(h, item)
                    else:
                        heapq.heapreplace(h, item)

    snippets = {m: [s for _, _, s in sorted(heaps[m], reverse=True)] for m in range(n_nodes)}
    rates = fire_counts / max(1, total_pos)
    return snippets, rates


@torch.no_grad()
def capture_limbic_activations(limbic, x: torch.Tensor) -> torch.Tensor:
    """Capture the exact sparse (B, T, M) firing tensor before Mode A/B readout."""
    captured: list[torch.Tensor] = []
    orig_readout = limbic._readout

    def _spy(h_norm: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        captured.append(act_seq.detach().float())
        return orig_readout(h_norm, act_seq)

    limbic._readout = _spy
    try:
        limbic(x)
    finally:
        limbic._readout = orig_readout
    assert captured, "Limbic _readout was not invoked"
    return captured[0]


@torch.no_grad()
def probe_prompt(model, tok: Tokenizer, prompt: str, device: torch.device, top_themes: int = 8) -> dict:
    """Inspect active themes and top-5 next-token predictions on the final token of a prompt."""
    ids = tok.encode(prompt).ids
    if not ids:
        raise ValueError("Empty prompt")
    x = torch.tensor([ids[-model.cfg.ctx :]], dtype=torch.long, device=device)
    limbic_in = model.extract_limbic_input(x) if hasattr(model, "extract_limbic_input") else rms_norm(model.embed(x))
    act_seq = capture_limbic_activations(model.limbic, limbic_in)
    last_act = act_seq[0, -1].cpu().numpy()
    active_ids = np.where(last_act > 0.0)[0]
    order = active_ids[np.argsort(-last_act[active_ids])][:top_themes]

    logits, _, _ = model(x)
    probs = torch.softmax(logits[0, -1], dim=-1)
    top_p, top_i = probs.topk(5)
    preds = [(tok.decode([int(i)]), round(float(p), 4)) for i, p in zip(top_i.tolist(), top_p.tolist())]
    return {
        "prompt": prompt,
        "n_active_themes": int(len(active_ids)),
        "top_themes": [(int(m), round(float(last_act[m]), 3)) for m in order],
        "top5_next": preds,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Inspect Organos limbic theme nodes and lateral chains.")
    p.add_argument("--ckpt", required=True, help="Path to trained ckpt.pt")
    p.add_argument("--data-dir", required=True, help="Directory with val.bin and tokenizer.json")
    p.add_argument("--tokens", type=int, default=131072, help="Validation tokens to scan")
    p.add_argument("--top-nodes", type=int, default=10, help="Number of active theme nodes to display")
    p.add_argument("--top-chains", type=int, default=8, help="Number of strongest lateral i->j links to display")
    p.add_argument("--prompt", action="append", default=[], help="Optional prompt(s) to probe live")
    p.add_argument("--out-json", default=None, help="Optional JSON path to dump full inspection report")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint_model(args.ckpt, device)
    data_dir = Path(args.data_dir)
    val_stream = open_stream(data_dir / cfg.train.val_file, dtype=cfg.train.dtype)
    tok = Tokenizer.from_file(str(data_dir / cfg.train.tokenizer_file))

    snippets, rates = collect_theme_evidence(model, val_stream, tok, args.tokens, device)
    live_nodes = [m for m in range(cfg.model.limbic_nodes) if rates[m] > 0]
    print(f"Model: {cfg.name} ({cfg.model.arch}, {cfg.model.limbic_mode}) | Live nodes: {len(live_nodes)}/{cfg.model.limbic_nodes}")

    # Pick representative moderately selective nodes (not noisy always-on, not single-hit)
    selective = sorted(live_nodes, key=lambda m: abs(rates[m] - cfg.model.limbic_target_rate))[: args.top_nodes]
    print("\n=== Representative Selective Theme Nodes ===")
    for m in selective:
        print(f"\n[Theme #{m}] fire_rate={rates[m]*100:.2f}%")
        for s in snippets[m][:3]:
            print(f"  • {s}")

    # Strongest lateral links W_lat[i, j]
    assert model.limbic is not None
    w_lat = (model.limbic.w_lat.detach().float() * model.limbic.diag_mask).cpu().numpy()
    flat_top = np.argsort(-w_lat.ravel())[: args.top_chains]
    chains = []
    print("\n=== Strongest Lateral Theme-to-Theme Links (Theme i -> Theme j) ===")
    for idx_f in flat_top:
        i, j = divmod(int(idx_f), w_lat.shape[1])
        w_val = float(w_lat[i, j])
        if w_val <= 0.0:
            break
        chains.append({"src": i, "dst": j, "weight": round(w_val, 4), "src_ex": snippets[i][:2], "dst_ex": snippets[j][:2]})
        print(f"\nTheme #{i} --({w_val:+.3f})--> Theme #{j}")
        if snippets[i]:
            print(f"  src #{i}: {snippets[i][0]}")
        if snippets[j]:
            print(f"  dst #{j}: {snippets[j][0]}")

    probes = []
    default_prompts = args.prompt or [
        "A slave who had, through hard work and dedicated service, managed to purchase their freedom was called a",
        "In ancient Rome, a slave who had, through hard work and dedicated service, managed to purchase their freedom was called a",
    ]
    print("\n=== Live Prompt Theme Probes ===")
    for pr in default_prompts:
        res = probe_prompt(model, tok, pr, device)
        probes.append(res)
        print(f"\nPrompt: {pr}")
        print(f"  Active themes ({res['n_active_themes']}): {res['top_themes']}")
        print(f"  Top-5 next: {res['top5_next']}")

    if args.out_json:
        report = {
            "name": cfg.name,
            "arch": cfg.model.arch,
            "live_nodes": len(live_nodes),
            "total_nodes": cfg.model.limbic_nodes,
            "selective_nodes": {str(m): {"rate": float(rates[m]), "snippets": snippets[m]} for m in selective},
            "top_lateral_chains": chains,
            "probes": probes,
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
