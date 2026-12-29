#!/usr/bin/env python3
"""Inspect H-Net learned chunk boundaries and chunk-level limbic theme firing on text prompts."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.hnet import HNetOrganosLM, pack_chunks
from organos.model import build_model, rms_norm


@torch.no_grad()
def inspect_prompt(model: HNetOrganosLM, prompt: str, device: torch.device) -> None:
    raw = prompt.encode("utf-8")[: model.cfg.ctx]
    x = torch.tensor([list(raw)], dtype=torch.long, device=device)

    x_enc = rms_norm(model.embed(x))
    for blk in model.enc_blocks:
        x_enc = blk(x_enc, model.byte_cos, model.byte_sin)
    p_bytes, boundary, _ = model.router(x_enc)
    b_flags = boundary[0].cpu().tolist()

    # Segment raw bytes at learned chunk boundaries
    pieces: list[str] = []
    cur = bytearray()
    for byte_val, is_start in zip(raw, b_flags):
        if is_start and cur:
            pieces.append(cur.decode("utf-8", errors="replace"))
            cur = bytearray()
        cur.append(byte_val)
    if cur:
        pieces.append(cur.decode("utf-8", errors="replace"))

    ratio = len(raw) / max(1, len(pieces))
    print(f"\nPrompt ({len(raw)} bytes -> {len(pieces)} chunks, ratio {ratio:.2f}x):")
    print("  Chunks: " + "|".join(pieces))

    if model.limbic is not None:
        chunks, _, _, chunk_mask = pack_chunks(x_enc, p_bytes, boundary)
        h_main = rms_norm(model.enc_to_main(chunks)).float() * chunk_mask.unsqueeze(-1).float()
        captured: list[torch.Tensor] = []
        orig = model.limbic._readout
        model.limbic._readout = lambda h, a, *args, **kwargs: (
            captured.append(a.detach().float()),
            orig(h, a, *args, **kwargs),
        )[1]
        try:
            model.limbic(h_main, None, valid_mask=chunk_mask)
        finally:
            model.limbic._readout = orig
        last_act = captured[0][0, -1].cpu()
        nz = (last_act > 0.0).nonzero(as_tuple=True)[0]
        order = nz[last_act[nz].argsort(descending=True)][:8]
        top_t = [(int(i), round(float(last_act[i]), 3)) for i in order.tolist()]
        print(f"  Active chunk themes at end ({nz.numel()}): {top_t}")


def main() -> None:
    p = argparse.ArgumentParser(description="Visualize H-Net dynamic chunks on text prompts.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", action="append", default=[])
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    raw_cfg = ckpt["config"]
    cfg = ExperimentConfig(
        name=raw_cfg.get("name", "hnet"),
        model=ModelConfig(**raw_cfg["model"]),
        train=TrainConfig(**raw_cfg["train"]),
    )
    model = build_model(cfg.model, seed=int(ckpt.get("seed", 0))).to(device)
    assert isinstance(model, HNetOrganosLM), "Checkpoint is not an H-Net model"
    model.load_state_dict(ckpt["model"])
    model.eval()

    prompts = args.prompt or [
        "A slave who had, through hard work and dedicated service, managed to purchase their freedom was called a",
        "In ancient Rome, a slave who had, through hard work and dedicated service, managed to purchase their freedom was called a",
        "Non-communicable diseases such as heart disease and diabetes require long-term medical monitoring.",
    ]
    print(f"=== H-Net Chunk Inspection: {cfg.name} ({cfg.model.arch}) ===")
    for pr in prompts:
        inspect_prompt(model, pr, device)


if __name__ == "__main__":
    main()
