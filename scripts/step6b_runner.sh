#!/usr/bin/env bash
# Detached Step 6B runner: H-Net Option 1A (conv-only byte blocks, ctx=2048) + Step 6 #1 Looped Hybrid L0 (plain vs multi-chunk EMA), 781.8M bytes (~200M BPE tokens).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 6B (H-Net 1A + Loop Hybrid L0, 200M-BPE-equiv bytes) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

for run in step6b_hnet_loop_hybrid_l0_200m step6b_hnet_loop_hybrid_ema_l0_200m; do
  if [ -f "/mnt/organos/runs/${run}/results.json" ]; then
    echo "Skipping ${run} (already finished)"
    continue
  fi
  echo "============================================="
  echo "Starting ${run} at $(date)"
  echo "============================================="
  /root/venv/bin/python scripts/train.py \
    --config "configs/${run}.json" \
    --data-dir /mnt/organos/data \
    --out "/mnt/organos/runs/${run}" \
    --seed 0
done

echo "=== FINAL STEP 6B SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, math, torch

# Exact full-val B/tok on 2,097,152 BPE val tokens = 8,106,366 bytes -> 3.865417 B/tok
EXACT_BPT = 8106366 / 2097152
bpe_refs = {
    "step4_flat_200m": 3.41033,
    "step6_loop_flat_200m": 3.35799,
    "step6_loop_hybrid_muon_l2_200m": 3.35052,
    "step6_loop_hybrid_muon_l0_200m": 3.34572,
}
print("Exact BPE references (corrected 3.865417 B/tok):")
for name, loss in bpe_refs.items():
    print(f"  {name}: {loss:.5f} nats -> {loss / (math.log(2) * EXACT_BPT):.4f} BPB")

champ_bpb = bpe_refs["step6_loop_hybrid_muon_l0_200m"] / (math.log(2) * EXACT_BPT)

for run in ("step6b_hnet_loop_hybrid_l0_200m", "step6b_hnet_loop_hybrid_ema_l0_200m"):
    r = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    bpb = r["final_val_bpb"]
    curve = [(round(h["tokens"] / 1e6, 1), round(h["val_bpb"], 4)) for h in r.get("val_history", [])]
    print(
        f"{run}: params={r['non_embedding_params']/1e6:.2f}M final={r['final_val_loss']:.5f} nats/B "
        f"(bpb={bpb:.4f}, Δchamp={bpb - champ_bpb:+.4f}) "
        f"comp={r.get('compression_ratio', 0):.2f}x B/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m "
        f"vram={r['peak_vram_mib']:.0f}MiB skips={r.get('nonfinite_grad_skips', 0)} "
        f"live={r.get('live_node_share', 0):.2f} fire={r.get('fire_rate', 0):.4f} "
        f"lat={r.get('lateral_share', 0):.4f} Δno_theme={r.get('theme_ablation_delta', 0):+.5f} | curve={curve}"
    )
    ck = torch.load(f"/mnt/organos/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
    sd = ck["model"]
    lg = sd["loop_gain"].float()
    gb = sd["loop_gate_bias"].float()
    rp = sd["residual_proj.weight"].float().norm().item()
    hw = sd["head.weight"].float().norm().item()
    th = sd["limbic.theta"].float()
    er = sd["limbic.ema_rate"].float()
    print(
        f"  loop: gain_mean={[round(v, 3) for v in lg.mean(dim=-1).tolist()]} "
        f"gate_bias_mean={gb.mean().item():.3f} ||res_proj||_2={rp:.2f} ||head||_2={hw:.1f}"
    )
    print(
        f"  limbic: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] "
        f"ema=[{er.min():.3f},{er.mean():.4f},{er.max():.3f}]"
    )
PY

for run in step6b_hnet_loop_hybrid_l0_200m step6b_hnet_loop_hybrid_ema_l0_200m; do
  echo "=== CHUNK INSPECT: ${run} ==="
  /root/venv/bin/python scripts/inspect_chunks.py --ckpt "/mnt/organos/runs/${run}/ckpt.pt"
done

echo "=== Organos Step 6B ALL DONE at $(date) ==="
