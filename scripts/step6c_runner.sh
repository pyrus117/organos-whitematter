#!/usr/bin/env bash
# Detached Step 6C runner: Homeostatic Cosine H-Net Router + Step 6 #1 Looped Hybrid L0 (plain token, 781.8M bytes = 200M BPE equiv).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

RUN="step6c_hnet_homeo_loop_hybrid_l0_200m"

echo "=== Organos Step 6C (Homeostatic Cosine H-Net + Loop Hybrid L0, 200M-BPE-equiv bytes) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

if [ -f "/mnt/organos/runs/${RUN}/results.json" ]; then
  echo "Skipping ${RUN} (already finished)"
else
  echo "============================================="
  echo "Starting ${RUN} at $(date)"
  echo "============================================="
  /root/venv/bin/python scripts/train.py \
    --config "configs/${RUN}.json" \
    --data-dir /mnt/organos/data \
    --out "/mnt/organos/runs/${RUN}" \
    --seed 0
fi

echo "=== FINAL STEP 6C SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, math, torch

EXACT_BPT = 8106366 / 2097152
champ_bpb = 3.34572 / (math.log(2) * EXACT_BPT)
flat_bpb = 3.41033 / (math.log(2) * EXACT_BPT)

r6b = json.load(open("/mnt/organos/runs/step6b_hnet_loop_hybrid_l0_200m/results.json"))
r = json.load(open("/mnt/organos/runs/step6c_hnet_homeo_loop_hybrid_l0_200m/results.json"))
bpb = r["final_val_bpb"]
bpb_6b = r6b["final_val_bpb"]
curve = [
    (round(h["tokens"] / 1e6, 1), round(h["val_bpb"], 4), round(h.get("compression_ratio", 0), 2), round(h.get("router_tau_cos", 0), 3))
    for h in r.get("val_history", [])
]
print(f"Refs: BPE champ={champ_bpb:.4f} | BPE flat={flat_bpb:.4f} | Step 6B Arm 1={bpb_6b:.4f} ({r6b.get('compression_ratio', 0):.2f}x)")
print(
    f"step6c_homeo: params={r['non_embedding_params']/1e6:.2f}M final={r['final_val_loss']:.5f} nats/B "
    f"(bpb={bpb:.4f}, Δ6B={bpb - bpb_6b:+.4f}, Δchamp={bpb - champ_bpb:+.4f}) "
    f"comp={r.get('compression_ratio', 0):.3f}x tau_cos={r.get('router_tau_cos', 0):+.4f} "
    f"g_prob={r.get('router_g_prob', 0):.4f} capped={r.get('router_capped_share', 0):.4f} "
    f"B/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m vram={r['peak_vram_mib']:.0f}MiB "
    f"skips={r.get('nonfinite_grad_skips', 0)} live={r.get('live_node_share', 0):.2f} "
    f"fire={r.get('fire_rate', 0):.4f} lat={r.get('lateral_share', 0):.4f} "
    f"Δno_theme={r.get('theme_ablation_delta', 0):+.5f}"
)
print("curve (MB, bpb, comp, tau_cos):", curve)

ck = torch.load("/mnt/organos/runs/step6c_hnet_homeo_loop_hybrid_l0_200m/ckpt.pt", map_location="cpu", weights_only=False)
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
print(
    f"  router: tau_cos={sd['router.tau_cos'].item():+.4f} ema_b_rate={sd['router.ema_b_rate'].item():.4f}"
)
PY

echo "=== CHUNK INSPECT: ${RUN} ==="
/root/venv/bin/python scripts/inspect_chunks.py --ckpt "/mnt/organos/runs/${RUN}/ckpt.pt"

echo "=== Organos Step 6C ALL DONE at $(date) ==="
