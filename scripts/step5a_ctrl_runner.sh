#!/usr/bin/env bash
# Detached Step 5a Attribution Control runner: frozen stateless random-router control at Layer 0 (200M tokens).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 5a Attribution Control started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

run="step5a_ctrl_randhash_muon_l0_200m"
if [ -f "/mnt/organos/runs/${run}/results.json" ]; then
  echo "Skipping ${run} (already finished)"
else
  echo "============================================="
  echo "Starting ${run} at $(date)"
  echo "============================================="
  /root/venv/bin/python scripts/train.py \
    --config "configs/${run}.json" \
    --data-dir /mnt/organos/data \
    --out "/mnt/organos/runs/${run}" \
    --seed 0
fi

echo "=== ATTRIBUTION CONTROL COMPARISON ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, torch

runs = [
    "step4_flat_200m",
    "step5a_ctrl_randhash_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l2_200m",
]
flat_v = json.load(open("/mnt/organos/runs/step4_flat_200m/results.json"))["final_val_loss"]
vals = {}
for run in runs:
    r = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    vals[run] = r["final_val_loss"]
    curve = [(round(h["tokens"]/1e6, 1), round(h["val_loss"], 4)) for h in r.get("val_history", []) if h["step"] != 12200]
    print(
        f"{run}: final={r['final_val_loss']:.4f} (Δflat={r['final_val_loss']-flat_v:+.4f}, bpb={r['final_val_bpb']:.4f}) "
        f"tok/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m fire={r.get('fire_rate',0):.4f} "
        f"lat={r.get('lateral_share',0):.4f} Δno_theme={r.get('theme_ablation_delta',0):+.4f} | curve={curve}"
    )

ctrl = vals["step5a_ctrl_randhash_muon_l0_200m"]
l0 = vals["step5a_modeb_hybrid_muon_l0_200m"]
diff = ctrl - l0
if diff >= 0.008:
    verdict = "ROUTING_CONFIRMED"
elif diff <= 0.003:
    verdict = "CAPACITY_DOMINATED"
else:
    verdict = "MIXED_ATTRIBUTION"
print(f"\n>>> ATTRIBUTION GAP (ctrl - hybrid_l0) = {diff:+.4f} nats -> VERDICT: {verdict}")
PY

echo "=== Organos Step 5a Attribution Control ALL DONE at $(date) ==="
