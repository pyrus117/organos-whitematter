#!/usr/bin/env bash
# Detached overnight Step 4 runner for LXC 110 (safe across laptop sleep / SSH disconnects).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 4 (200M Scale-Up) started at $(date) ==="

for run in step4_flat_200m step4_modea_hebbian_200m step4_modeb_hebbian_200m step4_modeb_hybrid_200m; do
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

echo "=== FINAL STEP 4 LEADERBOARD ($(date)) ==="
/root/venv/bin/python scripts/compare_runs.py /mnt/organos/runs

echo "=== STEP 4 PROTOTYPE DIVERSITY & SCALING CURVE ==="
/root/venv/bin/python - <<'PY'
import json, torch

runs = ["step4_flat_200m", "step4_modea_hebbian_200m", "step4_modeb_hebbian_200m", "step4_modeb_hybrid_200m"]
for run in runs:
    res = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    curve = [(round(h["tokens"]/1e6, 1), round(h["val_loss"], 4)) for h in res.get("val_history", [])]
    print(f"{run}: final={res['final_val_loss']:.4f} (bpb={res['final_val_bpb']:.4f}) | curve={curve}")
    if run != "step4_flat_200m":
        ck = torch.load(f"/mnt/organos/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
        sd = ck["model"]
        th = sd["limbic.theta"].float()
        er = sd["limbic.ema_rate"].float()
        wlat = sd["limbic.w_lat"].float()
        win = sd.get("limbic.w_in", sd.get("limbic.w_in.weight")).float()
        win_n = torch.nn.functional.normalize(win, dim=-1)
        cos_m = win_n @ win_n.T
        cos_m.fill_diagonal_(0)
        print(f"  health: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] ema={er.mean():.4f} proto_cos={cos_m.mean().item():.4f} w_lat_max={wlat.max():.4f}")
PY

for run in step4_modea_hebbian_200m step4_modeb_hebbian_200m step4_modeb_hybrid_200m; do
  echo "=== THEME INSPECT: ${run} ==="
  /root/venv/bin/python scripts/inspect_themes.py \
    --ckpt "/mnt/organos/runs/${run}/ckpt.pt" \
    --data-dir /mnt/organos/data \
    --tokens 131072 --top-nodes 8 --top-chains 6 \
    --out-json "/mnt/organos/runs/${run}/themes_inspect.json"
done

echo "=== Organos Step 4 ALL DONE at $(date) ==="
