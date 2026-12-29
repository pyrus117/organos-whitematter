#!/usr/bin/env bash
# Detached Step 5a Addendum runner (Audit-patched Mode B: BatchedMuon3D @ 0.25x, causal L2 centering, fixed fast_every=8).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 5a Addendum (200M) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

for run in step5a_modeb_hybrid_muon_l0_200m step5a_modeb_hybrid_muon_l2_200m step5a_modeb_hebbian_muon_l2_200m; do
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

echo "=== FINAL STEP 5a LEADERBOARD ($(date)) ==="
/root/venv/bin/python scripts/compare_runs.py /mnt/organos/runs

echo "=== STEP 5a PROTOTYPE DIVERSITY & SCALING CURVE ==="
/root/venv/bin/python - <<'PY'
import json, torch

runs = [
    "step4_flat_200m",
    "step4_modea_hebbian_200m",
    "step4_modeb_hybrid_200m",
    "step5_modeb_hybrid_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l2_200m",
    "step5a_modeb_hebbian_muon_l2_200m",
]
for run in runs:
    res = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    curve = [(round(h["tokens"]/1e6, 1), round(h["val_loss"], 4)) for h in res.get("val_history", []) if h["step"] != 12200]
    skips = res.get("nonfinite_grad_skips", 0)
    print(f"{run}: final={res['final_val_loss']:.4f} (bpb={res['final_val_bpb']:.4f}) tok/s={res['tokens_per_sec']:.0f} wall={res['wall_s']/3600:.2f}h skips={skips} | curve={curve}")
    if run.startswith("step5a_"):
        ck = torch.load(f"/mnt/organos/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
        sd = ck["model"]
        th = sd["limbic.theta"].float()
        er = sd["limbic.ema_rate"].float()
        wlat = sd["limbic.w_lat"].float()
        wlat_off = wlat * (1.0 - torch.eye(wlat.shape[0]))
        win = sd.get("limbic.w_in", sd.get("limbic.w_in.weight")).float()
        win_n = torch.nn.functional.normalize(win, dim=-1)
        cos_m = win_n @ win_n.T
        cos_m.fill_diagonal_(0)
        n_off = cos_m.shape[0] * (cos_m.shape[0] - 1)
        print(
            f"  health: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] "
            f"ema=[{er.min():.3f},{er.mean():.4f},{er.max():.3f}] "
            f"proto_cos={cos_m.sum().item()/n_off:.4f} proto_abs_cos={cos_m.abs().sum().item()/n_off:.4f} "
            f"w_lat_max={wlat_off.abs().max():.4f}"
        )
PY

for run in step5a_modeb_hybrid_muon_l0_200m step5a_modeb_hybrid_muon_l2_200m step5a_modeb_hebbian_muon_l2_200m; do
  echo "=== THEME INSPECT: ${run} ==="
  /root/venv/bin/python scripts/inspect_themes.py \
    --ckpt "/mnt/organos/runs/${run}/ckpt.pt" \
    --data-dir /mnt/organos/data \
    --tokens 131072 --top-nodes 8 --top-chains 6 \
    --out-json "/mnt/organos/runs/${run}/themes_inspect.json"
done

echo "=== Organos Step 5a ALL DONE at $(date) ==="
