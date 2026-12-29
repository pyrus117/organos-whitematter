#!/usr/bin/env bash
# Detached Step 5b runner: Multi-Token Causal EMA Micro-Net Inputs at Layer 0 (200M tokens).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 5b (Multi-Token Context Micro-Nets — 200M) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

for run in step5b_modeb_hybrid_ema_cat_l0_200m step5b_ctrl_randhash_ema_cat_l0_200m step5b_modeb_hybrid_ema_only_l0_200m; do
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

echo "=== FINAL STEP 5b SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, torch

runs = [
    "step4_flat_200m",
    "step5a_ctrl_randhash_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l0_200m",
    "step5b_modeb_hybrid_ema_cat_l0_200m",
    "step5b_ctrl_randhash_ema_cat_l0_200m",
    "step5b_modeb_hybrid_ema_only_l0_200m",
]
flat_v = json.load(open("/mnt/organos/runs/step4_flat_200m/results.json"))["final_val_loss"]
vals = {}
for run in runs:
    r = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    vals[run] = r["final_val_loss"]
    curve = [(round(h["tokens"]/1e6, 1), round(h["val_loss"], 4)) for h in r.get("val_history", []) if h["step"] != 12200]
    print(
        f"{run}: params={r['non_embedding_params']/1e6:.2f}M final={r['final_val_loss']:.4f} "
        f"(Δflat={r['final_val_loss']-flat_v:+.4f}, bpb={r['final_val_bpb']:.4f}) "
        f"tok/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m skips={r.get('nonfinite_grad_skips',0)} "
        f"fire={r.get('fire_rate',0):.4f} lat={r.get('lateral_share',0):.4f} Δno_theme={r.get('theme_ablation_delta',0):+.4f} | curve={curve}"
    )
    if run.startswith("step5b_modeb_"):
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

gap_5a = vals["step5a_ctrl_randhash_muon_l0_200m"] - vals["step5a_modeb_hybrid_muon_l0_200m"]
gap_5b = vals["step5b_ctrl_randhash_ema_cat_l0_200m"] - vals["step5b_modeb_hybrid_ema_cat_l0_200m"]
print(f"\n>>> ROUTING GAP COMPARISON: Step 5a (token) = {gap_5a:+.4f} nats | Step 5b (token_and_ema) = {gap_5b:+.4f} nats")
PY

for run in step5b_modeb_hybrid_ema_cat_l0_200m step5b_modeb_hybrid_ema_only_l0_200m; do
  echo "=== THEME INSPECT: ${run} ==="
  /root/venv/bin/python scripts/inspect_themes.py \
    --ckpt "/mnt/organos/runs/${run}/ckpt.pt" \
    --data-dir /mnt/organos/data \
    --tokens 131072 --top-nodes 8 --top-chains 6 \
    --out-json "/mnt/organos/runs/${run}/themes_inspect.json"
done

echo "=== Organos Step 5b ALL DONE at $(date) ==="
