#!/usr/bin/env bash
# Detached Step 6 runner: Split-Cortex Looped Core (Inkling 2 Mini Style — 2 Prelude -> 2 Core x3 -> 2 Coda, 200M tokens).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 6 (Split-Cortex Looped Core — 200M) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

for run in step6_loop_flat_200m step6_loop_hybrid_muon_l2_200m step6_loop_hybrid_muon_l0_200m; do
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

echo "=== FINAL STEP 6 SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, torch

runs = [
    "step4_flat_200m",
    "step5a_modeb_hybrid_muon_l0_200m",
    "step5a_modeb_hybrid_muon_l2_200m",
    "step6_loop_flat_200m",
    "step6_loop_hybrid_muon_l2_200m",
    "step6_loop_hybrid_muon_l0_200m",
]
flat_v = json.load(open("/mnt/organos/runs/step4_flat_200m/results.json"))["final_val_loss"]
loop_flat_v = json.load(open("/mnt/organos/runs/step6_loop_flat_200m/results.json"))["final_val_loss"]

for run in runs:
    r = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    curve = [(round(h["tokens"]/1e6, 1), round(h["val_loss"], 4)) for h in r.get("val_history", []) if h["step"] != 12200]
    print(
        f"{run}: params={r['non_embedding_params']/1e6:.2f}M final={r['final_val_loss']:.4f} "
        f"(Δflat={r['final_val_loss']-flat_v:+.4f}, Δloop_flat={r['final_val_loss']-loop_flat_v:+.4f}, bpb={r['final_val_bpb']:.4f}) "
        f"tok/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m vram={r['peak_vram_mib']:.0f}MiB skips={r.get('nonfinite_grad_skips',0)} "
        f"fire={r.get('fire_rate',0):.4f} lat={r.get('lateral_share',0):.4f} Δno_theme={r.get('theme_ablation_delta',0):+.4f} | curve={curve}"
    )
    if run.startswith("step6_"):
        ck = torch.load(f"/mnt/organos/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
        sd = ck["model"]
        lg = sd["loop_gain"].float()
        gb = sd["loop_gate_bias"].float()
        hw = sd["head.weight"].float().norm().item()
        print(
            f"  loop: gain_mean={[round(v, 3) for v in lg.mean(dim=-1).tolist()]} "
            f"gate_bias_mean={gb.mean().item():.3f} ||head.weight||_2={hw:.1f}"
        )
        if "limbic.theta" in sd:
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
                f"  limbic: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] "
                f"ema=[{er.min():.3f},{er.mean():.4f},{er.max():.3f}] "
                f"proto_cos={cos_m.sum().item()/n_off:.4f} proto_abs_cos={cos_m.abs().sum().item()/n_off:.4f} "
                f"w_lat_max={wlat_off.abs().max():.4f}"
            )
PY

for run in step6_loop_hybrid_muon_l2_200m step6_loop_hybrid_muon_l0_200m; do
  echo "=== THEME INSPECT: ${run} ==="
  /root/venv/bin/python scripts/inspect_themes.py \
    --ckpt "/mnt/organos/runs/${run}/ckpt.pt" \
    --data-dir /mnt/organos/data \
    --tokens 131072 --top-nodes 8 --top-chains 6 \
    --out-json "/mnt/organos/runs/${run}/themes_inspect.json"
done

echo "=== Organos Step 6 ALL DONE at $(date) ==="
