#!/usr/bin/env bash
# Detached Step 7A runner: Opus #1 (bounded per-head QK gain) & Nate's Local-Prelude -> Global-Core variation (200M BPE tokens).
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

echo "=== Organos Step 7A (QK Gain + Local-Prelude->Global-Core Shootout, 200M BPE) started at $(date) ==="

echo "=== Verifying GPU Triton parity on target device ==="
/root/venv/bin/python scripts/check_triton_parity.py

for run in step7a_loop_hybrid_l0_qkgain_200m step7a_loop_hybrid_l0_local_global_qkgain_200m; do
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

echo "=== FINAL STEP 7A SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, math, torch

r6 = json.load(open("/mnt/organos/runs/step6_loop_hybrid_muon_l0_200m/results.json"))
ref_loss = r6["final_val_loss"]
ref_curve = [h["val_loss"] for h in r6.get("val_history", [])]
print(f"Ref Step 6 #1 (step6_loop_hybrid_muon_l0_200m): val_loss={ref_loss:.5f} nats, Δno_theme={r6.get('theme_ablation_delta', 0):+.4f}")

for run in ("step7a_loop_hybrid_l0_qkgain_200m", "step7a_loop_hybrid_l0_local_global_qkgain_200m"):
    r = json.load(open(f"/mnt/organos/runs/{run}/results.json"))
    loss = r["final_val_loss"]
    h = r.get("val_history", [])
    ahead = sum(1 for a, b in zip([x["val_loss"] for x in h], ref_curve) if a < b)
    curve = [(round(x["tokens"] / 1e6, 1), round(x["val_loss"], 4)) for x in h]
    print(
        f"\n{run}: params={r['non_embedding_params']/1e6:.3f}M final={loss:.5f} nats "
        f"(Δstep6={loss - ref_loss:+.5f}, ahead={ahead}/{min(len(h), len(ref_curve))}) "
        f"bpb={r['final_val_bpb']:.4f} tok/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/60:.1f}m "
        f"vram={r['peak_vram_mib']:.0f}MiB skips={r.get('nonfinite_grad_skips', 0)} "
        f"live={r.get('live_node_share', 0):.2f} fire={r.get('fire_rate', 0):.4f} "
        f"lat={r.get('lateral_share', 0):.4f} Δno_theme={r.get('theme_ablation_delta', 0):+.4f}"
    )
    print(
        f"  qk_gain: min={r.get('qk_gain_min', 0):.3f} mean={r.get('qk_gain_mean', 0):.3f} max={r.get('qk_gain_max', 0):.3f}"
    )
    print(f"  curve (M tok, nats): {curve}")

    ck = torch.load(f"/mnt/organos/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
    sd = ck["model"]
    lg = sd["loop_gain"].float()
    gb = sd["loop_gate_bias"].float()
    hw = sd["head.weight"].float().norm().item()
    th = sd["limbic.theta"].float()
    er = sd["limbic.ema_rate"].float()
    w_in = torch.nn.functional.normalize(sd["limbic.w_in.weight"].float(), dim=-1)
    gram = w_in @ w_in.T
    off = gram[~torch.eye(gram.shape[0], dtype=torch.bool)]
    w_lat = sd["limbic.w_lat"].float()
    w_lat_off = w_lat[~torch.eye(w_lat.shape[0], dtype=torch.bool)]
    print(
        f"  loop: gain_mean={[round(v, 3) for v in lg.mean(dim=-1).tolist()]} "
        f"gate_bias_mean={gb.mean().item():.3f} ||head||_2={hw:.1f}"
    )
    print(
        f"  limbic: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] "
        f"ema=[{er.min():.3f},{er.mean():.4f},{er.max():.3f}] "
        f"proto_abs_cos={off.abs().mean():.4f} w_lat_max={w_lat_off.abs().max():.3f}"
    )
    # Per-layer QK gain breakdown
    qk_max = float(ck["config"]["model"]["qk_gain_max"])
    p0 = (1.0 - 0.5) / (qk_max - 0.5)
    b0 = math.log(p0 / (1.0 - p0))
    per_layer = []
    for li in range(ck["config"]["model"]["n_layer"]):
        key = f"blocks.{li}.attn.qk_gain_logit"
        if key in sd:
            g = 0.5 + (qk_max - 0.5) * torch.sigmoid(sd[key].float() + b0)
            per_layer.append(f"L{li}:{[round(v, 2) for v in g.tolist()]}")
    print("  per-layer qk_gain:", " | ".join(per_layer))
PY

echo "=== Organos Step 7A ALL DONE at $(date) ==="
