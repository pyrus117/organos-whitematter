#!/usr/bin/env bash
# Detached Step 7 runner: Scale Step 7A Arm B champion (L L | G G x 3 | G G + QK Gain) to 500M unique tokens on count_corpus.bin.
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

RUN="step7_loop_hybrid_l0_local_global_qkgain_500m"

echo "=== Organos Step 7 (Arm B 500M-Token WSD Scale-Up on 881M count_corpus.bin) started at $(date) ==="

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

echo "=== FINAL STEP 7 SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, math, os
from pathlib import Path
import torch
from organos.config import load_config
from organos.data import eval_starts, open_stream, sample_batch
from organos.model import build_model, rms_norm

run = "step7_loop_hybrid_l0_local_global_qkgain_500m"
run_dir = Path(f"/mnt/organos/runs/{run}")
r = json.load(open(run_dir / "results.json"))
r7a = json.load(open("/mnt/organos/runs/step7a_loop_hybrid_l0_local_global_qkgain_200m/results.json"))
r6 = json.load(open("/mnt/organos/runs/step6_loop_hybrid_muon_l0_200m/results.json"))

loss = r["final_val_loss"]
ref7a = r7a["final_val_loss"]
ref6 = r6["final_val_loss"]
print(
    f"{run}: params={r['non_embedding_params']/1e6:.3f}M tokens={r['tokens_seen']/1e6:.2f}M "
    f"final={loss:.5f} nats (Δ7A_200m={loss - ref7a:+.5f}, Δ6_200m={loss - ref6:+.5f}) "
    f"exact_bpb={r['final_val_bpb']:.4f} tok/s={r['tokens_per_sec']:.0f} wall={r['wall_s']/3600:.2f}h "
    f"vram={r['peak_vram_mib']:.0f}MiB skips={r.get('nonfinite_grad_skips', 0)}"
)
print(
    f"  limbic: live={r.get('live_node_share', 0):.2f} fire={r.get('fire_rate', 0):.4f} "
    f"lat={r.get('lateral_share', 0):.4f} theme_rms={r.get('theme_gate_rms', 0):.4f} "
    f"Δno_theme={r.get('theme_ablation_delta', 0):+.4f}"
)
print(
    f"  qk_gain: min={r.get('qk_gain_min', 0):.3f} mean={r.get('qk_gain_mean', 0):.3f} max={r.get('qk_gain_max', 0):.3f} "
    f"| head: ||W||_2={r.get('head_weight_norm', 0):.1f} max_row={r.get('head_row_norm_max', 0):.3f}"
)
print("  curve (step, M tok, nats, exact_bpb, Δno_theme, qk_max, ||head||_2):")
for h in r.get("val_history", []):
    print(
        f"    step={h['step']:5d}  {h['tokens']/1e6:6.1f}M  nats={h['val_loss']:.5f}  "
        f"bpb={h['val_bpb']:.4f}  Δth={h.get('theme_ablation_delta', 0):+.4f}  "
        f"qk_max={h.get('qk_gain_max', 0):.3f}  ||head||={h.get('head_weight_norm', 0):.1f}"
    )

pre = run_dir / "ckpt_pre_decay.pt"
if pre.exists():
    pck = torch.load(pre, map_location="cpu", weights_only=False)
    print(f"  pre-decay checkpoint: PRESENT at step={pck['step']} ({pck['step']*32*512/1e6:.2f}M tok, offset={pck.get('epoch_window_offset', 0)})")
else:
    print("  pre-decay checkpoint: MISSING")

ck = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
sd = ck["model"]
lg = sd["loop_gain"].float()
gb = sd["loop_gate_bias"].float()
th = sd["limbic.theta"].float()
er = sd["limbic.ema_rate"].float()
w_in = torch.nn.functional.normalize(sd["limbic.w_in.weight"].float(), dim=-1)
gram = w_in @ w_in.T
off = gram[~torch.eye(gram.shape[0], dtype=torch.bool)]
w_lat = sd["limbic.w_lat"].float()
w_lat_off = w_lat[~torch.eye(w_lat.shape[0], dtype=torch.bool)]
print(
    f"  loop: gain_mean={[round(v, 3) for v in lg.mean(dim=-1).tolist()]} "
    f"gate_bias_mean={gb.mean().item():.3f}"
)
print(
    f"  limbic_ckpt: theta=[{th.min():.2f},{th.mean():.2f},{th.max():.2f}] "
    f"ema=[{er.min():.3f},{er.mean():.4f},{er.max():.3f}] "
    f"proto_abs_cos={off.abs().mean():.4f} w_lat_max={w_lat_off.abs().max():.3f}"
)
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

# Opus audit #7 diagnostic: measure pre-softcap raw logit saturation (|raw| > 15.0) on 16 val windows
cfg = load_config(f"configs/{run}.json")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(cfg.model, seed=0).to(device)
model.load_state_dict(sd)
model.eval()
val_stream = open_stream("/mnt/organos/data/val.bin", dtype="uint16")
starts = eval_starts(len(val_stream), cfg.model.ctx, 16 * cfg.model.ctx)
x, _ = sample_batch(val_stream, starts, cfg.model.ctx, device)
raw_gt15 = 0
raw_total = 0
raw_max = 0.0
def _hook(_mod, _inp, out):
    global raw_gt15, raw_total, raw_max
    a = out.detach().float().abs()
    raw_gt15 += int((a > cfg.model.softcap).sum().item())
    raw_total += int(a.numel())
    raw_max = max(raw_max, float(a.max().item()))
h_hook = model.head.register_forward_hook(_hook)
with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    model(x, compute_aux=False)
h_hook.remove()
print(
    f"  pre-softcap logits (16 val windows): max|raw|={raw_max:.2f}, "
    f"share>|{cfg.model.softcap:.0f}|={100.0 * raw_gt15 / max(1, raw_total):.4f}%"
)
PY

echo "=== Organos Step 7 ALL DONE at $(date) ==="
