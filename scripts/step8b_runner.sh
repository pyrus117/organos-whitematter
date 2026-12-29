#!/usr/bin/env bash
# Detached Step 8B runner: 1.0B weight-decay safety check (wd=0.035 vs Step 8 wd=0.10) on RX 9060 XT before 4B Colab run.
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

RUN="step8b_loop_hybrid_l0_local_global_qkgain_1b_wd035"

echo "=== Organos Step 8B (Arm B 1.0B wd=0.035 Safety Check vs Step 8 wd=0.10) started at $(date) ==="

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

echo "=== FINAL STEP 8B SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, math
from pathlib import Path
import torch
from organos.config import load_config
from organos.data import eval_starts, open_stream, sample_batch
from organos.model import build_model
from organos.train import evaluate

run = "step8b_loop_hybrid_l0_local_global_qkgain_1b_wd035"
run_dir = Path(f"/mnt/organos/runs/{run}")
r = json.load(open(run_dir / "results.json"))
r8 = json.load(open("/mnt/organos/runs/step8_loop_hybrid_l0_local_global_qkgain_1b/results.json"))
r7b = json.load(open("/mnt/organos/runs/step7b_loop_hybrid_l0_local_global_qkgain_500m/results.json"))

loss = r["final_val_loss"]
print(
    f"{run}: params={r['non_embedding_params']/1e6:.3f}M tokens={r['tokens_seen']/1e6:.2f}M "
    f"final={loss:.5f} nats (Δ8_wd010={loss - r8['final_val_loss']:+.5f}, "
    f"Δ7B_500m={loss - r7b['final_val_loss']:+.5f}) "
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
print("  curve (step, M tok, nats, Δvs_step8, exact_bpb, Δno_theme, qk_max, ||head||_2):")
h8_by_step = {h["step"]: h["val_loss"] for h in r8.get("val_history", [])}
for h in r.get("val_history", []):
    d8 = h["val_loss"] - h8_by_step[h["step"]] if h["step"] in h8_by_step else float("nan")
    print(
        f"    step={h['step']:5d}  {h['tokens']/1e6:6.1f}M  nats={h['val_loss']:.5f}  "
        f"Δ8={d8:+.5f}  bpb={h['val_bpb']:.4f}  Δth={h.get('theme_ablation_delta', 0):+.4f}  "
        f"qk_max={h.get('qk_gain_max', 0):.3f}  ||head||={h.get('head_weight_norm', 0):.1f}"
    )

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
print(
    f"  norms: ||head||={sd['head.weight'].float().norm():.1f} ||embed||={sd['embed.weight'].float().norm():.1f} "
    f"||b0.qkv||={sd['blocks.0.attn.qkv.weight'].float().norm():.2f} "
    f"||b2.qkv||={sd['blocks.2.attn.qkv.weight'].float().norm():.2f}"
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

cfg = load_config(f"configs/{run}.json")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(cfg.model, seed=0).to(device)
model.load_state_dict(sd)
model.eval()
val_stream = open_stream("/mnt/organos/data/val.bin", dtype="uint16")
starts = eval_starts(len(val_stream), cfg.model.ctx, 16 * cfg.model.ctx)
x, _ = sample_batch(val_stream, starts, cfg.model.ctx, device)
stats = {"gt15": 0, "tot": 0, "rmax": 0.0, "rstd": 0.0}
def _hook(_mod, _inp, out, st=stats):
    a = out.detach().float().abs()
    st["gt15"] += int((a > cfg.model.softcap).sum().item())
    st["tot"] += int(a.numel())
    st["rmax"] = max(st["rmax"], float(a.max().item()))
    st["rstd"] = float(out.detach().float().std().item())
h_hook = model.head.register_forward_hook(_hook)
with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    model(x, compute_aux=False)
h_hook.remove()
print(
    f"  pre-softcap logits (16 val windows): std={stats['rstd']:.2f}, max|raw|={stats['rmax']:.2f}, "
    f"share>|{cfg.model.softcap:.0f}|={100.0 * stats['gt15'] / max(1, stats['tot']):.4f}%"
)

phil_val = Path("/mnt/organos/data/val_philosophy_ethics.bin")
if phil_val.exists():
    p_stream = open_stream(phil_val, dtype="uint16")
    p_tok = min(len(p_stream) - 1, cfg.train.eval_tokens)
    p_res = evaluate(model, p_stream, cfg.model.ctx, p_tok, cfg.train.micro, device, cfg.train.precision)
    p_meta = json.loads(Path("/mnt/organos/data/philosophy_ethics.json").read_text())
    p_bpt = float(p_meta.get("val_bytes_per_token", 3.7294))
    p_bpb = p_res["val_loss"] / (math.log(2.0) * p_bpt)
    print(
        f"  zero-shot val_philosophy_ethics: nats={p_res['val_loss']:.5f} exact_bpb={p_bpb:.4f} "
        f"(Δ8_wd010={p_res['val_loss'] - 3.55815:+.5f}, Δno_theme={p_res.get('theme_ablation_delta', 0):+.4f}, "
        f"live={p_res.get('live_node_share', 0):.2f}, fire={p_res.get('fire_rate', 0):.4f})"
    )
PY

echo "=== Organos Step 8B ALL DONE at $(date) ==="
