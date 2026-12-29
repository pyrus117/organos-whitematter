#!/usr/bin/env bash
# Detached Step 7-Diag runner: 25-min decay-to-zero (min_lr_ratio=0.0) branch from Step 7's 450M ckpt_pre_decay.pt.
set -euo pipefail

cd /mnt/organos/repo
export PYTHONPATH=src
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1

RUN="step7_diag_cooldown_zero_50m"

echo "=== Organos Step 7-Diag (50M Decay-to-Zero from 450M ckpt_pre_decay.pt) started at $(date) ==="

if [ -f "/mnt/organos/runs/${RUN}/results.json" ]; then
  echo "Skipping ${RUN} (already finished)"
else
  /root/venv/bin/python scripts/train.py \
    --config "configs/${RUN}.json" \
    --data-dir /mnt/organos/data \
    --out "/mnt/organos/runs/${RUN}" \
    --seed 0
fi

echo "=== FINAL STEP 7-DIAG SUMMARY ($(date)) ==="
/root/venv/bin/python - <<'PY'
import json, torch
from pathlib import Path
from organos.config import load_config
from organos.data import eval_starts, open_stream, sample_batch
from organos.model import build_model

run = "step7_diag_cooldown_zero_50m"
run_dir = Path(f"/mnt/organos/runs/{run}")
r = json.load(open(run_dir / "results.json"))
r7 = json.load(open("/mnt/organos/runs/step7_loop_hybrid_l0_local_global_qkgain_500m/results.json"))
r7a = json.load(open("/mnt/organos/runs/step7a_loop_hybrid_l0_local_global_qkgain_200m/results.json"))

loss = r["final_val_loss"]
print(
    f"{run}: final={loss:.5f} nats (Δstep7={loss - r7['final_val_loss']:+.5f}, "
    f"Δ7A_200m={loss - r7a['final_val_loss']:+.5f}) exact_bpb={r['final_val_bpb']:.4f} "
    f"wall={r['wall_s']/60:.1f}m tok/s={r['tokens_per_sec']:.0f} skips={r.get('nonfinite_grad_skips', 0)}"
)
print(
    f"  limbic: live={r.get('live_node_share', 0):.2f} fire={r.get('fire_rate', 0):.4f} "
    f"Δno_theme={r.get('theme_ablation_delta', 0):+.4f} qk_max={r.get('qk_gain_max', 0):.3f} "
    f"||head||_2={r.get('head_weight_norm', 0):.1f}"
)
print("  cooldown curve (branch_step, total_M, nats, bpb, Δth, ||head||_2):")
for h in r.get("val_history", []):
    tot_m = 449.99 + h["tokens"] / 1e6
    print(
        f"    step={h['step']:4d}  {tot_m:6.2f}M  nats={h['val_loss']:.5f}  "
        f"bpb={h['val_bpb']:.4f}  Δth={h.get('theme_ablation_delta', 0):+.4f}  "
        f"||head||={h.get('head_weight_norm', 0):.1f}"
    )

ck = torch.load(run_dir / "ckpt.pt", map_location="cpu", weights_only=False)
sd = ck["model"]
cfg = load_config(f"configs/{run}.json")
device = torch.device("cuda")
m = build_model(cfg.model, seed=0).to(device)
m.load_state_dict(sd)
m.eval()
vs = open_stream("/mnt/organos/data/val.bin", dtype="uint16")
starts = eval_starts(len(vs), cfg.model.ctx, 16 * cfg.model.ctx)
x, _ = sample_batch(vs, starts, cfg.model.ctx, device)
stats = {"gt15": 0, "tot": 0, "rmax": 0.0, "rstd": 0.0}
def _hk(_m, _i, out, st=stats):
    a = out.detach().float().abs()
    st["gt15"] += int((a > 15.0).sum().item())
    st["tot"] += int(a.numel())
    st["rmax"] = max(st["rmax"], float(a.max().item()))
    st["rstd"] = float(out.detach().float().std().item())
h = m.head.register_forward_hook(_hk)
with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    m(x, compute_aux=False)
h.remove()
print(
    f"  norms: ||head||={sd['head.weight'].float().norm():.1f} ||embed||={sd['embed.weight'].float().norm():.1f} "
    f"||b2.qkv||={sd['blocks.2.attn.qkv.weight'].float().norm():.2f} "
    f"gate_bias={sd['loop_gate_bias'].float().mean():.3f}"
)
print(
    f"  raw logits: std={stats['rstd']:.2f} max|raw|={stats['rmax']:.2f} "
    f"share>|15|={100*stats['gt15']/stats['tot']:.4f}%"
)
PY

echo "=== Organos Step 7-Diag ALL DONE at $(date) ==="
