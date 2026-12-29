"""Score all 4 Phase 2 Hard-Stop Pass/Fail Bars across matched arms (A_mm_carried, C2_mm_reset, C1_mm_stateless).

Computes exact paired doc-level 1,000x bootstrap 95% CIs for:
  - Bar 1: Per-Modality Carry (`eval_carry >= +0.005` AND paired `delta_carry (C2_native - A_carried) >= +0.005`, 95% CI > 0)
           and `delta_vs_C1 (C1_stateless - A_carried)` across Text (Phil/FW/ArXiv), Audio-In, Speech-Out, Video+Audio.
  - Bar 2: Modality-Matched Cross-Modal Swap (`swap - self >= +0.005`, 95% CI > 0).
  - Bar 3: Trained-Gate Non-Regression (Chat NLL <= +0.05, ASR WER <= +0.5%, TTS audio_loss <= +0.02, VQA Acc >= -1.0 pp).
  - Bar 4: Streaming Bounded-KV Verification (`Lfm3BoundedKVStreamer`, BOS+512 pre-RoPE K cache).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def paired_bootstrap_ci(
    diff: np.ndarray,
    work_ids: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    arr = np.asarray(diff, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    mean = float(arr.mean())
    if work_ids is None or len(work_ids) != len(diff):
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = arr[idx].mean(axis=1)
    else:
        w = np.asarray(work_ids)[np.isfinite(diff)]
        uniq = np.unique(w)
        groups = [arr[w == u] for u in uniq]
        if all(len(g) == 1 for g in groups):
            idx = rng.integers(0, n, size=(n_boot, n))
            boots = arr[idx].mean(axis=1)
        else:
            n_w = len(groups)
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                pick = rng.integers(0, n_w, size=n_w)
                boots[b] = np.concatenate([groups[p] for p in pick]).mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": mean, "ci_lo": float(lo), "ci_hi": float(hi), "n": int(n)}


def main() -> None:
    p = argparse.ArgumentParser(description="Score Phase 2 4-Bar Gate Verdict across A, C2, C1.")
    p.add_argument("--run-root", type=Path, required=True, help="Dir containing A_mm_carried, C2_mm_reset, C1_mm_stateless")
    p.add_argument("--phil-work-ids", type=Path, default=Path("/mnt/organos/runs/lfm3_omni_p0/philosophy_ethics_val_work_ids.npy"))
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    res_a = json.loads((args.run_root / "A_mm_carried" / "results.json").read_text())
    res_c2 = json.loads((args.run_root / "C2_mm_reset" / "results.json").read_text())
    res_c1 = json.loads((args.run_root / "C1_mm_stateless" / "results.json").read_text())
    phil_wids = np.load(args.phil_work_ids) if args.phil_work_ids.exists() else None

    domains = ["text_philosophy", "text_fineweb", "text_arxiv_ood", "audio_in", "speech_out", "video_audio"]
    bar1_bar2_summary: dict[str, Any] = {}

    print("=" * 108)
    print("PHASE 2 — BAR 1 (PER-MODALITY CARRY) & BAR 2 (MODALITY-MATCHED SWAP)")
    print("=" * 108)
    print(f"{'Domain':16s} | {'eval_carry(A) [95% CI]':26s} | {'Δ_carry(C2-A) [95% CI]':26s} | {'Δ_vs_C1 [95% CI]':22s} | {'swap(A) [95% CI]':24s}")
    print("-" * 108)

    for dom in domains:
        da = res_a["bar1_bar2"][dom]
        dc2 = res_c2["bar1_bar2"][dom]
        dc1 = res_c1["bar1_bar2"][dom]
        wids = phil_wids if dom == "text_philosophy" else None

        # Native A = per_doc_loss_self; Native C2 = per_doc_loss_reset; Native C1 = per_doc_loss_reset
        loss_a = np.asarray(da["per_doc_loss_self"], dtype=np.float64)
        loss_c2 = np.asarray(dc2["per_doc_loss_reset"], dtype=np.float64)
        loss_c1 = np.asarray(dc1["per_doc_loss_reset"], dtype=np.float64)

        d_c2_a = paired_bootstrap_ci(loss_c2 - loss_a, work_ids=wids)
        d_c1_a = paired_bootstrap_ci(loss_c1 - loss_a, work_ids=wids)
        ec = da["eval_carry_s24"]
        sw = da["swap_penalty_s24"]

        bar1_pass = bool(ec["mean"] >= 0.005 and ec["ci_lo"] > 0.0 and d_c2_a["mean"] >= 0.005 and d_c2_a["ci_lo"] > 0.0)
        bar2_pass = bool(sw["mean"] >= 0.005 and sw["ci_lo"] > 0.0)

        bar1_bar2_summary[dom] = {
            "eval_carry_A": ec,
            "delta_carry_C2_minus_A": d_c2_a,
            "delta_vs_C1": d_c1_a,
            "swap_A": sw,
            "swap_at_1024_A": da.get("swap_at_1024_penalty_s24"),
            "gain_native_A": da["gain_raw_s24"],
            "gain_native_C2": paired_bootstrap_ci(np.asarray(dc2["per_doc_loss_zero"]) - loss_c2, work_ids=wids),
            "gain_native_C1": paired_bootstrap_ci(np.asarray(dc1["per_doc_loss_zero"]) - loss_c1, work_ids=wids),
            "pass_bar1": bar1_pass,
            "pass_bar2": bar2_pass,
        }
        print(
            f"{dom:16s} | {ec['mean']:+.5f} [{ec['ci_lo']:+.5f},{ec['ci_hi']:+.5f}] | "
            f"{d_c2_a['mean']:+.5f} [{d_c2_a['ci_lo']:+.5f},{d_c2_a['ci_hi']:+.5f}] | "
            f"{d_c1_a['mean']:+.5f} [{d_c1_a['ci_lo']:+.5f},{d_c1_a['ci_hi']:+.5f}] | "
            f"{sw['mean']:+.5f} [{sw['ci_lo']:+.5f},{sw['ci_hi']:+.5f}]"
        )

    print("\n" + "=" * 108)
    print("PHASE 2 — BAR 3 (TRAINED-GATE NON-REGRESSION on A_mm_carried)")
    print("=" * 108)
    b3 = res_a["bar3_non_regression"]
    print(json.dumps(b3, indent=2))

    print("\n" + "=" * 108)
    print("PHASE 2 — BAR 4 (Q4 STREAMING BOUNDED-KV BOS+512 on A_mm_carried vs C2_mm_reset)")
    print("=" * 108)
    bar4_summary: dict[str, Any] = {}
    b4a = res_a.get("bar4_streaming_kv", {})
    b4c2 = res_c2.get("bar4_streaming_kv", {})
    for dom in ["text_philosophy", "text_arxiv_ood", "audio_in", "speech_out", "video_audio"]:
        if dom not in b4a:
            continue
        va = b4a[dom]
        vc2 = b4c2.get(dom, {})
        d_s13 = (
            paired_bootstrap_ci(
                np.asarray(vc2["per_doc_s13_reset"]) - np.asarray(va["per_doc_s13_carried"])
            )
            if "per_doc_s13_reset" in vc2
            else None
        )
        bar4_summary[dom] = {
            "kv_caps": va["kv_caps"],
            "s13_carry_A": va["s13_carry"],
            "s13_gain_A": va["s13_gain"],
            "s23_evicted_carry_A": va["s23_evicted_carry"],
            "s23_evicted_gain_A": va["s23_evicted_gain"],
            "s13_delta_C2_reset_minus_A_carried": d_s13,
        }
        print(
            f"  {dom:16s} | caps={va['kv_caps']} | s13_carry={va['s13_carry']['mean']:+.5f} "
            f"[{va['s13_carry']['ci_lo']:+.5f},{va['s13_carry']['ci_hi']:+.5f}] | "
            f"s23_evict_carry={va['s23_evicted_carry']['mean']:+.5f} | "
            f"s13_gain={va['s13_gain']['mean']:+.5f}"
        )

    out_payload = {
        "bar1_bar2": bar1_bar2_summary,
        "bar3": b3,
        "bar4": bar4_summary,
        "gates_A": res_a["site_gates"],
        "gates_C2": res_c2["site_gates"],
        "gates_C1": res_c1["site_gates"],
    }
    out_p = args.out_json or (args.run_root / "phase2_gate_verdict.json")
    out_p.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved gate verdict -> {out_p}")


if __name__ == "__main__":
    main()
