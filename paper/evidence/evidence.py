#!/usr/bin/env python3
"""Build and verify the evidence behind paper/FINDINGS_DRAFT.md.

Every number in the draft must come from this script. It reads the primary result files,
computes the derived values, checks that numbers quoted from result notes still appear in
those notes, and writes:

  paper/evidence/findings_verified.json one entry per number: value as printed, source, kind
  paper/evidence/tables.md              the tables the draft includes verbatim

Usage (from the repo root):
  python3 paper/evidence/evidence.py                         build + verify
  python3 paper/evidence/evidence.py --check-draft FILE      also check that every number in
                                                             FILE is a verified claim

Kinds: json = read from a result file; derived = computed here from json or text values;
text = quoted from a note and found there; record = from a session or memory record that
this script cannot re-read (the draft must label these as not re-verified).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "paper" / "evidence"
W = ROOT / "notes" / "wm_v1_results"
Z = EV / "sources" / "z440_wm_runs"
S50 = EV / "sources" / "wm50m_20b"
G11 = EV / "sources" / "gap11_50m_ablation"
KV_BENCH = EV / "sources" / "kv_inference_bench.json"
EXT = EV / "sources" / "external"
TERN_ANALYSIS = (
    EXT / "ternlimbic1_analysis.json"
    if (EXT / "ternlimbic1_analysis.json").exists()
    else Path.home() / "Projects/organos-wm-v2-ternlimbic1/notes/ternlimbic1_analysis.json"
)
# Prefer bundled self-contained copies inside paper/evidence/sources/external/ so fresh clones verify offline.
_VAULT_NOTE = "experiments/hyper-router llm - Organos-350M 2B tranche.md"
VAULT_350M = next(
    (
        c
        for c in (
            EXT / "organos_350m_2b_tranche.md",
            Path.home() / "Projects/study/neural-vault" / _VAULT_NOTE,
            Path.home() / "Projects/neural-vault" / _VAULT_NOTE,
        )
        if c.exists()
    ),
    EXT / "organos_350m_2b_tranche.md",
)
POSTTRAIN = EXT if (EXT / "step10_stages0_to_2_results_2026-11-28.md").exists() else Path.home() / "Projects/organos-posttrain/notes"
PREREG_350M = EXT / "PREREG_organos_350m.md"

CLAIMS: dict[str, dict] = {}
FAILURES: list[str] = []


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_json(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"missing source file: {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        sys.exit(f"cannot parse {path}: {exc}")


def put(name: str, value: str, source: str, kind: str, detail: str = "") -> str:
    if name in CLAIMS:
        sys.exit(f"duplicate claim name: {name}")
    CLAIMS[name] = {"value": value, "source": source, "kind": kind, "detail": detail}
    return value


def normalise(text: str) -> str:
    return text.replace("−", "-").replace("`", "").replace("*", "")


def text_claim(name: str, literal: str, path: Path, detail: str = "") -> str:
    """A number quoted from a note. Fails if the note no longer contains it."""
    if not path.exists():
        FAILURES.append(f"{name}: source file missing: {path}")
    elif normalise(literal) not in normalise(path.read_text()):
        FAILURES.append(f"{name}: '{literal}' not found in {rel(path)}")
    return put(name, literal, rel(path), "text", detail)


def git_text_claim(name: str, literal: str, ref: str, path: str, detail: str = "") -> str:
    """A number quoted from a file that lives on another git branch."""
    import subprocess

    try:
        shown = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{ref}:{path}"], capture_output=True, text=True, check=True
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        FAILURES.append(f"{name}: cannot read {ref}:{path}: {exc}")
        shown = ""
    if shown and normalise(literal) not in normalise(shown):
        FAILURES.append(f"{name}: '{literal}' not found in {ref}:{path}")
    return put(name, literal, f"git branch {ref}: {path}", "text", detail)


def f4(x: float) -> str:
    return f"{x:.4f}"


def d4(x: float) -> str:
    return f"{x:+.4f}"


def pct(x: float) -> str:
    return f"{x:+.1f}%"


def kilo(x: float) -> str:
    return f"{x / 1000:.1f}k"


def mega(x: float) -> str:
    return f"{x / 1e6:.2f}M"


# ----------------------------------------------------------------------------- 85M campaign
def build_wm85() -> None:
    src4 = "notes/wm_v1_results/round4_262m"
    ctrl = load_json(W / "round4_262m/results_r3_control.json")
    apex = load_json(W / "round4_262m/results_r3b_apex_cyclic_lif.json")
    ff = load_json(W / "round4_262m/results_r3_ff_critical_lif.json")
    for tag, run in (("ctrl", ctrl), ("apex", apex), ("ff", ff)):
        put(f"wm85_params_{tag}", mega(run["params"]["total"]), src4, "json", "params.total")
        put(f"wm85_262_{tag}", f4(run["final_val"]["mean_5dom"]), src4, "json", "final_val.mean_5dom at 262.1M tokens")
        put(f"wm85_131_{tag}", f4(run["equal_token_eval"]["mean_5dom"]), src4, "json", "equal_token_eval.mean_5dom at 131.1M tokens")
        put(f"wm85_speed_{tag}", kilo(run["tok_per_sec"]), src4, "json", "tok_per_sec")
    put("wm85_size", f"{ctrl['params']['total'] / 1e6:.0f}M", src4, "derived", "nominal model size, from the control's params.total")
    put("wm85_tokens_final", f"{ctrl['final_tokens'] / 1e6:.1f}M", src4, "json", "final_tokens")
    put("wm85_tokens_mid", f"{ctrl['train_cfg']['equal_token_mark'] / 1e6:.1f}M", src4, "json", "train_cfg.equal_token_mark")
    for tag, run in (("apex", apex), ("ff", ff)):
        put(f"wm85_262_d_{tag}", d4(run["final_val"]["mean_5dom"] - ctrl["final_val"]["mean_5dom"]), src4, "derived", "arm minus control")
        put(f"wm85_131_d_{tag}", d4(run["equal_token_eval"]["mean_5dom"] - ctrl["equal_token_eval"]["mean_5dom"]), src4, "derived", "arm minus control")
        put(f"wm85_speed_pct_{tag}", pct(100 * (run["tok_per_sec"] / ctrl["tok_per_sec"] - 1)), src4, "derived", "tok/s vs control")
        put(f"wm85_wall_pct_{tag}", pct(100 * (run["train_wall_sec"] / ctrl["train_wall_sec"] - 1)), src4, "derived", "train wall time vs control")
        put(f"wm85_noslow_{tag}", d4(run["ablation_no_limbic_slow"]["mean_5dom"] - run["final_val"]["mean_5dom"]), src4, "derived", "loss with slow Limbic state removed at eval, minus normal loss")
        for dom in ("philosophy", "books"):
            ec = run["eviction_carry"][dom]
            put(f"wm85_carry_{tag}_{dom}", d4(ec["eval_carry"]), src4, "json", "eviction_carry.eval_carry")
            put(f"wm85_swap_{tag}_{dom}", d4(ec["swap_penalty"]), src4, "json", "eviction_carry.swap_penalty")
    put("wm85_carry_ndocs", str(apex["eviction_carry"]["philosophy"]["n_docs"]), src4, "json", "eviction_carry.n_docs")
    for dom in ("fineweb", "philosophy", "code", "math", "books"):
        put(f"wm85_262_dom_{dom}", d4(apex["final_val"][dom] - ctrl["final_val"][dom]), src4, "derived", "apex minus control, per domain")
    put("wm85_seed", str(ctrl["train_cfg"]["seed"]), src4, "json", "train_cfg.seed (same in every 85M run)")
    put("wm85_evict_frac", f"{100 * apex['cfg']['kv_evict_train_frac']:.0f}%", src4, "json", "cfg.kv_evict_train_frac in the WhiteMatter arms; 0 in the control")

    # 78.6M-token round (fixed 2,400 steps)
    src3 = "notes/wm_v1_results/round3a + round3b"
    c3 = load_json(W / "round3a/results_r3_control.json")
    a3 = load_json(W / "round3b/results_r3b_apex_cyclic_lif.json")
    lin_cyc = load_json(W / "round3a/results_r3_cyclic_deeplimbic.json")
    ff_lif = load_json(W / "round3a/results_r3_ff_critical_lif.json")
    ff_lin = load_json(W / "round3a/results_r3_ff_deeplimbic.json")
    put("wm85_tokens_r3", f"{c3['final_tokens'] / 1e6:.1f}M", src3, "json", "final_tokens")
    put("wm85_786_ctrl", f4(c3["final_val"]["mean_5dom"]), src3, "json", "final_val.mean_5dom")
    put("wm85_786_apex", f4(a3["final_val"]["mean_5dom"]), src3, "json", "final_val.mean_5dom")
    put("wm85_786_d_apex", d4(a3["final_val"]["mean_5dom"] - c3["final_val"]["mean_5dom"]), src3, "derived", "cyclic + gated-LIF minus control")
    put("wm85_786_d_lincyc", d4(lin_cyc["final_val"]["mean_5dom"] - c3["final_val"]["mean_5dom"]), src3, "derived", "cyclic + linear Limbic minus control")
    put("wm85_786_d_fflif", d4(ff_lif["final_val"]["mean_5dom"] - c3["final_val"]["mean_5dom"]), src3, "derived", "feed-forward + gated-LIF minus control")
    put("wm85_786_d_fflin", d4(ff_lin["final_val"]["mean_5dom"] - c3["final_val"]["mean_5dom"]), src3, "derived", "feed-forward + linear Limbic minus control")
    put("wm85_lif_vs_lin_ff", d4(ff_lif["final_val"]["mean_5dom"] - ff_lin["final_val"]["mean_5dom"]), src3, "derived", "gated-LIF minus linear, feed-forward trunk")
    put("wm85_lif_vs_lin_cyc", d4(a3["final_val"]["mean_5dom"] - lin_cyc["final_val"]["mean_5dom"]), src3, "derived", "gated-LIF minus linear, cyclic trunk")

    # 15-minute equal-wall-clock rounds (1, 2a, 2b): control against the best other arm
    for rnd, ctrl_file in (("round1", "results_control.json"), ("round2a", "results_r2_control_fixed.json"), ("round2b", "results_r2b_control_ds3.json")):
        c = load_json(W / rnd / ctrl_file)
        others = []
        for path in sorted((W / rnd).glob("results_*.json")):
            if path.name == ctrl_file:
                continue
            run = load_json(path)
            others.append((run["final_val"]["mean_5dom"], path.stem.replace("results_", "")))
        best_loss, best_arm = min(others)
        src = f"notes/wm_v1_results/{rnd}"
        put(f"wm85_{rnd}_ctrl", f4(c["final_val"]["mean_5dom"]), src, "json", "control final_val.mean_5dom after 15 minutes")
        put(f"wm85_{rnd}_best", f4(best_loss), src, "json", f"best other arm after 15 minutes: {best_arm}")
        put(f"wm85_{rnd}_d", d4(best_loss - c["final_val"]["mean_5dom"]), src, "derived", f"{best_arm} minus control")
        put(f"wm85_{rnd}_narms", str(len(others)), src, "json", "number of non-control arms in the round")
    put("wm85_wall_minutes", f"{c3['train_cfg']['wall_clock_minutes']:.0f}", src3, "json", "train_cfg.wall_clock_minutes")
    n_runs = len(list(W.glob("round*/results_*.json")))
    put("wm85_n_runs", str(n_runs), "notes/wm_v1_results", "json", "count of results_*.json files, rounds 1 to 4")

    prereg = ROOT / "PREREG_whitematter_v1.md"
    text_claim("wm85_bar_wall", "0.010", prereg, "registered equal-wall-clock bar, nats")
    text_claim("wm85_bar_token", "0.020", prereg, "registered equal-token bar, nats")
    text_claim("wm85_bar_token_at", "150M", prereg, "token count named by the equal-token bar")
    text_claim("wm85_bar_carry", "+0.005", prereg, "registered eval_carry bar")
    text_claim("wm85_bar_swap", "+0.002", prereg, "registered swap_penalty bar")
    text_claim("wm85_kv_cut", "58.3%", W / "FINAL_CAMPAIGN_REPORT.md", "designed KV cache reduction, 5 shared channels")


# ----------------------------------------------------------------------------- 250M runs
def build_wm250() -> None:
    src = "paper/evidence/sources/z440_wm_runs/scale250m_500mtok"
    ctrl = load_json(Z / "scale250m_500mtok/results_control_250m_64exp.json")
    a64 = load_json(Z / "scale250m_500mtok/results_apex_250m_64exp.json")
    a16 = load_json(Z / "scale250m_500mtok/results_apex_250m_16exp.json")
    put("wm250_tokens", f"{ctrl['final_tokens'] / 1e6:.0f}M", src, "json", "final_tokens")
    put("wm250_size", f"{a64['params']['total'] / 1e6:.0f}M", src, "derived", "nominal model size, from the 64-expert WhiteMatter arm's params.total")
    put("wm250_mid_tokens", "250M", src, "derived", "half of final_tokens: the midpoint evaluation")
    put("wm250_gran_d", d4(a64["final_val"]["mean_5dom"] - a16["final_val"]["mean_5dom"]), src, "derived", "64-expert arm minus 16-expert arm")
    plan = ROOT / "notes/scale250m_finer_grained_moe_plan_2026-12-09.md"
    text_claim("p250_gate_win", "0.020", plan, "plan gate: WhiteMatter arm must beat the control by this margin at 500M tokens")
    text_claim("p250_gate_carry", "+0.020", plan, "plan gate: eval_carry after a KV wipe")
    text_claim("p250_gate_parity2", "0.5%", plan, "plan gate: 2-pass cyclic vs exact autoregressive perplexity gap")
    text_claim("p250_gate_parity6", "0.15%", plan, "plan gate: 6-pass gap")
    text_claim("p250_gate_gran", "0.015", plan, "plan gate: 64 experts must beat 16 experts by this margin")
    text_claim("p250_gate_bd3", "+0.25", plan, "plan gate: block diffusion within this margin of autoregressive")
    for tag, run in (("ctrl", ctrl), ("a64", a64), ("a16", a16)):
        put(f"wm250_params_{tag}", mega(run["params"]["total"]), src, "json", "params.total")
        put(f"wm250_final_{tag}", f4(run["final_val"]["mean_5dom"]), src, "json", "final_val.mean_5dom at 500M tokens")
        put(f"wm250_mid_{tag}", f4(run["midpoint_eval"]["mean_5dom"]), src, "json", "midpoint_eval.mean_5dom at 250M tokens")
        put(f"wm250_speed_{tag}", f"{run['tok_per_sec']:,.0f}", src, "json", "tok_per_sec")
        put(f"wm250_vram_{tag}", f"{run['peak_vram_mib'] / 1024:.1f} GiB", src, "json", "peak_vram_mib during training")
    for tag, run in (("a64", a64), ("a16", a16)):
        put(f"wm250_final_d_{tag}", d4(run["final_val"]["mean_5dom"] - ctrl["final_val"]["mean_5dom"]), src, "derived", "arm minus 64-expert control")
        put(f"wm250_mid_d_{tag}", d4(run["midpoint_eval"]["mean_5dom"] - ctrl["midpoint_eval"]["mean_5dom"]), src, "derived", "arm minus 64-expert control, 250M tokens")
        put(f"wm250_speed_pct_{tag}", pct(100 * (run["tok_per_sec"] / ctrl["tok_per_sec"] - 1)), src, "derived", "tok/s vs control")
        put(f"wm250_wall_pct_{tag}", pct(100 * (run["train_wall_sec"] / ctrl["train_wall_sec"] - 1)), src, "derived", "train wall time vs control")
        put(f"wm250_vram_pct_{tag}", pct(100 * (run["peak_vram_mib"] / ctrl["peak_vram_mib"] - 1)), src, "derived", "peak training VRAM vs control")
        put(f"wm250_noslow_{tag}", d4(run["ablation_no_limbic_slow"]["mean_5dom"] - run["final_val"]["mean_5dom"]), src, "derived", "loss with slow Limbic state removed at eval, minus normal loss")
        put(f"wm250_parity2_{tag}", f"{run['ar_parity']['rel_ppl_gap_pct']:.2f}%", src, "json", "ar_parity.rel_ppl_gap_pct, 2-pass cyclic vs exact autoregressive")
        put(f"wm250_parity6_{tag}", f"{run['ar_parity']['rel_ppl_gap6_pct']:.2f}%", src, "json", "ar_parity.rel_ppl_gap6_pct, 6-pass")
        for dom in ("philosophy", "books"):
            ec = run["eviction_carry_512"][dom]
            put(f"wm250_carry_{tag}_{dom}", d4(ec["eval_carry"]), src, "json", "eviction_carry_512.eval_carry")
            put(f"wm250_swap_{tag}_{dom}", d4(ec["swap_penalty"]), src, "json", "eviction_carry_512.swap_penalty")
    put("wm250_carry_ndocs", str(a64["eviction_carry_512"]["philosophy"]["n_docs"]), src, "json", "eviction_carry_512.n_docs")
    for dom in ("fineweb", "philosophy", "code", "math", "books"):
        put(f"wm250_dom_{dom}", d4(a64["final_val"][dom] - ctrl["final_val"][dom]), src, "derived", "64-expert WhiteMatter arm minus 64-expert control, per domain")
    put("wm250_seed", str(ctrl["train_cfg"]["seed"]), src, "json", "train_cfg.seed (same in every 250M run)")
    put("wm250_experts_ctrl", f"{ctrl['cfg']['wide_n_experts']} experts, top-{ctrl['cfg']['wide_top_k']}", src, "json", "cfg.wide_n_experts / wide_top_k of the control")
    put("wm250_experts_a16", f"{a16['cfg']['wide_n_experts']} experts, top-{a16['cfg']['wide_top_k']}", src, "json", "cfg.wide_n_experts / wide_top_k of the 16-expert arm")

    src2 = "paper/evidence/sources/z440_wm_runs/phase2_wartfix_80mtok"
    ffm = load_json(Z / "phase2_wartfix_80mtok/results_ff_250m_16exp.json")
    mid2 = load_json(Z / "phase2_wartfix_80mtok/results_apex_250m_16exp_mid2_w4.json")
    put("ff250_tokens", f"{ffm['final_tokens'] / 1e6:.0f}M", src2, "json", "final_tokens")
    put("ff250_params", mega(ffm["params"]["total"]), src2, "json", "params.total, feed-forward WhiteMatter arm")
    put("mid2_params", mega(mid2["params"]["total"]), src2, "json", "params.total, cyclic comparison arm")
    put("ff250_final", f4(ffm["final_val"]["mean_5dom"]), src2, "json", "final_val.mean_5dom")
    put("mid2_final", f4(mid2["final_val"]["mean_5dom"]), src2, "json", "final_val.mean_5dom")
    put("ff250_d", d4(ffm["final_val"]["mean_5dom"] - mid2["final_val"]["mean_5dom"]), src2, "derived", "feed-forward arm minus cyclic arm")
    put("ff250_param_gap", pct(100 * (mid2["params"]["total"] / ffm["params"]["total"] - 1)), src2, "derived", "cyclic arm parameter count vs feed-forward arm")

    text_claim("kv_cut_1b", "56.25%", ROOT / "tests/test_wm1b_presets.py", "designed KV cache reduction, 7 of 16 channels")
    text_claim("kv_bytes_wm_1b", "7.0 KiB", ROOT / "tests/test_wm1b_presets.py", "designed bf16 KV bytes per token, organos_wm_1b")
    text_claim("kv_bytes_ctrl_1b", "16.0 KiB", ROOT / "tests/test_wm1b_presets.py", "designed bf16 KV bytes per token, control_wm_1b")
    text_claim("params_1b", "988.7M", ROOT / "STORIES.md", "organos_wm_1b total parameters")


# ----------------------------------------------------------------------------- long context
def build_long_context() -> None:
    src = "paper/evidence/sources/z440_wm_runs"
    runs = {
        "cyc2m": load_json(Z / "derisk_long_ctx/results_derisk_16exp_rope2m.json"),
        "cyc50k": load_json(Z / "derisk_long_ctx/results_derisk_16exp_rope50k.json"),
        "ff2m": load_json(Z / "pre1b_ff_long_ctx/results_derisk_16exp_rope2m.json"),
    }
    for tag, run in runs.items():
        pp = run["eval"]["per_position_16k"]
        put(f"lc_gain_{tag}", d4(pp["mean_gain_nats"]), src, "json", "eval.per_position_16k.mean_gain_nats")
        put(f"lc_ci_{tag}", f"[{pp['ci95_low']:+.4f}, {pp['ci95_high']:+.4f}]", src, "json", "eval.per_position_16k.ci95_low / ci95_high")
        put(f"lc_frac_{tag}", f"{round(pp['frac_docs_improved'] * pp['n_docs'])}/{pp['n_docs']}", src, "derived", "docs improved / docs")
        accs = [run["eval"]["passkey"][f"depth_{d}"]["token_acc"] for d in (4096, 8192, 16384)]
        put(f"lc_passkey_{tag}", " / ".join(f"{100 * a:.1f}%" for a in accs), src, "json", "eval.passkey.depth_*.token_acc at 4K / 8K / 16K")
        # The `stages` summary of the RoPE-50,000 file lacks its 8K stage, so count tokens from the
        # logged history: last step x tokens per step (taken from any stage that is summarised).
        any_stage = next(iter(run["stages"].values()))
        tok = run["history"][-1]["step"] * (any_stage["tokens"] / any_stage["steps"])
        put(f"lc_tokens_{tag}", f"{tok / 1e6:.0f}M", src, "derived", "history last step x tokens per step, 8K + 16K fine-tune")
        put(f"lc_rope_{tag}", f"{run['rope_base']:,.0f}", src, "json", "rope_base")
        put(f"lc_val2k_{tag}", f4(run["eval"]["val_2k"]["mean_5dom"]), src, "json", "eval.val_2k.mean_5dom after the fine-tune")
    any_run = runs["cyc2m"]["eval"]
    put("lc_ndocs", str(any_run["per_position_16k"]["n_docs"]), src, "json", "eval.per_position_16k.n_docs")
    put("lc_passkey_trials", str(any_run["passkey"]["depth_4096"]["n_trials"]), src, "json", "eval.passkey.depth_4096.n_trials")
    stage_lens = sorted({s["seq_len"] for s in runs["cyc2m"]["stages"].values()})
    put("ctx_stages", " and ".join(f"{n // 1024}K" for n in stage_lens), src, "json", "stages.*.seq_len")
    put("ctx_passkey", " / ".join(f"{int(k.split('_')[1]) // 1024}K" for k in any_run["passkey"]), src, "json", "eval.passkey depth keys")
    put("ctx_train", "2K", "paper/evidence/sources/z440_wm_runs/scale250m_500mtok", "json", "cfg.seq_len = 2048 in the 217M runs")


# ----------------------------------------------------------------------------- criticality
def build_criticality() -> None:
    entries: list[dict] = []

    def take(probe: dict | None) -> None:
        if not probe or "lif_spike_criticality" not in probe:
            return
        spike = probe["lif_spike_criticality"]
        entries.append({
            "sigma_cond": spike["branching_sigma_cond"], "sigma_mr": spike["branching_sigma_mr"],
            "tau": spike["powerlaw_tau"], "fire": probe["lif_fire_rate_mean"], "psd_z": probe["psd_alpha_z"],
        })

    for path in sorted(W.glob("round*/results_*.json")):
        take(load_json(path).get("criticality_probe"))
    for path in sorted(Z.glob("*/results_*.json")):
        run = load_json(path)
        take(run.get("criticality_probe"))
        for probe in (run.get("eval", {}).get("limbic_criticality", {}) or {}).values():
            if isinstance(probe, dict):
                take(probe)
    if not entries:
        sys.exit("no criticality probe entries found")
    src = "notes/wm_v1_results + paper/evidence/sources/z440_wm_runs"

    def span(key: str, digits: int) -> str:
        vals = [e[key] for e in entries]
        return f"{min(vals):.{digits}f} to {max(vals):.{digits}f}"

    put("crit_n", str(len(entries)), src, "json", "number of probe measurements with lif_spike_criticality")
    put("crit_model_sigma_cond", span("sigma_cond", 4), src, "json", "lif_spike_criticality.branching_sigma_cond, min to max")
    put("crit_model_sigma_mr", span("sigma_mr", 4), src, "json", "lif_spike_criticality.branching_sigma_mr, min to max")
    put("crit_model_tau", span("tau", 3), src, "json", "lif_spike_criticality.powerlaw_tau, min to max")
    put("crit_model_fire", span("fire", 2), src, "json", "lif_fire_rate_mean, min to max")
    put("crit_model_psd_z", span("psd_z", 2), src, "json", "psd_alpha_z, min to max")

    null = load_json(EV / "criticality_null_output.json")
    nsrc = "paper/evidence/criticality_null_output.json"
    s = null["summary"]
    put("crit_null_n", str(s["n_leaky_surrogate_runs"]), nsrc, "json", "surrogate runs: independent leaky units, no interaction")
    put("crit_null_sigma_cond", f"{s['leaky_sigma_cond_range'][0]:.4f} to {s['leaky_sigma_cond_range'][1]:.4f}", nsrc, "json", "summary.leaky_sigma_cond_range")
    put("crit_null_sigma_mr", f"{s['leaky_sigma_mr_range'][0]:.4f} to {s['leaky_sigma_mr_range'][1]:.4f}", nsrc, "json", "summary.leaky_sigma_mr_range")
    put("crit_null_tau", f"{s['leaky_tau_range'][0]:.3f} to {s['leaky_tau_range'][1]:.3f}", nsrc, "json", "summary.leaky_tau_range")
    lo, hi = (f"{x:.2f}" for x in s["leaky_psd_alpha_range"])
    put("crit_null_psd", lo if lo == hi else f"{lo} to {hi}", nsrc, "json", "summary.leaky_psd_alpha_range")
    put("crit_null_fire", f"{null['config']['fire_fraction']:.2f}", nsrc, "json", "config.fire_fraction")
    put("crit_null_fire_pct", f"{100 * null['config']['fire_fraction']:.0f}%", nsrc, "json", "config.fire_fraction as a percentage")
    put("crit_null_units", str(null["config"]["n_units"]), nsrc, "json", "config.n_units")
    plan = ROOT / "notes/scale250m_finer_grained_moe_plan_2026-12-09.md"
    text_claim("crit_claim_sigma", "1.00", plan, "branching ratio the notes describe as critical")
    text_claim("crit_claim_tau", "1.5\u20131.7", plan, "avalanche exponent range the notes describe as critical")


# ----------------------------------------------------------------------------- 110M / 350M
def build_tpu() -> None:
    src = "paper/evidence/sources/gate2_110m_evals.json"
    g2 = load_json(EV / "sources" / "gate2_110m_evals.json")
    flat, hyb = g2["gate2_110m_flat_s0"], g2["gate2_110m_hybrid_s0"]

    def at(events: list[dict], step: int) -> dict:
        hits = [e for e in events if e["step"] == step]
        if len(hits) != 1:
            sys.exit(f"expected one eval event at step {step}, found {len(hits)}")
        return hits[0]

    f_eq, h_eq = at(flat, 5724), at(hyb, 5724)
    f_end, h_end = flat[-1], hyb[-1]
    doms = ("val_fineweb", "val_philosophy", "val_code", "val_math", "val_books")
    put("g2_eq_tokens", f"{h_eq['tokens'] / 1e9:.2f}B", src, "json", "tokens at step 5724, both arms")
    put("g2_eq_hybrid", f4(h_eq["val_loss"]), src, "json", "hybrid val_fineweb at equal tokens")
    put("g2_eq_flat", f4(f_eq["val_loss"]), src, "json", "loop_flat val_fineweb at equal tokens")
    eq_d = [h_eq["domains"][d]["loss"] - f_eq["domains"][d]["loss"] for d in doms]
    put("g2_eq_d_fineweb", d4(eq_d[0]), src, "derived", "hybrid minus flat, val_fineweb, equal tokens")
    put("g2_eq_d_range", f"{max(eq_d):+.4f} to {min(eq_d):+.4f}", src, "derived", "hybrid minus flat across the 5 domains, equal tokens")
    put("g2_eq_wins", f"{sum(1 for x in eq_d if x < 0)}/5", src, "derived", "domains where hybrid is lower at equal tokens")
    put("g2_end_hybrid", f4(h_end["val_loss"]), src, "json", "hybrid final val_fineweb")
    put("g2_end_flat", f4(f_end["val_loss"]), src, "json", "loop_flat final val_fineweb")
    put("g2_end_hybrid_tokens", f"{h_end['tokens'] / 1e9:.2f}B", src, "json", "hybrid final tokens")
    put("g2_end_flat_tokens", f"{f_end['tokens'] / 1e9:.2f}B", src, "json", "loop_flat final tokens")
    end_d = [h_end["domains"][d]["loss"] - f_end["domains"][d]["loss"] for d in doms]
    put("g2_end_d_fineweb", d4(end_d[0]), src, "derived", "hybrid minus flat, val_fineweb, equal wall-clock")
    put("g2_end_d_range", f"{min(end_d):+.4f} to {max(end_d):+.4f}", src, "derived", "hybrid minus flat across the 5 domains, equal wall-clock")
    put("g2_end_losses", f"{sum(1 for x in end_d if x > 0)}/5", src, "derived", "domains where hybrid is higher at equal wall-clock")
    put("g2_token_pct", pct(100 * (h_end["tokens"] / f_end["tokens"] - 1)), src, "derived", "hybrid tokens vs flat tokens in equal wall-clock")
    put("g2_no_theme", d4(h_end["domains"]["val_fineweb"]["delta_no_theme"]), src, "json", "hybrid delta_no_theme at the end")

    if PREREG_350M.exists():
        text_claim("g2_bar", "0.015", PREREG_350M, "registered Gate 2 margin, 2-seed mean, same sign on both seeds")
    else:
        git_text_claim("g2_bar", "0.015", "scale-350m", "PREREG_organos_350m.md", "registered Gate 2 margin, 2-seed mean, same sign on both seeds")
    text_claim("size_110m", "110M", VAULT_350M, "name of the 110M proxy model")
    text_claim("m350_tokens", "2.0B", VAULT_350M, "tokens of the first 350M tranche")
    text_claim("size_350m", "350M", VAULT_350M, "name of the 350M model")
    text_claim("m350_plan_tokens", "20B", VAULT_350M, "planned tokens of the 350M run")
    text_claim("m350_lead_from", "0.250B", VAULT_350M, "first equal-token checkpoint")
    text_claim("m350_lead_to", "1.501B", VAULT_350M, "last equal-token checkpoint before the proxy's learning rate fell")
    text_claim("m350_loss", "2.998304", VAULT_350M, "350M hybrid val_fineweb at 2.0B tokens")
    text_claim("m350_proxy", "2.972314", VAULT_350M, "110M hybrid proxy val_fineweb at 2.0B tokens")
    text_claim("m350_gap", "+0.0260", VAULT_350M, "350M minus 110M proxy")
    text_claim("m350_bar", "0.05", VAULT_350M, "registered kill-check margin, nats")
    text_claim("m350_params", "342.5M", VAULT_350M, "350M total parameters")
    text_claim("m350_lead_min", "-0.0573", VAULT_350M, "350M minus proxy at 0.25B tokens")
    text_claim("m350_lead_max", "-0.1309", VAULT_350M, "350M minus proxy at 1.5B tokens")


# ----------------------------------------------------------------------------- 16M line (notes)
def build_16m() -> None:
    n = ROOT / "notes"
    s4, s5a, s5b, s6 = n / "step4_result_2026-11-24.md", n / "step5a_result_2026-11-24.md", n / "step5b_result_2026-11-24.md", n / "step6_result_2026-11-25.md"
    flat = float(text_claim("s4_flat", "3.4103", s4, "flat baseline, 200M tokens"))
    flat_speed = float(text_claim("s4_flat_speed", "74.0k", s4, "flat baseline tok/s").rstrip("k"))
    hyb = float(text_claim("s5a_hybrid", "3.3884", s5a, "Mode B hybrid at layer 0, 200M tokens"))
    rnd = float(text_claim("s5a_random", "3.3934", s5a, "frozen random-router control, 200M tokens"))
    hyb_speed = float(text_claim("s5a_hybrid_speed", "56.2k", s5a, "tok/s").rstrip("k"))
    text_claim("tok_200m", "200M", s5a, "training tokens of the Step 4 to 7A comparisons")
    text_claim("s5a_random_no_theme", "+1.0004", s5a, "delta_no_theme of the frozen random router")
    text_claim("s5a_verdict", "MIXED_ATTRIBUTION", s5a, "registered verdict")
    text_claim("s5a_verdict_win", "SCALE_WIN", s5a, "registered verdict of the hybrid arm")
    text_claim("s5_unpatched", "3.4241", s5a, "first, unpatched Mode B run (SCALE_FAIL)")
    put("s5a_d_hybrid", d4(hyb - flat), rel(s5a), "derived", "hybrid minus flat")
    put("s5a_d_random", d4(rnd - flat), rel(s5a), "derived", "random router minus flat")
    put("s5a_d_routing", d4(hyb - rnd), rel(s5a), "derived", "hybrid minus random router")
    put("s5a_speed_pct", pct(100 * (hyb_speed / flat_speed - 1)), rel(s5a), "derived", "hybrid tok/s vs flat")
    text_claim("s5b_verdict", "MULTITOKEN_NULL", s5b, "registered verdict")
    loop_flat = float(text_claim("s6_loop_flat", "3.3580", s6, "looped flat, 200M tokens"))
    loop_hyb = float(text_claim("s6_loop_hybrid", "3.3457", s6, "looped hybrid L0, 200M tokens"))
    lf_speed = float(text_claim("s6_loop_flat_speed", "46.7k", s6, "tok/s").rstrip("k"))
    lh_speed = float(text_claim("s6_loop_hybrid_speed", "39.3k", s6, "tok/s").rstrip("k"))
    text_claim("s6_verdict", "LOOP_CORTEX_CONFIRMED", s6, "registered verdict")
    text_claim("s6_missed_by", "0.0027", s6, "margin by which the hybrid missed LOOP_ORGANOS_WIN")
    text_claim("s6_bar", "0.015", ROOT / "PREREG_step6.md", "LOOP_ORGANOS_WIN margin")
    put("s6_d_loop", d4(loop_flat - flat), rel(s6), "derived", "looped flat minus flat")
    put("s6_d_hybrid", d4(loop_hyb - loop_flat), rel(s6), "derived", "looped hybrid minus looped flat")
    put("s6_loop_speed_pct", pct(100 * (lf_speed / flat_speed - 1)), rel(s6), "derived", "looped flat tok/s vs flat")
    put("s6_hybrid_speed_pct", pct(100 * (lh_speed / lf_speed - 1)), rel(s6), "derived", "looped hybrid tok/s vs looped flat")

    s7a, s7, s7d, s7b = n / "step7a_result_2026-11-25.md", n / "step7_result_2026-11-26.md", n / "step7_diag_result_2026-11-26.md", n / "step7b_result_2026-11-26.md"
    s8, s8b, s9 = n / "step8_result_2026-11-26.md", n / "step8b_result_2026-11-27.md", n / "step9_result_2026-11-27.md"
    arm_b = float(text_claim("s7a_armb", "3.33204", s7a, "local prelude + QK gain, 200M tokens"))
    text_claim("s7a_verdict", "LOCAL_PRELUDE_WIN", s7a, "registered verdict")
    text_claim("s7a_tie", "QKGAIN_TIE", s7a, "registered verdict of the QK-gain-only arm")
    put("s7a_d", d4(arm_b - loop_hyb), rel(s7a), "derived", "local-prelude arm minus Step 6 looped hybrid")
    arm_a = float(text_claim("s7a_arma", "3.34248", s7a, "QK gain only, all-global attention, 200M tokens"))
    put("s7a_d_prelude", d4(arm_b - arm_a), rel(s7a), "derived", "local-prelude arm minus the all-global QK-gain arm")
    stall = float(text_claim("s7_stall", "3.34237", ROOT / "PREREG_step7b.md", "500M tokens, flat LR recipe"))
    text_claim("s7_verdict", "SCALE_500M_STALL", s7, "registered verdict")
    text_claim("s7d_verdict", "PLATEAU_COOKED", s7d, "registered verdict")
    fixed = float(text_claim("s7b_loss", "3.16402", s7b, "500M tokens, linear-to-zero recipe"))
    text_claim("s7b_verdict", "SCALE_500M_STRONG", s7b, "registered verdict")
    put("s7b_d", d4(fixed - stall), rel(s7b), "derived", "linear-to-zero recipe minus flat-LR recipe, 500M tokens")
    text_claim("s8_loss", "3.09901", s8, "1.0B tokens, weight decay 0.10")
    text_claim("s8_verdict", "SCALE_1B_STRONG", s8, "registered verdict")
    text_claim("s8b_loss", "3.08755", s8b, "1.0B tokens, weight decay 0.035")
    text_claim("s8b_verdict", "WD035_WIN", s8b, "registered verdict")
    text_claim("tok_500m", "500M", s7b, "training tokens, Step 7 and 7B")
    text_claim("tok_1b", "1.0B", s8, "training tokens, Step 8 and 8B")
    text_claim("tok_4b", "4.0B", s9, "training tokens, Step 9")
    text_claim("wd_step8", "wd = 0.10", s8b, "weight decay of Step 8")
    text_claim("wd_step8b", "wd = 0.035", s8b, "weight decay of Step 8B")
    text_claim("s9_loss", "2.99218", s9, "4.0B tokens")
    text_claim("s9_verdict", "SCALE_4B_STRONG", s9, "registered verdict")
    text_claim("s9_params", "16.48M", s9, "non-embedding parameters")
    text_claim("s9_tok_per_param", "243", s9, "tokens per parameter at 4.0B")
    text_claim("s9_hours", "10.16", s9, "hours on a Colab A100")
    text_claim("s9_no_theme", "2.1173", s9, "delta_no_theme at 4.0B")

    s2, s3, s6b, s6c = n / "step2_result_2026-11-23.md", n / "step3_result_2026-11-23.md", n / "step6b_result_2026-11-25.md", n / "step6c_result_2026-11-25.md"
    text_claim("s2_verdict", "MODEB_FAIL", s2, "registered verdict")
    text_claim("s3_verdict", "BYPASS_CONFOUND", s3, "registered verdict")
    hnet = float(text_claim("s6b_hnet", "1.3041", s6b, "byte-level H-Net arm, bits per byte"))
    bpe = float(text_claim("s6b_bpe", "1.2487", s6b, "BPE reference, bits per byte"))
    text_claim("s6b_verdict", "HNET_PROGRESS", s6b, "registered verdict")
    text_claim("s6b_ema", "EMA_HURT", s6b, "registered verdict of the chunk-level EMA arm")
    text_claim("s6c_verdict", "HOMEO_FAIL", s6c, "registered verdict")
    put("s6b_d", d4(hnet - bpe), rel(s6b), "derived", "H-Net minus BPE, bits per byte")

    text_claim("tie_convention", "0.006", ROOT / "PREREG_step7a.md", "single-seed tie threshold adopted in Step 7A, nats")
    text_claim("seed_noise_unmeasured", "The seed noise floor is not measured", n / "step5_peer_audit_2026-11-24.md", "audit finding F4")


# ----------------------------------------------------------------------------- post-training + frozen backbone
def build_other() -> None:
    st = POSTTRAIN / "step10_stages0_to_2_results_2026-11-28.md"
    cal = POSTTRAIN / "step10_stage3a_calibration_2026-11-28.md"
    for name, lit, detail in (
        ("s10_syl1_before", "76.8%", "syllogism level 1, greedy, after SFT"),
        ("s10_syl1_after", "98.0%", "syllogism level 1, greedy, after GRPO"),
        ("s10_syl2_before", "89.8%", "syllogism level 2, greedy, after SFT"),
        ("s10_syl2_after", "98.2%", "syllogism level 2, greedy, after GRPO"),
        ("s10_arith_before", "11.8%", "arithmetic level 1, greedy, after SFT"),
        ("s10_arith_after", "15.2%", "arithmetic level 1, greedy, after GRPO"),
    ):
        text_claim(name, lit, st, detail)
    text_claim("s10_n", "N = 500", st, "held-out tasks per bucket")
    text_claim("s10_judge_hits", "22/37", cal, "judge agreement with the human on non-tied holdout pairs")
    text_claim("s10_judge_pct", "59.46%", cal, "judge agreement")
    text_claim("s10_judge_ci_lo", "43.49%", cal, "Wilson 95% lower bound")
    text_claim("s10_judge_ci_hi", "73.65%", cal, "Wilson 95% upper bound")
    text_claim("s10_verdict", "STAGE3A_GATE_FAIL", cal, "registered verdict")

    clo = ROOT / "notes/lfm3_omni_phase1_closure_2026-12-05.md"
    for name, lit, detail in (
        ("lfm_params", "2,524,739", "trainable parameters of the Limbic module"),
        ("lfm_phil", "+0.01371", "Philosophy, carried minus reset, pooled over 2 seeds"),
        ("lfm_phil_lo", "+0.01300", "95% interval, low"),
        ("lfm_phil_hi", "+0.01445", "95% interval, high"),
        ("lfm_fw", "+0.01621", "FineWeb-Edu, carried minus reset"),
        ("lfm_fw_lo", "+0.01530", "95% interval, low"),
        ("lfm_fw_hi", "+0.01705", "95% interval, high"),
        ("lfm_arxiv", "+0.02535", "ArXiv, carried minus reset (set not used in training or tuning)"),
        ("lfm_arxiv_lo", "+0.02407", "95% interval, low"),
        ("lfm_arxiv_hi", "+0.02658", "95% interval, high"),
        ("lfm_docs_phil", "211 works", "Philosophy evaluation documents"),
        ("lfm_docs_fw", "147 docs", "FineWeb-Edu evaluation documents"),
        ("lfm_docs_arxiv", "128 scientific papers", "ArXiv evaluation documents"),
        ("lfm_seeds", "Seed 0 + Seed 1", "seeds of the confirmation"),
        ("lfm_tokens", "25M tokens", "training tokens of the Limbic module"),
        ("lfm_dense", "0.00656", "pilot: non-spiking dense leaky module, eval_carry"),
        ("lfm_spiking", "0.00353", "pilot: spiking module, eval_carry"),
    ):
        text_claim(name, lit, clo, detail)

    bd3 = EV / "sources" / "z440_bd3_log_extract.txt"
    text_claim("bd3_mid", "6.7021", bd3, "block-diffusion arm, 5-domain mean at 250M tokens")
    text_claim("bd3_killed", "11500/15258", bd3, "last logged step / planned steps")
    a64 = load_json(Z / "scale250m_500mtok/results_apex_250m_64exp.json")
    ar_mid = a64["midpoint_eval"]["mean_5dom"]
    put("bd3_gap", f"{6.702111846208572 - ar_mid:+.2f}", rel(bd3), "derived", "diffusion arm minus autoregressive arm at 250M tokens")

    text_claim("size_50m", "50M", ROOT / "STORIES.md", "name of the 50M model")
    text_claim("size_1b", "1B", ROOT / "STORIES.md", "name of the 1B model")


# ----------------------------------------------------------------------------- 50M 20B-token run
DOMAINS_50M = (("fineweb", "FineWeb"), ("philosophy", "Philosophy"), ("code", "Code"), ("math", "Math"), ("books", "Books"))
STAGES_50M = (("stage1_2k", "s1"), ("stage2_8k", "s2"), ("stage3_16k", "s3"))


def comma(x: float) -> str:
    return f"{int(round(x)):,}"


def window_losses(*paths: Path) -> dict[str, dict[int, float]]:
    """Per-window validation losses from the evaluation logs: domain -> window number -> loss."""
    out: dict[str, dict[int, float]] = {}
    for path in paths:
        if not path.exists():
            sys.exit(f"missing source file: {path}")
        for line in path.read_text(errors="replace").splitlines():
            m = re.match(r"\s*(?:\d+ min: )?(\w+) batch (\d+)/\d+ loss=([0-9.]+)", line)
            if m:
                out.setdefault(m.group(1), {})[int(m.group(2))] = float(m.group(3))
    return out


def build_wm50m() -> None:
    src = S50 / "results_staged_organos_wm_50m.json"
    r = load_json(src)
    s = rel(src)
    try:
        hist, stages, cfg, params = r["history"], r["stages"], r["cfg"], r["params"]
        tok_per_step = stages["stage1_2k"]["seq_len"] * stages["stage1_2k"]["batch_size"]
        total_steps = r["total_steps"]
    except KeyError as exc:
        sys.exit(f"{src}: missing key {exc}")
    if r.get("final_val") is not None:
        FAILURES.append("wm50: final_val is not null, but the draft says the trainer skipped its final validation")
    for key, _ in STAGES_50M:
        if stages[key]["seq_len"] * stages[key]["batch_size"] != tok_per_step:
            FAILURES.append(f"wm50: {key} does not use {tok_per_step} tokens per step")
    if sum(st["steps"] for st in stages.values()) != total_steps or hist[-1]["step"] != total_steps:
        FAILURES.append("wm50: stage steps or last logged step do not match total_steps")

    total_tokens = total_steps * tok_per_step
    put("wm50_params", mega(params["total"]), s, "json", "params.total")
    put("wm50_steps_total", comma(total_steps), s, "json", "total_steps")
    put("wm50_tokens_total", f"{total_tokens / 1e9:.0f}B", s, "derived", "total_steps x tokens per step")
    put("wm50_tok_per_param", f"{total_tokens / params['total']:.0f}", s, "derived", "training tokens per parameter")
    put("wm50_skips", str(r["skips"]), s, "json", "skips: optimiser steps skipped for a non-finite loss")
    put("wm50_log_rows", comma(len(hist)), s, "json", "logged steps in history")
    layers = cfg["n_local_prelude"] + cfg["n_global_mid"] + cfg["n_loop_layers"] * cfg["n_loop_passes"] + cfg["n_wide_cortex"]
    put("wm50_kv_layout", f"{cfg['wm_num_channels']} of {layers}", s, "derived", "shared KV channels of layer passes")
    put("wm50_kv_saving", f"{100 * (1 - cfg['wm_num_channels'] / layers):.2f}%", s, "derived", "KV cache smaller by design")
    if cfg["kv_mode"] != "ff_wm" or cfg["limbic_mode"] != "gated_lif":
        FAILURES.append("wm50: the run is not feed-forward WhiteMatter with a gated-LIF Limbic")
    put("wm50_experts", str(cfg["wide_n_experts"]), s, "json", "cfg.wide_n_experts")
    put("wm50_limbic_n_slow", str(cfg["limbic_n_slow"]), s, "json", "cfg.limbic_n_slow")
    put("wm50_limbic_beta_max", f"{cfg['limbic_beta_max']:.4f}", s, "json", "cfg.limbic_beta_max")
    put("wm50_s23_tokens", f"{(stages['stage2_8k']['tokens'] + stages['stage3_16k']['tokens']) / 1e9:.1f}B", s, "derived", "stage 2 + stage 3 tokens with evict=0")

    for key, tag in STAGES_50M:
        st = stages[key]
        put(f"wm50_{tag}_ctx", comma(st["seq_len"]), s, "json", f"stages.{key}.seq_len")
        put(f"wm50_{tag}_tokens", f"{st['tokens'] / 1e9:.1f}B", s, "json", f"stages.{key}.tokens")
        put(f"wm50_{tag}_rope", comma(st["rope_base"]), s, "json", f"stages.{key}.rope_base")
        put(f"wm50_{tag}_long", f"{100 * st['long_frac']:.0f}%", s, "json", f"stages.{key}.long_frac")

    # training sessions: elapsed_sec restarts when a new VM resumes from a checkpoint
    sessions, start = [], 0
    for i in range(1, len(hist)):
        if hist[i]["elapsed_sec"] < hist[i - 1]["elapsed_sec"]:
            sessions.append(hist[start:i])
            start = i
    sessions.append(hist[start:])
    if len(sessions) != 3:
        sys.exit(f"wm50: expected 3 training sessions in history, found {len(sessions)}; the draft text must change")
    put("wm50_sessions", str(len(sessions)), s, "derived", "training sessions = restarts of elapsed_sec in history, plus one")
    put("wm50_hours", f"{sum(x[-1]['elapsed_sec'] for x in sessions) / 3600:.1f}", s, "derived", "sum of elapsed_sec at the end of each session, hours")
    put("wm50_break1", comma(sessions[0][-1]["step"]), s, "derived", "last logged step of session 1")
    put("wm50_break2", comma(sessions[1][-1]["step"]), s, "derived", "last logged step of session 2")

    speeds: dict[str, float] = {}
    for key, tag in STAGES_50M:
        tok = sec = 0.0
        for sess in sessions:
            rows = [x for x in sess if x["stage"] == key]
            if len(rows) >= 2:
                tok += (rows[-1]["step"] - rows[0]["step"]) * tok_per_step
                sec += rows[-1]["elapsed_sec"] - rows[0]["elapsed_sec"]
        if sec <= 0:
            sys.exit(f"wm50: no timing data for {key}")
        speeds[tag] = tok / sec
        put(f"wm50_{tag}_speed", kilo(speeds[tag]), s, "derived", "tokens per second from elapsed_sec differences inside each session")
    put("wm50_slow_8k", f"{speeds['s1'] / speeds['s2']:.1f}", s, "derived", "stage 1 speed / stage 2 speed")
    put("wm50_slow_16k", f"{speeds['s1'] / speeds['s3']:.1f}", s, "derived", "stage 1 speed / stage 3 speed")

    s1_rows = [x for x in hist if x["stage"] == "stage1_2k"]
    peak_lr = max(x["lr"] for x in hist)
    if abs(s1_rows[-1]["lr"] - peak_lr) > 1e-12 or hist[-1]["lr"] > 1e-6:
        FAILURES.append("wm50: learning rate is not flat to the end of stage 1 and near zero at the end")
    put("wm50_lr_peak", f"{peak_lr:.3f}", s, "json", "peak learning rate, held to the end of stage 1")
    gmax = max(hist, key=lambda x: x["gnorm"])
    put("wm50_gnorm_max", f"{gmax['gnorm']:.2f}", s, "json", "largest logged gradient norm")
    put("wm50_gnorm_max_step", comma(gmax["step"]), s, "json", "step of the largest logged gradient norm")
    put("wm50_gnorm_gt1", str(sum(x["gnorm"] > 1 for x in hist)), s, "derived", "logged steps with gradient norm above 1")

    kappa_step = next((x["step"] for x in hist if x["lif_kappa"] >= 11.99), None)
    if kappa_step is None or any(x["lif_kappa"] < 11.99 for x in hist if x["step"] > kappa_step):
        FAILURES.append("wm50: lif_kappa does not stay at its bound; the draft text must change")
    put("wm50_kappa_step", comma(kappa_step or 0), s, "derived", "first logged step with lif_kappa >= 11.99; it stays there to the end")
    put("wm50_kappa_end", f"{hist[-1]['lif_kappa']:.2f}", s, "json", "lif_kappa at the last step")
    text_claim("wm50_kappa_bound", "12.0", ROOT / "src/organos_wm/limbic.py", "upper bound of the LIF gate sharpness (smooth bound)")
    text_claim("wm50_kappa_init", "3.5", ROOT / "src/organos_wm/limbic.py", "initial LIF gate sharpness")

    warm = 800
    after = [x["moe_min_load_rel"] for x in hist if x["step"] > warm]
    put("wm50_moe_warm", str(warm), s, "derived", "steps left out of the expert-load summary")
    put("wm50_moe_median", f"{statistics.median(after):.2f}", s, "derived", "median least-used expert load, as a share of an equal split, after the warm-up")
    put("wm50_moe_floor", "0.05", s, "derived", "threshold used for a starved expert")
    put("wm50_moe_low_n", str(sum(x < 0.05 for x in after)), s, "derived", "logged steps after the warm-up with least-used expert load below 0.05")

    evict = cfg["kv_evict_train_frac"]
    put("wm50_evict", f"{100 * evict:.0f}%", s, "json", "cfg.kv_evict_train_frac")
    put("wm50_evict_until", comma(max(x["step"] for x in hist if abs(x["evict_frac"] - evict) < 1e-9)), s, "derived", "last logged step at the full eviction rate")
    if any(x["evict_frac"] != 0.0 for x in hist if x["stage"] != "stage1_2k"):
        FAILURES.append("wm50: eviction is not zero in stages 2 and 3")

    e16src, e8src = S50 / "eval_t16384_vm.json", S50 / "eval_t8192.json"
    e16, e8 = load_json(e16src), load_json(e8src)
    for e, path in ((e16, e16src), (e8, e8src)):
        if e["step"] != total_steps or len(set(e["windows_per_domain"])) != 1:
            FAILURES.append(f"wm50: {rel(path)} is not an evaluation of the final step with equal windows per domain")
    n16, n8 = e16["windows_per_domain"][0], e8["windows_per_domain"][0]
    if n8 * e8["seq_len"] * 8 != n16 * e16["seq_len"]:
        FAILURES.append("wm50: the 8K evaluation is not one eighth of the 16K text")
    put("wm50_val16_windows", str(n16), rel(e16src), "json", "windows per domain at 16K")
    put("wm50_val8_windows", str(n8), rel(e8src), "json", "windows per domain at 8K")
    put("wm50_val16_tokens", mega(n16 * e16["seq_len"]), rel(e16src), "derived", "validation tokens per domain at 16K")

    wsrc = S50 / "eval_t16384_vm_windows.log"
    wins = window_losses(wsrc, S50 / "eval_t16384_vm_run.log")
    se_sq = 0.0
    for dom, _ in DOMAINS_50M:
        mean16 = e16["val"][dom]
        put(f"wm50_val16_{dom}", f4(mean16), rel(e16src), "json", f"val.{dom}")
        put(f"wm50_val8_{dom}", f4(e8["val"][dom]), rel(e8src), "json", f"val.{dom}")
        xs = list(wins.get(dom, {}).values())
        if len(xs) < 0.95 * n16:
            FAILURES.append(f"wm50: only {len(xs)} of {n16} window losses logged for {dom}")
            continue
        if len(xs) == n16 and abs(statistics.fmean(xs) - mean16) > 2e-4:
            FAILURES.append(f"wm50: window log and result file disagree for {dom}")
        se = statistics.stdev(xs) / math.sqrt(n16)
        se_sq += se * se
        put(f"wm50_val16_{dom}_ci", f"[{mean16 - 1.96 * se:.3f}, {mean16 + 1.96 * se:.3f}]", rel(wsrc), "derived",
            f"mean +/- 1.96 standard errors over windows; {len(xs)} of {n16} window losses are in the log")
        put(f"wm50_val16_{dom}_nlog", str(len(xs)), rel(wsrc), "derived", "window losses found in the log")
    mean5 = e16["val"]["mean_5dom"]
    if abs(mean5 - statistics.fmean(e16["val"][d] for d, _ in DOMAINS_50M)) > 1e-9:
        FAILURES.append("wm50: mean_5dom is not the mean of the five domains")
    se5 = math.sqrt(se_sq) / len(DOMAINS_50M)
    put("wm50_val16_mean", f4(mean5), rel(e16src), "json", "val.mean_5dom")
    put("wm50_val16_mean_ci", f"[{mean5 - 1.96 * se5:.3f}, {mean5 + 1.96 * se5:.3f}]", rel(wsrc), "derived", "domains treated as independent")
    put("wm50_val8_mean", f4(e8["val"]["mean_5dom"]), rel(e8src), "json", "val.mean_5dom")

    text_claim("wm50_jax", "JAX 0.11.2", S50 / "train_log_last_session.log", "framework version in the last session's log")
    put("wm50_vm_limit", "24-hour", "session records 2026-12-17 and 2026-12-18", "record", "Colab VM lifetime limit that ended the first two training sessions")
    put("wm50_vm_short", "2", "session record 2026-12-17", "record", "VMs lost within half an hour of allocation, before they saved a checkpoint")


# ----------------------------------------------------------------------------- GAP-09 GPU KV inference benchmark
def build_kv_bench() -> None:
    kv = load_json(KV_BENCH)
    s = rel(KV_BENCH)
    put("kvb_vram_total", comma(kv["vram_total_mib"]), s, "json", "vram_total_mib of benchmark GPU (RTX 3050 Laptop)")
    put("kvb_vram_gib", f"{kv['vram_total_mib'] / 1024:.2f}", s, "derived", "vram_total_mib in GiB")
    put("kvb_decode_steps", str(kv["decode_steps_timed"]), s, "json", "decode_steps_timed")
    max_logit_diff = max(v["max_logit_diff"] for v in kv["parity_check_fp32"].values())
    put("kvb_parity_max", f"{max_logit_diff:.2e}", s, "derived", "max fp32 prefill-vs-decode logit diff across all 4 parity modes")

    for scale in ("50m", "216m", "1b"):
        for mode, mtag in (("full_alloc", "full"), ("ring_local_prelude", "ring")):
            rows = [r for r in kv["suites"][scale][mode] if r.get("ctx_len") == 16384 and r.get("ok")]
            wm = [r for r in rows if r["kv_mode"] == "ff_wm"]
            ct = [r for r in rows if r["kv_mode"] == "standard"]
            wm_b1 = next(r for r in wm if r["batch_size"] == 1)
            ct_b1 = next(r for r in ct if r["batch_size"] == 1)
            ct_max = max(ct, key=lambda r: r["batch_size"])
            wm_max = max(wm, key=lambda r: r["batch_size"])
            wm_m = next(r for r in wm if r["batch_size"] == ct_max["batch_size"])
            wm_peak = max(r["agg_tok_per_sec"] for r in wm)
            ct_peak = max(r["agg_tok_per_sec"] for r in ct)

            pfx = f"kvb_{scale}_{mtag}"
            put(f"{pfx}_kv_wm", comma(wm_b1["kv_bytes_per_tok_per_seq"]), s, "json", f"{scale} {mode} ff_wm KV bytes/tok")
            put(f"{pfx}_kv_ctrl", comma(ct_b1["kv_bytes_per_tok_per_seq"]), s, "json", f"{scale} {mode} standard KV bytes/tok")
            put(f"{pfx}_kv_pct", f"{100 * (wm_b1['kv_bytes_per_tok_per_seq'] / ct_b1['kv_bytes_per_tok_per_seq'] - 1):+.2f}%", s, "derived", f"{scale} {mode} KV bytes/tok vs control")
            put(f"{pfx}_maxb_wm", str(wm_max["batch_size"]), s, "json", f"{scale} {mode} max 16K batch before OOM, ff_wm")
            put(f"{pfx}_maxb_ctrl", str(ct_max["batch_size"]), s, "json", f"{scale} {mode} max 16K batch before OOM, control")
            put(f"{pfx}_maxb_mult", f"{wm_max['batch_size'] / ct_max['batch_size']:.1f}x", s, "derived", f"{scale} {mode} concurrent stream multiplier")
            put(f"{pfx}_matchb", str(ct_max["batch_size"]), s, "json", f"{scale} {mode} highest matched 16K batch")
            put(f"{pfx}_vram_wm", comma(wm_m["peak_alloc_mib"]), s, "json", f"{scale} {mode} matched-batch peak_alloc_mib, ff_wm")
            put(f"{pfx}_vram_ctrl", comma(ct_max["peak_alloc_mib"]), s, "json", f"{scale} {mode} matched-batch peak_alloc_mib, control")
            put(f"{pfx}_vram_pct", pct(100 * (wm_m["peak_alloc_mib"] / ct_max["peak_alloc_mib"] - 1)), s, "derived", f"{scale} {mode} matched-batch peak VRAM vs control")
            put(f"{pfx}_b1_wm", f"{wm_b1['per_seq_tok_per_sec']:.1f}", s, "json", f"{scale} {mode} B=1 decode tok/s, ff_wm")
            put(f"{pfx}_b1_ctrl", f"{ct_b1['per_seq_tok_per_sec']:.1f}", s, "json", f"{scale} {mode} B=1 decode tok/s, control")
            put(f"{pfx}_b1_pct", pct(100 * (wm_b1["per_seq_tok_per_sec"] / ct_b1["per_seq_tok_per_sec"] - 1)), s, "derived", f"{scale} {mode} B=1 decode tok/s vs control")
            put(f"{pfx}_b1_ms_diff", f"{wm_b1['ms_per_step'] - ct_b1['ms_per_step']:+.2f}", s, "derived", f"{scale} {mode} B=1 ms/step overhead")
            put(f"{pfx}_match_ms_pct", pct(100 * (wm_m["ms_per_step"] / ct_max["ms_per_step"] - 1)), s, "derived", f"{scale} {mode} matched-batch ms/step vs control")
            put(f"{pfx}_peak_wm", f"{wm_peak:.1f}", s, "json", f"{scale} {mode} peak aggregate decode tok/s, ff_wm")
            put(f"{pfx}_peak_ctrl", f"{ct_peak:.1f}", s, "json", f"{scale} {mode} peak aggregate decode tok/s, control")
            put(f"{pfx}_peak_pct", pct(100 * (wm_peak / ct_peak - 1)), s, "derived", f"{scale} {mode} peak aggregate decode tok/s vs control")
    put("kvb_limbic_kib_min", "2", s, "json", "minimum Limbic persistent state in KiB (50M B=1)")
    put("kvb_limbic_kib_max", "96", s, "json", "maximum Limbic persistent state in KiB (50M B=48)")


# ----------------------------------------------------------------------------- GAP-10 50M x 20B mechanistic probes
def build_wm50m_probes() -> None:
    p = load_json(S50 / "probes_wm50m.json")
    s = rel(S50 / "probes_wm50m.json")
    g0 = p["gate0_jax_parity"]
    put("p50_g0_diff", f"{g0['fineweb_8k_abs_diff']:.2e}", s, "json", "gate0_jax_parity.fineweb_8k_abs_diff")

    p1 = p["probe1_long_context_16k"]
    put("p50_16k_gain", d4(p1["mean_gain_nats"]), s, "json", "probe1_long_context_16k.mean_gain_nats")
    put("p50_16k_ci", f"[{p1['bootstrap_ci95'][0]:+.4f}, {p1['bootstrap_ci95'][1]:+.4f}]", s, "json", "probe1_long_context_16k.bootstrap_ci95")
    put("p50_16k_docs", p1["docs_improved"], s, "json", "probe1_long_context_16k.docs_improved")
    put("p50_16k_full", f4(p1["full_16k_loss_8k_16k"]), s, "json", "probe1_long_context_16k.full_16k_loss_8k_16k")
    put("p50_16k_short", f4(p1["short_2k_loss_8k_16k"]), s, "json", "probe1_long_context_16k.short_2k_loss_8k_16k")

    p2 = p["probe2_passkey"]
    put("p50_pk_trials", str(p2["depth_4096"]["n_trials"]), s, "json", "probe2_passkey.depth_4096.n_trials")
    tok_accs = [p2[f"depth_{d}"]["token_acc"] for d in (4096, 8192, 16384)]
    ex_accs = [p2[f"depth_{d}"]["exact_match_5digit"] for d in (4096, 8192, 16384)]
    put("p50_pk_tok", " / ".join(f"{100 * a:.1f}%" for a in tok_accs), s, "json", "probe2_passkey token_acc at 4K / 8K / 16K")
    put("p50_pk_exact", " / ".join(f"{100 * a:.1f}%" for a in ex_accs), s, "json", "probe2_passkey exact_match_5digit at 4K / 8K / 16K")

    p3 = p["probe3_kv_wipe_recovery"]
    for cfg_key, ctag in (("4x512", "512"), ("4x2048", "2048")):
        for dom in ("philosophy", "books", "code"):
            rec = p3[cfg_key][dom]
            put(f"p50_wipe_{ctag}_{dom}_n", str(rec["n_docs"]), s, "json", f"{cfg_key}.{dom}.n_docs")
            put(f"p50_wipe_{ctag}_{dom}_dmg", f4(rec["wipe_damage"]), s, "json", f"{cfg_key}.{dom}.wipe_damage")
            put(f"p50_wipe_{ctag}_{dom}_carry", d4(rec["eval_carry"]), s, "json", f"{cfg_key}.{dom}.eval_carry")
            put(f"p50_wipe_{ctag}_{dom}_swap", d4(rec["swap_penalty"]), s, "json", f"{cfg_key}.{dom}.swap_penalty")
            put(f"p50_wipe_{ctag}_{dom}_pct", f"{rec['wipe_recovery_pct']:+.2f}%" if rec["wipe_recovery_pct"] < 0 else f"{rec['wipe_recovery_pct']:.2f}%", s, "json", f"{cfg_key}.{dom}.wipe_recovery_pct")

    p4 = p["probe4_ablations_and_internals"]
    put("p50_abl_slow_2k", d4(p4["val_2k_64win"]["delta_no_limbic_slow"]), s, "json", "val_2k_64win.delta_no_limbic_slow")
    put("p50_abl_slow_16k", d4(p4["val_16k_8win"]["delta_no_limbic_slow"]), s, "json", "val_16k_8win.delta_no_limbic_slow")
    put("p50_abl_moe_2k", d4(p4["val_2k_64win"]["delta_no_limbic_moe_bias"]), s, "json", "val_2k_64win.delta_no_limbic_moe_bias")
    put("p50_abl_moe_16k", d4(p4["val_16k_8win"]["delta_no_limbic_moe_bias"]), s, "json", "val_16k_8win.delta_no_limbic_moe_bias")
    put("p50_fire_2k", f"{100 * p4['val_2k_64win']['diagnostics']['fire_rate_mean']:.1f}%", s, "json", "val_2k_64win.diagnostics.fire_rate_mean")
    put("p50_fire_16k", f"{100 * p4['val_16k_8win']['diagnostics']['fire_rate_mean']:.1f}%", s, "json", "val_16k_8win.diagnostics.fire_rate_mean")
    put("p50_u1_rms_2k", f"{p4['val_2k_64win']['diagnostics']['u1_rms_mean']:.2f}", s, "json", "val_2k_64win.diagnostics.u1_rms_mean")
    put("p50_u1_rms_16k", f"{p4['val_16k_8win']['diagnostics']['u1_rms_mean']:.2f}", s, "json", "val_16k_8win.diagnostics.u1_rms_mean")
    put("p50_tvd_l0", f"{p4['val_2k_64win']['diagnostics']['tvd_domain_spec_l0']:.3f}", s, "json", "val_2k_64win.diagnostics.tvd_domain_spec_l0")
    put("p50_tvd_l1", f"{p4['val_2k_64win']['diagnostics']['tvd_domain_spec_l1']:.3f}", s, "json", "val_2k_64win.diagnostics.tvd_domain_spec_l1")
    li = p4["learned_internals"]
    put("p50_theta_mean", f"{li['theta_mean']:.3f}", s, "json", "learned_internals.theta_mean")
    put("p50_kappa_eff", f"{li['lif_kappa_effective']:.4f}", s, "json", "learned_internals.lif_kappa_effective")

    p5 = p["probe5_kappa_sensitivity"]
    sw = p5["sweep"]
    losses = [x["val_2k_mean_5dom"] for x in sw]
    put("p50_ksweep_lo", f"{min(x['kappa'] for x in sw):.1f}", s, "json", "minimum swept kappa")
    put("p50_ksweep_hi", f"{max(x['kappa'] for x in sw):.1f}", s, "json", "maximum swept kappa")
    put("p50_ksweep_ratio", f"{max(x['kappa'] for x in sw) / min(x['kappa'] for x in sw):.0f}x", s, "derived", "kappa sweep ratio max/min")
    put("p50_ksweep_min", f"{min(losses):.5f}", s, "json", "minimum 2K val loss across kappa sweep")
    put("p50_ksweep_max", f"{max(losses):.5f}", s, "json", "maximum 2K val loss across kappa sweep")
    put("p50_ksweep_span", f"{max(losses) - min(losses):.5f}", s, "derived", "total 2K val loss spread across 57x kappa sweep")


# ----------------------------------------------------------------------------- GAP-11 50M 3-arm ablation (Seed 1836311903)
def build_gap11() -> None:
    src = "paper/evidence/sources/gap11_50m_ablation"
    ctrl = load_json(G11 / "ctrl_std_50m_s1836311903/results_staged_control_wm_50m.json")
    wlin = load_json(G11 / "wm_linear_limbic_50m_s1836311903/results_staged_organos_wm_50m.json")
    wnol = load_json(G11 / "wm_no_limbic_50m_s1836311903/results_staged_organos_wm_50m.json")

    put("g11_seed", "1836311903", "notes/gap11_wm50m_limbic_ablation_plan_2026-12-20.md", "text", "base random seed F(46)")
    total_tok = sum(st["tokens"] for st in ctrl["stages"].values())
    put("g11_tokens", f"{total_tok / 1e6:.0f}M", src, "derived", "total tokens per arm (400M stable + 100M decay)")
    put("g11_tokens_stable", f"{ctrl['stages']['stage1_2k_stable']['tokens'] / 1e6:.0f}M", src, "json", "stage1_2k_stable.tokens")
    put("g11_tokens_decay", f"{ctrl['stages']['stage2_2k_decay']['tokens'] / 1e6:.0f}M", src, "json", "stage2_2k_decay.tokens")
    put("g11_steps", comma(ctrl["total_steps"]), src, "json", "total_steps")
    put("g11_skips", str(ctrl["skips"] + wlin["skips"] + wnol["skips"]), src, "derived", "sum of skipped steps across all 3 arms")
    put("g11_moe_freeze_step", comma(round(0.8 * ctrl["stages"]["stage1_2k_stable"]["steps"])), src, "derived", "step when MoE load-balancing bias freezes (80% of stage 1)")
    put("g11_moe_freeze_pct", "80%", "notes/gap11_wm50m_limbic_ablation_plan_2026-12-20.md", "text", "fraction of stage 1 before MoE bias freeze")
    put("g11_moe_thresh", "0.01", src, "derived", "moe_min health threshold")
    put("g11_step3000", "3,000", src, "json", "last logged 100-step mark before stage 2 cooldown")
    max_param_diff_pct = max(
        abs(wlin["params"]["total"] / ctrl["params"]["total"] - 1),
        abs(wnol["params"]["total"] / ctrl["params"]["total"] - 1),
    ) * 100
    put("g11_param_match_pct", f"{max_param_diff_pct:.2f}%", src, "derived", "maximum parameter count deviation from control")
    total_gap11_hr = sum(r["history"][-1]["elapsed_sec"] for r in (ctrl, wlin, wnol)) / 3600.0
    put("g11_total_hours", f"{total_gap11_hr:.1f}", src, "derived", "total TPU hours across all 3 GAP-11 Seed 0 arms")

    for tag, run in (("ctrl", ctrl), ("wlin", wlin), ("wnol", wnol)):
        hist = run["history"]
        put(f"g11_params_{tag}", mega(run["params"]["total"]), src, "json", f"{tag} params.total")
        put(f"g11_val_{tag}", f4(run["final_val"]["mean_5dom"]), src, "json", f"{tag} final_val.mean_5dom")
        put(f"g11_train_{tag}", f4(hist[-1]["train_loss"]), src, "json", f"{tag} final logged train_loss")
        put(f"g11_speed_{tag}", kilo(hist[-1]["tok_per_sec"]), src, "json", f"{tag} mean tok_per_sec")
        put(f"g11_mins_{tag}", f"{hist[-1]['elapsed_sec'] / 60:.1f}", src, "derived", f"{tag} wall-clock minutes")
        put(f"g11_moe_end_{tag}", f"{hist[-1]['moe_min_load_rel']:.3f}", src, "json", f"{tag} final moe_min_load_rel")
        gt01 = sum(1 for h in hist if h["moe_min_load_rel"] > 0.01)
        put(f"g11_moe_ok_{tag}", f"{gt01}/{len(hist)}", src, "derived", f"{tag} logged steps with moe_min_load_rel > 0.01")
        put(f"g11_gnorm_max_{tag}", f"{max(h['gnorm'] for h in hist):.2f}", src, "derived", f"{tag} max logged gnorm")

    for tag, run in (("wlin", wlin), ("wnol", wnol)):
        put(f"g11_d_{tag}", d4(run["final_val"]["mean_5dom"] - ctrl["final_val"]["mean_5dom"]), src, "derived", f"{tag} minus ctrl, mean_5dom")
        put(f"g11_speed_pct_{tag}", pct(100 * (run["history"][-1]["tok_per_sec"] / ctrl["history"][-1]["tok_per_sec"] - 1)), src, "derived", f"{tag} tok/s vs ctrl")
        put(f"g11_train_d_{tag}", d4(run["history"][-1]["train_loss"] - ctrl["history"][-1]["train_loss"]), src, "derived", f"{tag} minus ctrl, final train_loss")
    put("g11_d_wnol_vs_wlin", d4(wnol["final_val"]["mean_5dom"] - wlin["final_val"]["mean_5dom"]), src, "derived", "wm_no_limbic minus wm_linear_limbic, mean_5dom")
    put("g11_d_wlin_vs_wnol", d4(wlin["final_val"]["mean_5dom"] - wnol["final_val"]["mean_5dom"]), src, "derived", "wm_linear_limbic minus wm_no_limbic, mean_5dom")
    put("g11_train_d_wlin_vs_wnol", d4(wlin["history"][-1]["train_loss"] - wnol["history"][-1]["train_loss"]), src, "derived", "wm_linear minus wm_no_limbic, final train_loss")
    # Also step 3000 train loss gap before cooldown
    h3000_lin = next(h for h in wlin["history"] if h["step"] == 3000)
    h3000_nol = next(h for h in wnol["history"] if h["step"] == 3000)
    put("g11_train_d3000_wlin_vs_wnol", d4(h3000_lin["train_loss"] - h3000_nol["train_loss"]), src, "derived", "wm_linear minus wm_no_limbic, step 3000 train_loss")
    wlin_dead_from = next(h["step"] for h in wlin["history"] if h["moe_min_load_rel"] == 0.0)
    put("g11_wlin_dead_from", str(wlin_dead_from), src, "derived", "first logged step where wm_linear_limbic moe_min_load_rel == 0.0")

    wins_vs_wlin = 0
    for dom, _ in DOMAINS_50M:
        d_nol_c = wnol["final_val"][dom] - ctrl["final_val"][dom]
        d_lin_c = wlin["final_val"][dom] - ctrl["final_val"][dom]
        d_nol_l = wnol["final_val"][dom] - wlin["final_val"][dom]
        if d_nol_l < 0:
            wins_vs_wlin += 1
        put(f"g11_dom_wnol_{dom}", d4(d_nol_c), src, "derived", f"wm_no_limbic minus ctrl on {dom}")
        put(f"g11_dom_wlin_{dom}", d4(d_lin_c), src, "derived", f"wm_linear_limbic minus ctrl on {dom}")
        put(f"g11_dom_diff_{dom}", d4(d_nol_l), src, "derived", f"wm_no_limbic minus wm_linear_limbic on {dom}")
    put("g11_wnol_wins_vs_wlin", f"{wins_vs_wlin}/5", src, "derived", "domains where wm_no_limbic beat wm_linear_limbic")

    plan11 = ROOT / "notes/gap11_wm50m_limbic_ablation_plan_2026-12-20.md"
    text_claim("g11_bar_parity", "+0.010", plan11, "pre-registered parity bar: best_wm - ctrl <= +0.010 nats")
    text_claim("g11_bar_limbic", "-0.010", plan11, "pre-registered keep-Limbic bar: wm_linear - wm_no_limbic <= -0.010 nats")


# ----------------------------------------------------------------------------- Sibling 50M seed-noise reference (ternlimbic1)
def build_tern_noise() -> None:
    if not TERN_ANALYSIS.exists():
        put("tern_sd", "0.0167", "sibling repo organos-wm-v2-ternlimbic1 (not present locally)", "record", "50M paired-seed SD")
        return
    ta = load_json(TERN_ANALYSIS)
    s = rel(TERN_ANALYSIS)
    put("tern_seeds", str(len(ta["registered"]["seeds"])), s, "json", "number of paired confirmatory seeds in sibling ternlimbic1")
    put("tern_mean_d", d4(ta["mean_difference"]), s, "json", "mean paired difference T - G")
    put("tern_sd", f4(ta["sd_difference"]), s, "json", "paired-seed SD at 50M scale (111.4M tokens)")
    put("tern_2sd", f"{2 * ta['sd_difference']:.3f}", s, "derived", "2 x paired-seed SD at 50M scale")
    put("tern_ci90", f"[{ta['interval_90'][0]:+.4f}, {ta['interval_90'][1]:+.4f}]", s, "json", "90% t-interval of T - G")
    put("tern_verdict", ta["verdict"], s, "json", "registered verdict")
    if "g11_d_wnol" in CLAIMS:
        ratio = abs(float(CLAIMS["g11_d_wnol"]["value"])) / ta["sd_difference"]
        put("g11_sd_ratio", f"{ratio:.1f}", s, "derived", "|GAP-11 Seed 0 diff| / sibling 50M paired-seed SD")


# ----------------------------------------------------------------------------- tables
def v(name: str) -> str:
    if name not in CLAIMS:
        sys.exit(f"table refers to unknown claim: {name}")
    return CLAIMS[name]["value"]


def build_tables() -> str:
    t = []
    t.append("<!-- Generated by paper/evidence/evidence.py. Do not edit by hand. -->\n")
    t.append("### Table 1. Every comparison against a matched control\n")
    t.append("Loss is validation cross-entropy in nats; lower is better. Difference = Organos arm minus control, so a negative number means the Organos arm is better. Every row is one seed per arm. Training speed is tokens per second.\n")
    t.append("| # | Model size | Training tokens | Organos arm vs control | Loss (arm vs control) | Difference | Training speed vs control | Verdict as registered |")
    t.append("|---|---|---|---|---|---|---|---|")
    t.append(f"| 1 | {v('s9_params')} | {v('tok_200m')} | Sparse micro-nets with learned router vs flat | {v('s5a_hybrid')} vs {v('s4_flat')} | {v('s5a_d_hybrid')} | {v('s5a_speed_pct')} | `SCALE_WIN` |")
    t.append(f"| 2 | {v('s9_params')} | {v('tok_200m')} | Same micro-nets with a frozen random router vs flat | {v('s5a_random')} vs {v('s4_flat')} | {v('s5a_d_random')} | not compared | `MIXED_ATTRIBUTION` |")
    t.append(f"| 3 | {v('s9_params')} | {v('tok_200m')} | Looped core, no Limbic, vs flat | {v('s6_loop_flat')} vs {v('s4_flat')} | {v('s6_d_loop')} | {v('s6_loop_speed_pct')} | `LOOP_CORTEX_CONFIRMED` |")
    t.append(f"| 4 | {v('s9_params')} | {v('tok_200m')} | Looped core with Limbic vs looped core without | {v('s6_loop_hybrid')} vs {v('s6_loop_flat')} | {v('s6_d_hybrid')} | {v('s6_hybrid_speed_pct')} | Missed `LOOP_ORGANOS_WIN` by {v('s6_missed_by')} |")
    t.append(f"| 5 | {v('size_110m')} | {v('g2_eq_tokens')}, equal tokens | Hybrid vs looped flat | {v('g2_eq_hybrid')} vs {v('g2_eq_flat')} | {v('g2_eq_d_fineweb')} | not compared | Secondary reading; row 6 is the registered test |")
    t.append(f"| 6 | {v('size_110m')} | Equal wall-clock: {v('g2_end_hybrid_tokens')} vs {v('g2_end_flat_tokens')} | Hybrid vs looped flat | {v('g2_end_hybrid')} vs {v('g2_end_flat')} | {v('g2_end_d_fineweb')} | {v('g2_token_pct')} tokens in the same time | Gate 2 failed (bar: {v('g2_bar')} better) |")
    t.append(f"| 7 | {v('wm85_size')} | {v('wm85_tokens_r3')} | Cyclic WhiteMatter + gated-LIF Limbic vs full-KV control | {v('wm85_786_apex')} vs {v('wm85_786_ctrl')} | {v('wm85_786_d_apex')} | {v('wm85_speed_pct_apex')} | Equal-token bar met |")
    t.append(f"| 8 | {v('wm85_size')} | {v('wm85_tokens_mid')}, mid-run | Same arm vs control | {v('wm85_131_apex')} vs {v('wm85_131_ctrl')} | {v('wm85_131_d_apex')} | {v('wm85_speed_pct_apex')} | Equal-token bar met |")
    t.append(f"| 9 | {v('wm85_size')} | {v('wm85_tokens_final')} | Same arm vs control | {v('wm85_262_apex')} vs {v('wm85_262_ctrl')} | {v('wm85_262_d_apex')} | {v('wm85_speed_pct_apex')} | Equal-token bar not met |")
    t.append(f"| 10 | {v('wm85_size')} | {v('wm85_tokens_final')} | Feed-forward WhiteMatter + gated-LIF Limbic vs control | {v('wm85_262_ff')} vs {v('wm85_262_ctrl')} | {v('wm85_262_d_ff')} | {v('wm85_speed_pct_ff')} | Equal-token bar not met |")
    t.append(f"| 11 | {v('wm250_size')} | {v('wm250_tokens')} | Cyclic WhiteMatter + Limbic vs control, both 64 experts | {v('wm250_final_a64')} vs {v('wm250_final_ctrl')} | {v('wm250_final_d_a64')} | {v('wm250_speed_pct_a64')} | Plan gate of {v('p250_gate_win')} not met |")
    t.append(f"| 12 | {v('wm250_size')} | {v('wm250_tokens')} | Same arm with 16 experts vs the 64-expert control | {v('wm250_final_a16')} vs {v('wm250_final_ctrl')} | {v('wm250_final_d_a16')} | {v('wm250_speed_pct_a16')} | Not matched: expert layout differs |")
    t.append(f"| 13 | {v('size_50m')} | {v('g11_tokens')} | Feed-forward WhiteMatter + linear Limbic vs full-KV control (`kv_evict=0`) | {v('g11_val_wlin')} vs {v('g11_val_ctrl')} | {v('g11_d_wlin')} | {v('g11_speed_pct_wlin')} | Dead MoE (`0.000`); lost 5/5 domains to row 14 |")
    t.append(f"| 14 | {v('size_50m')} | {v('g11_tokens')} | Feed-forward WhiteMatter, no Limbic, vs full-KV control (`kv_evict=0`) | {v('g11_val_wnol')} vs {v('g11_val_ctrl')} | {v('g11_d_wnol')} | {v('g11_speed_pct_wnol')} | Parity bar met (Seed 0; 1 seed) |")
    t.append("")
    t.append("Rows 5 and 6 report the FineWeb validation set; the other four domains agree in sign (see Finding 3). Rows 7 to 14 report the mean of five validation domains.\n")

    t.append("### Table 2. Per-domain difference at the three matched WhiteMatter comparisons\n")
    t.append("Difference = WhiteMatter arm minus full-KV control, in nats. Negative means the WhiteMatter arm is better.\n")
    t.append("| Comparison | FineWeb | Philosophy | Code | Math | Books | Mean |")
    t.append("|---|---|---|---|---|---|---|")
    t.append(f"| {v('wm85_size')} model, {v('wm85_tokens_final')} tokens (Table 1 row 9) | {v('wm85_262_dom_fineweb')} | {v('wm85_262_dom_philosophy')} | {v('wm85_262_dom_code')} | {v('wm85_262_dom_math')} | {v('wm85_262_dom_books')} | {v('wm85_262_d_apex')} |")
    t.append(f"| {v('wm250_size')} model, {v('wm250_tokens')} tokens (Table 1 row 11) | {v('wm250_dom_fineweb')} | {v('wm250_dom_philosophy')} | {v('wm250_dom_code')} | {v('wm250_dom_math')} | {v('wm250_dom_books')} | {v('wm250_final_d_a64')} |")
    t.append(f"| {v('size_50m')} model, {v('g11_tokens')} tokens, no Limbic (Table 1 row 14) | {v('g11_dom_wnol_fineweb')} | {v('g11_dom_wnol_philosophy')} | {v('g11_dom_wnol_code')} | {v('g11_dom_wnol_math')} | {v('g11_dom_wnol_books')} | {v('g11_d_wnol')} |")
    t.append("")

    t.append("### Table 3. The registered bars of the 85M campaign and what happened\n")
    t.append("| Registered bar (`PREREG_whitematter_v1.md`) | Outcome |")
    t.append("|---|---|")
    t.append(f"| Beat the control by at least {v('wm85_bar_wall')} nats after {v('wm85_wall_minutes')} minutes of equal wall-clock time | Not met. Best non-control arm minus control: {v('wm85_round1_d')} (round 1), {v('wm85_round2a_d')} (round 2a), {v('wm85_round2b_d')} (round 2b). Rounds 3 and 4 used fixed steps and did not test this bar. |")
    t.append(f"| Beat the control by at least {v('wm85_bar_token')} nats at equal tokens (registered at {v('wm85_bar_token_at')} tokens) | Met at {v('wm85_tokens_r3')} tokens ({v('wm85_786_d_apex')}) and at {v('wm85_tokens_mid')} tokens ({v('wm85_131_d_apex')}). Not met at {v('wm85_tokens_final')} tokens ({v('wm85_262_d_apex')}). |")
    t.append(f"| Carry at least {v('wm85_bar_carry')} nats and swap penalty at least {v('wm85_bar_swap')} nats after a KV wipe | Met at {v('wm85_tokens_final')} tokens: carry {v('wm85_carry_apex_philosophy')} (Philosophy) and {v('wm85_carry_apex_books')} (Books); swap penalty {v('wm85_swap_apex_philosophy')} and {v('wm85_swap_apex_books')}. {v('wm85_carry_ndocs')} documents per domain, no interval. |")
    t.append("")

    t.append("### Table 4. The gates in the 217M plan and what happened\n")
    t.append("The plan (`notes/scale250m_finer_grained_moe_plan_2026-12-09.md`) was written while the first arm was still training, so it is a plan and not a sealed pre-registration.\n")
    t.append("| Gate in the plan | Outcome |")
    t.append("|---|---|")
    t.append(f"| WhiteMatter arm beats the full-KV control by at least {v('p250_gate_win')} nats at {v('wm250_tokens')} tokens | Not met: {v('wm250_final_d_a64')} |")
    t.append(f"| Carry above {v('p250_gate_carry')} nats after a KV wipe, Philosophy and Books | Not met: {v('wm250_carry_a64_philosophy')} and {v('wm250_carry_a64_books')} |")
    t.append(f"| 2-pass cyclic mode within {v('p250_gate_parity2')} of exact autoregressive perplexity, and within {v('p250_gate_parity6')} at 6 passes | 2-pass not met: {v('wm250_parity2_a64')}. 6-pass met: {v('wm250_parity6_a64')} |")
    t.append(f"| 64 experts beat 16 experts by at least {v('p250_gate_gran')} nats | Not met, opposite sign: the 64-expert arm is {v('wm250_gran_d')} worse |")
    t.append(f"| Block diffusion within {v('p250_gate_bd3')} nats of the autoregressive arm | Not met: {v('bd3_gap')} at {v('wm250_mid_tokens')} tokens; the arm was stopped |")
    t.append("| Criticality statistics inside the stated ranges | Readings were inside the ranges, but Table 7 shows the probe cannot tell a critical system from a non-critical one |")
    t.append("")

    t.append("### Table 5. Memory that survives a cache wipe\n")
    t.append("Carry = loss with the Limbic state reset, minus loss with it carried across the wipe. Swap penalty = loss with another document's state swapped in, minus loss with the right one. Positive means the carried state helps.\n")
    t.append("| Setting | Seeds | Documents | Carry (nats) | Swap penalty (nats) | Interval |")
    t.append("|---|---|---|---|---|---|")
    t.append(f"| Frozen LFM3-Omni-2B plus a {v('lfm_params')}-parameter Limbic module, Philosophy | 2 | {v('lfm_docs_phil')} | {v('lfm_phil')} | positive | 95% [{v('lfm_phil_lo')}, {v('lfm_phil_hi')}] |")
    t.append(f"| Same, FineWeb-Edu | 2 | {v('lfm_docs_fw')} | {v('lfm_fw')} | positive | 95% [{v('lfm_fw_lo')}, {v('lfm_fw_hi')}] |")
    t.append(f"| Same, ArXiv papers held out from all training and tuning | 2 | {v('lfm_docs_arxiv')} | {v('lfm_arxiv')} | positive | 95% [{v('lfm_arxiv_lo')}, {v('lfm_arxiv_hi')}] |")
    t.append(f"| {v('wm85_size')} WhiteMatter model, {v('wm85_tokens_final')} tokens, Philosophy / Books | 1 | {v('wm85_carry_ndocs')} each | {v('wm85_carry_apex_philosophy')} / {v('wm85_carry_apex_books')} | {v('wm85_swap_apex_philosophy')} / {v('wm85_swap_apex_books')} | none |")
    t.append(f"| {v('wm250_size')} WhiteMatter model, 64 experts, {v('wm250_tokens')} tokens, Philosophy / Books | 1 | {v('wm250_carry_ndocs')} each | {v('wm250_carry_a64_philosophy')} / {v('wm250_carry_a64_books')} | {v('wm250_swap_a64_philosophy')} / {v('wm250_swap_a64_books')} | none |")
    t.append(f"| {v('wm250_size')} WhiteMatter model, 16 experts, {v('wm250_tokens')} tokens, Philosophy / Books | 1 | {v('wm250_carry_ndocs')} each | {v('wm250_carry_a16_philosophy')} / {v('wm250_carry_a16_books')} | {v('wm250_swap_a16_philosophy')} / {v('wm250_swap_a16_books')} | none |")
    t.append("")

    t.append("### Table 6. Long context after a short staged fine-tune\n")
    t.append(f"All three runs start from a model trained at a {v('ctx_train')} context and fine-tune it at {v('ctx_stages')}. Gain = loss on the second half of a 16K document when the model sees only a {v('ctx_train')} window, minus the loss on the same tokens when it sees the whole document, on {v('lc_ndocs')} held-out long documents. Passkey accuracy uses {v('lc_passkey_trials')} trials per depth.\n")
    t.append(f"| Model | Fine-tune tokens | 16K gain (nats) | 95% interval | Documents improved | Passkey accuracy at {v('ctx_passkey')} |")
    t.append("|---|---|---|---|---|---|")
    t.append(f"| Cyclic WhiteMatter, RoPE base {v('lc_rope_cyc2m')} | {v('lc_tokens_cyc2m')} | {v('lc_gain_cyc2m')} | {v('lc_ci_cyc2m')} | {v('lc_frac_cyc2m')} | {v('lc_passkey_cyc2m')} |")
    t.append(f"| Cyclic WhiteMatter, RoPE base {v('lc_rope_cyc50k')} | {v('lc_tokens_cyc50k')} | {v('lc_gain_cyc50k')} | {v('lc_ci_cyc50k')} | {v('lc_frac_cyc50k')} | {v('lc_passkey_cyc50k')} |")
    t.append(f"| Feed-forward WhiteMatter, RoPE base {v('lc_rope_ff2m')} | {v('lc_tokens_ff2m')} | {v('lc_gain_ff2m')} | {v('lc_ci_ff2m')} | {v('lc_frac_ff2m')} | {v('lc_passkey_ff2m')} |")
    t.append("")

    t.append("### Table 7. The criticality probe gives the same reading on a signal that cannot be critical\n")
    t.append(f"Model = {v('crit_n')} probe measurements across the {v('wm85_size')} and {v('wm250_size')} runs. Surrogate = {v('crit_null_n')} runs of leaky units driven by random noise, with no connections between units; half of the runs add a weak common input.\n")
    t.append("| Statistic | Trained models | Non-critical surrogate | Does the probe separate them? |")
    t.append("|---|---|---|---|")
    t.append(f"| Branching ratio, conditional estimate | {v('crit_model_sigma_cond')} | {v('crit_null_sigma_cond')} | No |")
    t.append(f"| Branching ratio, regression estimate | {v('crit_model_sigma_mr')} | {v('crit_null_sigma_mr')} | No |")
    t.append(f"| Avalanche size exponent | {v('crit_model_tau')} | {v('crit_null_tau')} | No |")
    t.append(f"| Share of units firing | {v('crit_model_fire')} | {v('crit_null_fire')} (set to match) | n/a |")
    t.append(f"| Spectral slope of the slow state | {v('crit_model_psd_z')} | {v('crit_null_psd')} | Yes, they differ |")
    t.append("")

    t.append(f"### Table 8. The {v('s9_params')} model trained on more data (no control at these sizes)\n")
    t.append("| Training tokens | Validation loss (nats) | Verdict as registered |")
    t.append("|---|---|---|")
    t.append(f"| {v('tok_200m')} | {v('s7a_armb')} | `LOCAL_PRELUDE_WIN` |")
    t.append(f"| {v('tok_500m')}, first recipe | {v('s7_stall')} | `SCALE_500M_STALL` |")
    t.append(f"| {v('tok_500m')}, learning rate straight to zero | {v('s7b_loss')} | `SCALE_500M_STRONG` |")
    t.append(f"| {v('tok_1b')}, {v('wd_step8')} | {v('s8_loss')} | `SCALE_1B_STRONG` |")
    t.append(f"| {v('tok_1b')}, {v('wd_step8b')} | {v('s8b_loss')} | `WD035_WIN` |")
    t.append(f"| {v('tok_4b')} | {v('s9_loss')} | `SCALE_4B_STRONG` |")
    t.append("")

    t.append(f"### Table 9. The {v('size_50m')} run: {v('wm50_tokens_total')} tokens in three context stages (single run, no control)\n")
    t.append(f"Feed-forward WhiteMatter with a gated-LIF Limbic, {v('wm50_params')} parameters, {v('wm50_steps_total')} steps. Training speed is tokens per second on one Colab TPU v6e-1, measured inside each session so that start-up time is left out.\n")
    t.append("| Stage | Context (tokens) | Training tokens | RoPE base | Long-document share of the mix | Training speed |")
    t.append("|---|---|---|---|---|---|")
    for n, tag in enumerate(("s1", "s2", "s3"), start=1):
        t.append(f"| {n} | {v(f'wm50_{tag}_ctx')} | {v(f'wm50_{tag}_tokens')} | {v(f'wm50_{tag}_rope')} | {v(f'wm50_{tag}_long')} | {v(f'wm50_{tag}_speed')} |")
    t.append("")

    t.append(f"### Table 10. Validation loss of the {v('size_50m')} run at the end of training (single run, no control)\n")
    t.append(f"Loss in nats, computed after the run from the final checkpoint, with bf16-rounded weights in float32. The 16K column covers the first {v('wm50_val16_windows')} windows of {v('wm50_s3_ctx')} tokens in each validation file. The 8K column covers the first {v('wm50_val8_windows')} windows of {v('wm50_s2_ctx')} tokens, which is one eighth of that text. The two columns cover different text, so their difference is not a context-length effect. The interval is a normal 95% interval from the standard error over windows. It shows the sampling error of the estimate, not run-to-run noise. For Books the log holds {v('wm50_val16_books_nlog')} of the {v('wm50_val16_windows')} window losses, and the standard error uses those.\n")
    t.append("| Domain | Loss at 16K context | 95% interval | Loss at 8K context |")
    t.append("|---|---|---|---|")
    for dom, label in DOMAINS_50M:
        t.append(f"| {label} | {v(f'wm50_val16_{dom}')} | {v(f'wm50_val16_{dom}_ci')} | {v(f'wm50_val8_{dom}')} |")
    t.append(f"| Mean of five | {v('wm50_val16_mean')} | {v('wm50_val16_mean_ci')} | {v('wm50_val8_mean')} |")
    t.append("")

    t.append("### Table 11. Real GPU KV cache and 16K decode benchmark (BF16 on RTX 3050, 3,790 MiB VRAM)\n")
    t.append(f"Exact incremental KV-cached decode (`scripts/bench_kv_inference.py`, {v('kvb_decode_steps')} timed steps per point, fp32 prefill-vs-decode logit parity within `{v('kvb_parity_max')}`). Full-allocation mode compares feed-forward WhiteMatter (7/16 KV) against standard full-KV controls (16/16 KV). Ring-buffer Local Prelude (`W=256`) pushes KV savings to `{v('kvb_50m_ring_kv_pct')}`.\n")
    t.append("| Model scale (16K context) | KV bytes/tok (WM vs ctrl) | Matched-batch peak VRAM | Max 16K batch before OOM | Eager B=1 decode tok/s | Peak aggregate decode tok/s |")
    t.append("|---|---|---|---|---|---|")
    for scale, label in (("50m", "50M (`organos_wm_50m`)"), ("216m", "216M (`ff_250m_16exp`)"), ("1b", "1B (`organos_wm_1b`)")):
        p = f"kvb_{scale}_full"
        t.append(
            f"| {label} | {v(p+'_kv_wm')} vs {v(p+'_kv_ctrl')} ({v(p+'_kv_pct')}) "
            f"| B={v(p+'_matchb')}: {v(p+'_vram_wm')} vs {v(p+'_vram_ctrl')} MiB ({v(p+'_vram_pct')}) "
            f"| {v(p+'_maxb_wm')} vs {v(p+'_maxb_ctrl')} ({v(p+'_maxb_mult')}) "
            f"| {v(p+'_b1_wm')} vs {v(p+'_b1_ctrl')} ({v(p+'_b1_pct')}) "
            f"| {v(p+'_peak_wm')} vs {v(p+'_peak_ctrl')} ({v(p+'_peak_pct')}) |"
        )
    t.append("")

    t.append("### Table 12. Mechanistic and long-context probes on the finished 50M x 20B checkpoint\n")
    t.append(f"Evaluated in float32 from the final bf16-rounded checkpoint (`scripts/probe_wm50m.py`, Gate-0 JAX parity `{v('p50_g0_diff')}` on FineWeb 8K). Wipe damage = reset loss minus unwiped loss; recovery share = carry divided by wipe damage.\n")
    t.append("| Probe | Measured outcome |")
    t.append("|---|---|")
    t.append(f"| 16K context gain (2K window vs full 16K, second half) | {v('p50_16k_gain')} nats, 95% CI {v('p50_16k_ci')}, {v('p50_16k_docs')} docs improved ({v('p50_16k_full')} vs {v('p50_16k_short')}) |")
    t.append(f"| Passkey retrieval ({v('p50_pk_trials')} trials/depth, 4K / 8K / 16K) | Token acc: {v('p50_pk_tok')}; 5-digit exact: {v('p50_pk_exact')} |")
    t.append(f"| KV-wipe recovery at 4x512 (Phil / Books / Code, {v('p50_wipe_512_philosophy_n')} docs each) | Carry {v('p50_wipe_512_philosophy_carry')} / {v('p50_wipe_512_books_carry')} / {v('p50_wipe_512_code_carry')} of {v('p50_wipe_512_philosophy_dmg')} / {v('p50_wipe_512_books_dmg')} / {v('p50_wipe_512_code_dmg')} wipe damage ({v('p50_wipe_512_philosophy_pct')} / {v('p50_wipe_512_books_pct')} / {v('p50_wipe_512_code_pct')}); swap {v('p50_wipe_512_philosophy_swap')} / {v('p50_wipe_512_books_swap')} / {v('p50_wipe_512_code_swap')} |")
    t.append(f"| KV-wipe recovery at 4x2048 (Phil / Books / Code) | Carry {v('p50_wipe_2048_philosophy_carry')} / {v('p50_wipe_2048_books_carry')} / {v('p50_wipe_2048_code_carry')} ({v('p50_wipe_2048_philosophy_pct')} / {v('p50_wipe_2048_books_pct')} / {v('p50_wipe_2048_code_pct')}); swap {v('p50_wipe_2048_philosophy_swap')} / {v('p50_wipe_2048_books_swap')} / {v('p50_wipe_2048_code_swap')} |")
    t.append(f"| Eval-time slow Limbic ablation / MoE bias ablation | Slow path: {v('p50_abl_slow_2k')} (2K), {v('p50_abl_slow_16k')} (16K); MoE bias: {v('p50_abl_moe_2k')} (2K), {v('p50_abl_moe_16k')} (16K) |")
    t.append(f"| LIF gate diagnostics & {v('p50_ksweep_ratio')} sharpness sweep (`kappa` {v('p50_ksweep_lo')} to {v('p50_ksweep_hi')}) | `theta_mean` = {v('p50_theta_mean')}, `u1_rms` = {v('p50_u1_rms_2k')}–{v('p50_u1_rms_16k')}, fire rate {v('p50_fire_2k')}–{v('p50_fire_16k')}; 2K val spread {v('p50_ksweep_span')} nats ({v('p50_ksweep_min')}–{v('p50_ksweep_max')}) |")
    t.append("")

    t.append(f"### Table 13. Clean 3-arm 50M WhiteMatter and Limbic ablation (Seed {v('g11_seed')}, {v('g11_tokens')} tokens at 2K)\n")
    t.append(f"All three arms trained on one Colab TPU v6e-1 with `kv_evict_train_frac = 0.0`, {v('g11_tokens_stable')} stable + {v('g11_tokens_decay')} linear cooldown ({v('g11_steps')} steps), and {v('g11_skips')} skipped steps total. Single seed; measured 50M paired-seed SD in sibling `ternlimbic1` is {v('tern_sd')} nats.\n")
    t.append("| Arm | Parameters | 5-domain val (diff vs ctrl) | Final train loss | TPU speed (vs ctrl) | End `moe_min` (steps > 0.01) | Max grad norm |")
    t.append("|---|---|---|---|---|---|---|")
    t.append(f"| `ctrl_std_50m` (16/16 KV) | {v('g11_params_ctrl')} | {v('g11_val_ctrl')} (baseline) | {v('g11_train_ctrl')} | {v('g11_speed_ctrl')} ({v('g11_mins_ctrl')}m) | {v('g11_moe_end_ctrl')} ({v('g11_moe_ok_ctrl')}) | {v('g11_gnorm_max_ctrl')} |")
    t.append(f"| `wm_linear_limbic_50m` (7/16 KV) | {v('g11_params_wlin')} | {v('g11_val_wlin')} ({v('g11_d_wlin')}) | {v('g11_train_wlin')} | {v('g11_speed_wlin')} ({v('g11_speed_pct_wlin')}) | {v('g11_moe_end_wlin')} ({v('g11_moe_ok_wlin')}) | {v('g11_gnorm_max_wlin')} |")
    t.append(f"| `wm_no_limbic_50m` (7/16 KV) | {v('g11_params_wnol')} | {v('g11_val_wnol')} ({v('g11_d_wnol')}) | {v('g11_train_wnol')} | {v('g11_speed_wnol')} ({v('g11_speed_pct_wnol')}) | {v('g11_moe_end_wnol')} ({v('g11_moe_ok_wnol')}) | {v('g11_gnorm_max_wnol')} |")
    t.append("")
    return "\n".join(t)


# ----------------------------------------------------------------------------- draft check
NUMBER = re.compile(r"[+\-−]?\d[\d,]*(?:\.\d+)?(?:\s?%|[kKMB]\b)?")
STRIP = [
    re.compile(r"`[^`]*`"),                       # file names, run names, verdict names
    re.compile(r"<!--.*?-->", re.S),
    re.compile(r"https?://[^\s<>)]+"),            # URLs (GitHub, Zenodo DOI, ORCID)
    re.compile(r"\b10\.\d{4,9}/[^\s<>)]+"),       # bare DOIs
    re.compile(r"\b\d{4}-\d{4}-\d{4}-\d{3}[\dX]\b"),  # ORCID iDs
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),         # dates
    re.compile(r"\[TK:[^\]]*\]"),
    # APA 7th citation years attached to author names (never strips metrics sharing the same parentheses)
    re.compile(r"(?:[A-Z][A-Za-z0-9'\-\u00C0-\u024F]+|et al\.),\s*(?:19|20)\d{2}[a-z]?\b"),
    re.compile(r"(?:[A-Z][A-Za-z0-9'\-\u00C0-\u024F]+|et al\.)\s*\(\s*(?:19|20)\d{2}[a-z]?\b"),
    re.compile(r"\b(?:Tables?|Findings?|Sections?|Steps?|Gates?|Stages?|Phases?|Rounds?|rounds?|Rows?|rows?|Seeds?|seeds?|Lines?|lines?)\s+\d+[A-Za-z]?(?:\s*(?:,|to|and|-|–)\s*\d+[A-Za-z]?)*"),
    re.compile(r"\b(?:GAP-\d+[A-Za-z]?|RX 9060 XT|RTX 4090|RTX 3050|A100|v6e-1|v5e-1|MI300X|LFM3-Omni-2B|gfx1200|64-gram|top-\d+|4x512|4x256|4x2048|bf16|BF16|fp32|float32|H100|CC-BY-4\.0|W=256|B=\d+|2K|4K|8K|16K|216M|Claude Opus 5\.5|Gemini 4 Neon|DeepSeek-V3|Mistral 7B|Common Pile v0\.1|FlashAttention-2|Inkling 2 Mini|SmolLM2|BD3-LM|BD3)\b"),
    re.compile(r"\b(?:ROCm|PyTorch|JAX)\s+[\d.]+(?:\+rocm[\d.]+)?"),
    re.compile(r"\b(?:95|90)%"),
]


def number_tokens(text: str) -> list[str]:
    text = normalise(text)
    out = []
    for m in NUMBER.finditer(text):
        tok = m.group(0).replace(",", "").replace(" ", "")
        if tok.endswith("."):
            tok = tok[:-1]
        out.append(tok)
    return out


def check_draft(path: Path, tables: str) -> list[str]:
    if not path.exists():
        return [f"draft not found: {path}"]
    allowed: set[str] = set()
    for claim in CLAIMS.values():
        allowed.update(number_tokens(claim["value"]))
    unsigned = {a.lstrip("+-") for a in allowed}
    text = path.read_text().replace("−", "-")
    # Bibliographic reference list (years, DOIs, volumes, pages) is not experimental claims
    text = re.split(r"(?m)^##\s+References\b", text, maxsplit=1)[0]
    for pattern in STRIP:
        text = pattern.sub(" ", text)
    unknown = []
    for tok in number_tokens(text):
        bare = tok.lstrip("+-")
        if tok in allowed:
            continue
        if tok[0] not in "+-" and bare in unsigned:
            continue
        if re.fullmatch(r"\d+", bare) and int(bare) <= 14 and tok[0] not in "+-":
            continue
        unknown.append(tok)
    return sorted(set(unknown))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-draft", type=Path, help="markdown file whose numbers must all be verified claims")
    args = parser.parse_args()

    for build in (
        build_wm85,
        build_wm250,
        build_long_context,
        build_criticality,
        build_tpu,
        build_16m,
        build_other,
        build_wm50m,
        build_kv_bench,
        build_wm50m_probes,
        build_gap11,
        build_tern_noise,
    ):
        build()
    tables = build_tables()
    (EV / "findings_verified.json").write_text(json.dumps({"generated_by": "paper/evidence/evidence.py", "claims": CLAIMS}, indent=1) + "\n")
    (EV / "tables.md").write_text(tables + "\n")
    kinds: dict[str, int] = {}
    for claim in CLAIMS.values():
        kinds[claim["kind"]] = kinds.get(claim["kind"], 0) + 1
    print(f"{len(CLAIMS)} claims written: {kinds}")

    if FAILURES:
        print("CLAIMS FAILED")
        for failure in FAILURES:
            print("  FAIL", failure)
        sys.exit(1)
    print("CLAIMS OK: every text claim was found in its source; json and derived claims were computed from the source files")

    if args.check_draft:
        unknown = check_draft(args.check_draft, tables)
        if unknown:
            print(f"DRAFT CHECK FAILED: {len(unknown)} number(s) in {args.check_draft} are not verified claims:")
            print("  " + "  ".join(unknown))
            sys.exit(2)
        print(f"DRAFT OK: every number in {args.check_draft} is a verified claim")


if __name__ == "__main__":
    main()
