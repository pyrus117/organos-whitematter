#!/usr/bin/env python3
"""Split-process finisher for Phase 1B using saved Ouro & Qwen3-4B Jacobians (fits cleanly in LXC 110 12 GiB RAM)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from organos.ouro import OuroBackbone
from phase1_jspace_probes import (
    cosine_kernel,
    debiased_cka,
    decode_passages_from_val_bin,
    double_center,
    eval_trait_steering_ouro,
    extract_single_token_words_hf,
    extract_single_token_words_tokenizers_lib,
    extract_trait_vecs_hf,
    extract_trait_vecs_ouro,
    fit_procrustes,
    fit_ridge,
    fit_whiten_rotate_recolor,
    matrix_sqrt_invsqrt,
    ouro_steer_eval,
    shuffled_cka_null,
    spectral_summary,
    stem_disjoint_split,
)


def get_shared_split(ouro_tok: Any, teacher_tok: Any) -> tuple[dict[str, int], dict[str, int], list[str], list[str], list[str]]:
    ouro_words = extract_single_token_words_hf(ouro_tok)
    teacher_words = extract_single_token_words_hf(teacher_tok)
    shared_words = sorted(set(ouro_words.keys()) & set(teacher_words.keys()))
    if len(shared_words) > 3500:
        rng_w = np.random.default_rng(0)
        shared_words = sorted(rng_w.choice(shared_words, size=3500, replace=False).tolist())
    fit_words, test_words = stem_disjoint_split(shared_words, n_test=120, seed=42)
    return ouro_words, teacher_words, fit_words, test_words, fit_words + test_words


def step_extract_teacher(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ouro_dir = sorted(Path("/mnt/organos/.hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots").glob("*"))[0]
    ouro_tok = AutoTokenizer.from_pretrained(str(ouro_dir), trust_remote_code=False)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=False)
    _, teacher_words, _, _, all_eval_words = get_shared_split(ouro_tok, teacher_tok)

    print(f"[Step 1] Loading {args.teacher_model} to extract U_shared, P_t, and trait vecs...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model, dtype=torch.bfloat16, attn_implementation="eager", low_cpu_mem_usage=True
    ).to(device)
    teacher.eval()
    g_t = teacher.model.norm.weight.detach().float().cpu().numpy()
    t_tids = np.array([teacher_words[w] for w in all_eval_words], dtype=np.int64)
    U_t_shared = (teacher.lm_head.weight.detach()[t_tids].float().cpu().numpy()) * g_t[None, :]
    _, s_ut, Vt_ut = np.linalg.svd(U_t_shared - U_t_shared.mean(0, keepdims=True), full_matrices=False)
    P_t = Vt_ut[: args.proj_k].astype(np.float32)
    var_cap_t = float(np.sum(s_ut[: args.proj_k] ** 2) / np.sum(s_ut ** 2))
    n_layers = len(teacher.model.layers)
    ell_t = max(1, min(n_layers - 2, int(round(0.80 * n_layers))))
    traits = extract_trait_vecs_hf(teacher, teacher_tok, ell=ell_t)

    np.save(args.out_dir / "teacher_U_shared.npy", U_t_shared.astype(np.float32))
    np.save(args.out_dir / "teacher_P.npy", P_t)
    np.savez(args.out_dir / "teacher_traits.npz", **traits)
    (args.out_dir / "teacher_meta.json").write_text(json.dumps({"ell_t": ell_t, "var_cap_t": var_cap_t}, indent=2))
    print(f"[Step 1] Saved teacher artifacts (ell={ell_t}, var_cap={var_cap_t:.4f})", flush=True)


def step_eval_transfer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ouro_dir = sorted(Path("/mnt/organos/.hf_cache/hub/models--ByteDance--Ouro-1.4B/snapshots").glob("*"))[0]
    ouro_tok = AutoTokenizer.from_pretrained(str(ouro_dir), trust_remote_code=False)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=False)
    ouro_words, _, fit_words, test_words, all_eval_words = get_shared_split(ouro_tok, teacher_tok)

    print("[Step 2] Loading Ouro-1.4B and saved J-space matrices...", flush=True)
    ouro = OuroBackbone.from_pretrained(ouro_dir, device=device, dtype=torch.bfloat16)
    ouro.eval()
    g_ouro = ouro.norm.weight.detach().float().cpu().numpy()
    ouro_tids = np.array([ouro_words[w] for w in all_eval_words], dtype=np.int64)
    U_ouro_shared = (ouro.lm_head.weight.detach()[ouro_tids].float().cpu().numpy()) * g_ouro[None, :]
    _, s_u, Vt_u = np.linalg.svd(U_ouro_shared - U_ouro_shared.mean(0, keepdims=True), full_matrices=False)
    var_cap = float(np.sum(s_u[: args.proj_k] ** 2) / np.sum(s_u ** 2))
    P_ouro = Vt_u[: args.proj_k]

    J_ouro_map = {t: np.load(args.out_dir / f"ouro_J_tap{t}.npy").astype(np.float64) for t in (0, 1, 2)}
    Sig_ouro_map = {t: np.load(args.out_dir / f"ouro_Sigma_tap{t}.npy").astype(np.float64) for t in (0, 1, 2)}
    V_ouro_map: dict[int, np.ndarray] = {}
    ouro_specs: dict[str, Any] = {"u_svd_var_captured": round(var_cap, 4)}
    for tap in (0, 1, 2):
        ouro_specs[f"tap_{tap}_to_3"] = spectral_summary(J_ouro_map[tap])
        V_ouro_map[tap] = (U_ouro_shared @ P_ouro.T) @ J_ouro_map[tap]

    # Load teacher saved artifacts
    U_t_shared = np.load(args.out_dir / "teacher_U_shared.npy").astype(np.float64)
    P_t = np.load(args.out_dir / "teacher_P.npy").astype(np.float64)
    J_t = np.load(args.out_dir / "teacher_J.npy").astype(np.float64)
    Sig_t = np.load(args.out_dir / "teacher_Sigma.npy").astype(np.float64)
    t_meta = json.loads((args.out_dir / "teacher_meta.json").read_text())
    teacher_traits = {k: v for k, v in np.load(args.out_dir / "teacher_traits.npz").items()}
    V_teacher = (U_t_shared @ P_t.T) @ J_t

    # 110M vs Ouro-1.4B comparison
    tok_32k = Tokenizer.from_file(str(args.tok_32k))
    w32 = extract_single_token_words_tokenizers_lib(tok_32k)
    common_110_ouro = sorted(set(w32.keys()) & set(all_eval_words))
    idx_ouro_c = [all_eval_words.index(w) for w in common_110_ouro]
    tids_32_c = np.array([w32[w] for w in common_110_ouro], dtype=np.int64)
    V_ouro_ref = V_ouro_map[2][idx_ouro_c]
    K_ouro_ref = cosine_kernel(V_ouro_ref)
    Sig_o_sqrt, _ = matrix_sqrt_invsqrt(Sig_ouro_map[2], eps=1e-3)
    KS_ouro_ref = cosine_kernel(V_ouro_ref @ Sig_o_sqrt)

    Uh_c = np.load(args.out_dir / "g2_110m_hybrid_fw_U.npy")[tids_32_c]
    Uf_c = np.load(args.out_dir / "g2_110m_flat_fw_U.npy")[tids_32_c]
    ref_cmp: dict[str, Any] = {
        "n_common_words": len(common_110_ouro),
        "static_unembed_hybrid_vs_ouro": round(debiased_cka(cosine_kernel(Uh_c), cosine_kernel(U_ouro_shared[idx_ouro_c])), 4),
        "static_unembed_flat_vs_ouro": round(debiased_cka(cosine_kernel(Uf_c), cosine_kernel(U_ouro_shared[idx_ouro_c])), 4),
        "shuffled_null": shuffled_cka_null(K_ouro_ref, cosine_kernel(Uh_c), n_perm=50),
    }
    for stg in ("x_prelude", "after_pass_1", "after_pass_2", "after_pass_3"):
        Jh = np.load(args.out_dir / f"g2_110m_hybrid_fw_J_{stg}.npy")
        Jf = np.load(args.out_dir / f"g2_110m_flat_fw_J_{stg}.npy")
        Sh_s, _ = matrix_sqrt_invsqrt(np.load(args.out_dir / f"g2_110m_hybrid_fw_Sigma_{stg}.npy"), eps=1e-3)
        Sf_s, _ = matrix_sqrt_invsqrt(np.load(args.out_dir / f"g2_110m_flat_fw_Sigma_{stg}.npy"), eps=1e-3)
        Vh, Vf = Uh_c @ Jh, Uf_c @ Jf
        ref_cmp[stg] = {
            "hybrid_K_J_vs_ouro": round(debiased_cka(cosine_kernel(Vh), K_ouro_ref), 4),
            "flat_K_J_vs_ouro": round(debiased_cka(cosine_kernel(Vf), K_ouro_ref), 4),
            "hybrid_K_S_vs_ouro": round(debiased_cka(cosine_kernel(Vh @ Sh_s), KS_ouro_ref), 4),
            "flat_K_S_vs_ouro": round(debiased_cka(cosine_kernel(Vf @ Sf_s), KS_ouro_ref), 4),
        }
    Jh_p = np.load(args.out_dir / "g2_110m_hybrid_phil_J_after_pass_3.npy")
    Jf_p = np.load(args.out_dir / "g2_110m_flat_phil_J_after_pass_3.npy")
    ref_cmp["phil_after_pass_3_hybrid_vs_ouro"] = round(debiased_cka(cosine_kernel(Uh_c @ Jh_p), K_ouro_ref), 4)
    ref_cmp["phil_after_pass_3_flat_vs_ouro"] = round(debiased_cka(cosine_kernel(Uf_c @ Jf_p), K_ouro_ref), 4)

    # Also compare 110M hybrid vs flat directly against Qwen3-4B!
    V_t_ref = V_teacher[idx_ouro_c]
    K_t_ref = cosine_kernel(V_t_ref)
    for stg in ("x_prelude", "after_pass_1", "after_pass_2", "after_pass_3"):
        Jh = np.load(args.out_dir / f"g2_110m_hybrid_fw_J_{stg}.npy")
        Jf = np.load(args.out_dir / f"g2_110m_flat_fw_J_{stg}.npy")
        ref_cmp[stg]["hybrid_K_J_vs_qwen3_4b"] = round(debiased_cka(cosine_kernel(Uh_c @ Jh), K_t_ref), 4)
        ref_cmp[stg]["flat_K_J_vs_qwen3_4b"] = round(debiased_cka(cosine_kernel(Uf_c @ Jf), K_t_ref), 4)

    # Teacher vs Ouro CKA
    K_t = cosine_kernel(V_teacher)
    Sig_t_sqrt, _ = matrix_sqrt_invsqrt(Sig_t, eps=1e-3)
    KS_t = cosine_kernel(V_teacher @ Sig_t_sqrt)
    cka_t_ouro: dict[str, Any] = {
        "teacher_layer": t_meta["ell_t"],
        "teacher_u_svd_var_captured": round(t_meta["var_cap_t"], 4),
        "static_unembed_cka": round(debiased_cka(cosine_kernel(U_t_shared), cosine_kernel(U_ouro_shared)), 4),
        "shuffled_null": shuffled_cka_null(K_t, cosine_kernel(V_ouro_map[2]), n_perm=50),
    }
    for tap in (0, 1, 2):
        Ko = cosine_kernel(V_ouro_map[tap])
        Sig_o_s, _ = matrix_sqrt_invsqrt(Sig_ouro_map[tap], eps=1e-3)
        KSo = cosine_kernel(V_ouro_map[tap] @ Sig_o_s)
        cka_t_ouro[f"tap_{tap}"] = {
            "K_J_cka": round(debiased_cka(K_t, Ko), 4),
            "K_S_cka": round(debiased_cka(KS_t, KSo), 4),
        }

    # Causal steering & Appendix N thought-swaps on Ouro-1.4B
    ouro_traits_t0 = extract_trait_vecs_ouro(ouro, ouro_tok, tap=0)
    ouro_traits_t2 = extract_trait_vecs_ouro(ouro, ouro_tok, tap=2)
    phil_passages = decode_passages_from_val_bin(args.data_dir / "val_philosophy_ethics.bin", args.data_dir / "tokenizer.json", n_passages=16)
    prompt_seqs = [ouro_tok.encode(t, add_special_tokens=False)[:128] for t in phil_passages if len(ouro_tok.encode(t, add_special_tokens=False)) >= 128][:8]
    prompt_ids = torch.tensor(prompt_seqs, dtype=torch.long)

    n_fit = len(fit_words)
    X_fit, X_test = V_teacher[:n_fit], V_teacher[n_fit:]
    n_steer = min(40, len(test_words))
    eval_word_indices = np.concatenate([
        np.arange(n_fit, n_fit + n_steer),
        np.linspace(0, n_fit - 1, min(460, n_fit), dtype=np.int64),
    ])
    eval_tids = ouro_tids[eval_word_indices]
    target_pos = np.arange(n_steer, dtype=np.int64)

    transfer_results: dict[str, Any] = {}
    for tap in (0, 2):
        Y_fit, Y_test = V_ouro_map[tap][:n_fit], V_ouro_map[tap][n_fit:]
        R_proc, xm, ym = fit_procrustes(X_fit, Y_fit)
        M_wrr, _, _ = fit_whiten_rotate_recolor(X_fit, Y_fit, eps=1e-2)
        W_ridge, _, _, best_lam = fit_ridge(X_fit, Y_fit, lambdas=(1e-1, 1.0, 10.0, 100.0))
        rng_s = np.random.default_rng(123)
        R_shuf, _, _ = fit_procrustes(X_fit, Y_fit[rng_s.permutation(n_fit)])

        X_ts = X_test[:n_steer] - xm
        Y_ts = Y_test[:n_steer] - ym
        vecs_own = Y_ts
        vecs_proc = X_ts @ R_proc.T
        vecs_wrr = X_ts @ M_wrr.T
        vecs_ridge = X_ts @ W_ridge.T
        vecs_shuf = X_ts @ R_shuf.T

        def _mean_cos(A: np.ndarray, B: np.ndarray) -> float:
            An = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
            Bn = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
            return float(np.mean(np.sum(An * Bn, axis=1)))

        ev_own = ouro_steer_eval(ouro, prompt_ids, tap, vecs_own, eval_tids, target_pos, alpha=0.6)
        ev_proc = ouro_steer_eval(ouro, prompt_ids, tap, vecs_proc, eval_tids, target_pos, alpha=0.6)
        ev_wrr = ouro_steer_eval(ouro, prompt_ids, tap, vecs_wrr, eval_tids, target_pos, alpha=0.6)
        ev_ridge = ouro_steer_eval(ouro, prompt_ids, tap, vecs_ridge, eval_tids, target_pos, alpha=0.6)
        ev_shuf = ouro_steer_eval(ouro, prompt_ids, tap, vecs_shuf, eval_tids, target_pos, alpha=0.6)

        own_dc = double_center(ev_own["delta_lps"])
        def _side_spearman(ev_other: dict[str, Any]) -> float:
            oth_dc = double_center(ev_other["delta_lps"])
            rhos = []
            for i in range(n_steer):
                mask = np.ones(own_dc.shape[1], dtype=bool)
                mask[i] = False
                rhos.append(float(spearmanr(own_dc[i, mask], oth_dc[i, mask]).statistic))
            return float(np.mean(rhos))

        pred_own = np.array([
            V_ouro_map[tap][eval_word_indices] @ (vecs_own[i] / (np.linalg.norm(vecs_own[i]) + 1e-12))
            for i in range(n_steer)
        ])
        pred_own_dc = double_center(pred_own)
        within_rhos = [float(spearmanr(pred_own_dc[i], own_dc[i]).statistic) for i in range(n_steer)]

        ouro_traits = ouro_traits_t0 if tap == 0 else ouro_traits_t2
        trait_report: dict[str, Any] = {}
        for tname, tvec_src in teacher_traits.items():
            tvec_own = ouro_traits[tname]
            tvec_proc = tvec_src @ R_proc.T
            tvec_wrr = tvec_src @ M_wrr.T
            tvec_shuf = tvec_src @ R_shuf.T
            def _cos1(a: np.ndarray, b: np.ndarray) -> float:
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            trait_report[tname] = {
                "cos_proc_vs_own": round(_cos1(tvec_proc, tvec_own), 4),
                "cos_wrr_vs_own": round(_cos1(tvec_wrr, tvec_own), 4),
                "cos_shuf_vs_own": round(_cos1(tvec_shuf, tvec_own), 4),
                "steer_margin_own_nats": round(eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_own, tname), 4),
                "steer_margin_proc_nats": round(eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_proc, tname), 4),
                "steer_margin_wrr_nats": round(eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_wrr, tname), 4),
                "steer_margin_shuf_nats": round(eval_trait_steering_ouro(ouro, ouro_tok, tap, tvec_shuf, tname), 4),
            }

        transfer_results[f"tap_{tap}"] = {
            "ridge_best_lambda": best_lam,
            "within_model_jlens_spearman": round(float(np.mean(within_rhos)), 4),
            "heldout_vec_cos": {
                "procrustes": round(_mean_cos(vecs_proc, vecs_own), 4),
                "whiten_rotate_recolor": round(_mean_cos(vecs_wrr, vecs_own), 4),
                "ridge": round(_mean_cos(vecs_ridge, vecs_own), 4),
                "shuffled": round(_mean_cos(vecs_shuf, vecs_own), 4),
            },
            "delta_rel_nats": {
                "own": round(ev_own["delta_rel_mean"], 4),
                "procrustes": round(ev_proc["delta_rel_mean"], 4),
                "whiten_rotate_recolor": round(ev_wrr["delta_rel_mean"], 4),
                "ridge": round(ev_ridge["delta_rel_mean"], 4),
                "shuffled": round(ev_shuf["delta_rel_mean"], 4),
            },
            "delta_rel_pos_rate": {
                "own": round(ev_own["delta_rel_pos_rate"], 4),
                "procrustes": round(ev_proc["delta_rel_pos_rate"], 4),
                "whiten_rotate_recolor": round(ev_wrr["delta_rel_pos_rate"], 4),
                "ridge": round(ev_ridge["delta_rel_pos_rate"], 4),
                "shuffled": round(ev_shuf["delta_rel_pos_rate"], 4),
            },
            "side_effect_spearman_vs_own": {
                "procrustes": round(_side_spearman(ev_proc), 4),
                "whiten_rotate_recolor": round(_side_spearman(ev_wrr), 4),
                "ridge": round(_side_spearman(ev_ridge), 4),
                "shuffled": round(_side_spearman(ev_shuf), 4),
            },
            "trait_thought_swaps": trait_report,
        }
        print(f"  [Ouro tap={tap} Transfer]: {json.dumps(transfer_results[f'tap_{tap}'])}", flush=True)

    summary_path = args.out_dir / "phase1_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["probe_1b"] = {
        "teacher_model": args.teacher_model,
        "n_shared_words": len(all_eval_words),
        "n_fit_words": len(fit_words),
        "n_test_words": len(test_words),
        "ouro_pass_spectra": ouro_specs,
        "organos_110m_vs_ouro_1_4b": ref_cmp,
        "teacher_vs_ouro_cka": cka_t_ouro,
        "cross_model_transfer": transfer_results,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\nALL DONE! Merged summary saved to", summary_path, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--step", choices=["teacher", "eval"], required=True)
    p.add_argument("--out-dir", type=Path, default=Path("/mnt/organos/runs/phase1_jspace"))
    p.add_argument("--data-dir", type=Path, default=Path("/mnt/organos/data"))
    p.add_argument("--tok-32k", type=Path, default=Path("/mnt/organos/repo/data_32k_20b/tokenizer_32k.json"))
    p.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--proj-k", type=int, default=512)
    args = p.parse_args()
    if args.step == "teacher":
        step_extract_teacher(args)
    else:
        step_eval_transfer(args)


if __name__ == "__main__":
    main()
