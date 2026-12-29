"""Standalone training loop for Organos with checkpoint resume, BPB reporting, and NaN guard."""
from __future__ import annotations

import contextlib
import json
import math
import resource
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from organos.config import ExperimentConfig, ModelConfig, TrainConfig
from organos.data import EpochWindowSampler, bytes_per_token, eval_starts, nats_to_bpb, open_stream, sample_batch
from organos.model import OrganosLM, build_model
from organos.optim import build_optimizers


def peak_rss_mib() -> float:
    """Peak host RAM (resident set size) in MiB on Linux."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def peak_vram_mib(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)


def autocast_ctx(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def lr_schedule(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float,
    *,
    schedule: str = "cosine",
    decay_ratio: float = 0.10,
    decay_steps: int | None = None,
) -> float:
    """Linear warmup followed by either cosine decay ('cosine') or Warmup-Stable-Decay ('wsd')."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return base_lr
    if schedule == "cosine":
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
    if schedule == "wsd":
        d_steps = int(decay_steps) if decay_steps is not None else int(round(total_steps * decay_ratio))
        d_steps = max(0, min(d_steps, max(0, total_steps - warmup_steps)))
        decay_start = total_steps - d_steps
        if d_steps == 0 or step < decay_start:
            return base_lr
        prog = 1.0 if d_steps <= 1 else min(1.0, (step - decay_start) / float(d_steps - 1))
        return base_lr * (1.0 - prog * (1.0 - min_lr_ratio))
    raise ValueError(f"unknown lr_schedule {schedule!r}; expected 'cosine' or 'wsd'")


@torch.no_grad()
def evaluate(
    model: OrganosLM,
    val_stream: np.memmap | np.ndarray,
    ctx: int,
    eval_tokens: int,
    micro: int,
    device: torch.device,
    precision: str,
) -> dict[str, float]:
    """Evaluate average cross-entropy loss (nats) and limbic health diagnostics on val windows."""
    model.eval()
    starts = eval_starts(len(val_stream), ctx, eval_tokens)
    total_loss = 0.0
    total_count = 0

    has_limbic = model.limbic is not None
    node_counts_sum: torch.Tensor | None = None
    fire_rate_sum = 0.0
    active_tok_sum = 0.0
    lateral_sum = 0.0
    active_min = float("inf")
    active_max = 0.0
    comp_ratio_sum = 0.0
    router_g_sum = 0.0
    router_cap_sum = 0.0
    router_tau_last: float | None = None
    comp_batches = 0
    n_batches = 0

    # Zero-theme ablation on up to 64 validation windows to measure Cortex dependence on themes
    ablation_windows = min(len(starts), 64)
    abl_loss_full = 0.0
    abl_loss_zero = 0.0
    abl_count = 0

    for i in range(0, len(starts), micro):
        batch_starts = starts[i : i + micro]
        x, y = sample_batch(val_stream, batch_starts, ctx, device)
        with autocast_ctx(device, precision):
            _, loss, aux = model(x, targets=y)
        assert loss is not None
        n_pos = x.numel()
        loss_val = float(loss.item())
        total_loss += loss_val * n_pos
        total_count += n_pos

        if "compression_ratio" in aux:
            comp_ratio_sum += float(aux["compression_ratio"])
            router_g_sum += float(aux.get("router_g_prob", 0.0))
            router_cap_sum += float(aux.get("router_capped_share", 0.0))
            if "router_tau_cos" in aux:
                router_tau_last = float(aux["router_tau_cos"])
            comp_batches += 1

        if has_limbic and "node_counts" in aux:
            nc = aux["node_counts"].detach().float().cpu()
            node_counts_sum = nc if node_counts_sum is None else node_counts_sum + nc
            fire_rate_sum += float(aux["fire_rate"])
            active_tok_sum += float(aux["active_per_token"])
            lateral_sum += float(aux["lateral_share"])
            active_min = min(active_min, float(aux["active_min"]))
            active_max = max(active_max, float(aux["active_max"]))
            n_batches += 1

            if i < ablation_windows:
                zero_theme = torch.zeros(x.shape[0], x.shape[1], model.cfg.theme_dim, device=device)
                with autocast_ctx(device, precision):
                    _, z_loss, _ = model(x, targets=y, theme_ctx=zero_theme)
                assert z_loss is not None
                abl_loss_full += loss_val * n_pos
                abl_loss_zero += float(z_loss.item()) * n_pos
                abl_count += n_pos

    model.train()
    out: dict[str, float] = {
        "val_loss": total_loss / max(1, total_count),
        "val_tokens": float(total_count),
    }
    if comp_batches > 0:
        out["compression_ratio"] = comp_ratio_sum / comp_batches
        out["router_g_prob"] = router_g_sum / comp_batches
        out["router_capped_share"] = router_cap_sum / comp_batches
        if router_tau_last is not None:
            out["router_tau_cos"] = router_tau_last
    if has_limbic and n_batches > 0 and node_counts_sum is not None:
        gates = [blk.theme_gate.detach().float().item() for blk in model.blocks if blk.theme_gate is not None]
        gate_rms = math.sqrt(sum(g * g for g in gates) / max(1, len(gates))) if gates else 0.0
        out.update(
            {
                "live_node_share": float((node_counts_sum > 0).float().mean().item()),
                "fire_rate": fire_rate_sum / n_batches,
                "active_per_token": active_tok_sum / n_batches,
                "active_min": active_min,
                "active_max": active_max,
                "lateral_share": lateral_sum / n_batches,
                "mean_threshold": float(model.limbic.theta.float().mean().item()),  # type: ignore[union-attr]
                "theme_gate_rms": gate_rms,
            }
        )
        if abl_count > 0:
            full_slice = abl_loss_full / abl_count
            zero_slice = abl_loss_zero / abl_count
            out["val_loss_no_themes"] = zero_slice
            out["theme_ablation_delta"] = zero_slice - full_slice
    qk_gains = [blk.attn.qk_gain().detach().float() for blk in model.blocks if blk.attn.qk_gain() is not None]
    if qk_gains:
        g_all = torch.cat(qk_gains, dim=0)
        out["qk_gain_min"] = float(g_all.min().item())
        out["qk_gain_mean"] = float(g_all.mean().item())
        out["qk_gain_max"] = float(g_all.max().item())
    if hasattr(model, "head") and hasattr(model.head, "weight"):
        hw = model.head.weight.detach().float()
        out["head_weight_norm"] = float(hw.norm().item())
        out["head_row_norm_max"] = float(hw.norm(dim=-1).max().item())
    return out


def save_checkpoint(
    path: Path,
    step: int,
    model: OrganosLM,
    optimizers: list[torch.optim.Optimizer],
    rng_state: dict[str, Any],
    cfg: ExperimentConfig,
    seed: int,
    epoch_window_offset: int = 0,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "seed": seed,
            "epoch_window_offset": int(epoch_window_offset),
            "config": cfg.to_dict(),
            "model": model.state_dict(),
            "optimizers": [opt.state_dict() for opt in optimizers],
            "rng": rng_state,
        },
        tmp,
    )
    tmp.replace(path)


def trim_jsonl(path: Path, keep_before_step: int) -> None:
    if not path.exists():
        return
    kept = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rec_step = rec.get("step", -1)
        # Eval records log 1-indexed completed steps (step + 1), while train records log 0-indexed step
        if (rec.get("event") == "eval" and rec_step <= keep_before_step) or rec_step < keep_before_step:
            kept.append(line)
    path.write_text("".join(line + "\n" for line in kept))


def _clip_and_check_grads(raw_model: nn.Module, grad_clip: float) -> bool:
    """Clip gradients (separately for limbic vs. Cortex so BPTT spikes cannot throttle Cortex) and verify finiteness."""
    if grad_clip > 0.0:
        has_limbic = getattr(raw_model, "limbic", None) is not None
        if has_limbic:
            limbic_params = [p for n, p in raw_model.named_parameters() if n.startswith("limbic.") and p.grad is not None]
            cortex_params = [p for n, p in raw_model.named_parameters() if not n.startswith("limbic.") and p.grad is not None]
            ok_t: torch.Tensor | None = None
            if limbic_params:
                lnorm = torch.nn.utils.clip_grad_norm_(limbic_params, grad_clip)
                ok_t = torch.isfinite(lnorm)
            if cortex_params:
                cnorm = torch.nn.utils.clip_grad_norm_(cortex_params, grad_clip)
                ok_t = torch.isfinite(cnorm) if ok_t is None else (ok_t & torch.isfinite(cnorm))
            return True if ok_t is None else bool(ok_t.item())
        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), grad_clip)
        return bool(torch.isfinite(gnorm).item())
    return all(bool(torch.isfinite(p.grad).all().item()) for p in raw_model.parameters() if p.grad is not None)


def run_training(
    cfg: ExperimentConfig,
    out_dir: str | Path,
    seed: int = 0,
    device_str: str | None = None,
    max_steps: int | None = None,
    limbic: nn.Module | None = None,
) -> dict[str, Any]:
    """Train a model from cfg, supporting seamless checkpoint resume."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / "results.json"
    if results_path.exists() and max_steps is None:
        raise RuntimeError(f"{out} already holds a finished run ({results_path}); refusing to overwrite")

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    mcfg: ModelConfig = cfg.model
    tcfg: TrainConfig = cfg.train
    if tcfg.batch % tcfg.micro != 0:
        raise ValueError(f"batch ({tcfg.batch}) must be divisible by micro ({tcfg.micro})")
    if tcfg.sample_mode not in ("random", "epoch"):
        raise ValueError(f"unknown sample_mode {tcfg.sample_mode!r}; expected 'random' or 'epoch'")
    accum_steps = tcfg.batch // tcfg.micro
    tokens_per_step = tcfg.batch * mcfg.ctx
    total_steps = max(1, tcfg.tokens // tokens_per_step)
    stop_step = min(total_steps, max_steps) if max_steps is not None else total_steps

    data_dir = Path(tcfg.data_dir)
    train_stream = open_stream(data_dir / tcfg.train_file, dtype=tcfg.dtype)
    val_stream = open_stream(data_dir / tcfg.val_file, dtype=tcfg.dtype)
    tok_path = data_dir / tcfg.tokenizer_file
    eval_tok_span = len(eval_starts(len(val_stream), mcfg.ctx, tcfg.eval_tokens)) * mcfg.ctx
    bpt = bytes_per_token(
        val_stream, tok_path if tok_path.exists() else None, dtype=tcfg.dtype, sample_tokens=eval_tok_span
    )

    max_start = len(train_stream) - mcfg.ctx - 1
    if max_start <= 0:
        raise ValueError(f"train stream too short ({len(train_stream)}) for ctx {mcfg.ctx}")
    epoch_sampler = EpochWindowSampler(len(train_stream), mcfg.ctx, seed=seed) if tcfg.sample_mode == "epoch" else None

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
        if tcfg.tf32 and getattr(torch.version, "hip", None) is None:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    model = build_model(mcfg, seed=seed, limbic=limbic).to(device)
    raw_model: OrganosLM = model  # type: ignore[assignment]
    if tcfg.compile_model and hasattr(torch, "compile"):
        # Compile per CortexBlock in-place to avoid MicroNetBank graph breaks and preserve clean state_dict keys
        for blk in raw_model.blocks:
            blk.compile()
    optimizers = build_optimizers(raw_model, tcfg)

    rng = np.random.default_rng(seed)
    start_step = 0
    epoch_window_offset = 0
    ckpt_path = out / "ckpt.pt"
    log_path = out / "train.jsonl"

    def _assert_model_cfg_match(saved_ckpt: dict[str, Any], label: str) -> None:
        saved_mcfg = saved_ckpt.get("config", {}).get("model")
        if saved_mcfg is not None:
            # Allow backward-compatible loading of older checkpoints missing newly added default fields
            cur_mcfg = cfg.to_dict()["model"]
            default_mcfg = ExperimentConfig().to_dict()["model"]
            for k, v in cur_mcfg.items():
                saved_v = saved_mcfg.get(k, default_mcfg[k])
                if saved_v != v:
                    raise ValueError(f"{label} model config mismatch on {k!r}: ckpt={saved_v!r} vs cur={v!r}")

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        _assert_model_cfg_match(ckpt, "resume")
        raw_model.load_state_dict(ckpt["model"])
        for opt, state in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(state)
        rng.bit_generator.state = ckpt["rng"]
        start_step = int(ckpt["step"])
        epoch_window_offset = int(ckpt.get("epoch_window_offset", 0))
        trim_jsonl(log_path, start_step)
    elif tcfg.init_from is not None:
        init_ckpt = torch.load(Path(tcfg.init_from), map_location=device, weights_only=False)
        _assert_model_cfg_match(init_ckpt, "init_from")
        raw_model.load_state_dict(init_ckpt["model"])
        if "optimizers" in init_ckpt and len(init_ckpt["optimizers"]) == len(optimizers):
            for opt, state in zip(optimizers, init_ckpt["optimizers"]):
                if len(state.get("param_groups", [])) != len(opt.param_groups):
                    continue
                desired = [(g.get("lr_mult", 1.0), g.get("weight_decay", 0.0), g.get("lr")) for g in opt.param_groups]
                opt.load_state_dict(state)
                for g, (lr_mult, wd, lr_val) in zip(opt.param_groups, desired):
                    g["lr_mult"] = lr_mult
                    g["weight_decay"] = wd
                    if lr_val is not None:
                        g["lr"] = lr_val
        if "rng" in init_ckpt:
            rng.bit_generator.state = init_ckpt["rng"]
        prev_batch = int(init_ckpt.get("config", {}).get("train", {}).get("batch", tcfg.batch))
        epoch_window_offset = int(init_ckpt.get("epoch_window_offset", 0)) + int(init_ckpt.get("step", 0)) * prev_batch

    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")

    step_times: list[float] = []
    val_history: list[dict[str, Any]] = []
    if start_step > 0 and log_path.exists():
        for line in log_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("event") == "eval":
                ev_rec = {k: v for k, v in rec.items() if k != "event"}
                val_history.append(ev_rec)
    nonfinite_grad_skips = 0
    consecutive_nonfinite = 0
    t_run_start = time.perf_counter()
    t_win_start = t_run_start
    win_steps = 0

    wsd_decay_start: int | None = None
    if tcfg.lr_schedule == "wsd" and total_steps > tcfg.warmup_steps:
        d_steps = int(tcfg.decay_steps) if tcfg.decay_steps is not None else int(round(total_steps * tcfg.decay_ratio))
        d_steps = max(0, min(d_steps, max(0, total_steps - tcfg.warmup_steps)))
        if 0 < d_steps < total_steps:
            wsd_decay_start = total_steps - d_steps

    model.train()
    for step in range(start_step, stop_step):
        is_last = step == stop_step - 1
        is_log_step = (step % tcfg.log_every == 0) or is_last
        is_eval_step = (tcfg.eval_every > 0 and (step + 1) % tcfg.eval_every == 0) or is_last
        is_ckpt_step = (tcfg.ckpt_every > 0 and (step + 1) % tcfg.ckpt_every == 0) or is_last
        is_milestone_step = tcfg.milestone_every > 0 and (step + 1) % tcfg.milestone_every == 0
        is_pre_decay_step = wsd_decay_start is not None and (step + 1) == wsd_decay_start

        cur_lr = lr_schedule(
            step,
            total_steps,
            tcfg.warmup_steps,
            tcfg.lr,
            tcfg.min_lr_ratio,
            schedule=tcfg.lr_schedule,
            decay_ratio=tcfg.decay_ratio,
            decay_steps=tcfg.decay_steps,
        )
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = cur_lr * group.get("lr_mult", 1.0)
            opt.zero_grad(set_to_none=True)

        step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        last_aux: dict[str, Any] = {}
        for m_idx in range(accum_steps):
            if epoch_sampler is not None:
                starts = epoch_sampler.slice_starts(
                    epoch_window_offset + step * tcfg.batch + m_idx * tcfg.micro, tcfg.micro
                )
            else:
                starts = rng.integers(0, max_start, size=tcfg.micro, dtype=np.int64)
            x, y = sample_batch(train_stream, starts, mcfg.ctx, device)
            need_aux = is_log_step and (m_idx == accum_steps - 1)
            with autocast_ctx(device, tcfg.precision):
                _, loss, aux = model(x, targets=y, compute_aux=need_aux)
            assert loss is not None
            scaled = loss / accum_steps
            scaled.backward()
            step_loss_t = step_loss_t + loss.detach().float() / accum_steps
            if aux:
                last_aux = aux

        if _clip_and_check_grads(raw_model, tcfg.grad_clip):
            consecutive_nonfinite = 0
            for opt in optimizers:
                opt.step()
            if raw_model.limbic is not None and hasattr(raw_model.limbic, "post_step_update"):
                raw_model.limbic.post_step_update()
            if hasattr(raw_model, "router") and hasattr(raw_model.router, "post_step_update"):
                raw_model.router.post_step_update()
        else:
            nonfinite_grad_skips += 1
            consecutive_nonfinite += 1
            if hasattr(raw_model, "router") and hasattr(raw_model.router, "reset_pending"):
                raw_model.router.reset_pending()
            if raw_model.limbic is not None:
                raw_model.limbic._pending_fire_sum = None
                raw_model.limbic._pending_tokens = 0
                if hasattr(raw_model.limbic, "_pend_in_sum"):
                    raw_model.limbic._pend_in_sum = None
                if hasattr(raw_model.limbic, "_pend_in_count"):
                    raw_model.limbic._pend_in_count = 0
                if hasattr(raw_model.limbic, "_pend_proto_num"):
                    raw_model.limbic._pend_proto_num = None
                    raw_model.limbic._pend_proto_den = None
                    raw_model.limbic._pend_lat_co = None
                    raw_model.limbic._pend_lat_steps = 0
            with log_path.open("a") as fh:
                fh.write(
                    json.dumps(
                        {
                            "event": "skip_nonfinite_grad",
                            "step": step,
                            "tokens": (step + 1) * tokens_per_step,
                            "consecutive": consecutive_nonfinite,
                        }
                    )
                    + "\n"
                )
            if consecutive_nonfinite >= 20:
                raise RuntimeError(f"20 consecutive non-finite gradient steps at step {step}")

        win_steps += 1
        avg_dt = 0.0
        if is_log_step or is_eval_step or is_ckpt_step or step == start_step:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            now = time.perf_counter()
            avg_dt = (now - t_win_start) / max(1, win_steps)
            step_times.extend([avg_dt] * win_steps)
            t_win_start = now
            win_steps = 0

        if is_log_step:
            step_loss = float(step_loss_t.item())
            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite loss ({step_loss}) at step {step}")
            rec: dict[str, Any] = {
                "step": step,
                "tokens": (step + 1) * tokens_per_step,
                "train_loss": round(step_loss, 6),
                "lr": cur_lr,
                "step_s": round(avg_dt, 5),
                "tok_per_s": round(tokens_per_step / max(avg_dt, 1e-9), 1),
            }
            for k in (
                "ce_loss",
                "fire_rate",
                "active_per_token",
                "lateral_share",
                "mean_threshold",
                "compression_ratio",
                "router_tau_cos",
                "router_g_prob",
                "router_capped_share",
                "l_max",
                "pad_share",
            ):
                if k in last_aux:
                    rec[k] = round(float(last_aux[k]), 5)
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")

        if is_eval_step:
            ev = evaluate(raw_model, val_stream, mcfg.ctx, tcfg.eval_tokens, tcfg.micro, device, tcfg.precision)
            ev["step"] = step + 1
            ev["tokens"] = (step + 1) * tokens_per_step
            bpb = nats_to_bpb(ev["val_loss"], bpt)
            if bpb is not None:
                ev["val_bpb"] = bpb
            val_history.append(ev)
            with log_path.open("a") as fh:
                fh.write(json.dumps({"event": "eval", **ev}) + "\n")
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_win_start = time.perf_counter()

        if is_ckpt_step:
            save_checkpoint(
                ckpt_path,
                step + 1,
                raw_model,
                optimizers,
                rng.bit_generator.state,
                cfg,
                seed,
                epoch_window_offset=epoch_window_offset,
            )
            t_win_start = time.perf_counter()

        if is_milestone_step:
            save_checkpoint(
                out / f"ckpt_step{step + 1:06d}.pt",
                step + 1,
                raw_model,
                optimizers,
                rng.bit_generator.state,
                cfg,
                seed,
                epoch_window_offset=epoch_window_offset,
            )
            t_win_start = time.perf_counter()

        if is_pre_decay_step:
            save_checkpoint(
                out / "ckpt_pre_decay.pt",
                step + 1,
                raw_model,
                optimizers,
                rng.bit_generator.state,
                cfg,
                seed,
                epoch_window_offset=epoch_window_offset,
            )
            t_win_start = time.perf_counter()

    wall_s = time.perf_counter() - t_run_start
    median_step_s = float(np.median(step_times[min(5, len(step_times) - 1) :])) if step_times else 0.0
    tok_per_s = tokens_per_step / median_step_s if median_step_s > 0 else 0.0
    final_eval = val_history[-1] if val_history else {}

    summary: dict[str, Any] = {
        "name": cfg.name,
        "arch": mcfg.arch,
        "seed": seed,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "total_params": raw_model.total_params(),
        "non_embedding_params": raw_model.non_embedding_params(),
        "steps_completed": stop_step,
        "tokens_seen": stop_step * tokens_per_step,
        "final_val_loss": final_eval.get("val_loss"),
        "final_val_bpb": final_eval.get("val_bpb"),
        "bytes_per_token": bpt,
        "median_step_s": round(median_step_s, 5),
        "tokens_per_sec": round(tok_per_s, 1),
        "wall_s": round(wall_s, 2),
        "peak_vram_mib": round(peak_vram_mib(device), 1),
        "peak_rss_mib": round(peak_rss_mib(), 1),
        "nonfinite_grad_skips": nonfinite_grad_skips,
        "val_history": val_history,
    }
    for k in (
        "live_node_share",
        "fire_rate",
        "active_per_token",
        "active_min",
        "active_max",
        "lateral_share",
        "mean_threshold",
        "theme_gate_rms",
        "val_loss_no_themes",
        "theme_ablation_delta",
        "compression_ratio",
        "router_tau_cos",
        "router_g_prob",
        "router_capped_share",
        "qk_gain_min",
        "qk_gain_mean",
        "qk_gain_max",
        "head_weight_norm",
        "head_row_norm_max",
    ):
        if k in final_eval:
            summary[k] = round(float(final_eval[k]), 6)

    target_file = out / ("speed.json" if max_steps is not None and max_steps < total_steps else "results.json")
    target_file.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
