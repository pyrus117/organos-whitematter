"""Triton-accelerated fused limbic recurrence kernels for ROCm / CUDA GPUs.

Replaces the T-step Python autograd loop with 1 forward + 1 backward GPU kernel launch
(keeping u, s, beta, theta, and w_lat in registers/SRAM), giving >500x recurrence speedup
and cutting VRAM while matching the pure-PyTorch reference to ~1e-6.

Supports both legacy single-nucleus (G=1) and Multi-Nucleus 2D (B, G) block-diagonal
layouts (e.g. 16 nuclei x 64 nodes = 1,024 theme nodes), plus exact segment-boundary
resets (`reset_every > 0`) for beyond-window carry controls.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


def triton_limbic_available(device: torch.device, n_nodes: int) -> bool:
    """True when Triton fused limbic kernels are supported for this device and per-nucleus node count."""
    if not HAS_TRITON or device.type != "cuda":
        return False
    # Power-of-2 per-nucleus node counts up to 128 fit in Triton tiles (64 recommended for zero VGPR spill)
    return n_nodes in (16, 32, 64, 128)


if HAS_TRITON:

    @triton.jit
    def _hybrid_fwd_kernel(
        INP_ptr,
        WLAT_ptr,
        BETA_ptr,
        THETA_ptr,
        ACT_ptr,
        DIR_ptr,
        U0_ptr,
        U1_ptr,
        S0_ptr,
        FL_ptr,
        T_len,
        reset_scale,
        fast_decay,
        fast_decay_chunk,
        fast_scale,
        fast_lr,
        stride_ib,
        stride_ig,
        stride_it,
        stride_im,
        stride_wg,
        stride_wi,
        stride_wj,
        stride_flb,
        stride_flg,
        stride_flt,
        stride_fli,
        stride_flj,
        M_NODES: tl.constexpr,
        FAST_EVERY: tl.constexpr,
        RESET_EVERY: tl.constexpr,
        PERSIST_MODE: tl.constexpr = False,
    ):
        pid_b = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs = tl.arange(0, M_NODES)
        base_i = pid_b * stride_ib + pid_g * stride_ig
        base_w = pid_g * stride_wg
        base_bt = pid_g * M_NODES
        base_fl = pid_b * stride_flb + pid_g * stride_flg

        beta = tl.load(BETA_ptr + base_bt + offs)
        theta = tl.load(THETA_ptr + base_bt + offs)
        diag = tl.where(offs[:, None] != offs[None, :], 1.0, 0.0)
        w_slow = tl.load(WLAT_ptr + base_w + offs[:, None] * stride_wi + offs[None, :] * stride_wj) * diag
        fast_lat = tl.zeros((M_NODES, M_NODES), dtype=tl.float32)
        trace = tl.zeros((M_NODES,), dtype=tl.float32)
        chunk_fb = tl.zeros((M_NODES,), dtype=tl.float32)
        chunk_tr = tl.zeros((M_NODES,), dtype=tl.float32)

        u = tl.zeros((M_NODES,), dtype=tl.float32)
        s = tl.zeros((M_NODES,), dtype=tl.float32)

        for step in range(T_len):
            if RESET_EVERY > 0:
                if step > 0 and (step % RESET_EVERY) == 0:
                    u = tl.zeros((M_NODES,), dtype=tl.float32)
                    s = tl.zeros((M_NODES,), dtype=tl.float32)
                    trace = tl.zeros((M_NODES,), dtype=tl.float32)
                    fast_lat = tl.zeros((M_NODES, M_NODES), dtype=tl.float32)
                    chunk_fb = tl.zeros((M_NODES,), dtype=tl.float32)
                    chunk_tr = tl.zeros((M_NODES,), dtype=tl.float32)

            if step % FAST_EVERY == 0:
                c_idx = step // FAST_EVERY
                fl_off = (
                    base_fl
                    + c_idx * stride_flt
                    + offs[:, None] * stride_fli
                    + offs[None, :] * stride_flj
                )
                tl.store(FL_ptr + fl_off, fast_lat)
            w_eff = w_slow + fast_lat * fast_scale
            inp_t = tl.load(INP_ptr + base_i + step * stride_it + offs * stride_im)
            lat = tl.sum(s[:, None] * w_eff, axis=0)
            if PERSIST_MODE:
                u0 = beta * u + inp_t + (1.0 - beta) * lat
            else:
                u0 = beta * u + inp_t + lat - reset_scale * theta * s
            diff0 = u0 - theta
            pos0 = tl.maximum(diff0, 0.0)
            e0 = tl.exp(-2.0 * pos0)
            th0 = (1.0 - e0) / (1.0 + e0)
            s0 = tl.where(diff0 > 0.0, 0.1 + 0.9 * th0, 0.0)

            spread = tl.sum(s0[:, None] * w_eff, axis=0)
            u1 = u0 + spread
            diff1 = u1 - theta
            pos1 = tl.maximum(diff1, 0.0)
            e1 = tl.exp(-2.0 * pos1)
            th1 = (1.0 - e1) / (1.0 + e1)
            s1 = tl.where(diff1 > 0.0, 0.1 + 0.9 * th1, 0.0)

            out_off = base_i + step * stride_it + offs * stride_im
            tl.store(ACT_ptr + out_off, s1)
            tl.store(DIR_ptr + out_off, tl.where(diff0 > 0.0, 1.0, 0.0))
            tl.store(U0_ptr + out_off, u0)
            tl.store(U1_ptr + out_off, u1)
            tl.store(S0_ptr + out_off, s0)

            fb = tl.where(diff1 > 0.0, 1.0, 0.0)
            chunk_fb = fast_decay * chunk_fb + fb
            chunk_tr = chunk_tr + trace
            if (step + 1) % FAST_EVERY == 0:
                tr_avg = chunk_tr * (1.0 / FAST_EVERY)
                outer = tr_avg[:, None] * chunk_fb[None, :] * diag
                f_raw = tl.maximum(fast_decay_chunk * fast_lat + fast_lr * outer, 0.0)
                col_l1 = tl.maximum(tl.sum(f_raw, axis=0), 1.0)
                fast_lat = f_raw / col_l1[None, :]
                chunk_fb = tl.zeros((M_NODES,), dtype=tl.float32)
                chunk_tr = tl.zeros((M_NODES,), dtype=tl.float32)
            trace = tl.minimum(fast_decay * trace + fb, 1.0)

            if PERSIST_MODE:
                u = u0
            else:
                u = u1
            s = s1

    @triton.jit
    def _hybrid_bwd_kernel(
        DACT_ptr,
        WLAT_ptr,
        BETA_ptr,
        THETA_ptr,
        ACT_ptr,
        U0_ptr,
        U1_ptr,
        S0_ptr,
        FL_ptr,
        DINP_ptr,
        DWLAT_BG_ptr,
        DBETA_BG_ptr,
        T_len,
        G_NUCLEI,
        reset_scale,
        fast_scale,
        alpha,
        stride_ib,
        stride_ig,
        stride_it,
        stride_im,
        stride_wg,
        stride_wi,
        stride_wj,
        stride_flb,
        stride_flg,
        stride_flt,
        stride_fli,
        stride_flj,
        M_NODES: tl.constexpr,
        FAST_EVERY: tl.constexpr,
        RESET_EVERY: tl.constexpr,
        PERSIST_MODE: tl.constexpr = False,
    ):
        pid_b = tl.program_id(0)
        pid_g = tl.program_id(1)
        offs = tl.arange(0, M_NODES)
        base_i = pid_b * stride_ib + pid_g * stride_ig
        base_w = pid_g * stride_wg
        base_bt = pid_g * M_NODES
        base_fl = pid_b * stride_flb + pid_g * stride_flg

        beta = tl.load(BETA_ptr + base_bt + offs)
        theta = tl.load(THETA_ptr + base_bt + offs)
        diag = tl.where(offs[:, None] != offs[None, :], 1.0, 0.0)
        w_slow = tl.load(WLAT_ptr + base_w + offs[:, None] * stride_wi + offs[None, :] * stride_wj) * diag

        dw_acc = tl.zeros((M_NODES, M_NODES), dtype=tl.float32)
        dbeta_acc = tl.zeros((M_NODES,), dtype=tl.float32)
        du_next = tl.zeros((M_NODES,), dtype=tl.float32)
        ds_next = tl.zeros((M_NODES,), dtype=tl.float32)

        cur_chunk = -1
        fast_lat = tl.zeros((M_NODES, M_NODES), dtype=tl.float32)

        for rev in range(T_len):
            step = T_len - 1 - rev

            off = base_i + step * stride_it + offs * stride_im
            d_s1 = tl.load(DACT_ptr + off)
            u1 = tl.load(U1_ptr + off)
            s0 = tl.load(S0_ptr + off)

            diff1 = u1 - theta
            pos1 = tl.maximum(diff1, 0.0)
            e1 = tl.exp(-2.0 * pos1)
            th1 = (1.0 - e1) / (1.0 + e1)
            act1 = tl.where(diff1 > 0.0, 1.0, 0.0)
            den1 = 1.0 + alpha * tl.abs(diff1)
            j1 = act1 * (0.9 * (1.0 - th1 * th1)) + 0.1 * alpha / (2.0 * den1 * den1)
            # Detach recurrent spikes (s, s0) in lateral/reset BPTT (matches _run_pytorch_recurrence):
            # step-to-step backward Jacobian is strictly diag(beta) <= 0.999 < 1.0 while keeping exact
            # gradients to w_slow (via s0 and s_prev), beta (full T-step BPTT), and inp (w_in).
            d_u1 = d_s1 * j1
            if PERSIST_MODE:
                dw_acc += s0[:, None] * d_u1[None, :]
                d_u0 = du_next + d_u1
            else:
                d_u0 = du_next + d_u1
                dw_acc += s0[:, None] * d_u0[None, :]

            tl.store(DINP_ptr + off, d_u0)
            if step > 0:
                if RESET_EVERY > 0:
                    at_reset = (step % RESET_EVERY) == 0
                else:
                    at_reset = False
                if at_reset:
                    du_next = tl.zeros((M_NODES,), dtype=tl.float32)
                else:
                    prev_off = base_i + (step - 1) * stride_it + offs * stride_im
                    s_prev = tl.load(ACT_ptr + prev_off)
                    if PERSIST_MODE:
                        c_idx = step // FAST_EVERY
                        if c_idx != cur_chunk:
                            fl_off = (
                                base_fl
                                + c_idx * stride_flt
                                + offs[:, None] * stride_fli
                                + offs[None, :] * stride_flj
                            )
                            fast_lat = tl.load(FL_ptr + fl_off)
                            cur_chunk = c_idx
                        w_eff = w_slow + fast_lat * fast_scale
                        lat_prev = tl.sum(s_prev[:, None] * w_eff, axis=0)
                        u_prev = tl.load(U0_ptr + prev_off)
                        dbeta_acc += d_u0 * (u_prev - lat_prev)
                        dw_acc += s_prev[:, None] * ((1.0 - beta) * d_u0)[None, :]
                    else:
                        u_prev = tl.load(U1_ptr + prev_off)
                        dbeta_acc += d_u0 * u_prev
                        dw_acc += s_prev[:, None] * d_u0[None, :]
                    du_next = d_u0 * beta
            else:
                du_next = tl.zeros((M_NODES,), dtype=tl.float32)

        bg_idx = pid_b * G_NUCLEI + pid_g
        tl.store(
            DWLAT_BG_ptr + bg_idx * M_NODES * M_NODES + offs[:, None] * M_NODES + offs[None, :],
            dw_acc * diag,
        )
        tl.store(DBETA_BG_ptr + bg_idx * M_NODES + offs, dbeta_acc)

    @triton.jit
    def _hebbian_fwd_kernel(
        INP_ptr,
        WLAT_ptr,
        BETA_ptr,
        THETA_ptr,
        ACT_ptr,
        DIR_ptr,
        LATCO_B_ptr,
        T_len,
        lateral_scale,
        reset_scale,
        trace_decay,
        stride_ib,
        stride_it,
        stride_im,
        stride_wi,
        stride_wj,
        M_NODES: tl.constexpr,
        TRACK_CO: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, M_NODES)
        beta = tl.load(BETA_ptr + offs)
        theta = tl.load(THETA_ptr + offs)
        diag = tl.where(offs[:, None] != offs[None, :], 1.0, 0.0)
        w_lat = tl.load(WLAT_ptr + offs[:, None] * stride_wi + offs[None, :] * stride_wj) * diag

        u = tl.zeros((M_NODES,), dtype=tl.float32)
        s = tl.zeros((M_NODES,), dtype=tl.float32)
        trace = tl.zeros((M_NODES,), dtype=tl.float32)
        co_acc = tl.zeros((M_NODES, M_NODES), dtype=tl.float32)

        for step in range(T_len):
            inp_t = tl.load(INP_ptr + pid * stride_ib + step * stride_it + offs * stride_im)
            lat = tl.sum(s[:, None] * w_lat, axis=0) * lateral_scale
            u0 = beta * u + inp_t + lat - reset_scale * theta * s
            d0 = tl.maximum(u0 - theta, 0.0)
            e0 = tl.exp(-2.0 * d0)
            s0 = (1.0 - e0) / (1.0 + e0)

            u1 = u0 + tl.sum(s0[:, None] * w_lat, axis=0) * lateral_scale
            d1 = tl.maximum(u1 - theta, 0.0)
            e1 = tl.exp(-2.0 * d1)
            s1 = (1.0 - e1) / (1.0 + e1)

            out_off = pid * stride_ib + step * stride_it + offs * stride_im
            tl.store(ACT_ptr + out_off, s1)
            tl.store(DIR_ptr + out_off, tl.where(s0 > 0.0, 1.0, 0.0))

            if TRACK_CO:
                fb = tl.where(s1 > 0.0, 1.0, 0.0)
                co_acc += trace[:, None] * fb[None, :]
                trace = trace * trace_decay + fb

            u = u1
            s = s1

        if TRACK_CO:
            tl.store(
                LATCO_B_ptr + pid * M_NODES * M_NODES + offs[:, None] * M_NODES + offs[None, :],
                co_acc,
            )

    @triton.jit
    def _dense_leaky_fwd_kernel(
        INP_ptr,
        BETA_ptr,
        RMASK_ptr,
        U_ptr,
        T_len,
        M_total,
        stride_ib,
        stride_it,
        stride_im,
        stride_rb,
        stride_rt,
        BLOCK_M: tl.constexpr,
        RESET_EVERY: tl.constexpr,
        HAS_RESET_MASK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M_total
        beta = tl.load(BETA_ptr + offs, mask=mask, other=0.0)
        u = tl.zeros((BLOCK_M,), dtype=tl.float32)
        base_b = pid_b * stride_ib
        base_rb = pid_b * stride_rb

        for step in range(T_len):
            if HAS_RESET_MASK:
                r_t = tl.load(RMASK_ptr + base_rb + step * stride_rt)
                u = tl.where(r_t != 0, 0.0, u)
            elif RESET_EVERY > 0:
                if step > 0 and (step % RESET_EVERY) == 0:
                    u = tl.zeros((BLOCK_M,), dtype=tl.float32)
            off = base_b + step * stride_it + offs * stride_im
            inp_t = tl.load(INP_ptr + off, mask=mask, other=0.0)
            u = beta * u + inp_t
            tl.store(U_ptr + off, u, mask=mask)

    @triton.jit
    def _dense_leaky_bwd_kernel(
        DU_ptr,
        BETA_ptr,
        RMASK_ptr,
        U_ptr,
        DINP_ptr,
        DBETA_B_ptr,
        T_len,
        M_total,
        stride_ib,
        stride_it,
        stride_im,
        stride_rb,
        stride_rt,
        BLOCK_M: tl.constexpr,
        RESET_EVERY: tl.constexpr,
        HAS_RESET_MASK: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask = offs < M_total
        beta = tl.load(BETA_ptr + offs, mask=mask, other=0.0)
        du_next = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dbeta_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        base_b = pid_b * stride_ib
        base_rb = pid_b * stride_rb

        for rev in range(T_len):
            step = T_len - 1 - rev
            off = base_b + step * stride_it + offs * stride_im
            d_out = tl.load(DU_ptr + off, mask=mask, other=0.0)
            d_u = du_next + d_out
            tl.store(DINP_ptr + off, d_u, mask=mask)
            if step > 0:
                if HAS_RESET_MASK:
                    r_t = tl.load(RMASK_ptr + base_rb + step * stride_rt)
                    keep = r_t == 0
                    prev_off = base_b + (step - 1) * stride_it + offs * stride_im
                    u_prev = tl.load(U_ptr + prev_off, mask=mask, other=0.0)
                    dbeta_acc += tl.where(keep, d_u * u_prev, 0.0)
                    du_next = tl.where(keep, d_u * beta, 0.0)
                else:
                    if RESET_EVERY > 0:
                        at_reset = (step % RESET_EVERY) == 0
                    else:
                        at_reset = False
                    if at_reset:
                        du_next = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    else:
                        prev_off = base_b + (step - 1) * stride_it + offs * stride_im
                        u_prev = tl.load(U_ptr + prev_off, mask=mask, other=0.0)
                        dbeta_acc += d_u * u_prev
                        du_next = d_u * beta
            else:
                du_next = tl.zeros((BLOCK_M,), dtype=tl.float32)

        tl.store(DBETA_B_ptr + pid_b * M_total + offs, dbeta_acc, mask=mask)


class _TritonHybridRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        w_lat_slow: torch.Tensor,
        beta: torch.Tensor,
        theta: torch.Tensor,
        reset_scale: float,
        fast_decay: float,
        fast_scale: float,
        fast_lr: float,
        alpha: float,
        fast_every: int,
        reset_every: int,
        persist_mode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if reset_every < 0:
            raise ValueError(f"reset_every must be >= 0, got {reset_every}")
        if reset_every > 0 and reset_every % fast_every != 0:
            raise ValueError(
                f"reset_every ({reset_every}) must be a multiple of fast_every ({fast_every}) for chunked fast_lat"
            )

        is_multi = inp.ndim == 4
        if is_multi:
            # inp: (B, G, T, M), w_lat_slow: (G, M, M), beta/theta: (G, M)
            inp_c = inp.float().contiguous()
            w_c = w_lat_slow.float().contiguous()
            b_c = beta.float().contiguous()
            th_c = theta.float().contiguous()
            bsz, n_nuclei, seq_len, n_nodes = inp_c.shape
        else:
            # Legacy single-nucleus: inp (B, T, M), w_lat_slow (M, M), beta/theta (M,)
            inp_c = inp.float().unsqueeze(1).contiguous()
            w_c = w_lat_slow.float().unsqueeze(0).contiguous()
            b_c = beta.float().unsqueeze(0).contiguous()
            th_c = theta.float().unsqueeze(0).contiguous()
            bsz, n_nuclei, seq_len, n_nodes = inp_c.shape

        n_chunks = (seq_len + fast_every - 1) // fast_every

        act = torch.empty_like(inp_c)
        direc = torch.empty_like(inp_c)
        u0 = torch.empty_like(inp_c)
        u1 = torch.empty_like(inp_c)
        s0 = torch.empty_like(inp_c)
        fl = torch.empty((bsz, n_nuclei, n_chunks, n_nodes, n_nodes), device=inp_c.device, dtype=torch.float32)

        fast_decay_chunk = fast_decay**fast_every

        _hybrid_fwd_kernel[(bsz, n_nuclei)](
            inp_c,
            w_c,
            b_c,
            th_c,
            act,
            direc,
            u0,
            u1,
            s0,
            fl,
            seq_len,
            reset_scale,
            fast_decay,
            fast_decay_chunk,
            fast_scale,
            fast_lr,
            inp_c.stride(0),
            inp_c.stride(1),
            inp_c.stride(2),
            inp_c.stride(3),
            w_c.stride(0),
            w_c.stride(1),
            w_c.stride(2),
            fl.stride(0),
            fl.stride(1),
            fl.stride(2),
            fl.stride(3),
            fl.stride(4),
            M_NODES=n_nodes,
            FAST_EVERY=fast_every,
            RESET_EVERY=reset_every,
            PERSIST_MODE=persist_mode,
        )

        ctx.save_for_backward(w_c, b_c, th_c, act, u0, u1, s0, fl)
        ctx.reset_scale = reset_scale
        ctx.fast_scale = fast_scale
        ctx.alpha = alpha
        ctx.fast_every = fast_every
        ctx.reset_every = reset_every
        ctx.persist_mode = persist_mode
        ctx.is_multi = is_multi
        ctx.mark_non_differentiable(direc)
        if not is_multi:
            return act.squeeze(1), direc.squeeze(1)
        return act, direc

    @staticmethod
    def backward(ctx, d_act: torch.Tensor, _d_dir: torch.Tensor | None):
        w_c, b_c, th_c, act, u0, u1, s0, fl = ctx.saved_tensors
        is_multi = ctx.is_multi
        d_act_c = d_act.float().contiguous() if is_multi else d_act.float().unsqueeze(1).contiguous()
        bsz, n_nuclei, seq_len, n_nodes = d_act_c.shape

        d_inp = torch.empty_like(d_act_c)
        d_w_bg = torch.empty((bsz, n_nuclei, n_nodes, n_nodes), device=d_act_c.device, dtype=torch.float32)
        d_b_bg = torch.empty((bsz, n_nuclei, n_nodes), device=d_act_c.device, dtype=torch.float32)

        _hybrid_bwd_kernel[(bsz, n_nuclei)](
            d_act_c,
            w_c,
            b_c,
            th_c,
            act,
            u0,
            u1,
            s0,
            fl,
            d_inp,
            d_w_bg,
            d_b_bg,
            seq_len,
            n_nuclei,
            ctx.reset_scale,
            ctx.fast_scale,
            ctx.alpha,
            d_act_c.stride(0),
            d_act_c.stride(1),
            d_act_c.stride(2),
            d_act_c.stride(3),
            w_c.stride(0),
            w_c.stride(1),
            w_c.stride(2),
            fl.stride(0),
            fl.stride(1),
            fl.stride(2),
            fl.stride(3),
            fl.stride(4),
            M_NODES=n_nodes,
            FAST_EVERY=ctx.fast_every,
            RESET_EVERY=ctx.reset_every,
            PERSIST_MODE=ctx.persist_mode,
        )
        d_w = d_w_bg.sum(dim=0)
        d_b = d_b_bg.sum(dim=0)
        if not is_multi:
            return d_inp.squeeze(1), d_w.squeeze(0), d_b.squeeze(0), None, None, None, None, None, None, None, None, None
        return d_inp, d_w, d_b, None, None, None, None, None, None, None, None, None


def hybrid_recurrence_triton(
    inp: torch.Tensor,
    w_lat_slow: torch.Tensor,
    beta: torch.Tensor,
    theta: torch.Tensor,
    *,
    reset_scale: float,
    fast_decay: float,
    fast_scale: float,
    fast_lr: float,
    alpha: float,
    fast_every: int,
    reset_every: int = 0,
    persist_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused Triton forward + backward for HybridAssociativeLimbic (single- or multi-nucleus)."""
    return _TritonHybridRecurrence.apply(
        inp,
        w_lat_slow,
        beta,
        theta,
        reset_scale,
        fast_decay,
        fast_scale,
        fast_lr,
        alpha,
        fast_every,
        reset_every,
        persist_mode,
    )


@torch.no_grad()
def hebbian_recurrence_triton(
    inp: torch.Tensor,
    w_lat: torch.Tensor,
    beta: torch.Tensor,
    theta: torch.Tensor,
    *,
    lateral_scale: float,
    reset_scale: float,
    trace_decay: float,
    track_co: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused Triton forward for zero-backprop HebbianOjaLimbic."""
    inp_c = inp.float().contiguous()
    w_c = w_lat.float().contiguous()
    b_c = beta.float().contiguous()
    th_c = theta.float().contiguous()
    bsz, seq_len, n_nodes = inp_c.shape

    act = torch.empty_like(inp_c)
    direc = torch.empty_like(inp_c)
    lat_co_b = torch.empty((bsz, n_nodes, n_nodes), device=inp_c.device, dtype=torch.float32)

    _hebbian_fwd_kernel[(bsz,)](
        inp_c,
        w_c,
        b_c,
        th_c,
        act,
        direc,
        lat_co_b,
        seq_len,
        lateral_scale,
        reset_scale,
        trace_decay,
        inp_c.stride(0),
        inp_c.stride(1),
        inp_c.stride(2),
        w_c.stride(0),
        w_c.stride(1),
        M_NODES=n_nodes,
        TRACK_CO=track_co,
    )
    lat_co = lat_co_b.sum(dim=0) if track_co else torch.zeros((n_nodes, n_nodes), device=inp_c.device, dtype=torch.float32)
    return act, direc, lat_co


class _TritonDenseLeakyRecurrence(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        inp: torch.Tensor,
        beta: torch.Tensor,
        reset_every: int,
        reset_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        inp_c = inp.float().contiguous()
        b_c = beta.float().contiguous()
        bsz, seq_len, n_nodes = inp_c.shape
        has_rmask = reset_mask is not None
        if has_rmask:
            rm_c = reset_mask.to(device=inp_c.device, dtype=torch.uint8).contiguous()
            if rm_c.shape != (bsz, seq_len):
                raise ValueError(f"reset_mask shape {tuple(rm_c.shape)} != ({bsz}, {seq_len})")
            stride_rb, stride_rt = rm_c.stride(0), rm_c.stride(1)
        else:
            rm_c = torch.empty((1, 1), device=inp_c.device, dtype=torch.uint8)
            stride_rb, stride_rt = 0, 0
        u_out = torch.empty_like(inp_c)
        block_m = 64
        grid = (bsz, (n_nodes + block_m - 1) // block_m)
        _dense_leaky_fwd_kernel[grid](
            inp_c,
            b_c,
            rm_c,
            u_out,
            seq_len,
            n_nodes,
            inp_c.stride(0),
            inp_c.stride(1),
            inp_c.stride(2),
            stride_rb,
            stride_rt,
            BLOCK_M=block_m,
            RESET_EVERY=reset_every,
            HAS_RESET_MASK=has_rmask,
        )
        ctx.save_for_backward(b_c, rm_c, u_out)
        ctx.reset_every = reset_every
        ctx.has_rmask = has_rmask
        ctx.stride_rb = stride_rb
        ctx.stride_rt = stride_rt
        return u_out

    @staticmethod
    def backward(ctx, d_u_out: torch.Tensor):
        b_c, rm_c, u_out = ctx.saved_tensors
        du_c = d_u_out.float().contiguous()
        bsz, seq_len, n_nodes = du_c.shape
        d_inp = torch.empty_like(du_c)
        d_beta_b = torch.empty((bsz, n_nodes), device=du_c.device, dtype=torch.float32)
        block_m = 64
        grid = (bsz, (n_nodes + block_m - 1) // block_m)
        _dense_leaky_bwd_kernel[grid](
            du_c,
            b_c,
            rm_c,
            u_out,
            d_inp,
            d_beta_b,
            seq_len,
            n_nodes,
            du_c.stride(0),
            du_c.stride(1),
            du_c.stride(2),
            ctx.stride_rb,
            ctx.stride_rt,
            BLOCK_M=block_m,
            RESET_EVERY=ctx.reset_every,
            HAS_RESET_MASK=ctx.has_rmask,
        )
        return d_inp, d_beta_b.sum(dim=0), None, None


def dense_leaky_recurrence_triton(
    inp: torch.Tensor,
    beta: torch.Tensor,
    *,
    reset_every: int = 0,
    reset_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run fused Triton forward + backward for DenseLeakyLimbic / DualPathLeakyLimbic (supports variable reset_mask)."""
    return _TritonDenseLeakyRecurrence.apply(inp, beta, reset_every, reset_mask)
