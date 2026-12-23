"""Exp-010: explicit, opt-in affine CP ablation for a single BSND sequence.

The state is stored [V,K]. For each segment F(S) = S @ M + B. Evaluate
B=F(0) and M=F_{V=0}(I) with the existing fused kernel. This measures a
straightforward two-pass implementation, including its redundant query/output
work. All gates are retained. BF16 GEMM boundaries still introduce rounding.
"""
import ctypes
import functools
import tilelang
import tilelang.language as T
import torch

from flashqla._kernels.runtime_kernels import get_device_const_ptrs, get_stream_workspace
from flashqla._kernels.kkt_kernels import (
    BT,
    HALF_BT,
    NUM_AIC,
    build_chunk_metadata,
    flashqla_prepare_npu,
)
from flashqla._kernels.fused_kernels import (
    _get_compiled_pipeline,
    _get_tril64,
    _get_zero64x128,
    _resolve_qkv_strided_input,
    build_fused_gdr_fwd_kernel,
)


def partition(length, parts):
    chunks = (length + BT - 1) // BT
    if not 1 <= parts <= chunks:
        raise ValueError("CP requires at least one chunk per segment")
    return [i * chunks // parts * BT for i in range(parts)] + [length]


def metadata(length, parts, device):
    return build_chunk_metadata(length, None, BT, device, partition(length, parts))[:2]


@torch.no_grad()
def run_cp(q, k, v, g, beta, initial_state, parts, *, prepared=None, mark=None):
    batch, length, hk, dim = q.shape
    hv = v.shape[2]
    if batch != 1 or dim != 128 or v.shape[-1] != dim or hv % hk:
        raise ValueError("CP prototype requires single-sequence 128x128 GVA or MHA")
    if initial_state is None:
        initial_state = torch.zeros(1, hv, dim, dim, device=q.device, dtype=torch.float32)
    if initial_state.shape != (1, hv, dim, dim) or initial_state.dtype != torch.float32:
        raise ValueError("Expected one FP32 [V,K] initial state per value head")
    cm, sm = metadata(length, parts, q.device) if prepared is None else prepared
    if len(sm) != parts:
        raise ValueError("Segment count does not match prepared metadata")
    qh, kh, ar, gc, bp = flashqla_prepare_npu(
        q[0].contiguous(), k[0].contiguous(), g[0].contiguous(), beta[0].contiguous(), cm
    )
    kernel = build_fused_gdr_fwd_kernel(hk, hv, scale=dim ** -0.5, use_initial_state=True)
    mask, zero = _get_tril64(q.device), _get_zero64x128(q.device)
    values = v[0].contiguous()
    starts = initial_state.contiguous()
    if mark:
        mark("prepare")
    if parts > 1:
        # The last segment does not feed another segment. Its summary is unused.
        prefix = partition(length, parts)[-2]
        count = prefix // BT
        def summarize(v_in, h):
            return kernel(qh[:prefix], kh[:prefix], v_in, ar[:count], gc[:count], bp[:count],
                          h, sm[:-1], mask, zero)[1]

        shape = (parts - 1, hv, dim, dim)
        bias = summarize(values[:prefix], starts.new_zeros(shape))
        if mark:
            mark("B")
        eye = torch.eye(dim, dtype=starts.dtype, device=q.device).expand(shape).contiguous()
        transform = summarize(torch.zeros_like(values[:prefix]), eye)
        if mark:
            mark("M")
        states = [starts[0]]
        for p in range(parts - 1):
            states.append(torch.bmm(states[-1], transform[p]) + bias[p])
        starts = torch.stack(states)
        if mark:
            mark("fold")
    output, final = kernel(qh, kh, values, ar, gc, bp, starts, sm, mask, zero)
    if mark:
        mark("forward")
    return output.unsqueeze(0), final[-1:]


@functools.lru_cache(maxsize=32)
def build_wy_state_summary_kernel(
    Hk: int,
    Hv: int,
    K: int = 128,
    V: int = 128,
    target: str = "ascendc",
):
    """Exp-015: Dedicated 2-GEMM/chunk WY state-only affine summary kernel.

    Computes exact untruncated segment summaries in ONE 24-AIC launch:
      - use_u == 1: S_{c+1} = exp(g_last)*S_c + (g_rev * (U_wy - W_wy @ S_c^T))^T @ K
                    -> computes F_0(H_0) (segment 0) and B_p = F_p(0) (segments 1..P-2)
      - use_u == 0: M_{c+1} = exp(g_last)*M_c + ((-g_rev) * (W_wy @ M_c^T))^T @ K
                    -> computes M_p = F_{p, V=0}(I) (segments 1..P-2, zero U_wy load!)
    For TP4 (Hv=8) with P=3: [F_0(H_0), B_1, M_1] = 3 * 8 = 24 AIC = 1 SINGLE WAVE!
    """
    assert Hv % Hk == 0
    assert K == 128 and V == 128
    ratio = Hv // Hk
    V_HALF = V // 2

    SEM_S_V2C = 0
    SEM_WS_C2V = 1
    SEM_VP_V2C = 2
    SEM_DS_C2V = 3

    @tilelang.jit(
        out_idx=[-1],
        workspace_idx=[-5, -4, -3, -2],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        num_chunks = T.symbolic("num_chunks")
        num_groups = T.symbolic("num_groups")

        @T.prim_func
        def main(
            K_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            U_wy: T.Tensor([num_chunks, Hv, BT, V], "bfloat16"),
            W_wy: T.Tensor([num_chunks, Hv, BT, K], "bfloat16"),
            G_cum: T.Tensor([num_chunks, Hv, BT], "float32"),
            H_init: T.Tensor([num_groups, Hv, V, K], "float32"),
            task_meta: T.Tensor([num_groups, 4], "int32"),  # (bos, slen, first_c, use_u)
            Zero64x128: T.Tensor([BT, K], "bfloat16"),
            # 4 L2 workspaces (reused directly from FlashQLAWorkspace.fwd_wy_ws_ptrs!)
            ws_s: T.Tensor([NUM_AIC, V, K], "bfloat16"),
            ws_ws: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_vp: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_ds: T.Tensor([NUM_AIC, V, K], "float32"),
            # Output FP32 summary states [num_groups, Hv, V, K]
            S_out: T.Tensor([num_groups, Hv, V, K], "float32"),
        ):
            total_tasks = num_groups * Hv
            num_waves = T.ceildiv(total_tasks, NUM_AIC)

            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                # Cube L1 (112 KB / 512 KB) & L0C (96 KB / 128 KB)
                k_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                w_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                s_l1 = T.alloc_L1([V, K], "bfloat16")
                vp_l1 = T.alloc_L1([BT, V], "bfloat16")
                u_l0 = T.alloc_L0C([BT, V], "float32")
                ds_l0 = T.alloc_L0C([V, K], "float32")

                # Vector UB (~145 KB / 192 KB)
                s_fp32 = T.alloc_ub([V_HALF, K], "float32")
                s_bf16 = T.alloc_ub([V_HALF, K], "bfloat16")
                ds_fp32 = T.alloc_ub([V_HALF, K], "float32")
                v_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                u_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                scale_2d = T.alloc_ub([HALF_BT, V], "float32")
                vin_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")
                tmp_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")

                g_full = T.alloc_ub([BT], "float32")
                g_half = T.alloc_ub([HALF_BT], "float32")
                g_rev = T.alloc_ub([HALF_BT], "float32")
                g_last_ub = T.alloc_ub([1], "float32")
                col32 = T.alloc_ub([HALF_BT, 1], "float32")

                with T.Scope("C"):
                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            g_idx = task_id // Hv
                            hv = task_id % Hv
                            hk = hv // ratio
                            bos = task_meta[g_idx, 0]
                            slen = task_meta[g_idx, 1]
                            first_c = task_meta[g_idx, 2]
                            num_c = T.ceildiv(slen, BT)

                            if num_c > 0:
                                clen0 = T.min(BT, slen)
                                if clen0 < BT:
                                    T.copy(Zero64x128, k_l1[0, :, :])
                                T.copy(K_hat[bos : bos + clen0, hk, :], k_l1[0, :clen0, :])
                                T.copy(W_wy[first_c, hv, :, :], w_l1[0, :, :])
                                T.set_flag("mte2", "m", 3)

                            for ci in T.serial(num_c):
                                slot = ci % 2
                                nslot = 1 - slot

                                # 1. G1: WS = W_wy @ S^T
                                T.wait_cross_flag(SEM_S_V2C)
                                T.copy(ws_s[cid, :, :], s_l1)
                                T.set_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 3)
                                if ci > 0:
                                    T.wait_flag("fix", "m", 0)

                                T.gemm_v0(w_l1[slot, :, :], s_l1, u_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_ws[cid, :, :])
                                T.set_cross_flag("FIX", SEM_WS_C2V)
                                T.set_flag("fix", "m", 0)

                                # Prefetch next chunk's K_hat & W_wy while Vector computes V'!
                                if ci + 1 < num_c:
                                    npos = bos + (ci + 1) * BT
                                    nclen = T.min(BT, bos + slen - npos)
                                    if nclen < BT:
                                        T.copy(Zero64x128, k_l1[nslot, :, :])
                                    T.copy(K_hat[npos : npos + nclen, hk, :], k_l1[nslot, :nclen, :])
                                    T.copy(W_wy[first_c + ci + 1, hv, :, :], w_l1[nslot, :, :])
                                    T.set_flag("mte2", "m", 3)

                                # 2. G5: dS = V'^T @ K
                                T.wait_cross_flag(SEM_VP_V2C)
                                T.copy(ws_vp[cid, :, :], vp_l1)
                                T.set_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 0)
                                if ci > 0:
                                    T.wait_flag("fix", "m", 2)

                                T.gemm_v0(vp_l1, k_l1[slot, :, :], ds_l0, transpose_A=True, init=True)
                                T.set_flag("m", "fix", 2)
                                T.wait_flag("m", "fix", 2)
                                T.copy(ds_l0, ws_ds[cid, :, :])
                                T.set_cross_flag("FIX", SEM_DS_C2V)
                                T.set_flag("fix", "m", 2)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                            if num_c > 0:
                                T.wait_flag("fix", "m", 0)
                                T.wait_flag("fix", "m", 2)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                with T.Scope("V"):
                    v_off = vid * HALF_BT

                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            g_idx = task_id // Hv
                            hv = task_id % Hv
                            bos = task_meta[g_idx, 0]
                            slen = task_meta[g_idx, 1]
                            first_c = task_meta[g_idx, 2]
                            use_u = task_meta[g_idx, 3]
                            num_c = T.ceildiv(slen, BT)

                            T.copy(H_init[g_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :], s_fp32)
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)

                            if num_c > 0:
                                T.copy(s_fp32, s_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(s_bf16, ws_s[cid, vid * V_HALF : (vid + 1) * V_HALF, :])
                                T.set_cross_flag("MTE3", SEM_S_V2C)

                                clen0 = T.min(BT, slen)
                                T.copy(G_cum[first_c, hv, :], g_full)
                                if use_u != 0:
                                    T.copy(U_wy[first_c, hv, v_off : v_off + HALF_BT, :], vin_bf16)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte2", "s", 0)
                                T.wait_flag("mte2", "s", 0)

                                T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                g_last_val0 = g_full[BT - 1]
                                T.tile.fill(g_last_ub, g_last_val0)
                                T.tile.exp(g_last_ub, g_last_ub)

                                T.tile.fill(g_rev, g_last_val0)
                                T.tile.sub(g_rev, g_rev, g_half)
                                T.tile.exp(g_rev, g_rev)
                                if clen0 < BT:
                                    T.set_flag("v", "s", 0)
                                    T.wait_flag("v", "s", 0)
                                    for r in T.serial(HALF_BT):
                                        if v_off + r >= clen0:
                                            g_rev[r] = 0.0
                                    T.set_flag("s", "v", 0)
                                    T.wait_flag("s", "v", 0)
                                if use_u == 0:
                                    T.tile.mul(g_rev, g_rev, -1.0)
                                else:
                                    T.copy(vin_bf16, v_fp32)

                            for ci in T.serial(num_c):
                                pos = bos + ci * BT

                                if ci > 0:
                                    T.set_flag("mte3", "v", 0)
                                    T.wait_flag("mte3", "v", 0)
                                    T.copy(s_fp32, s_bf16)
                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(s_bf16, ws_s[cid, vid * V_HALF : (vid + 1) * V_HALF, :])
                                    T.set_cross_flag("MTE3", SEM_S_V2C)

                                T.set_flag("v", "s", 0)
                                T.wait_flag("v", "s", 0)
                                g_last_exp_scalar = g_last_ub[0]
                                T.tile.mul(s_fp32, s_fp32, g_last_exp_scalar)
                                T.copy(g_rev, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)

                                # Wait WS = W_wy@S^T -> compute V' -> SEM_VP_V2C
                                T.wait_cross_flag(SEM_WS_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_ws[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)

                                if use_u != 0:
                                    T.tile.sub(v_fp32, v_fp32, u_fp32)
                                    T.tile.mul(v_fp32, v_fp32, scale_2d)
                                    T.copy(v_fp32, tmp_bf16)
                                else:
                                    T.tile.mul(u_fp32, u_fp32, scale_2d)
                                    T.copy(u_fp32, tmp_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_vp[cid, v_off : v_off + HALF_BT, :])
                                T.set_cross_flag("MTE3", SEM_VP_V2C)

                                # Prep next chunk ci+1 hidden behind Cube G5(dS)!
                                if ci + 1 < num_c:
                                    nc_idx = first_c + ci + 1
                                    npos = pos + BT
                                    nclen = T.min(BT, bos + slen - npos)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)
                                    T.copy(G_cum[nc_idx, hv, :], g_full)
                                    if use_u != 0:
                                        T.copy(U_wy[nc_idx, hv, v_off : v_off + HALF_BT, :], vin_bf16)
                                    T.set_flag("mte2", "v", 0)
                                    T.wait_flag("mte2", "v", 0)
                                    T.set_flag("mte2", "s", 0)
                                    T.wait_flag("mte2", "s", 0)

                                    T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                    ng_last_val = g_full[BT - 1]
                                    T.tile.fill(g_last_ub, ng_last_val)
                                    T.tile.exp(g_last_ub, g_last_ub)

                                    T.tile.fill(g_rev, ng_last_val)
                                    T.tile.sub(g_rev, g_rev, g_half)
                                    T.tile.exp(g_rev, g_rev)
                                    if nclen < BT:
                                        T.set_flag("v", "s", 0)
                                        T.wait_flag("v", "s", 0)
                                        for r in T.serial(HALF_BT):
                                            if v_off + r >= nclen:
                                                g_rev[r] = 0.0
                                        T.set_flag("s", "v", 0)
                                        T.wait_flag("s", "v", 0)
                                    if use_u == 0:
                                        T.tile.mul(g_rev, g_rev, -1.0)
                                    else:
                                        T.copy(vin_bf16, v_fp32)

                                # Wait dS -> S += dS
                                T.wait_cross_flag(SEM_DS_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_ds[cid, vid * V_HALF : (vid + 1) * V_HALF, :], ds_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.add(s_fp32, s_fp32, ds_fp32)

                            T.set_flag("v", "mte3", 0)
                            T.wait_flag("v", "mte3", 0)
                            T.copy(s_fp32, S_out[g_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :])
                            T.set_flag("mte3", "v", 0)
                            T.wait_flag("mte3", "v", 0)
                            T.set_flag("mte3", "mte2", 0)
                            T.wait_flag("mte3", "mte2", 0)

        return main

    return kernel_fn()


@torch.no_grad()
def run_wy_cp(q, k, v, g, beta, initial_state, parts, *, use_qk_l2norm=True, mark=None):
    """Exp-015: Exact untruncated WY-CP using 1-wave 24-AIC state-only summary + 5-GEMM pass-2.

    Supports g=0, strongly correlated keys, non-zero initial_state, and non-aligned lengths
    with ZERO gate truncation. Explicit opt-in prototype (CP remains disabled by default).
    """
    batch, length, hk, dim = q.shape
    hv = v.shape[2]
    if batch != 1 or dim != 128 or v.shape[-1] != dim or hv % hk:
        raise ValueError("WY-CP prototype requires single-sequence 128x128 GVA or MHA")
    dev = q.device
    scale = dim ** -0.5

    q_c, q_stride_h, _ = _resolve_qkv_strided_input(q, batch, length, hk, dim, "q")
    k_c, k_stride_h, _ = _resolve_qkv_strided_input(k, batch, length, hk, dim, "k")
    v_c, v_stride_h, _ = _resolve_qkv_strided_input(v, batch, length, hv, dim, "v")
    copy_qk_on_nol2 = (not use_qk_l2norm) and (q_stride_h != hk or k_stride_h != hk)
    hv_buf = ((hv + 7) // 8) * 8
    beta_is_bf16 = (hv_buf >= 16) and (hv_buf % 16 == 0)
    beta_dtype = torch.bfloat16 if beta_is_bf16 else torch.float32
    g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.to(torch.float32).contiguous()
    b_c = beta if (beta.dtype == beta_dtype and beta.is_contiguous()) else beta.to(beta_dtype).contiguous()

    if initial_state is None:
        h0 = torch.zeros((1, hv, dim, dim), dtype=torch.float32, device=dev)
    else:
        h0 = initial_state.to(torch.float32).contiguous()

    # Build partition boundaries & metadata
    cuts = partition(length, parts)
    cm, sm, _, num_chunks = build_chunk_metadata(length, None, BT, dev, cuts)

    (
        _prep_k, _kkt_k, _solve_k, _wy_k, _fwd_k,
        prep_call, kkt_call, solve_call, wy_call, fwd_call,
    ) = _get_compiled_pipeline(hk, hv, dim, dim, hv_buf, beta_is_bf16, use_qk_l2norm, scale, True, "ascendc", copy_qk_on_nol2=copy_qk_on_nol2)
    sum_ker = build_wy_state_summary_kernel(hk, hv, dim, dim)
    sum_call = sum_ker.adapter.lib.call

    _consts = get_device_const_ptrs(dev)
    p_i16, p_tril16, p_tril64, p_z64 = _consts[4], _consts[5], _consts[6], _consts[7]
    stream_ptr = torch.npu.current_stream(dev).npu_stream
    c_stream = ctypes.c_void_p(stream_ptr)
    ws, ws_lock = get_stream_workspace(dev, stream_ptr)

    o_out = torch.empty((1, length, hv, dim), dtype=torch.bfloat16, device=dev)
    ht_out = torch.empty((parts, hv, dim, dim), dtype=torch.float32, device=dev)

    c_T = ctypes.c_int64(length)
    c_nc = ctypes.c_int64(num_chunks)
    p_cm = ctypes.c_void_p(cm.data_ptr())
    p_sm = ctypes.c_void_p(sm.data_ptr())

    with ws_lock:
        dyn = ws.ensure_dynamic(
            T_total=length, Hk=hk, Hv=hv, D=dim, num_chunks=num_chunks, num_seqs=parts,
        )
        p_q, p_k, p_v = ctypes.c_void_p(q_c.data_ptr()), ctypes.c_void_p(k_c.data_ptr()), ctypes.c_void_p(v_c.data_ptr())
        p_g, p_b = ctypes.c_void_p(g_c.data_ptr()), ctypes.c_void_p(b_c.data_ptr())

        c_qsh = ctypes.c_int64(q_stride_h)
        c_ksh = ctypes.c_int64(k_stride_h)
        c_vsh = ctypes.c_int64(v_stride_h)
        # Flush torch_npu async host task queue before first ctypes kernel launch
        c_stream = ctypes.c_void_p(torch.npu.current_stream(dev).npu_stream)
        # Shared front-end ONCE across all 24 AIC: prep + kkt + solve64 + wy_prep
        prep_call(p_q, p_k, p_g, p_b, p_cm, dyn["q_hat"], dyn["k_hat"], dyn["g_cum"], dyn["beta_pad"], c_T, c_qsh, c_ksh, c_nc, c_stream)
        p_qh = dyn["q_hat"] if (use_qk_l2norm or copy_qk_on_nol2) else p_q
        p_kh = dyn["k_hat"] if (use_qk_l2norm or copy_qk_on_nol2) else p_k
        kkt_call(p_kh, p_cm, p_z64, dyn["kkt"], c_T, c_nc, c_stream)
        solve_call(dyn["kkt"], dyn["beta_pad"], p_i16, p_tril16, *ws.solve_ws_ptrs, dyn["ar"], c_nc, c_stream)
        wy_call(p_kh, p_v, dyn["ar"], dyn["g_cum"], dyn["beta_pad"], p_cm, p_tril64, p_z64, *ws.wy_ws_ptrs, dyn["u_wy"], dyn["w_wy"], c_T, c_vsh, c_nc, c_stream)
        if mark:
            mark("front")

        if parts == 1:
            starts = h0
        else:
            # Build 1-wave summary tasks: Group 0 = F_0(H_0); for p=1..P-2: B_p=F_p(0), M_p=F_{p,V=0}(I)
            num_groups = 1 + 2 * (parts - 2)
            t_rows = []
            h_list = []
            eye128 = torch.eye(dim, dtype=torch.float32, device=dev).expand(hv, dim, dim)
            zeros128 = torch.zeros((hv, dim, dim), dtype=torch.float32, device=dev)

            # Group 0: segment 0 with real H0 (no M_0 needed!)
            bos0, slen0, fc0 = cuts[0], cuts[1] - cuts[0], cuts[0] // BT
            t_rows.append([bos0, slen0, fc0, 1])
            h_list.append(h0[0])

            for p in range(1, parts - 1):
                bosp, slenp, fcp = cuts[p], cuts[p + 1] - cuts[p], cuts[p] // BT
                t_rows.append([bosp, slenp, fcp, 1])  # B_p
                h_list.append(zeros128)
                t_rows.append([bosp, slenp, fcp, 0])  # M_p
                h_list.append(eye128)

            task_meta = torch.tensor(t_rows, dtype=torch.int32, device=dev).contiguous()
            h_init = torch.stack(h_list, dim=0).contiguous()
            s_sum = torch.empty((num_groups, hv, dim, dim), dtype=torch.float32, device=dev)
            # Flush torch_npu host task queue so task_meta & h_init are enqueued on hardware stream!
            c_stream = ctypes.c_void_p(torch.npu.current_stream(dev).npu_stream)

            # Single 24-AIC state-only summary launch (2 GEMMs/chunk!)
            sum_ws = (ws.fwd_wy_ws_ptrs[0], ws.fwd_wy_ws_ptrs[1], ws.fwd_wy_ws_ptrs[7], ws.fwd_wy_ws_ptrs[8])
            sum_call(
                p_kh, dyn["u_wy"], dyn["w_wy"], dyn["g_cum"],
                ctypes.c_void_p(h_init.data_ptr()),
                ctypes.c_void_p(task_meta.data_ptr()),
                p_z64,
                *sum_ws,
                ctypes.c_void_p(s_sum.data_ptr()),
                c_T, c_nc, ctypes.c_int64(num_groups), c_stream,
            )
            if mark:
                mark("summary")

            # Exact affine prefix scan merge: S_1 = F_0(H_0); S_{p+1} = S_p @ M_p + B_p
            states = [h0[0], s_sum[0]]
            for p in range(1, parts - 1):
                b_p = s_sum[2 * p - 1]
                m_p = s_sum[2 * p]
                states.append(torch.bmm(states[-1], m_p) + b_p)
            starts = torch.stack(states, dim=0).contiguous()
            # Flush torch_npu host task queue so bmm & stack complete on hardware stream before Pass 2!
            c_stream = ctypes.c_void_p(torch.npu.current_stream(dev).npu_stream)
            if mark:
                mark("merge")

        # Pass 2: 24-AIC parallel WY-Fused forward across all P segments!
        fwd_call(
            p_qh, p_kh, dyn["u_wy"], dyn["w_wy"], dyn["g_cum"],
            ctypes.c_void_p(starts.data_ptr()),
            p_sm, p_tril64, p_z64,
            *ws.fwd_wy_ws_ptrs,
            ctypes.c_void_p(o_out.data_ptr()),
            ctypes.c_void_p(ht_out.data_ptr()),
            c_T, c_nc, ctypes.c_int64(parts), c_stream,
        )
        if mark:
            mark("second_pass")

    return o_out, ht_out[-1:]
