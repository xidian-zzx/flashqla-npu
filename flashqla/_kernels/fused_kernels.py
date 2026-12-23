"""Exp-008: Async Cube/Vector scheduling of fused GDN on Ascend A3.

U releases W before P and O_inter complete. dS releases the next state
before O_intra completes. Drain the preceding output before reusing oi_fp32,
and consume the last O_intra signal only for nonempty sequences.
"""

import ctypes
import functools
from typing import Optional, Tuple

import tilelang
import tilelang.language as T
import torch
try:
    import torch_npu as _torch_npu
    _get_raw_stream_nowait = getattr(_torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
except Exception:
    _get_raw_stream_nowait = None

from flashqla._kernels.runtime_kernels import (
    FlashQLAWorkspace,
    PreparedMetadata,
    _build_meta_1seq_kernel,
    _build_meta_dense_kernel,
    _build_meta_varlen_kernel,
    build_chunk_metadata_fast,
    get_device_const_ptrs,
    get_stream_workspace,
    prepare_flashqla_metadata,
)
from flashqla._kernels.kkt_kernels import (
    BT,
    HALF_BT,
    NUM_AIC,
    _build_kkt_gemm_kernel,
    _build_prepare_vec_kernel,
    _build_solve_tril_batched_kernel,
    build_chunk_metadata,
    flashqla_prepare_npu,
)


@functools.lru_cache(maxsize=32)
def build_fused_gdr_fwd_kernel(
    Hk: int,
    Hv: int,
    K: int = 128,
    V: int = 128,
    scale: float = 128 ** -0.5,
    use_initial_state: bool = True,
    target: str = "ascendc",
):
    assert Hv % Hk == 0
    assert K == 128 and V == 128
    ratio = Hv // Hk
    V_HALF = V // 2  # 64

    # 8 fine-grained FFTS cross-core flags (exact 1:1 balanced set/wait per chunk)
    SEM_S_V2C = 0
    SEM_U_C2V = 1
    SEM_AGW_V2C = 2
    SEM_P_C2V = 3
    SEM_VD_C2V = 4
    SEM_VP_V2C = 5
    SEM_DS_C2V = 6
    SEM_OI_C2V = 7

    @tilelang.jit(
        out_idx=[-2, -1],
        workspace_idx=[-14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        num_chunks = T.symbolic("num_chunks")
        num_seqs = T.symbolic("num_seqs")

        @T.prim_func
        def main(
            Q_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            K_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            V_in: T.Tensor([T_total, Hv, V], "bfloat16"),
            Ar: T.Tensor([num_chunks, Hv, BT, BT], "bfloat16"),
            G_cum: T.Tensor([num_chunks, Hv, BT], "float32"),
            Beta_pad: T.Tensor([num_chunks, Hv, BT], "float32"),
            H0: T.Tensor([num_seqs, Hv, V, K], "float32"),
            seq_meta: T.Tensor([num_seqs, 3], "int32"),
            Tril64: T.Tensor([BT, BT], "float32"),
            Zero64x128: T.Tensor([BT, K], "bfloat16"),
            # 12 cid-indexed L2-resident workspaces (~7.1 MB total for 24 AIC -> 100% L2!)
            ws_s: T.Tensor([NUM_AIC, V, K], "bfloat16"),
            ws_p: T.Tensor([NUM_AIC, BT, BT], "float32"),
            ws_u: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_oi: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_ointra: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_ag: T.Tensor([NUM_AIC, 2, BT, BT], "bfloat16"),
            ws_w: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_pg: T.Tensor([NUM_AIC, BT, BT], "bfloat16"),
            ws_vd_f: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_vd_b: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_vp: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_ds: T.Tensor([NUM_AIC, V, K], "float32"),
            # Native BSND output + FP32 final state [num_seqs, Hv, V, K]
            O_out: T.Tensor([T_total, Hv, V], "bfloat16"),
            Ht: T.Tensor([num_seqs, Hv, V, K], "float32"),
        ):
            total_tasks = num_seqs * Hv
            num_waves = T.ceildiv(total_tasks, NUM_AIC)

            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                # ===== Cube L1 (~152 KB / 512 KB) & L0C (112 KB / 128 KB) =====
                # Critical-path-first 6-GEMM schedule:
                #   G1(K@S^T) -> G2(Q@K^T) -> G4(Ag@W) -> G3(Q@S^T) -> G5(V'^T@K) -> G6(Pg@Vd)
                # Every FIX drain overlaps with the next independent GEMM or MTE2 prefetch!
                q_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                k_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                s_l1 = T.alloc_L1([V, K], "bfloat16")
                ag_l1 = T.alloc_L1([BT, BT], "bfloat16")
                w_l1 = T.alloc_L1([BT, V], "bfloat16")
                pg_l1 = T.alloc_L1([BT, BT], "bfloat16")
                vd_l1 = T.alloc_L1([BT, V], "bfloat16")
                vp_l1 = T.alloc_L1([BT, V], "bfloat16")
                p_l0 = T.alloc_L0C([BT, BT], "float32")
                u_l0 = T.alloc_L0C([BT, V], "float32")
                ds_l0 = T.alloc_L0C([V, K], "float32")

                # ===== Vector UB buffers (per AIV, ~188 KB / 192 KB) =====
                s_fp32 = T.alloc_ub([V_HALF, K], "float32")
                ds_fp32 = T.alloc_ub([V_HALF, K], "float32")

                oi_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                v_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                u_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                scale_2d = T.alloc_ub([HALF_BT, V], "float32")
                vin_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")
                tmp_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")
                tmp2_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")

                tril_ub = T.alloc_ub([HALF_BT, BT], "float32")
                g_mat = T.alloc_ub([HALF_BT, BT], "float32")
                sq_fp32 = T.alloc_ub([HALF_BT, BT], "float32")
                sq_bf16 = T.alloc_ub([HALF_BT, BT], "bfloat16")

                g_full = T.alloc_ub([BT], "float32")
                b_full = T.alloc_ub([BT], "float32")
                g_half = T.alloc_ub([HALF_BT], "float32")
                g_exp = T.alloc_ub([HALF_BT], "float32")
                g_exp_prev = T.alloc_ub([HALF_BT], "float32")
                g_rev = T.alloc_ub([HALF_BT], "float32")
                g_last_ub = T.alloc_ub([1], "float32")
                col32 = T.alloc_ub([HALF_BT, 1], "float32")
                b_row_1x64 = T.alloc_ub([1, BT], "float32")
                b_bcast = T.alloc_ub([HALF_BT, BT], "float32")

                with T.Scope("C"):
                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            seq_idx = task_id // Hv
                            hv = task_id % Hv
                            hk = hv // ratio
                            bos = seq_meta[seq_idx, 0]
                            slen = seq_meta[seq_idx, 1]
                            num_c = T.ceildiv(slen, BT)

                            # Prefetch chunk 0's Q_hat and K_hat into slot 0 before loop!
                            if num_c > 0:
                                clen0 = T.min(BT, slen)
                                if clen0 < BT:
                                    T.copy(Zero64x128, q_l1[0, :, :])
                                    T.copy(Zero64x128, k_l1[0, :, :])
                                T.copy(Q_hat[bos : bos + clen0, hk, :], q_l1[0, :clen0, :])
                                T.copy(K_hat[bos : bos + clen0, hk, :], k_l1[0, :clen0, :])
                                T.set_flag("mte2", "m", 3)

                            for ci in T.serial(num_c):
                                slot = ci % 2
                                nslot = 1 - slot

                                # 1. G1: U = K @ S^T (u_l0 -> ws_u -> SEM_U_C2V) — ON CRITICAL PATH!
                                T.wait_cross_flag(SEM_S_V2C)
                                T.copy(ws_s[cid, :, :], s_l1)
                                T.set_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 3)
                                if ci > 0:
                                    T.wait_flag("fix", "m", 0)

                                T.gemm_v0(k_l1[slot, :, :], s_l1, u_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_u[cid, :, :])
                                T.set_cross_flag("FIX", SEM_U_C2V)  # <-- Release Vector for W immediately!
                                T.set_flag("fix", "m", 0)

                                # 2. G2: P = Q @ K^T (p_l0 -> ws_p -> SEM_P_C2V) overlapped with u_l0 FIX & Vector W!
                                # For ci > 0, ws_ag[cid, slot] is already published (from ci-1 Step 5) -> prefetch ag_l1 now!
                                if ci > 0:
                                    T.copy(ws_ag[cid, slot, :, :], ag_l1)
                                    T.wait_flag("fix", "m", 1)
                                T.gemm_v0(q_l1[slot, :, :], k_l1[slot, :, :], p_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 1)
                                T.wait_flag("m", "fix", 1)
                                T.copy(p_l0, ws_p[cid, :, :])
                                T.set_cross_flag("FIX", SEM_P_C2V)  # <-- Release Vector for Pg!
                                T.set_flag("fix", "m", 1)

                                # 3. G4: Vd = Ag @ W (u_l0 -> ws_vd_f -> SEM_VD_C2V) — RUN BEFORE O_inter (CRITICAL PATH FIRST!)
                                T.wait_cross_flag(SEM_AGW_V2C)
                                if ci == 0:
                                    T.copy(ws_ag[cid, 0, :, :], ag_l1)
                                T.copy(ws_w[cid, :, :], w_l1)
                                T.set_flag("mte2", "m", 0)
                                T.wait_flag("mte2", "m", 0)
                                T.wait_flag("fix", "m", 0)

                                T.gemm_v0(ag_l1, w_l1, u_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_vd_f[cid, :, :])
                                T.set_cross_flag("FIX", SEM_VD_C2V)  # <-- Release Vector for Vd_b & V' immediately!
                                T.set_flag("fix", "m", 0)

                                # 4. G3: O_inter = Q @ S^T (u_l0 -> ws_oi) hidden behind Vector's Vd_b & V' compute!
                                T.wait_flag("fix", "m", 0)
                                T.gemm_v0(q_l1[slot, :, :], s_l1, u_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_oi[cid, :, :])
                                T.set_flag("fix", "m", 0)

                                # 5. G5: dS = V'^T @ K (ds_l0 -> ws_ds -> SEM_DS_C2V) overlapped with ws_oi FIX drain!
                                T.wait_cross_flag(SEM_VP_V2C)
                                T.copy(ws_vp[cid, :, :], vp_l1)
                                T.set_flag("mte2", "m", 0)
                                T.copy(ws_pg[cid, :, :], pg_l1)
                                T.copy(ws_vd_b[cid, :, :], vd_l1)
                                T.set_flag("mte2", "m", 1)

                                T.wait_flag("mte2", "m", 0)
                                if ci > 0:
                                    T.wait_flag("fix", "m", 2)
                                T.gemm_v0(vp_l1, k_l1[slot, :, :], ds_l0, transpose_A=True, init=True)
                                T.set_flag("m", "fix", 2)
                                T.wait_flag("m", "fix", 2)
                                T.copy(ds_l0, ws_ds[cid, :, :])
                                T.set_cross_flag("FIX", SEM_DS_C2V)  # <-- Release Vector for S_next immediately!
                                T.set_flag("fix", "m", 2)

                                # Prefetch next chunk's Q & K into nslot WHILE O_intra runs & ds_l0 drains!
                                if ci + 1 < num_c:
                                    npos = bos + (ci + 1) * BT
                                    nclen = T.min(BT, bos + slen - npos)
                                    if nclen < BT:
                                        T.copy(Zero64x128, q_l1[nslot, :, :])
                                        T.copy(Zero64x128, k_l1[nslot, :, :])
                                    T.copy(Q_hat[npos : npos + nclen, hk, :], q_l1[nslot, :nclen, :])
                                    T.copy(K_hat[npos : npos + nclen, hk, :], k_l1[nslot, :nclen, :])
                                    T.set_flag("mte2", "m", 3)

                                # 6. G6: O_intra = Pg @ Vd (u_l0 -> ws_ointra -> SEM_OI_C2V) overlapped with Vector S_next!
                                # Note: SEM_OI_C2V guarantees BOTH ws_oi (G3) and ws_ointra (G6) are visible to Vector!
                                T.wait_flag("mte2", "m", 1)
                                T.wait_flag("fix", "m", 0)
                                T.gemm_v0(pg_l1, vd_l1, u_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_ointra[cid, :, :])
                                T.set_cross_flag("FIX", SEM_OI_C2V)
                                T.set_flag("fix", "m", 0)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                            if num_c > 0:
                                T.wait_flag("fix", "m", 0)
                                T.wait_flag("fix", "m", 1)
                                T.wait_flag("fix", "m", 2)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                with T.Scope("V"):
                    T.copy(Tril64[vid * HALF_BT : (vid + 1) * HALF_BT, :], tril_ub)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)

                    v_off = vid * HALF_BT

                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            seq_idx = task_id // Hv
                            hv = task_id % Hv
                            bos = seq_meta[seq_idx, 0]
                            slen = seq_meta[seq_idx, 1]
                            first_c = seq_meta[seq_idx, 2]
                            num_c = T.ceildiv(slen, BT)

                            if use_initial_state:
                                T.copy(H0[seq_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :], s_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                            else:
                                T.tile.fill(s_fp32, 0.0)

                            # ===== Prologue for chunk 0: publish S[0] FIRST, then prep chunk 0! =====
                            if num_c > 0:
                                T.copy(s_fp32[:HALF_BT, :], tmp_bf16)
                                T.copy(s_fp32[HALF_BT:, :], tmp2_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_s[cid, vid * V_HALF : vid * V_HALF + HALF_BT, :])
                                T.copy(tmp2_bf16, ws_s[cid, vid * V_HALF + HALF_BT : (vid + 1) * V_HALF, :])
                                T.set_cross_flag("MTE3", SEM_S_V2C)

                                clen0 = T.min(BT, slen)
                                v_len0 = T.if_then_else(clen0 > v_off, T.min(HALF_BT, clen0 - v_off), 0)
                                if v_len0 < HALF_BT:
                                    T.tile.fill(v_fp32, 0.0)
                                    if v_len0 > 0:
                                        T.copy(v_fp32, vin_bf16)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)
                                T.copy(G_cum[first_c, hv, :], g_full)
                                T.copy(Beta_pad[first_c, hv, :], b_full)
                                T.copy(Ar[first_c, hv, v_off : v_off + HALF_BT, :], sq_bf16)
                                if v_len0 > 0:
                                    T.copy(V_in[bos + v_off : bos + v_off + v_len0, hv, :], vin_bf16[:v_len0, :])
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte2", "s", 0)
                                T.wait_flag("mte2", "s", 0)

                                T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                g_last_val0 = g_full[BT - 1]
                                T.tile.fill(g_last_ub, g_last_val0)
                                T.tile.exp(g_last_ub, g_last_ub)

                                T.tile.exp(g_exp, g_half)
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

                                T.copy(g_half, col32[:, 0])
                                T.tile.broadcast(g_mat, col32)
                                T.copy(g_full, b_row_1x64[0, :])
                                T.tile.broadcast(b_bcast, b_row_1x64)
                                T.tile.sub(g_mat, g_mat, b_bcast)
                                T.tile.mul(g_mat, g_mat, tril_ub)
                                T.tile.exp(g_mat, g_mat)
                                T.tile.mul(g_mat, g_mat, tril_ub)

                                T.copy(sq_bf16, sq_fp32)
                                T.tile.mul(sq_fp32, sq_fp32, g_mat)
                                T.copy(b_full, b_row_1x64[0, :])
                                T.tile.broadcast(b_bcast, b_row_1x64)
                                T.tile.mul(sq_fp32, sq_fp32, b_bcast)
                                T.copy(sq_fp32, sq_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(sq_bf16, ws_ag[cid, 0, v_off : v_off + HALF_BT, :])

                                if v_len0 > 0:
                                    T.copy(vin_bf16, v_fp32)
                                T.copy(g_exp, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)

                            for ci in T.serial(num_c):
                                pos = bos + ci * BT

                                # 1. Publish S[ci] immediately (for ci > 0) + Interval 1 hidden work!
                                if ci > 0:
                                    T.set_flag("mte3", "v", 0)
                                    T.wait_flag("mte3", "v", 0)
                                    T.copy(s_fp32[:HALF_BT, :], tmp_bf16)
                                    T.copy(s_fp32[HALF_BT:, :], tmp2_bf16)
                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(tmp_bf16, ws_s[cid, vid * V_HALF : vid * V_HALF + HALF_BT, :])
                                    T.copy(tmp2_bf16, ws_s[cid, vid * V_HALF + HALF_BT : (vid + 1) * V_HALF, :])
                                    T.set_cross_flag("MTE3", SEM_S_V2C)

                                # Decay s_fp32 for chunk ci right now (s_fp32 already copied to ws_s!)
                                T.set_flag("v", "s", 0)
                                T.wait_flag("v", "s", 0)
                                g_last_exp_scalar = g_last_ub[0]
                                T.tile.mul(s_fp32, s_fp32, g_last_exp_scalar)

                                # Interval 1 (hidden behind Cube G1: K@S^T): drain O_out[ci-1] (BOTH O_inter & O_intra!)
                                if ci > 0:
                                    prev_pos = pos - BT
                                    T.copy(g_exp_prev, col32[:, 0])
                                    T.tile.broadcast(scale_2d, col32)
                                    T.wait_cross_flag(SEM_OI_C2V)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)
                                    T.copy(ws_oi[cid, v_off : v_off + HALF_BT, :], oi_fp32)
                                    T.copy(ws_ointra[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                    T.set_flag("mte2", "v", 0)
                                    T.wait_flag("mte2", "v", 0)

                                    T.tile.mul(oi_fp32, oi_fp32, scale_2d)
                                    T.tile.mul(oi_fp32, oi_fp32, scale)
                                    T.tile.add(oi_fp32, oi_fp32, u_fp32)
                                    T.set_flag("mte3", "v", 0)
                                    T.wait_flag("mte3", "v", 0)
                                    T.copy(oi_fp32, tmp2_bf16)
                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(tmp2_bf16, O_out[prev_pos + v_off : prev_pos + v_off + HALF_BT, hv, :])

                                    # Prepare scale_2d = exp(g_half[ci]) for Step 2 W!
                                    T.copy(g_exp, col32[:, 0])
                                    T.tile.broadcast(scale_2d, col32)

                                # 2. Wait ONLY for U -> compute W IMMEDIATELY -> fire SEM_AGW_V2C!
                                T.wait_cross_flag(SEM_U_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_u[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)

                                T.tile.mul(u_fp32, u_fp32, scale_2d)
                                T.tile.sub(v_fp32, v_fp32, u_fp32)
                                T.copy(v_fp32, tmp_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_w[cid, v_off : v_off + HALF_BT, :])
                                T.set_cross_flag("MTE3", SEM_AGW_V2C)  # <-- Release Cube for G4: Vd = Ag @ W!

                                # 3. Interval 2 (hidden behind Cube G4: Ag@W): compute Pg = scale * G * P + prep g_rev!
                                T.wait_cross_flag(SEM_P_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_p[cid, v_off : v_off + HALF_BT, :], sq_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.mul(sq_fp32, sq_fp32, g_mat)
                                T.tile.mul(sq_fp32, sq_fp32, scale)
                                T.copy(sq_fp32, sq_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(sq_bf16, ws_pg[cid, v_off : v_off + HALF_BT, :])

                                T.copy(g_rev, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)

                                # 4. Wait for Vd -> publish Vd_b & V' = g_rev * Vd -> SEM_VP_V2C!
                                T.wait_cross_flag(SEM_VD_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_vd_f[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)

                                T.copy(u_fp32, tmp_bf16)
                                T.tile.mul(u_fp32, u_fp32, scale_2d)
                                T.copy(u_fp32, tmp2_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_vd_b[cid, v_off : v_off + HALF_BT, :])
                                T.copy(tmp2_bf16, ws_vp[cid, v_off : v_off + HALF_BT, :])
                                T.set_cross_flag("MTE3", SEM_VP_V2C)

                                # 5. Interval 3 (hidden behind Cube G3: O_inter + G5: dS = ~1.15 us FREE!):
                                #    Prep ALL of chunk ci+1 (G_cum, Beta, Ar, V_in -> g_mat, ws_ag[nslot], v_fp32)!
                                if ci + 1 < num_c:
                                    nc_idx = first_c + ci + 1
                                    npos = pos + BT
                                    nclen = T.min(BT, bos + slen - npos)
                                    nv_len = T.if_then_else(nclen > v_off, T.min(HALF_BT, nclen - v_off), 0)
                                    nslot = (ci + 1) % 2

                                    T.copy(g_exp, g_exp_prev)
                                    if nv_len < HALF_BT:
                                        T.tile.fill(v_fp32, 0.0)
                                        if nv_len > 0:
                                            T.copy(v_fp32, vin_bf16)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)

                                    # Note: vin_bf16 is dedicated (no mte3->mte2 stall on ws_vd_b/ws_vp!);
                                    # sq_bf16 was written to ws_pg back in Interval 2 -> already complete!
                                    T.copy(G_cum[nc_idx, hv, :], g_full)
                                    T.copy(Beta_pad[nc_idx, hv, :], b_full)
                                    T.copy(Ar[nc_idx, hv, v_off : v_off + HALF_BT, :], sq_bf16)
                                    if nv_len > 0:
                                        T.copy(V_in[npos + v_off : npos + v_off + nv_len, hv, :], vin_bf16[:nv_len, :])
                                    T.set_flag("mte2", "v", 0)
                                    T.wait_flag("mte2", "v", 0)
                                    T.set_flag("mte2", "s", 0)
                                    T.wait_flag("mte2", "s", 0)

                                    T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                    ng_last_val = g_full[BT - 1]
                                    T.tile.fill(g_last_ub, ng_last_val)
                                    T.tile.exp(g_last_ub, g_last_ub)

                                    T.tile.exp(g_exp, g_half)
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

                                    T.copy(g_half, col32[:, 0])
                                    T.tile.broadcast(g_mat, col32)
                                    T.copy(g_full, b_row_1x64[0, :])
                                    T.tile.broadcast(b_bcast, b_row_1x64)
                                    T.tile.sub(g_mat, g_mat, b_bcast)
                                    T.tile.mul(g_mat, g_mat, tril_ub)
                                    T.tile.exp(g_mat, g_mat)
                                    T.tile.mul(g_mat, g_mat, tril_ub)

                                    T.copy(sq_bf16, sq_fp32)
                                    T.tile.mul(sq_fp32, sq_fp32, g_mat)
                                    T.copy(b_full, b_row_1x64[0, :])
                                    T.tile.broadcast(b_bcast, b_row_1x64)
                                    T.tile.mul(sq_fp32, sq_fp32, b_bcast)
                                    T.copy(sq_fp32, sq_bf16)

                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(sq_bf16, ws_ag[cid, nslot, v_off : v_off + HALF_BT, :])

                                    if nv_len > 0:
                                        T.copy(vin_bf16, v_fp32)

                                # 6. Wait for dS -> update S immediately & loop to ci+1!
                                T.wait_cross_flag(SEM_DS_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_ds[cid, vid * V_HALF : (vid + 1) * V_HALF, :], ds_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.add(s_fp32, s_fp32, ds_fp32)

                            # ===== Epilogue: drain final chunk's O_out and write final FP32 state Ht =====
                            if num_c > 0:
                                last_pos = bos + (num_c - 1) * BT
                                last_clen = bos + slen - last_pos
                                last_v_len = T.if_then_else(last_clen > v_off, T.min(HALF_BT, last_clen - v_off), 0)

                                T.copy(g_exp, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)
                                T.wait_cross_flag(SEM_OI_C2V)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_oi[cid, v_off : v_off + HALF_BT, :], oi_fp32)
                                T.copy(ws_ointra[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.mul(oi_fp32, oi_fp32, scale_2d)
                                T.tile.mul(oi_fp32, oi_fp32, scale)
                                T.tile.add(oi_fp32, oi_fp32, u_fp32)
                                T.copy(oi_fp32, tmp_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                if last_v_len > 0:
                                    T.copy(tmp_bf16[:last_v_len, :], O_out[last_pos + v_off : last_pos + v_off + last_v_len, hv, :])
                            else:
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                            T.copy(s_fp32, Ht[seq_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :])
                            T.set_flag("mte3", "v", 0)
                            T.wait_flag("mte3", "v", 0)
                            T.set_flag("mte3", "mte2", 0)
                            T.wait_flag("mte3", "mte2", 0)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=32)
def build_wy_prep_kernel(
    Hk: int,
    Hv: int,
    K: int = 128,
    V: int = 128,
    target: str = "ascendc",
):
    """Exp-013D: Parallel 24-AIC / 48-AIV GVA-reusing double-buffered WY builder.

    Processes GVA_STEP=2 value heads per wave when Hv/Hk is even (all Qwen4 TP1/TP2/TP4):
      - Loads and casts K_hat ONCE per (chunk, hk) and reuses across both hv heads!
      - Halves chunk_meta scalar reads and FFTS cross-core barriers!
      - Computes U_wy = Ag@V and W_wy = Ag@(exp(g)*K) in BF16 via 2-L0C FixPipe overlap.
    """
    assert Hv % Hk == 0
    assert K == 128 and V == 128
    ratio = Hv // Hk
    GVA_STEP = 2 if (ratio % 2 == 0) else 1
    groups_per_chunk = Hv // GVA_STEP

    SEM_V2C_0 = 0
    SEM_V2C_1 = 1
    SEM_C2V_0 = 2
    SEM_C2V_1 = 3

    @tilelang.jit(
        out_idx=[-2, -1],
        workspace_idx=[-4, -3],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        v_stride_h = T.symbolic("v_stride_h")
        num_chunks = T.symbolic("num_chunks")

        @T.prim_func
        def main(
            K_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            V_in: T.Tensor([T_total, v_stride_h, V], "bfloat16"),
            Ar: T.Tensor([num_chunks, Hv, BT, BT], "bfloat16"),
            G_cum: T.Tensor([num_chunks, Hv, BT], "float32"),
            Beta_pad: T.Tensor([num_chunks, Hv, BT], "float32"),
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            Tril64: T.Tensor([BT, BT], "float32"),
            Zero64x128: T.Tensor([BT, K], "bfloat16"),
            # 2 L2-resident ping-pong workspaces (~2.3 MB total across 24 AIC)
            ws_ag: T.Tensor([NUM_AIC, 2, 2, BT, BT], "bfloat16"),
            ws_kg: T.Tensor([NUM_AIC, 2, 2, BT, K], "bfloat16"),
            # Outputs: chunk-aligned BF16 U_wy and W_wy
            U_wy: T.Tensor([num_chunks, Hv, BT, V], "bfloat16"),
            W_wy: T.Tensor([num_chunks, Hv, BT, K], "bfloat16"),
        ):
            total_tasks = num_chunks * groups_per_chunk
            num_waves = T.ceildiv(total_tasks, NUM_AIC)

            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                # Cube L1 (160 KB / 512 KB) & L0C (64 KB / 128 KB)
                ag_l1 = T.alloc_L1([2, GVA_STEP, BT, BT], "bfloat16")
                kg_l1 = T.alloc_L1([2, GVA_STEP, BT, K], "bfloat16")
                v_l1 = T.alloc_L1([2, GVA_STEP, BT, V], "bfloat16")
                u_l0 = T.alloc_L0C([BT, V], "float32")
                w_l0 = T.alloc_L0C([BT, K], "float32")

                # Vector UB (~128 KB / 192 KB)
                tril_ub = T.alloc_ub([HALF_BT, BT], "float32")
                g_mat = T.alloc_ub([HALF_BT, BT], "float32")
                sq_fp32 = T.alloc_ub([HALF_BT, BT], "float32")
                b_bcast = T.alloc_ub([HALF_BT, BT], "float32")
                k_fp32 = T.alloc_ub([HALF_BT, K], "float32")
                ks_fp32 = T.alloc_ub([HALF_BT, K], "float32")
                scale_2d = T.alloc_ub([HALF_BT, K], "float32")
                sq_bf16 = T.alloc_ub([2, GVA_STEP, HALF_BT, BT], "bfloat16")
                tmp_bf16 = T.alloc_ub([2, GVA_STEP, HALF_BT, K], "bfloat16")
                kin_bf16 = T.alloc_ub([HALF_BT, K], "bfloat16")

                g_full = T.alloc_ub([GVA_STEP, BT], "float32")
                b_full = T.alloc_ub([GVA_STEP, BT], "float32")
                g_half = T.alloc_ub([HALF_BT], "float32")
                g_exp = T.alloc_ub([HALF_BT], "float32")
                col32 = T.alloc_ub([HALF_BT, 1], "float32")
                b_row_1x64 = T.alloc_ub([1, BT], "float32")

                with T.Scope("C"):
                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            c_idx = task_id // groups_per_chunk
                            g_idx = task_id % groups_per_chunk
                            hv0 = g_idx * GVA_STEP
                            pos = chunk_meta[c_idx, 0]
                            clen = chunk_meta[c_idx, 1]
                            slot = wave % 2

                            if slot == 0:
                                T.wait_cross_flag(SEM_V2C_0)
                                if wave >= 2:
                                    T.wait_flag("m", "mte2", 0)
                            else:
                                T.wait_cross_flag(SEM_V2C_1)
                                if wave >= 2:
                                    T.wait_flag("m", "mte2", 1)

                            for sub in T.serial(GVA_STEP):
                                T.copy(ws_ag[cid, slot, sub, :, :], ag_l1[slot, sub, :, :])
                                T.copy(ws_kg[cid, slot, sub, :, :], kg_l1[slot, sub, :, :])
                            if task_id + 2 * NUM_AIC < total_tasks:
                                if slot == 0:
                                    T.set_cross_flag("MTE2", SEM_C2V_0)
                                else:
                                    T.set_cross_flag("MTE2", SEM_C2V_1)

                            for sub in T.serial(GVA_STEP):
                                hv = hv0 + sub
                                if clen < BT:
                                    T.copy(Zero64x128, v_l1[slot, sub, :, :])
                                if clen > 0:
                                    T.copy(V_in[pos : pos + clen, hv, :], v_l1[slot, sub, :clen, :])

                            T.set_flag("mte2", "m", 0)
                            T.wait_flag("mte2", "m", 0)

                            for sub in T.serial(GVA_STEP):
                                hv = hv0 + sub
                                if wave + sub > 0:
                                    T.wait_flag("fix", "m", 0)
                                T.gemm_v0(ag_l1[slot, sub, :, :], v_l1[slot, sub, :, :], u_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, U_wy[c_idx, hv, :, :])
                                T.set_flag("fix", "m", 0)

                                if wave + sub > 0:
                                    T.wait_flag("fix", "m", 1)
                                T.gemm_v0(ag_l1[slot, sub, :, :], kg_l1[slot, sub, :, :], w_l0, init=True)
                                T.set_flag("m", "fix", 1)
                                T.wait_flag("m", "fix", 1)
                                T.copy(w_l0, W_wy[c_idx, hv, :, :])
                                T.set_flag("fix", "m", 1)

                            if slot == 0:
                                T.set_flag("m", "mte2", 0)
                            else:
                                T.set_flag("m", "mte2", 1)

                    if cid < total_tasks:
                        T.wait_flag("fix", "m", 0)
                        T.wait_flag("fix", "m", 1)
                        T.wait_flag("m", "mte2", 0)
                        if cid + NUM_AIC < total_tasks:
                            T.wait_flag("m", "mte2", 1)

                with T.Scope("V"):
                    T.copy(Tril64[vid * HALF_BT : (vid + 1) * HALF_BT, :], tril_ub)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)

                    v_off = vid * HALF_BT

                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            c_idx = task_id // groups_per_chunk
                            g_idx = task_id % groups_per_chunk
                            hv0 = g_idx * GVA_STEP
                            hk = hv0 // ratio
                            pos = chunk_meta[c_idx, 0]
                            clen = chunk_meta[c_idx, 1]
                            v_len = T.if_then_else(clen > v_off, T.min(HALF_BT, clen - v_off), 0)
                            slot = wave % 2

                            if wave >= 2:
                                if slot == 0:
                                    T.wait_cross_flag(SEM_C2V_0)
                                    T.wait_flag("mte3", "v", 0)
                                else:
                                    T.wait_cross_flag(SEM_C2V_1)
                                    T.wait_flag("mte3", "v", 1)

                            if v_len < HALF_BT:
                                T.tile.fill(k_fp32, 0.0)
                                if v_len > 0:
                                    T.copy(k_fp32, kin_bf16)
                            T.set_flag("v", "mte2", 0)
                            T.wait_flag("v", "mte2", 0)

                            # Burst load G_cum[GVA_STEP], Beta_pad[GVA_STEP], Ar[GVA_STEP], and shared K_hat ONCE!
                            T.copy(G_cum[c_idx, hv0 : hv0 + GVA_STEP, :], g_full)
                            T.copy(Beta_pad[c_idx, hv0 : hv0 + GVA_STEP, :], b_full)
                            for sub in T.serial(GVA_STEP):
                                T.copy(Ar[c_idx, hv0 + sub, v_off : v_off + HALF_BT, :], sq_bf16[slot, sub, :, :])
                            if v_len > 0:
                                T.copy(K_hat[pos + v_off : pos + v_off + v_len, hk, :], kin_bf16[:v_len, :])
                            T.set_flag("mte2", "v", 0)
                            T.wait_flag("mte2", "v", 0)

                            # Cast shared K_hat ONCE for all GVA_STEP heads!
                            if v_len > 0:
                                T.copy(kin_bf16, k_fp32)

                            for sub in T.serial(GVA_STEP):
                                # 1. g_mat[32, 64] & Ag = Ar * g_mat * beta_col
                                T.copy(g_full[sub, v_off : v_off + HALF_BT], g_half)
                                T.tile.exp(g_exp, g_half)
                                T.copy(g_half, col32[:, 0])
                                T.tile.broadcast(g_mat, col32)
                                T.copy(g_full[sub, :], b_row_1x64[0, :])
                                T.tile.broadcast(b_bcast, b_row_1x64)
                                T.tile.sub(g_mat, g_mat, b_bcast)
                                T.tile.mul(g_mat, g_mat, tril_ub)
                                T.tile.exp(g_mat, g_mat)
                                T.tile.mul(g_mat, g_mat, tril_ub)

                                T.copy(sq_bf16[slot, sub, :, :], sq_fp32)
                                T.tile.mul(sq_fp32, sq_fp32, g_mat)
                                T.copy(b_full[sub, :], b_row_1x64[0, :])
                                T.tile.broadcast(b_bcast, b_row_1x64)
                                T.tile.mul(sq_fp32, sq_fp32, b_bcast)
                                T.copy(sq_fp32, sq_bf16[slot, sub, :, :])

                                # 2. K_g = exp(g_half) * K_hat (reusing k_fp32!)
                                if v_len > 0:
                                    T.copy(g_exp, col32[:, 0])
                                    T.tile.broadcast(scale_2d, col32)
                                    T.tile.mul(ks_fp32, k_fp32, scale_2d)
                                    T.copy(ks_fp32, tmp_bf16[slot, sub, :, :])
                                else:
                                    T.copy(k_fp32, tmp_bf16[slot, sub, :, :])

                            T.set_flag("v", "mte3", 0)
                            T.wait_flag("v", "mte3", 0)
                            for sub in T.serial(GVA_STEP):
                                T.copy(sq_bf16[slot, sub, :, :], ws_ag[cid, slot, sub, v_off : v_off + HALF_BT, :])
                                T.copy(tmp_bf16[slot, sub, :, :], ws_kg[cid, slot, sub, v_off : v_off + HALF_BT, :])
                            if slot == 0:
                                T.set_cross_flag("MTE3", SEM_V2C_0)
                                T.set_flag("mte3", "v", 0)
                            else:
                                T.set_cross_flag("MTE3", SEM_V2C_1)
                                T.set_flag("mte3", "v", 1)

                    if cid < total_tasks:
                        T.wait_flag("mte3", "v", 0)
                        if cid + NUM_AIC < total_tasks:
                            T.wait_flag("mte3", "v", 1)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=32)
def build_fused_gdr_fwd_wy_kernel(
    Hk: int,
    Hv: int,
    K: int = 128,
    V: int = 128,
    scale: float = 128 ** -0.5,
    use_initial_state: bool = True,
    target: str = "ascendc",
):
    """Exp-013D: WY-Fused 5-GEMM / 4-round-trip GDN forward recurrence with off-critical-path O_out drain.

    Consumes precomputed chunk-aligned U_wy and W_wy from build_wy_prep_kernel:
      - Zero HBM materialization of P_qkt or Pg (preserves 192 MB L2 at 32K/64K!).
      - Double-buffered ws_oi[2] & ws_ointra[2] move O_out[ci-1] drain completely off the
        S -> WS -> V' critical path into the free window behind Cube's G5(dS)!
    """
    assert Hv % Hk == 0
    assert K == 128 and V == 128
    ratio = Hv // Hk
    V_HALF = V // 2  # 64

    SEM_S_V2C = 0
    SEM_WS_C2V = 1
    SEM_P_C2V = 2
    SEM_VP_V2C = 3
    SEM_DS_C2V = 4
    SEM_OI_C2V = 5

    @tilelang.jit(
        out_idx=[-2, -1],
        workspace_idx=[-11, -10, -9, -8, -7, -6, -5, -4, -3],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        num_chunks = T.symbolic("num_chunks")
        num_seqs = T.symbolic("num_seqs")

        @T.prim_func
        def main(
            Q_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            K_hat: T.Tensor([T_total, Hk, K], "bfloat16"),
            U_wy: T.Tensor([num_chunks, Hv, BT, V], "bfloat16"),
            W_wy: T.Tensor([num_chunks, Hv, BT, K], "bfloat16"),
            G_cum: T.Tensor([num_chunks, Hv, BT], "float32"),
            H0: T.Tensor([num_seqs, Hv, V, K], "float32"),
            seq_meta: T.Tensor([num_seqs, 3], "int32"),
            Tril64: T.Tensor([BT, BT], "float32"),
            Zero64x128: T.Tensor([BT, K], "bfloat16"),
            # 9 cid-indexed L2-resident workspaces (~7.0 MB total for 24 AIC -> 100% L2!)
            ws_s: T.Tensor([NUM_AIC, V, K], "bfloat16"),
            ws_ws: T.Tensor([NUM_AIC, BT, V], "float32"),
            ws_p: T.Tensor([NUM_AIC, BT, BT], "float32"),
            ws_oi: T.Tensor([NUM_AIC, 2, BT, V], "float32"),
            ws_ointra: T.Tensor([NUM_AIC, 2, BT, V], "float32"),
            ws_pg: T.Tensor([NUM_AIC, BT, BT], "bfloat16"),
            ws_vd_b: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_vp: T.Tensor([NUM_AIC, BT, V], "bfloat16"),
            ws_ds: T.Tensor([NUM_AIC, V, K], "float32"),
            # Native BSND output + FP32 final state [num_seqs, Hv, V, K]
            O_out: T.Tensor([T_total, Hv, V], "bfloat16"),
            Ht: T.Tensor([num_seqs, Hv, V, K], "float32"),
        ):
            total_tasks = num_seqs * Hv
            num_waves = T.ceildiv(total_tasks, NUM_AIC)

            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                # Cube L1 (168 KB / 512 KB) & L0C (112 KB / 128 KB)
                q_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                k_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                w_l1 = T.alloc_L1([2, BT, K], "bfloat16")
                s_l1 = T.alloc_L1([V, K], "bfloat16")
                pg_l1 = T.alloc_L1([BT, BT], "bfloat16")
                vd_l1 = T.alloc_L1([BT, V], "bfloat16")
                vp_l1 = T.alloc_L1([BT, V], "bfloat16")
                p_l0 = T.alloc_L0C([BT, BT], "float32")
                u_l0 = T.alloc_L0C([BT, V], "float32")
                ds_l0 = T.alloc_L0C([V, K], "float32")

                # Vector UB (~186 KB / 192 KB)
                s_fp32 = T.alloc_ub([V_HALF, K], "float32")
                ds_fp32 = T.alloc_ub([V_HALF, K], "float32")

                oi_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                v_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                u_fp32 = T.alloc_ub([HALF_BT, V], "float32")
                scale_2d = T.alloc_ub([HALF_BT, V], "float32")
                vin_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")
                tmp_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")
                tmp2_bf16 = T.alloc_ub([HALF_BT, V], "bfloat16")

                tril_ub = T.alloc_ub([HALF_BT, BT], "float32")
                g_mat = T.alloc_ub([HALF_BT, BT], "float32")
                sq_fp32 = T.alloc_ub([HALF_BT, BT], "float32")
                sq_bf16 = T.alloc_ub([HALF_BT, BT], "bfloat16")
                b_bcast = T.alloc_ub([HALF_BT, BT], "float32")

                g_full = T.alloc_ub([BT], "float32")
                g_half = T.alloc_ub([HALF_BT], "float32")
                g_exp = T.alloc_ub([HALF_BT], "float32")
                g_exp_prev = T.alloc_ub([HALF_BT], "float32")
                g_rev = T.alloc_ub([HALF_BT], "float32")
                g_last_ub = T.alloc_ub([1], "float32")
                col32 = T.alloc_ub([HALF_BT, 1], "float32")
                b_row_1x64 = T.alloc_ub([1, BT], "float32")

                with T.Scope("C"):
                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            seq_idx = task_id // Hv
                            hv = task_id % Hv
                            hk = hv // ratio
                            bos = seq_meta[seq_idx, 0]
                            slen = seq_meta[seq_idx, 1]
                            first_c = seq_meta[seq_idx, 2]
                            num_c = T.ceildiv(slen, BT)

                            if num_c > 0:
                                clen0 = T.min(BT, slen)
                                if clen0 < BT:
                                    T.copy(Zero64x128, q_l1[0, :, :])
                                    T.copy(Zero64x128, k_l1[0, :, :])
                                T.copy(Q_hat[bos : bos + clen0, hk, :], q_l1[0, :clen0, :])
                                T.copy(K_hat[bos : bos + clen0, hk, :], k_l1[0, :clen0, :])
                                T.copy(W_wy[first_c, hv, :, :], w_l1[0, :, :])
                                T.set_flag("mte2", "m", 3)

                            for ci in T.serial(num_c):
                                slot = ci % 2
                                nslot = 1 - slot

                                # 1. G1: WS = W_wy @ S^T (u_l0 -> ws_ws -> SEM_WS_C2V)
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

                                # 2. G2: P = Q @ K^T (p_l0 -> ws_p -> SEM_P_C2V) overlapped with u_l0 FIX!
                                if ci > 0:
                                    T.wait_flag("fix", "m", 1)
                                T.gemm_v0(q_l1[slot, :, :], k_l1[slot, :, :], p_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 1)
                                T.wait_flag("m", "fix", 1)
                                T.copy(p_l0, ws_p[cid, :, :])
                                T.set_cross_flag("FIX", SEM_P_C2V)
                                T.set_flag("fix", "m", 1)

                                # 3. G3: O_inter = Q @ S^T (u_l0 -> ws_oi[slot]) hidden behind Vector V_new/V'/Pg!
                                T.wait_flag("fix", "m", 0)
                                T.gemm_v0(q_l1[slot, :, :], s_l1, u_l0, transpose_B=True, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_oi[cid, slot, :, :])
                                T.set_flag("fix", "m", 0)

                                # 4. G5: dS = V'^T @ K (ds_l0 -> ws_ds -> SEM_DS_C2V) overlapped with ws_oi FIX!
                                T.wait_cross_flag(SEM_VP_V2C)
                                T.copy(ws_vp[cid, :, :], vp_l1)
                                T.set_flag("mte2", "m", 0)
                                T.copy(ws_pg[cid, :, :], pg_l1)
                                T.copy(ws_vd_b[cid, :, :], vd_l1)
                                T.set_flag("mte2", "m", 1)

                                T.wait_flag("mte2", "m", 0)
                                if ci > 0:
                                    T.wait_flag("fix", "m", 2)
                                T.gemm_v0(vp_l1, k_l1[slot, :, :], ds_l0, transpose_A=True, init=True)
                                T.set_flag("m", "fix", 2)
                                T.wait_flag("m", "fix", 2)
                                T.copy(ds_l0, ws_ds[cid, :, :])
                                T.set_cross_flag("FIX", SEM_DS_C2V)
                                T.set_flag("fix", "m", 2)

                                # Prefetch next chunk's Q, K, W_wy into nslot while G6 runs & ds_l0 drains!
                                if ci + 1 < num_c:
                                    npos = bos + (ci + 1) * BT
                                    nclen = T.min(BT, bos + slen - npos)
                                    if nclen < BT:
                                        T.copy(Zero64x128, q_l1[nslot, :, :])
                                        T.copy(Zero64x128, k_l1[nslot, :, :])
                                    T.copy(Q_hat[npos : npos + nclen, hk, :], q_l1[nslot, :nclen, :])
                                    T.copy(K_hat[npos : npos + nclen, hk, :], k_l1[nslot, :nclen, :])
                                    T.copy(W_wy[first_c + ci + 1, hv, :, :], w_l1[nslot, :, :])
                                    T.set_flag("mte2", "m", 3)

                                # 5. G6: O_intra = Pg @ Vd_b (u_l0 -> ws_ointra[slot] -> SEM_OI_C2V)
                                T.wait_flag("mte2", "m", 1)
                                T.wait_flag("fix", "m", 0)
                                T.gemm_v0(pg_l1, vd_l1, u_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(u_l0, ws_ointra[cid, slot, :, :])
                                T.set_cross_flag("FIX", SEM_OI_C2V)
                                T.set_flag("fix", "m", 0)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                            if num_c > 0:
                                T.wait_flag("fix", "m", 0)
                                T.wait_flag("fix", "m", 1)
                                T.wait_flag("fix", "m", 2)
                                T.set_flag("m", "mte2", 0)
                                T.wait_flag("m", "mte2", 0)

                with T.Scope("V"):
                    T.copy(Tril64[vid * HALF_BT : (vid + 1) * HALF_BT, :], tril_ub)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)

                    v_off = vid * HALF_BT

                    for wave in T.serial(num_waves):
                        task_id = cid + wave * NUM_AIC
                        if task_id < total_tasks:
                            seq_idx = task_id // Hv
                            hv = task_id % Hv
                            bos = seq_meta[seq_idx, 0]
                            slen = seq_meta[seq_idx, 1]
                            first_c = seq_meta[seq_idx, 2]
                            num_c = T.ceildiv(slen, BT)

                            if use_initial_state:
                                T.copy(H0[seq_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :], s_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                            else:
                                T.tile.fill(s_fp32, 0.0)

                            # ===== Prologue for chunk 0: publish S[0] FIRST, then prep chunk 0 =====
                            if num_c > 0:
                                T.copy(s_fp32[:HALF_BT, :], tmp_bf16)
                                T.copy(s_fp32[HALF_BT:, :], tmp2_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_s[cid, vid * V_HALF : vid * V_HALF + HALF_BT, :])
                                T.copy(tmp2_bf16, ws_s[cid, vid * V_HALF + HALF_BT : (vid + 1) * V_HALF, :])
                                T.set_cross_flag("MTE3", SEM_S_V2C)

                                clen0 = T.min(BT, slen)
                                T.copy(G_cum[first_c, hv, :], g_full)
                                T.copy(U_wy[first_c, hv, v_off : v_off + HALF_BT, :], vin_bf16)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte2", "s", 0)
                                T.wait_flag("mte2", "s", 0)

                                T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                g_last_val0 = g_full[BT - 1]
                                T.tile.fill(g_last_ub, g_last_val0)
                                T.tile.exp(g_last_ub, g_last_ub)

                                T.tile.exp(g_exp, g_half)
                                T.tile.mul(g_exp, g_exp, scale)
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

                                T.copy(g_half, col32[:, 0])
                                T.tile.broadcast(g_mat, col32)
                                T.copy(g_full, b_row_1x64[0, :])
                                T.tile.broadcast(b_bcast, b_row_1x64)
                                T.tile.sub(g_mat, g_mat, b_bcast)
                                T.tile.mul(g_mat, g_mat, tril_ub)
                                T.tile.exp(g_mat, g_mat)
                                T.tile.mul(g_mat, g_mat, tril_ub)
                                T.tile.mul(g_mat, g_mat, scale)

                                T.copy(vin_bf16, v_fp32)

                            for ci in T.serial(num_c):
                                pos = bos + ci * BT
                                prev_slot = 1 - (ci % 2)

                                # 1. Publish S[ci] immediately (ci > 0) — NOTHING blocks SEM_WS_C2V!
                                if ci > 0:
                                    T.set_flag("mte3", "v", 0)
                                    T.wait_flag("mte3", "v", 0)
                                    T.copy(s_fp32[:HALF_BT, :], tmp_bf16)
                                    T.copy(s_fp32[HALF_BT:, :], tmp2_bf16)
                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(tmp_bf16, ws_s[cid, vid * V_HALF : vid * V_HALF + HALF_BT, :])
                                    T.copy(tmp2_bf16, ws_s[cid, vid * V_HALF + HALF_BT : (vid + 1) * V_HALF, :])
                                    T.set_cross_flag("MTE3", SEM_S_V2C)

                                # Decay s_fp32 + broadcast g_rev -> scale_2d (tiny ~0.25 us < Cube G1 0.65 us!)
                                T.set_flag("v", "s", 0)
                                T.wait_flag("v", "s", 0)
                                g_last_exp_scalar = g_last_ub[0]
                                T.tile.mul(s_fp32, s_fp32, g_last_exp_scalar)
                                T.copy(g_rev, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)

                                # 2. Wait WS = W_wy@S^T IMMEDIATELY -> compute V_new, Vd_b, V' -> ws_vd_b, ws_vp!
                                T.wait_cross_flag(SEM_WS_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_ws[cid, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)

                                T.tile.sub(v_fp32, v_fp32, u_fp32)
                                T.copy(v_fp32, tmp_bf16)
                                T.tile.mul(v_fp32, v_fp32, scale_2d)
                                T.copy(v_fp32, tmp2_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(tmp_bf16, ws_vd_b[cid, v_off : v_off + HALF_BT, :])
                                T.copy(tmp2_bf16, ws_vp[cid, v_off : v_off + HALF_BT, :])

                                # 3. Wait P -> compute Pg -> ws_pg -> fire SEM_VP_V2C!
                                T.wait_cross_flag(SEM_P_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_p[cid, v_off : v_off + HALF_BT, :], sq_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.mul(sq_fp32, sq_fp32, g_mat)
                                T.copy(sq_fp32, sq_bf16)
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                T.copy(sq_bf16, ws_pg[cid, v_off : v_off + HALF_BT, :])
                                T.set_cross_flag("MTE3", SEM_VP_V2C)

                                # 4. Off-critical-path window (hidden behind Cube G3_tail + G5: dS!):
                                #    (a) Drain O_out[ci-1] from prev_slot (completely race-free!)
                                if ci > 0:
                                    prev_pos = pos - BT
                                    T.copy(g_exp_prev, col32[:, 0])
                                    T.tile.broadcast(scale_2d, col32)
                                    T.wait_cross_flag(SEM_OI_C2V)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)
                                    T.copy(ws_oi[cid, prev_slot, v_off : v_off + HALF_BT, :], oi_fp32)
                                    T.copy(ws_ointra[cid, prev_slot, v_off : v_off + HALF_BT, :], u_fp32)
                                    T.set_flag("mte2", "v", 0)
                                    T.wait_flag("mte2", "v", 0)

                                    T.tile.mul(oi_fp32, oi_fp32, scale_2d)
                                    T.tile.add(oi_fp32, oi_fp32, u_fp32)
                                    T.set_flag("mte3", "v", 0)
                                    T.wait_flag("mte3", "v", 0)
                                    T.copy(oi_fp32, tmp2_bf16)
                                    T.set_flag("v", "mte3", 0)
                                    T.wait_flag("v", "mte3", 0)
                                    T.copy(tmp2_bf16, O_out[prev_pos + v_off : prev_pos + v_off + HALF_BT, hv, :])

                                #    (b) Prep chunk ci+1 (G_cum & U_wy -> g_mat & v_fp32)
                                if ci + 1 < num_c:
                                    nc_idx = first_c + ci + 1
                                    npos = pos + BT
                                    nclen = T.min(BT, bos + slen - npos)

                                    T.copy(g_exp, g_exp_prev)
                                    T.set_flag("v", "mte2", 0)
                                    T.wait_flag("v", "mte2", 0)
                                    T.copy(G_cum[nc_idx, hv, :], g_full)
                                    T.copy(U_wy[nc_idx, hv, v_off : v_off + HALF_BT, :], vin_bf16)
                                    T.set_flag("mte2", "v", 0)
                                    T.wait_flag("mte2", "v", 0)
                                    T.set_flag("mte2", "s", 0)
                                    T.wait_flag("mte2", "s", 0)

                                    T.copy(g_full[v_off : v_off + HALF_BT], g_half)
                                    ng_last_val = g_full[BT - 1]
                                    T.tile.fill(g_last_ub, ng_last_val)
                                    T.tile.exp(g_last_ub, g_last_ub)

                                    T.tile.exp(g_exp, g_half)
                                    T.tile.mul(g_exp, g_exp, scale)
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

                                    T.copy(g_half, col32[:, 0])
                                    T.tile.broadcast(g_mat, col32)
                                    T.copy(g_full, b_row_1x64[0, :])
                                    T.tile.broadcast(b_bcast, b_row_1x64)
                                    T.tile.sub(g_mat, g_mat, b_bcast)
                                    T.tile.mul(g_mat, g_mat, tril_ub)
                                    T.tile.exp(g_mat, g_mat)
                                    T.tile.mul(g_mat, g_mat, tril_ub)
                                    T.tile.mul(g_mat, g_mat, scale)

                                    T.copy(vin_bf16, v_fp32)

                                # 5. Wait for dS -> update S immediately & loop to ci+1!
                                T.wait_cross_flag(SEM_DS_C2V)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_ds[cid, vid * V_HALF : (vid + 1) * V_HALF, :], ds_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.add(s_fp32, s_fp32, ds_fp32)

                            # ===== Epilogue: drain final chunk's O_out and write final FP32 state Ht =====
                            if num_c > 0:
                                last_pos = bos + (num_c - 1) * BT
                                last_slot = (num_c - 1) % 2
                                last_clen = bos + slen - last_pos
                                last_v_len = T.if_then_else(last_clen > v_off, T.min(HALF_BT, last_clen - v_off), 0)

                                T.copy(g_exp, col32[:, 0])
                                T.tile.broadcast(scale_2d, col32)
                                T.wait_cross_flag(SEM_OI_C2V)
                                T.set_flag("mte3", "v", 0)
                                T.wait_flag("mte3", "v", 0)
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(ws_oi[cid, last_slot, v_off : v_off + HALF_BT, :], oi_fp32)
                                T.copy(ws_ointra[cid, last_slot, v_off : v_off + HALF_BT, :], u_fp32)
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.tile.mul(oi_fp32, oi_fp32, scale_2d)
                                T.tile.add(oi_fp32, oi_fp32, u_fp32)
                                T.copy(oi_fp32, tmp_bf16)

                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                                if last_v_len > 0:
                                    T.copy(tmp_bf16[:last_v_len, :], O_out[last_pos + v_off : last_pos + v_off + last_v_len, hv, :])
                            else:
                                T.set_flag("v", "mte3", 0)
                                T.wait_flag("v", "mte3", 0)
                            T.copy(s_fp32, Ht[seq_idx, hv, vid * V_HALF : (vid + 1) * V_HALF, :])
                            T.set_flag("mte3", "v", 0)
                            T.wait_flag("mte3", "v", 0)
                            T.set_flag("mte3", "mte2", 0)
                            T.wait_flag("mte3", "mte2", 0)

        return main

    return kernel_fn()


_TRIL64_CACHE: dict[str, torch.Tensor] = {}
_ZERO64X128_CACHE: dict[str, torch.Tensor] = {}


def _get_tril64(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _TRIL64_CACHE:
        _TRIL64_CACHE[key] = torch.tril(torch.ones((BT, BT), dtype=torch.float32, device=device), diagonal=0)
    return _TRIL64_CACHE[key]


def _get_zero64x128(device: torch.device) -> torch.Tensor:
    key = str(device)
    if key not in _ZERO64X128_CACHE:
        _ZERO64X128_CACHE[key] = torch.zeros((BT, 128), dtype=torch.bfloat16, device=device)
    return _ZERO64X128_CACHE[key]


MAX_ND2NZ_SRC_STRIDE = 65535


def _resolve_qkv_strided_input(
    x: torch.Tensor,
    B: int,
    T_len: int,
    H: int,
    D: int,
    name: str,
    require_zero_copy: bool = False,
) -> Tuple[torch.Tensor, int, bool]:
    """Resolve a 4D [B, T, H, D] tensor for zero-copy strided or contiguous kernel input.

    Supports both standard contiguous BSND (`stride_h == H`) and strided views over a
    packed `mixed_qkv` buffer (`stride_h == 2*Hk + Hv` or any D-aligned row stride
    within Ascend Nd2Nz hardware limits), with arbitrary 32B-aligned `storage_offset`.
    """
    if (
        x.dtype == torch.bfloat16
        and x.ndim == 4
        and x.stride(3) == 1
        and (H == 1 or x.stride(2) == D)
        and (T_len <= 1 or (x.stride(1) >= H * D and x.stride(1) % D == 0))
        and (B <= 1 or T_len == 0 or x.stride(0) == T_len * x.stride(1))
        and (x.data_ptr() % 32 == 0)
    ):
        stride_h = H if T_len <= 1 else (x.stride(1) // D)
        if stride_h * D <= MAX_ND2NZ_SRC_STRIDE:
            return x, int(stride_h), True
    if require_zero_copy:
        raise ValueError(
            f"FlashQLA zero-copy strided input required for {name}, but got "
            f"shape={tuple(x.shape)}, stride={tuple(x.stride())}, dtype={x.dtype}, "
            f"offset={x.storage_offset()}, ptr_mod32={x.data_ptr() % 32}"
        )
    x_c = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    return x_c, int(H), False


@functools.lru_cache(maxsize=64)
def _get_compiled_pipeline(
    Hk: int,
    Hv: int,
    K: int,
    V: int,
    Hv_buf: int,
    beta_is_bf16: bool,
    use_qk_l2norm: bool,
    scale: float,
    use_initial_state: bool,
    target: str,
    copy_qk_on_nol2: bool = False,
):
    """Cache the 5 compiled TileLang kernel C callables for a static (Hk, Hv, ...) signature."""
    prep_ker = _build_prepare_vec_kernel(
        Hk, Hv, K, Hv_buf=Hv_buf, beta_is_bf16=beta_is_bf16,
        use_qk_l2norm=use_qk_l2norm, copy_qk_on_nol2=copy_qk_on_nol2, target=target,
    )
    kkt_ker = _build_kkt_gemm_kernel(Hk, K, target=target)
    solve_ker = _build_solve_tril_batched_kernel(Hk, Hv, target=target)
    wy_ker = build_wy_prep_kernel(Hk=Hk, Hv=Hv, K=K, V=V, target=target)
    fwd_ker = build_fused_gdr_fwd_wy_kernel(
        Hk=Hk, Hv=Hv, K=K, V=V, scale=scale,
        use_initial_state=use_initial_state, target=target,
    )
    # Fail-fast compile-time C ABI verification before caching direct ctypes callables
    assert len(prep_ker.params) == 9, f"prep_vec ABI mismatch: {len(prep_ker.params)} params"
    assert len(kkt_ker.params) == 4, f"kkt_gemm ABI mismatch: {len(kkt_ker.params)} params"
    assert len(solve_ker.params) == 10, f"solve64 ABI mismatch: {len(solve_ker.params)} params"
    assert len(wy_ker.params) == 12, f"wy_prep ABI mismatch: {len(wy_ker.params)} params"
    assert len(fwd_ker.params) == 20, f"fused_fwd ABI mismatch: {len(fwd_ker.params)} params"

    return (
        prep_ker,
        kkt_ker,
        solve_ker,
        wy_ker,
        fwd_ker,
        prep_ker.adapter.lib.call,
        kkt_ker.adapter.lib.call,
        solve_ker.adapter.lib.call,
        wy_ker.adapter.lib.call,
        fwd_ker.adapter.lib.call,
    )


def run_flashqla_v02_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    state_v_first: bool = True,
    target: str = "ascendc",
    cu_seqlens_host: Optional[list[int]] = None,
    chunk_meta: Optional[torch.Tensor] = None,
    seq_meta: Optional[torch.Tensor] = None,
    prepared_meta: Optional[PreparedMetadata] = None,
    workspace: Optional[FlashQLAWorkspace] = None,
    require_zero_copy: bool = False,
    packed_qkv: Optional[torch.Tensor] = None,
    packed_spec: Optional[Tuple[int, int, int, int, int, int, int, int, int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """End-to-end FlashQLA-NPU Prefill (native BSND, zero Transpose, async-pipelined W/H/O).

    Supports three invocation tiers:
      1. Full API: pass BSND tensors + optional device `cu_seqlens` (no pre-built metadata).
         Uses NPU-side metadata generation (zero D2H/H2D) for single-seq and dense batches,
         and single-H2D vectorized packing for multi-seq varlen.
      2. Prepared API: pass reusable `prepared_meta: PreparedMetadata` (or `chunk_meta`/`seq_meta`)
         and optional `workspace: FlashQLAWorkspace` shared across layers of the same batch.
      3. Direct workspace-pooled 4-kernel ctypes launch (stream/device-private, concurrency-safe).
    """
    if packed_qkv is not None and packed_spec is not None:
        # Direct zero-view packed pointer path: avoids 3x torch.as_strided / split+unflatten ATen overhead!
        B, T_len, Hk, Hv, K, V, q_off, k_off, v_off, r_stride = packed_spec
        T_total = B * T_len
        dev = packed_qkv.device
        if scale is None:
            scale = K ** -0.5
        if (
            packed_qkv.dtype == torch.bfloat16
            and (T_len <= 1 or (r_stride >= max(q_off + Hk * K, k_off + Hk * K, v_off + Hv * V) and r_stride % K == 0))
            and (q_off % 16 == 0 and k_off % 16 == 0 and v_off % 16 == 0)
            and (packed_qkv.data_ptr() % 32 == 0)
            and ((Hk if T_len <= 1 else (r_stride // K)) * K <= MAX_ND2NZ_SRC_STRIDE)
        ):
            stride_h = Hk if T_len <= 1 else (r_stride // K)
            base_ptr = packed_qkv.data_ptr()
            p_q_val = base_ptr + q_off * 2
            p_k_val = base_ptr + k_off * 2
            p_v_val = base_ptr + v_off * 2
            q_stride_h = k_stride_h = v_stride_h = int(stride_h)
            q_c = k_c = v_c = packed_qkv
        else:
            if require_zero_copy:
                raise ValueError(
                    f"FlashQLA zero-copy packed input invalid: shape={tuple(packed_qkv.shape)}, "
                    f"stride={tuple(packed_qkv.stride())}, dtype={packed_qkv.dtype}, "
                    f"spec={packed_spec}, ptr_mod32={packed_qkv.data_ptr() % 32}"
                )
            # Safe fallback via contiguous extraction
            flat = packed_qkv.reshape(B, T_len, -1)
            q_c = flat[..., q_off : q_off + Hk * K].to(torch.bfloat16).contiguous().view(B, T_len, Hk, K)
            k_c = flat[..., k_off : k_off + Hk * K].to(torch.bfloat16).contiguous().view(B, T_len, Hk, K)
            v_c = flat[..., v_off : v_off + Hv * V].to(torch.bfloat16).contiguous().view(B, T_len, Hv, V)
            p_q_val, p_k_val, p_v_val = q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr()
            q_stride_h, k_stride_h, v_stride_h = Hk, Hk, Hv
        copy_qk_on_nol2 = (not use_qk_l2norm) and (q_stride_h != Hk or k_stride_h != Hk)
    else:
        B, T_len, Hk, K = q.shape
        _, _, Hv, V = v.shape
        T_total = B * T_len
        dev = q.device
        if scale is None:
            scale = K ** -0.5

        # Zero-copy strided or contiguous BSND resolution (supports native packed mixed_qkv views)
        q_c, q_stride_h, _ = _resolve_qkv_strided_input(q, B, T_len, Hk, K, "q", require_zero_copy=require_zero_copy)
        k_c, k_stride_h, _ = _resolve_qkv_strided_input(k, B, T_len, Hk, K, "k", require_zero_copy=require_zero_copy)
        v_c, v_stride_h, _ = _resolve_qkv_strided_input(v, B, T_len, Hv, V, "v", require_zero_copy=require_zero_copy)
        p_q_val, p_k_val, p_v_val = q_c.data_ptr(), k_c.data_ptr(), v_c.data_ptr()
        copy_qk_on_nol2 = (not use_qk_l2norm) and (q_stride_h != Hk or k_stride_h != Hk)

    Hv_buf = ((Hv + 7) // 8) * 8
    beta_is_bf16 = (Hv_buf >= 16) and (Hv_buf % 16 == 0)
    beta_dtype = torch.bfloat16 if beta_is_bf16 else torch.float32

    if Hv_buf == Hv:
        g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.to(torch.float32).contiguous()
        b_c = beta if (beta.dtype == beta_dtype and beta.is_contiguous()) else beta.to(beta_dtype).contiguous()
    else:
        g_f = g.reshape(T_total, Hv)
        b_f = beta.reshape(T_total, Hv)
        if g_f.dtype != torch.float32:
            g_f = g_f.to(torch.float32)
        if b_f.dtype != beta_dtype:
            b_f = b_f.to(beta_dtype)
        g_c = torch.nn.functional.pad(g_f, (0, Hv_buf - Hv)).contiguous()
        b_c = torch.nn.functional.pad(b_f, (0, Hv_buf - Hv)).contiguous()

    # Resolve metadata strategy: PreparedMetadata > explicit (chunk_meta, seq_meta) > NPU-side > fast H2D
    meta_mode = "provided"
    cu_dev_i64: Optional[torch.Tensor] = None
    if prepared_meta is not None:
        prepared_meta.validate(
            B=B,
            T_len=T_len,
            device=dev,
            num_initial_states=None if initial_state is None else int(initial_state.shape[0]),
            cu_seqlens_host=cu_seqlens_host,
        )
        chunk_meta = prepared_meta.chunk_meta
        seq_meta = prepared_meta.seq_meta
        num_chunks = prepared_meta.num_chunks
        num_seqs = prepared_meta.num_seqs
    elif chunk_meta is not None and seq_meta is not None:
        if not chunk_meta.is_contiguous():
            chunk_meta = chunk_meta.contiguous()
        if not seq_meta.is_contiguous():
            seq_meta = seq_meta.contiguous()
        num_chunks = int(chunk_meta.shape[0])
        num_seqs = int(seq_meta.shape[0])
    elif B > 1:
        assert cu_seqlens is None
        num_seqs = B
        num_chunks = B * ((T_len + BT - 1) // BT)
        meta_mode = "npu_dense"
    elif cu_seqlens is None and cu_seqlens_host is None:
        num_seqs = 1
        num_chunks = (T_len + BT - 1) // BT
        meta_mode = "npu_dense"
    elif cu_seqlens_host is None and cu_seqlens is not None and cu_seqlens.numel() == 2 and T_len > 0:
        num_seqs = 1
        num_chunks = (T_len + BT - 1) // BT
        cu_dev_i64 = (
            cu_seqlens
            if (cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous())
            else cu_seqlens.to(torch.int64).contiguous()
        )
        meta_mode = "npu_1seq"
    elif (
        cu_seqlens_host is None
        and cu_seqlens is not None
        and 2 < cu_seqlens.numel() <= 257
        and T_len > 0
    ):
        num_seqs = int(cu_seqlens.numel()) - 1
        num_chunks = (T_len // BT) + num_seqs
        cu_dev_i64 = (
            cu_seqlens
            if (cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous())
            else cu_seqlens.to(torch.int64).contiguous()
        )
        meta_mode = "npu_varlen"
    else:
        chunk_meta, seq_meta, _, num_chunks = build_chunk_metadata_fast(
            T_total, cu_seqlens, BT, dev, cu_seqlens_host=cu_seqlens_host
        )
        num_seqs = int(seq_meta.shape[0])

    # Handle degenerate zero-token / zero-chunk inputs safely
    if T_total == 0 or num_chunks == 0:
        o_out = torch.empty((B, T_len, Hv, V), dtype=torch.bfloat16, device=dev)
        if initial_state is not None:
            final_state = initial_state.to(torch.float32).clone()
        else:
            shape = (num_seqs, Hv, V, K) if state_v_first else (num_seqs, Hv, K, V)
            final_state = torch.zeros(shape, dtype=torch.float32, device=dev)
        return o_out, final_state

    if initial_state is not None:
        if state_v_first:
            h0_vf = (
                initial_state
                if (initial_state.dtype == torch.float32 and initial_state.is_contiguous())
                else initial_state.to(torch.float32).contiguous()
            )
        else:
            h0_vf = initial_state.transpose(-1, -2).to(torch.float32).contiguous()
        use_h0 = True
    else:
        h0_vf = None
        use_h0 = False

    # Allocate fresh output tensors (never aliased to workspace)
    o_out = torch.empty((B, T_len, Hv, V), dtype=torch.bfloat16, device=dev)
    ht_vf = torch.empty((num_seqs, Hv, V, K), dtype=torch.float32, device=dev)

    # Fetch compiled C callables and device constants
    (
        _prep_k,
        _kkt_k,
        _solve_k,
        _wy_k,
        _fwd_k,
        prep_call,
        kkt_call,
        solve_call,
        wy_call,
        fwd_call,
    ) = _get_compiled_pipeline(
        Hk, Hv, K, V, Hv_buf, beta_is_bf16, use_qk_l2norm, float(scale), use_h0, target,
        copy_qk_on_nol2=copy_qk_on_nol2,
    )
    _consts = get_device_const_ptrs(dev)
    p_i16, p_tril16, p_tril64, p_z64 = _consts[4], _consts[5], _consts[6], _consts[7]

    if workspace is not None:
        if workspace.device != dev:
            raise ValueError(f"FlashQLAWorkspace device mismatch: {workspace.device} vs {dev}")
        ws = workspace
        ws_lock = None
    else:
        dev_idx = 0 if dev.index is None else int(dev.index)
        if _get_raw_stream_nowait is not None:
            stream_ptr_key = int(_get_raw_stream_nowait(dev_idx))
        else:
            stream_ptr_key = int(torch.npu.current_stream(dev).npu_stream)
        ws, ws_lock = get_stream_workspace(dev, stream_ptr_key)

    p_q = ctypes.c_void_p(p_q_val)
    p_k = ctypes.c_void_p(p_k_val)
    p_v = ctypes.c_void_p(p_v_val)
    p_g = ctypes.c_void_p(g_c.data_ptr())
    p_b = ctypes.c_void_p(b_c.data_ptr())
    p_o = ctypes.c_void_p(o_out.data_ptr())
    p_ht = ctypes.c_void_p(ht_vf.data_ptr())

    c_T = ctypes.c_int64(T_total)
    c_qsh = ctypes.c_int64(q_stride_h)
    c_ksh = ctypes.c_int64(k_stride_h)
    c_vsh = ctypes.c_int64(v_stride_h)
    c_nc = ctypes.c_int64(num_chunks)
    c_ns = ctypes.c_int64(num_seqs)

    need_meta_scratch = meta_mode != "provided"

    def _submit():
        dyn = ws.ensure_dynamic(
            T_total=T_total,
            Hk=Hk,
            Hv=Hv,
            D=K,
            num_chunks=num_chunks,
            num_seqs=num_seqs,
            need_h0_empty=not use_h0,
            need_meta_scratch=need_meta_scratch,
        )
        dummy_ptr = ws.get_dummy_ptr() if meta_mode == "npu_dense" else None
        # Flush torch_npu async host task queue AFTER all preceding PyTorch ops & workspace
        # allocations so every producer op (conv1d, gating, gather, metadata H2D) is
        # guaranteed to be enqueued on aclrtStream before the first ctypes kernel launch.
        cur_stream = torch.npu.current_stream(dev)
        c_stream_now = ctypes.c_void_p(cur_stream.npu_stream)
        # Protect cross-stream NPUCachingAllocator reuse for inputs/temporaries on non-default streams
        if cur_stream != torch.npu.default_stream(dev):
            for _t in (q_c, k_c, v_c, g_c, b_c, h0_vf, chunk_meta, seq_meta, cu_dev_i64, o_out, ht_vf):
                if _t is not None:
                    _t.record_stream(cur_stream)

        if meta_mode == "npu_1seq":
            p_cm = dyn["chunk_meta"]
            p_sm = dyn["seq_meta"]
            meta_k = _build_meta_1seq_kernel(target=target)
            meta_k.adapter.lib.call(
                ctypes.c_void_p(cu_dev_i64.data_ptr()),
                p_cm,
                p_sm,
                c_nc,
                c_stream_now,
            )
        elif meta_mode == "npu_varlen":
            p_cm = dyn["chunk_meta"]
            p_sm = dyn["seq_meta"]
            meta_k = _build_meta_varlen_kernel(target=target)
            meta_k.adapter.lib.call(
                ctypes.c_void_p(cu_dev_i64.data_ptr()),
                p_cm,
                p_sm,
                ctypes.c_int64(num_seqs + 1),
                c_nc,
                c_ns,
                c_stream_now,
            )
        elif meta_mode == "npu_dense":
            p_cm = dyn["chunk_meta"]
            p_sm = dyn["seq_meta"]
            meta_k = _build_meta_dense_kernel(target=target)
            meta_k.adapter.lib.call(
                p_cm,
                p_sm,
                dummy_ptr,
                c_nc,
                c_ns,
                ctypes.c_int64(T_len),
                c_stream_now,
            )
        else:
            p_cm = ctypes.c_void_p(chunk_meta.data_ptr())
            p_sm = ctypes.c_void_p(seq_meta.data_ptr())

        p_qhat_out = dyn["q_hat"]
        p_khat_out = dyn["k_hat"]
        p_gcum = dyn["g_cum"]
        p_bpad = dyn["beta_pad"]
        p_kkt = dyn["kkt"]
        p_ar = dyn["ar"]
        p_uwy = dyn["u_wy"]
        p_wwy = dyn["w_wy"]
        p_h0 = ctypes.c_void_p(h0_vf.data_ptr()) if use_h0 else dyn["h0_empty"]

        # 1. Pure-Vector Fused G_cum + Beta_pad + Strided/Contiguous L2Norm(Q, K)
        prep_call(
            p_q, p_k, p_g, p_b, p_cm,
            p_qhat_out, p_khat_out, p_gcum, p_bpad,
            c_T, c_qsh, c_ksh, c_nc, c_stream_now,
        )
        p_qhat_use = p_qhat_out if (use_qk_l2norm or copy_qk_on_nol2) else p_q
        p_khat_use = p_khat_out if (use_qk_l2norm or copy_qk_on_nol2) else p_k

        # 2. Pure-Cube K @ K^T (2x GVA reuse)
        kkt_call(
            p_khat_use, p_cm, p_z64, p_kkt,
            c_T, c_nc, c_stream_now,
        )

        # 3. Batch-8 Ping-Pong 64x64 Triangular Inverse
        solve_call(
            p_kkt, p_bpad, p_i16, p_tril16,
            *ws.solve_ws_ptrs,
            p_ar,
            c_nc, c_stream_now,
        )

        # 4. Parallel 24-AIC GVA-Reusing WY Builder (U_wy = Ag@V_strided, W_wy = Ag@(exp(g)*K))
        wy_call(
            p_khat_use, p_v, p_ar, p_gcum, p_bpad,
            p_cm, p_tril64, p_z64,
            *ws.wy_ws_ptrs,
            p_uwy, p_wwy,
            c_T, c_vsh, c_nc, c_stream_now,
        )

        # 5. WY-Fused 5-GEMM Async-Pipelined State & Output Recurrence (off-critical-path O_out)
        fwd_call(
            p_qhat_use, p_khat_use, p_uwy, p_wwy, p_gcum,
            p_h0, p_sm, p_tril64, p_z64,
            *ws.fwd_wy_ws_ptrs,
            p_o, p_ht,
            c_T, c_nc, c_ns, c_stream_now,
        )

    dev_idx = 0 if dev.index is None else int(dev.index)
    need_dev_ctx = (torch.npu.current_device() != dev_idx)
    if ws_lock is not None:
        with ws_lock:
            if need_dev_ctx:
                with torch.npu.device(dev):
                    _submit()
            else:
                _submit()
    else:
        if need_dev_ctx:
            with torch.npu.device(dev):
                _submit()
        else:
            _submit()

    final_state = ht_vf if state_v_first else ht_vf.transpose(-1, -2).contiguous()
    return o_out, final_state
