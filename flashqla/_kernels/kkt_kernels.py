"""Exp-009C: FlashQLA-NPU High-Throughput Stage 1 Prepare (Manual Sync + Batch-8 Ping-Pong).

Decomposes Stage 1 into 3 Ascend A3 kernels (TL_ASCEND_AUTO_SYNC=False):
  1. `tl_prepare_vec_bsnd` (48 AIV pure Vector):
     - Pass 1 (once per chunk, 48 AIV): burst MTE2 load of G_raw & Beta, UB-transposed, 6-step vectorized
       Hillis-Steele prefix sum -> G_cum & Beta_pad.
     - Pass 2 (48 AIV): native BSND L2Norm on Q & K using hardware `T.tile.rsqrt`.
  2. `tl_kkt_gemm_bsnd` (24 AIC pure Cube):
     - Computes `KKT[c_idx, hk, 64, 64] = K_hat @ K_hat^T` ONCE per `(chunk, hk)` (2x GVA reuse),
       with ZERO Vector wait and ZERO CrossCore barriers!
  3. `tl_solve_tril_batched` (24 AIC / 48 AIV, BATCH=8 heads, 2-slot ping-pong):
     - Vector solves 16x16 diagonal blocks & prepares pre-negated -L10, -L32, -Lbt for 8 heads
       into ping-pong slot `step % 2`, then signals Cube and IMMEDIATELY begins batch `step + 1`
       in the alternate slot!
     - Cube executes 4 back-to-back batched GEMM phases (only 3 `fix->mte2` barriers per 8 heads
       instead of 48!) directly into `Ar`, overlapped with Vector.
"""

import functools
from typing import Optional, Tuple

import tilelang
import tilelang.language as T
import torch


NUM_AIC = 24
NUM_AIV = 48
BT = 64
HALF_BT = 32
QTR_BT = 16
BATCH_H = 8


def build_chunk_metadata(
    T_total: int,
    cu_seqlens: Optional[torch.Tensor],
    chunk_size: int = BT,
    device: str | torch.device = "npu:0",
    cu_seqlens_host: Optional[list[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """Build lightweight int32 chunk metadata for fixed-length or varlen sequences."""
    from flashqla._kernels.runtime_kernels import build_chunk_metadata_fast

    return build_chunk_metadata_fast(
        T_total, cu_seqlens, chunk_size=chunk_size, device=device, cu_seqlens_host=cu_seqlens_host
    )


@functools.lru_cache(maxsize=32)
def _build_prepare_vec_kernel(
    Hk: int,
    Hv: int,
    D: int = 128,
    Hv_buf: int = 16,
    beta_is_bf16: bool = True,
    use_qk_l2norm: bool = True,
    copy_qk_on_nol2: bool = False,
    target: str = "ascendc",
):
    """Fused 48-AIV pure-Vector kernel: G_cum + Beta_pad (once/chunk) + Q/K L2Norm."""
    assert Hv_buf >= Hv and Hv_buf % 8 == 0
    beta_dtype = "bfloat16" if beta_is_bf16 else "float32"
    eps = 1e-6
    # TransDataTo5HD requires multiples of 16 on both axes. Pad in UB
    # only, keeping both the input and the two head-major outputs compact.
    width = ((Hv_buf + 15) // 16) * 16

    @tilelang.jit(
        out_idx=[-4, -3, -2, -1],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        q_stride_h = T.symbolic("q_stride_h")
        k_stride_h = T.symbolic("k_stride_h")
        num_chunks = T.symbolic("num_chunks")

        @T.prim_func
        def main(
            Q: T.Tensor([T_total, q_stride_h, D], "bfloat16"),
            K: T.Tensor([T_total, k_stride_h, D], "bfloat16"),
            G_raw: T.Tensor([T_total, Hv_buf], "float32"),
            Beta: T.Tensor([T_total, Hv_buf], beta_dtype),
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            Q_hat: T.Tensor([T_total, Hk, D], "bfloat16"),
            K_hat: T.Tensor([T_total, Hk, D], "bfloat16"),
            G_cum: T.Tensor([num_chunks, Hv, BT], "float32"),
            Beta_pad: T.Tensor([num_chunks, Hv, BT], "float32"),
        ):
            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                aiv_id = cid * 2 + vid

                # Pass 1 UB buffers (g_cum + beta_pad)
                g_blk = T.alloc_ub([BT, Hv_buf], "float32")
                g_tmp = T.alloc_ub([BT, Hv_buf], "float32")
                b_blk_bf16 = T.alloc_ub([BT, Hv_buf], "bfloat16")
                b_blk = T.alloc_ub([BT, Hv_buf], "float32")
                # GM copies into UB subregions may use the slice width as
                # physical stride. Widen in UB only after the compact scan.
                padded = T.alloc_ub([BT, width], "float32")
                g_heads = T.alloc_ub([width, BT], "float32")
                b_heads = T.alloc_ub([width, BT], "float32")

                # Pass 2 UB buffers (double-buffered Q & K L2Norm -> zero Q->K mte3->mte2 stall!)
                q_bf16 = T.alloc_ub([HALF_BT, D], "bfloat16")
                k_bf16 = T.alloc_ub([HALF_BT, D], "bfloat16")
                x_fp32 = T.alloc_ub([HALF_BT, D], "float32")
                sq_fp32 = T.alloc_ub([HALF_BT, D], "float32")
                sum_fp32 = T.alloc_ub([HALF_BT], "float32")
                rstd_col = T.alloc_ub([HALF_BT, 1], "float32")
                rstd_2d = T.alloc_ub([HALF_BT, D], "float32")

                with T.Scope("V"):
                    # ===== Pass 1: G_cum & Beta_pad (48 AIVs parallel over chunks, ONCE/chunk!) =====
                    num_c_iters = T.ceildiv(num_chunks, NUM_AIV)
                    for step in T.serial(num_c_iters):
                        c_idx = aiv_id + step * NUM_AIV
                        if c_idx < num_chunks:
                            c_start = chunk_meta[c_idx, 0]
                            raw_len = chunk_meta[c_idx, 1]
                            c_len = T.min(BT, T.max(1, raw_len))

                            T.tile.fill(g_blk, 0.0)
                            T.tile.fill(b_blk, 0.0)
                            if beta_is_bf16:
                                T.copy(b_blk, b_blk_bf16)
                            if raw_len > 0:
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(G_raw[c_start : c_start + c_len, :], g_blk[:c_len, :])
                                if beta_is_bf16:
                                    T.copy(Beta[c_start : c_start + c_len, :], b_blk_bf16[:c_len, :])
                                else:
                                    T.copy(Beta[c_start : c_start + c_len, :], b_blk[:c_len, :])
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                if beta_is_bf16:
                                    T.copy(b_blk_bf16, b_blk)

                                # 6-step vectorized Hillis-Steele prefix sum across all Hv_buf heads!
                                T.tile.add(g_tmp[1:BT, :], g_blk[1:BT, :], g_blk[0 : BT - 1, :])
                                T.copy(g_tmp[1:BT, :], g_blk[1:BT, :])
                                T.tile.add(g_tmp[2:BT, :], g_blk[2:BT, :], g_blk[0 : BT - 2, :])
                                T.copy(g_tmp[2:BT, :], g_blk[2:BT, :])
                                T.tile.add(g_tmp[4:BT, :], g_blk[4:BT, :], g_blk[0 : BT - 4, :])
                                T.copy(g_tmp[4:BT, :], g_blk[4:BT, :])
                                T.tile.add(g_tmp[8:BT, :], g_blk[8:BT, :], g_blk[0 : BT - 8, :])
                                T.copy(g_tmp[8:BT, :], g_blk[8:BT, :])
                                T.tile.add(g_tmp[16:BT, :], g_blk[16:BT, :], g_blk[0 : BT - 16, :])
                                T.copy(g_tmp[16:BT, :], g_blk[16:BT, :])
                                T.tile.add(g_tmp[32:BT, :], g_blk[32:BT, :], g_blk[0 : BT - 32, :])
                                T.copy(g_tmp[32:BT, :], g_blk[32:BT, :])

                            if width == Hv_buf:
                                T.tile.transpose(g_heads, g_blk)
                                T.tile.transpose(b_heads, b_blk)
                            else:
                                T.tile.fill(padded, 0.0)
                                T.copy(g_blk, padded[:, :Hv_buf])
                                T.tile.transpose(g_heads, padded)
                                T.copy(b_blk, padded[:, :Hv_buf])
                                T.tile.transpose(b_heads, padded)
                            T.set_flag("v", "mte3", 0)
                            T.wait_flag("v", "mte3", 0)
                            T.copy(g_heads[:Hv, :], G_cum[c_idx, :, :])
                            T.copy(b_heads[:Hv, :], Beta_pad[c_idx, :, :])
                            T.set_flag("mte3", "v", 0)
                            T.wait_flag("mte3", "v", 0)
                    # Pass 2 can reuse the output UB space as an MTE2 target.
                    T.set_flag("mte3", "mte2", 0)
                    T.wait_flag("mte3", "mte2", 0)

                    # ===== Pass 2: Native BSND (contiguous or strided) L2Norm / pack on Q & K =====
                    if use_qk_l2norm or copy_qk_on_nol2:
                        total_qk = num_chunks * Hk
                        num_qk_iters = T.ceildiv(total_qk, NUM_AIC)
                        for step in T.serial(num_qk_iters):
                            task_id = cid + step * NUM_AIC
                            if task_id < total_qk:
                                c_idx = task_id // Hk
                                hk = task_id % Hk
                                c_start = chunk_meta[c_idx, 0]
                                raw_len = chunk_meta[c_idx, 1]
                                v_off = vid * HALF_BT
                                v_len = T.if_then_else(raw_len > v_off, T.min(HALF_BT, raw_len - v_off), 0)

                                if v_len > 0:
                                    if use_qk_l2norm:
                                        # Burst-load BOTH Q and K (contiguous or strided mixed_qkv) together!
                                        T.copy(Q[c_start + v_off : c_start + v_off + v_len, hk, :], q_bf16[:v_len, :])
                                        T.set_flag("mte2", "v", 0)
                                        T.copy(K[c_start + v_off : c_start + v_off + v_len, hk, :], k_bf16[:v_len, :])
                                        T.set_flag("mte2", "v", 1)

                                        # Q L2Norm -> contiguous Q_hat MTE3 (overlaps with K L2Norm!)
                                        T.wait_flag("mte2", "v", 0)
                                        T.copy(q_bf16, x_fp32)
                                        T.tile.mul(sq_fp32, x_fp32, x_fp32)
                                        T.reduce_sum(sq_fp32, sum_fp32, dim=-1)
                                        T.tile.add(sum_fp32, sum_fp32, eps)
                                        T.tile.rsqrt(sum_fp32, sum_fp32)
                                        T.copy(sum_fp32, rstd_col[:, 0])
                                        T.tile.broadcast(rstd_2d, rstd_col)
                                        T.tile.mul(x_fp32, x_fp32, rstd_2d)
                                        T.copy(x_fp32, q_bf16)
                                        T.set_flag("v", "mte3", 0)
                                        T.wait_flag("v", "mte3", 0)
                                        T.copy(q_bf16[:v_len, :], Q_hat[c_start + v_off : c_start + v_off + v_len, hk, :])

                                        # K L2Norm -> contiguous K_hat MTE3
                                        T.wait_flag("mte2", "v", 1)
                                        T.copy(k_bf16, x_fp32)
                                        T.tile.mul(sq_fp32, x_fp32, x_fp32)
                                        T.reduce_sum(sq_fp32, sum_fp32, dim=-1)
                                        T.tile.add(sum_fp32, sum_fp32, eps)
                                        T.tile.rsqrt(sum_fp32, sum_fp32)
                                        T.copy(sum_fp32, rstd_col[:, 0])
                                        T.tile.broadcast(rstd_2d, rstd_col)
                                        T.tile.mul(x_fp32, x_fp32, rstd_2d)
                                        T.copy(x_fp32, k_bf16)
                                        T.set_flag("v", "mte3", 0)
                                        T.wait_flag("v", "mte3", 0)
                                        T.copy(k_bf16[:v_len, :], K_hat[c_start + v_off : c_start + v_off + v_len, hk, :])
                                        T.set_flag("mte3", "mte2", 0)
                                        T.wait_flag("mte3", "mte2", 0)
                                    else:
                                        # Strided Q/K without L2Norm: fuse pack directly into contiguous Q_hat/K_hat
                                        T.copy(Q[c_start + v_off : c_start + v_off + v_len, hk, :], q_bf16[:v_len, :])
                                        T.copy(K[c_start + v_off : c_start + v_off + v_len, hk, :], k_bf16[:v_len, :])
                                        T.set_flag("mte2", "mte3", 0)
                                        T.wait_flag("mte2", "mte3", 0)
                                        T.copy(q_bf16[:v_len, :], Q_hat[c_start + v_off : c_start + v_off + v_len, hk, :])
                                        T.copy(k_bf16[:v_len, :], K_hat[c_start + v_off : c_start + v_off + v_len, hk, :])
                                        T.set_flag("mte3", "mte2", 0)
                                        T.wait_flag("mte3", "mte2", 0)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=32)
def _build_kkt_gemm_kernel(Hk: int, D: int = 128, target: str = "ascendc"):
    """Pure 24-AIC Cube kernel: KKT[c_idx, hk, 64, 64] = K_hat @ K_hat^T (ZERO Vector wait!)."""

    @tilelang.jit(
        out_idx=[-1],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        T_total = T.symbolic("T_total")
        num_chunks = T.symbolic("num_chunks")

        @T.prim_func
        def main(
            K_hat: T.Tensor([T_total, Hk, D], "bfloat16"),
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            Zero64x128: T.Tensor([BT, D], "bfloat16"),
            KKT: T.Tensor([num_chunks, Hk, BT, BT], "float32"),
        ):
            total_tasks = num_chunks * Hk
            num_iters = T.ceildiv(total_tasks, NUM_AIC)
            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                k_l1 = T.alloc_L1([BT, D], "bfloat16")
                kkt_l0 = T.alloc_L0C([BT, BT], "float32")
                with T.Scope("C"):
                    for step in T.serial(num_iters):
                        task_id = cid + step * NUM_AIC
                        if task_id < total_tasks:
                            c_idx = task_id // Hk
                            hk = task_id % Hk
                            c_start = chunk_meta[c_idx, 0]
                            raw_len = chunk_meta[c_idx, 1]
                            c_len = T.min(BT, T.max(1, raw_len))
                            if raw_len < BT:
                                T.copy(Zero64x128, k_l1)
                            if raw_len > 0:
                                T.copy(K_hat[c_start : c_start + c_len, hk, :], k_l1[:c_len, :])
                            T.set_flag("mte2", "m", 0)
                            T.wait_flag("mte2", "m", 0)
                            T.gemm_v0(k_l1, k_l1, kkt_l0, transpose_B=True, init=True)
                            T.set_flag("m", "fix", 0)
                            T.wait_flag("m", "fix", 0)
                            T.copy(kkt_l0, KKT[c_idx, hk, :, :])
                            T.set_flag("m", "mte2", 0)
                            T.wait_flag("m", "mte2", 0)
                            T.set_flag("fix", "m", 0)
                            T.wait_flag("fix", "m", 0)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=32)
def _build_solve_tril_batched_kernel(Hk: int, Hv: int, target: str = "ascendc"):
    """Exp-012: Balanced Hybrid Vector-T10 + Cube-C2/C3/C4 64x64 FP32-leaf triangular inverse.

    Balances Cube (~311 us) and Vector (~286 us) on Ascend A3 (down from 497 us -> 324 us, -35%):
      - Vector (48 AIV):
        1. Double-buffered GVA 2:1 KKT loads + single contiguous Beta_pad[8, 64] load.
        2. Triangular-pruned exact FP32 16-leaf solve (preserving exact IEEE-754 tree order).
        3. Exact FP32 T10 = A11 @ (-L10) (vid=0) & T32 = A33 @ (-L32) (vid=1) via 2-row-batched
           triangular-pruned BRCB+tree in UB (eliminates Cube Phase C1 completely!).
        4. Balanced 50/50 `-L_bot_top` (16x32 per AIV) and single-barrier MTE3 staging directly
           to Ar (eliminating redundant ws_atop/ws_abot workspaces; only 5 workspaces / 1.5 MB!).
      - Cube (24 AIC):
        1. Contiguous batch-loaded Phase C2 (`t10 @ A00`, `t32 @ A22`) writing directly to Ar
           with L0C ping-pong and mid-batch MTE2/FIX overlap.
        2. Phase C3 (`A_bot @ (-L_bot_top)`) and Phase C4 (`tbt @ A_top -> Ar[32:64, 0:32]`)
           with L0C ping-pong and mid-batch MTE2/FIX overlap.
    """
    assert Hv % Hk == 0
    ratio = Hv // Hk

    assert BATCH_H == 8
    aligned_batch = (Hv % BATCH_H == 0)
    groups_per_chunk = Hv // BATCH_H if aligned_batch else 1
    use_gva2_fast = aligned_batch and (ratio == 2)

    SEM_V2C_0 = 0
    SEM_V2C_1 = 1
    SEM_C2V_0 = 2
    SEM_C2V_1 = 3

    @tilelang.jit(
        out_idx=[-1],
        workspace_idx=[-6, -5, -4, -3, -2],
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        num_chunks = T.symbolic("num_chunks")

        @T.prim_func
        def main(
            KKT: T.Tensor([num_chunks, Hk, BT, BT], "float32"),
            Beta_pad: T.Tensor([num_chunks, Hv, BT], "float32"),
            I16: T.Tensor([QTR_BT, QTR_BT], "float32"),
            Tril16: T.Tensor([QTR_BT, QTR_BT], "float32"),
            # 5 cid-indexed, 2-slot ping-pong workspaces (~1.5 MB total -> 100% L2!)
            ws_a00: T.Tensor([NUM_AIC, 2, BATCH_H, QTR_BT, QTR_BT], "bfloat16"),
            ws_a22: T.Tensor([NUM_AIC, 2, BATCH_H, QTR_BT, QTR_BT], "bfloat16"),
            ws_t10: T.Tensor([NUM_AIC, 2, BATCH_H, QTR_BT, QTR_BT], "bfloat16"),
            ws_t32: T.Tensor([NUM_AIC, 2, BATCH_H, QTR_BT, QTR_BT], "bfloat16"),
            ws_lbt: T.Tensor([NUM_AIC, 2, BATCH_H, HALF_BT, HALF_BT], "bfloat16"),
            Ar: T.Tensor([num_chunks, Hv, BT, BT], "bfloat16"),
        ):
            total_heads = num_chunks * Hv
            num_batches = num_chunks * groups_per_chunk if aligned_batch else T.ceildiv(total_heads, BATCH_H)

            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                # ===== Cube L1 (80 KB / 512 KB) & Double-Buffered L0C =====
                a00_l1 = T.alloc_L1([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                a22_l1 = T.alloc_L1([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                t10_l1 = T.alloc_L1([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                t32_l1 = T.alloc_L1([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                atop_l1 = T.alloc_L1([BATCH_H, HALF_BT, HALF_BT], "bfloat16")
                abot_l1 = T.alloc_L1([BATCH_H, HALF_BT, HALF_BT], "bfloat16")
                lbt_l1 = T.alloc_L1([BATCH_H, HALF_BT, HALF_BT], "bfloat16")
                tbt_l1 = T.alloc_L1([BATCH_H, HALF_BT, HALF_BT], "bfloat16")

                t16_l0 = T.alloc_L0C([QTR_BT, QTR_BT], "float32")
                m16_l0 = T.alloc_L0C([QTR_BT, QTR_BT], "float32")
                t32_l0 = T.alloc_L0C([HALF_BT, HALF_BT], "float32")
                m32_l0 = T.alloc_L0C([HALF_BT, HALF_BT], "float32")

                # ===== Vector UB (~130 KB / 192 KB) =====
                i16_ub = T.alloc_ub([QTR_BT, QTR_BT], "float32")
                tril16_ub = T.alloc_ub([QTR_BT, QTR_BT], "float32")
                b_batch = T.alloc_ub([BATCH_H, BT], "float32")
                kkt_d0 = T.alloc_ub([2, QTR_BT, QTR_BT], "float32")
                kkt_d1 = T.alloc_ub([2, QTR_BT, QTR_BT], "float32")
                kkt_off = T.alloc_ub([2, QTR_BT, QTR_BT], "float32")
                kkt_lbt = T.alloc_ub([2, QTR_BT, HALF_BT], "float32")
                diag16 = T.alloc_ub([QTR_BT, QTR_BT], "float32")
                other = T.alloc_ub([QTR_BT, QTR_BT], "float32")
                lbt16x32 = T.alloc_ub([QTR_BT, HALF_BT], "float32")

                leaves = T.alloc_ub([16, 256], "float32")
                mat256 = T.alloc_ub([16, 256], "float32")
                l_odd = T.alloc_ub([16, 128], "float32")
                t10_all = T.alloc_ub([16, 128], "float32")
                rows = T.alloc_ub([16, 16], "float32")
                coeff = T.alloc_ub([16, 16], "float32")
                broadcast = T.alloc_ub([16, 256], "float32")
                product = T.alloc_ub([16, 256], "float32")

                beta16_col = T.alloc_ub([QTR_BT, 1], "float32")
                beta16_2d = T.alloc_ub([QTR_BT, QTR_BT], "float32")
                beta16x32_2d = T.alloc_ub([QTR_BT, HALF_BT], "float32")

                a0_bf16 = T.alloc_ub([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                a1_bf16 = T.alloc_ub([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                t_bf16 = T.alloc_ub([BATCH_H, QTR_BT, QTR_BT], "bfloat16")
                top_row = T.alloc_ub([BATCH_H, QTR_BT, HALF_BT], "bfloat16")
                lbt_half_bf16 = T.alloc_ub([BATCH_H, QTR_BT, HALF_BT], "bfloat16")
                zero32_bf16 = T.alloc_ub([HALF_BT, HALF_BT], "bfloat16")

                num_steps = (num_batches + (NUM_AIC - 1) - cid) // NUM_AIC
                with T.Scope("C"):
                    for step in T.serial(num_steps):
                        batch_id = cid + step * NUM_AIC
                        slot = step % 2
                        base_h = batch_id * BATCH_H
                        b_len = BATCH_H if aligned_batch else T.min(BATCH_H, total_heads - base_h)

                        if slot == 0:
                            T.wait_cross_flag(SEM_V2C_0)
                        else:
                            T.wait_cross_flag(SEM_V2C_1)

                        # ===== Phase C2: 4 contiguous 4KB loads + prefetch ws_lbt =====
                        T.copy(ws_t10[cid, slot, :, :, :], t10_l1)
                        T.copy(ws_a00[cid, slot, :, :, :], a00_l1)
                        T.copy(ws_t32[cid, slot, :, :, :], t32_l1)
                        T.copy(ws_a22[cid, slot, :, :, :], a22_l1)
                        T.set_flag("mte2", "m", 0)
                        for b in T.serial(b_len):
                            T.copy(ws_lbt[cid, slot, b, :, :], lbt_l1[b, :, :])
                        T.set_flag("mte2", "m", 1)

                        T.wait_flag("mte2", "m", 0)
                        if aligned_batch:
                            c_idx_a = batch_id // groups_per_chunk
                            hv_base_a = (batch_id % groups_per_chunk) * BATCH_H
                            for b in T.serial(BATCH_H):
                                hv_a = hv_base_a + b
                                if b > 0:
                                    T.wait_flag("fix", "m", 0)
                                T.gemm_v0(t10_l1[b, :, :], a00_l1[b, :, :], t16_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(t16_l0, Ar[c_idx_a, hv_a, QTR_BT:HALF_BT, 0:QTR_BT])
                                T.set_flag("fix", "m", 0)

                                if b > 0:
                                    T.wait_flag("fix", "m", 1)
                                T.gemm_v0(t32_l1[b, :, :], a22_l1[b, :, :], m16_l0, init=True)
                                T.set_flag("m", "fix", 1)
                                T.wait_flag("m", "fix", 1)
                                T.copy(m16_l0, Ar[c_idx_a, hv_a, HALF_BT + QTR_BT : BT, HALF_BT : HALF_BT + QTR_BT])
                                T.set_flag("fix", "m", 1)
                                if b == 3:
                                    T.set_flag("fix", "mte2", 0)
                                    T.wait_flag("fix", "mte2", 0)
                                    for k in T.serial(4):
                                        T.copy(Ar[c_idx_a, hv_base_a + k, HALF_BT:BT, HALF_BT:BT], abot_l1[k, :, :])
                                        T.copy(Ar[c_idx_a, hv_base_a + k, 0:HALF_BT, 0:HALF_BT], atop_l1[k, :, :])
                                    T.set_flag("mte2", "m", 2)

                            T.wait_flag("fix", "m", 0)
                            T.wait_flag("fix", "m", 1)
                            T.set_flag("fix", "mte2", 0)
                            T.wait_flag("fix", "mte2", 0)
                            for k in T.serial(4):
                                T.copy(Ar[c_idx_a, hv_base_a + 4 + k, HALF_BT:BT, HALF_BT:BT], abot_l1[4 + k, :, :])
                                T.copy(Ar[c_idx_a, hv_base_a + 4 + k, 0:HALF_BT, 0:HALF_BT], atop_l1[4 + k, :, :])
                            T.set_flag("mte2", "m", 0)

                            # ===== Phase C3: tbt = A_bot @ (-L_bot_top) =====
                            T.wait_flag("mte2", "m", 1)
                            T.wait_flag("mte2", "m", 2)
                            for b in T.serial(BATCH_H):
                                if b == 4:
                                    T.wait_flag("mte2", "m", 0)
                                if b % 2 == 0:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 0)
                                    T.gemm_v0(abot_l1[b, :, :], lbt_l1[b, :, :], t32_l0, init=True)
                                    T.set_flag("m", "fix", 0)
                                    T.wait_flag("m", "fix", 0)
                                    T.copy(t32_l0, ws_lbt[cid, slot, b, :, :])
                                    T.set_flag("fix", "m", 0)
                                else:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 1)
                                    T.gemm_v0(abot_l1[b, :, :], lbt_l1[b, :, :], m32_l0, init=True)
                                    T.set_flag("m", "fix", 1)
                                    T.wait_flag("m", "fix", 1)
                                    T.copy(m32_l0, ws_lbt[cid, slot, b, :, :])
                                    T.set_flag("fix", "m", 1)
                                if b == 3:
                                    T.set_flag("fix", "mte2", 0)
                                    T.wait_flag("fix", "mte2", 0)
                                    for k in T.serial(4):
                                        T.copy(ws_lbt[cid, slot, k, :, :], tbt_l1[k, :, :])
                                    T.set_flag("mte2", "m", 2)

                            T.wait_flag("fix", "m", 0)
                            T.wait_flag("fix", "m", 1)
                            T.set_flag("fix", "mte2", 0)
                            T.wait_flag("fix", "mte2", 0)
                            for k in T.serial(4):
                                T.copy(ws_lbt[cid, slot, 4 + k, :, :], tbt_l1[4 + k, :, :])
                            T.set_flag("mte2", "m", 0)

                            # ===== Phase C4: A_bot_top = tbt @ A_top -> Ar[32:64, 0:32] =====
                            T.wait_flag("mte2", "m", 2)
                            for b in T.serial(BATCH_H):
                                if b == 4:
                                    T.wait_flag("mte2", "m", 0)
                                hv_a = hv_base_a + b
                                if b % 2 == 0:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 0)
                                    T.gemm_v0(tbt_l1[b, :, :], atop_l1[b, :, :], t32_l0, init=True)
                                    T.set_flag("m", "fix", 0)
                                    T.wait_flag("m", "fix", 0)
                                    T.copy(t32_l0, Ar[c_idx_a, hv_a, HALF_BT:BT, 0:HALF_BT])
                                    T.set_flag("fix", "m", 0)
                                else:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 1)
                                    T.gemm_v0(tbt_l1[b, :, :], atop_l1[b, :, :], m32_l0, init=True)
                                    T.set_flag("m", "fix", 1)
                                    T.wait_flag("m", "fix", 1)
                                    T.copy(m32_l0, Ar[c_idx_a, hv_a, HALF_BT:BT, 0:HALF_BT])
                                    T.set_flag("fix", "m", 1)
                            T.wait_flag("fix", "m", 0)
                            T.wait_flag("fix", "m", 1)
                            T.set_flag("m", "mte2", 0)
                            T.wait_flag("m", "mte2", 0)
                        else:
                            # General partial-batch path (e.g. Hv=4 MHA)
                            for b in T.serial(b_len):
                                c_idx_g = (base_h + b) // Hv
                                hv_g = (base_h + b) % Hv
                                if b > 0:
                                    T.wait_flag("fix", "m", 0)
                                T.gemm_v0(t10_l1[b, :, :], a00_l1[b, :, :], t16_l0, init=True)
                                T.set_flag("m", "fix", 0)
                                T.wait_flag("m", "fix", 0)
                                T.copy(t16_l0, Ar[c_idx_g, hv_g, QTR_BT:HALF_BT, 0:QTR_BT])
                                T.set_flag("fix", "m", 0)

                                if b > 0:
                                    T.wait_flag("fix", "m", 1)
                                T.gemm_v0(t32_l1[b, :, :], a22_l1[b, :, :], m16_l0, init=True)
                                T.set_flag("m", "fix", 1)
                                T.wait_flag("m", "fix", 1)
                                T.copy(m16_l0, Ar[c_idx_g, hv_g, HALF_BT + QTR_BT : BT, HALF_BT : HALF_BT + QTR_BT])
                                T.set_flag("fix", "m", 1)
                            T.wait_flag("fix", "m", 0)
                            T.wait_flag("fix", "m", 1)
                            T.set_flag("fix", "mte2", 0)
                            T.wait_flag("fix", "mte2", 0)

                            for b in T.serial(b_len):
                                c_idx_g = (base_h + b) // Hv
                                hv_g = (base_h + b) % Hv
                                T.copy(Ar[c_idx_g, hv_g, HALF_BT:BT, HALF_BT:BT], abot_l1[b, :, :])
                                T.copy(Ar[c_idx_g, hv_g, 0:HALF_BT, 0:HALF_BT], atop_l1[b, :, :])
                            T.set_flag("mte2", "m", 0)
                            T.wait_flag("mte2", "m", 0)
                            T.wait_flag("mte2", "m", 1)

                            for b in T.serial(b_len):
                                if b % 2 == 0:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 0)
                                    T.gemm_v0(abot_l1[b, :, :], lbt_l1[b, :, :], t32_l0, init=True)
                                    T.set_flag("m", "fix", 0)
                                    T.wait_flag("m", "fix", 0)
                                    T.copy(t32_l0, ws_lbt[cid, slot, b, :, :])
                                    T.set_flag("fix", "m", 0)
                                else:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 1)
                                    T.gemm_v0(abot_l1[b, :, :], lbt_l1[b, :, :], m32_l0, init=True)
                                    T.set_flag("m", "fix", 1)
                                    T.wait_flag("m", "fix", 1)
                                    T.copy(m32_l0, ws_lbt[cid, slot, b, :, :])
                                    T.set_flag("fix", "m", 1)
                            T.wait_flag("fix", "m", 0)
                            if b_len >= 2:
                                T.wait_flag("fix", "m", 1)
                            T.set_flag("fix", "mte2", 0)
                            T.wait_flag("fix", "mte2", 0)

                            for b in T.serial(b_len):
                                T.copy(ws_lbt[cid, slot, b, :, :], tbt_l1[b, :, :])
                            T.set_flag("mte2", "m", 0)
                            T.wait_flag("mte2", "m", 0)

                            for b in T.serial(b_len):
                                c_idx_g = (base_h + b) // Hv
                                hv_g = (base_h + b) % Hv
                                if b % 2 == 0:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 0)
                                    T.gemm_v0(tbt_l1[b, :, :], atop_l1[b, :, :], t32_l0, init=True)
                                    T.set_flag("m", "fix", 0)
                                    T.wait_flag("m", "fix", 0)
                                    T.copy(t32_l0, Ar[c_idx_g, hv_g, HALF_BT:BT, 0:HALF_BT])
                                    T.set_flag("fix", "m", 0)
                                else:
                                    if b >= 2:
                                        T.wait_flag("fix", "m", 1)
                                    T.gemm_v0(tbt_l1[b, :, :], atop_l1[b, :, :], m32_l0, init=True)
                                    T.set_flag("m", "fix", 1)
                                    T.wait_flag("m", "fix", 1)
                                    T.copy(m32_l0, Ar[c_idx_g, hv_g, HALF_BT:BT, 0:HALF_BT])
                                    T.set_flag("fix", "m", 1)
                            T.wait_flag("fix", "m", 0)
                            if b_len >= 2:
                                T.wait_flag("fix", "m", 1)
                            T.set_flag("m", "mte2", 0)
                            T.wait_flag("m", "mte2", 0)

                        if step + 2 < num_steps:
                            if slot == 0:
                                T.set_cross_flag("FIX", SEM_C2V_0)
                            else:
                                T.set_cross_flag("FIX", SEM_C2V_1)

                with T.Scope("V"):
                    T.copy(I16[:, :], i16_ub)
                    T.copy(Tril16[:, :], tril16_ub)
                    T.tile.fill(zero32_bf16, 0.0)
                    T.tile.fill(top_row, 0.0)
                    T.set_flag("mte2", "v", 0)
                    T.wait_flag("mte2", "v", 0)

                    base_off = vid * HALF_BT
                    off2 = base_off + QTR_BT
                    lbt_row_off = HALF_BT + vid * QTR_BT

                    for step in T.serial(num_steps):
                        batch_id = cid + step * NUM_AIC
                        slot = step % 2
                        base_h = batch_id * BATCH_H
                        b_len = BATCH_H if aligned_batch else T.min(BATCH_H, total_heads - base_h)

                        if step >= 2:
                            if slot == 0:
                                T.wait_cross_flag(SEM_C2V_0)
                            else:
                                T.wait_cross_flag(SEM_C2V_1)

                        if not aligned_batch:
                            T.tile.fill(leaves, 0.0)
                            T.tile.fill(mat256, 0.0)

                        # ===== Step V1: Load Beta + KKT (double-buffered GVA 2:1 on TP1/TP2/TP4) =====
                        if use_gva2_fast:
                            c_idx_v = batch_id // groups_per_chunk
                            hv_base_v = (batch_id % groups_per_chunk) * BATCH_H
                            hk_base_v = hv_base_v // 2
                            T.set_flag("v", "mte2", 0)
                            T.wait_flag("v", "mte2", 0)
                            T.copy(Beta_pad[c_idx_v, hv_base_v : hv_base_v + BATCH_H, :], b_batch)
                            T.copy(KKT[c_idx_v, hk_base_v, base_off:off2, base_off:off2], kkt_d0[0, :, :])
                            T.copy(KKT[c_idx_v, hk_base_v, off2 : off2 + QTR_BT, off2 : off2 + QTR_BT], kkt_d1[0, :, :])
                            T.copy(KKT[c_idx_v, hk_base_v, off2 : off2 + QTR_BT, base_off:off2], kkt_off[0, :, :])
                            T.copy(KKT[c_idx_v, hk_base_v, lbt_row_off : lbt_row_off + QTR_BT, 0:HALF_BT], kkt_lbt[0, :, :])
                            T.set_flag("mte2", "v", 0)

                            for p in T.serial(4):
                                buf = p % 2
                                nbuf = 1 - buf
                                if p + 1 < 4:
                                    if p >= 1:
                                        if nbuf == 0:
                                            T.wait_flag("v", "mte2", 0)
                                        else:
                                            T.wait_flag("v", "mte2", 1)
                                    hk_n = hk_base_v + p + 1
                                    T.copy(KKT[c_idx_v, hk_n, base_off:off2, base_off:off2], kkt_d0[nbuf, :, :])
                                    T.copy(KKT[c_idx_v, hk_n, off2 : off2 + QTR_BT, off2 : off2 + QTR_BT], kkt_d1[nbuf, :, :])
                                    T.copy(KKT[c_idx_v, hk_n, off2 : off2 + QTR_BT, base_off:off2], kkt_off[nbuf, :, :])
                                    T.copy(KKT[c_idx_v, hk_n, lbt_row_off : lbt_row_off + QTR_BT, 0:HALF_BT], kkt_lbt[nbuf, :, :])
                                    if nbuf == 0:
                                        T.set_flag("mte2", "v", 0)
                                    else:
                                        T.set_flag("mte2", "v", 1)
                                if buf == 0:
                                    T.wait_flag("mte2", "v", 0)
                                else:
                                    T.wait_flag("mte2", "v", 1)

                                for sub in T.serial(2):
                                    b = p * 2 + sub
                                    T.copy(b_batch[b, base_off:off2], beta16_col[:, 0])
                                    T.tile.broadcast(beta16_2d, beta16_col)
                                    T.tile.mul(diag16, kkt_d0[buf, :, :], beta16_2d)
                                    T.tile.mul(diag16, diag16, tril16_ub)
                                    T.copy(diag16, leaves[:, b * 32 : b * 32 + 16])

                                    T.copy(b_batch[b, off2 : off2 + QTR_BT], beta16_col[:, 0])
                                    T.tile.broadcast(beta16_2d, beta16_col)
                                    T.tile.mul(other, kkt_d1[buf, :, :], beta16_2d)
                                    T.tile.mul(other, other, tril16_ub)
                                    T.copy(other, leaves[:, b * 32 + 16 : b * 32 + 32])

                                    T.tile.mul(diag16, kkt_off[buf, :, :], beta16_2d)
                                    T.tile.mul(diag16, diag16, -1.0)
                                    T.copy(diag16, mat256[:, b * 16 : b * 16 + 16])

                                    T.copy(b_batch[b, lbt_row_off : lbt_row_off + QTR_BT], beta16_col[:, 0])
                                    T.tile.broadcast(beta16x32_2d, beta16_col)
                                    T.tile.mul(lbt16x32, kkt_lbt[buf, :, :], beta16x32_2d)
                                    T.tile.mul(lbt16x32, lbt16x32, -1.0)
                                    T.copy(lbt16x32, lbt_half_bf16[b, :, :])

                                if p + 2 < 4:
                                    if buf == 0:
                                        T.set_flag("v", "mte2", 0)
                                    else:
                                        T.set_flag("v", "mte2", 1)
                        else:
                            for b in T.serial(b_len):
                                c_idx_g = (batch_id // groups_per_chunk) if aligned_batch else ((base_h + b) // Hv)
                                hv_g = ((batch_id % groups_per_chunk) * BATCH_H + b) if aligned_batch else ((base_h + b) % Hv)
                                hk_g = hv_g // ratio
                                T.set_flag("v", "mte2", 0)
                                T.wait_flag("v", "mte2", 0)
                                T.copy(Beta_pad[c_idx_g, hv_g, :], b_batch[b, :])
                                T.copy(KKT[c_idx_g, hk_g, base_off:off2, base_off:off2], kkt_d0[0, :, :])
                                T.copy(KKT[c_idx_g, hk_g, off2 : off2 + QTR_BT, off2 : off2 + QTR_BT], kkt_d1[0, :, :])
                                T.copy(KKT[c_idx_g, hk_g, off2 : off2 + QTR_BT, base_off:off2], kkt_off[0, :, :])
                                T.copy(KKT[c_idx_g, hk_g, lbt_row_off : lbt_row_off + QTR_BT, 0:HALF_BT], kkt_lbt[0, :, :])
                                T.set_flag("mte2", "v", 0)
                                T.wait_flag("mte2", "v", 0)

                                T.copy(b_batch[b, base_off:off2], beta16_col[:, 0])
                                T.tile.broadcast(beta16_2d, beta16_col)
                                T.tile.mul(diag16, kkt_d0[0, :, :], beta16_2d)
                                T.tile.mul(diag16, diag16, tril16_ub)
                                T.copy(diag16, leaves[:, b * 32 : b * 32 + 16])

                                T.copy(b_batch[b, off2 : off2 + QTR_BT], beta16_col[:, 0])
                                T.tile.broadcast(beta16_2d, beta16_col)
                                T.tile.mul(other, kkt_d1[0, :, :], beta16_2d)
                                T.tile.mul(other, other, tril16_ub)
                                T.copy(other, leaves[:, b * 32 + 16 : b * 32 + 32])

                                T.tile.mul(diag16, kkt_off[0, :, :], beta16_2d)
                                T.tile.mul(diag16, diag16, -1.0)
                                T.copy(diag16, mat256[:, b * 16 : b * 16 + 16])

                                T.copy(b_batch[b, lbt_row_off : lbt_row_off + QTR_BT], beta16_col[:, 0])
                                T.tile.broadcast(beta16x32_2d, beta16_col)
                                T.tile.mul(lbt16x32, kkt_lbt[0, :, :], beta16x32_2d)
                                T.tile.mul(lbt16x32, lbt16x32, -1.0)
                                T.copy(lbt16x32, lbt_half_bf16[b, :, :])

                        T.copy(mat256[:, 0:128], mat256[:, 128:256])

                        # ===== Step V2: Triangular-pruned exact FP32 16-leaf solve =====
                        for i in range(2, 16):
                            T.copy(leaves[i, :], rows)
                            T.tile.transpose(coeff, rows)
                            if i == 2:
                                T.tile.brcb_experiment(broadcast[:2, :], coeff[:2, :], 4, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:2, :], 4, 2, 16)
                                T.tile.mul(product[1:2, :], leaves[1:2, :], broadcast[1:2, :])
                                T.tile.sub(leaves[2, :], leaves[2, :], product[1, :])
                            elif i <= 4:
                                T.tile.brcb_experiment(broadcast[:4, :], coeff[:4, :], 8, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:4, :], 8, 2, 16)
                                T.tile.mul(product[:4, :], leaves[:4, :], broadcast[:4, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                                T.tile.sub(leaves[i, :], leaves[i, :], product[0, :])
                            elif i <= 8:
                                T.tile.brcb_experiment(broadcast[:8, :], coeff[:8, :], 16, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:8, :], 16, 2, 16)
                                T.tile.mul(product[:8, :], leaves[:8, :], broadcast[:8, :])
                                T.tile.add(product[:4, :], product[:4, :], product[4:8, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                                T.tile.sub(leaves[i, :], leaves[i, :], product[0, :])
                            else:
                                T.tile.brcb_experiment(broadcast, coeff, 32, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff, 32, 2, 16)
                                T.tile.mul(product, leaves, broadcast)
                                T.tile.add(product[:8, :], product[:8, :], product[8:16, :])
                                T.tile.add(product[:4, :], product[:4, :], product[4:8, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                                T.tile.sub(leaves[i, :], leaves[i, :], product[0, :])

                        # ===== Step V3: Stage A00/A11 + exact FP32 T10 = A11 @ (-L10) in UB =====
                        for b in T.serial(b_len):
                            T.copy(leaves[:, b * 32 : b * 32 + 16], diag16)
                            T.tile.sub(diag16, i16_ub, diag16)
                            T.copy(diag16, a0_bf16[b, :, :])
                            T.copy(a0_bf16[b, :, :], top_row[b, :, 0:QTR_BT])

                            T.copy(leaves[:, b * 32 + 16 : b * 32 + 32], diag16)
                            T.copy(diag16, l_odd[:, b * 16 : b * 16 + 16])
                            T.tile.sub(diag16, i16_ub, diag16)
                            T.copy(diag16, a1_bf16[b, :, :])

                        # Row 0: T10[0] = (-L10)[0]
                        T.copy(mat256[0, 0:128], t10_all[0, :])
                        # Row 1: T10[1] = (-L10)[1] - l_odd[1, 0] * (-L10)[0]
                        T.copy(l_odd[1, :], rows[0:8, :])
                        T.tile.transpose(coeff, rows)
                        T.tile.brcb_experiment(broadcast[:1, :], coeff[:1, :], 2, 2, 16)
                        T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:1, :], 2, 2, 16)
                        T.tile.mul(product[0, 0:128], mat256[0, 0:128], broadcast[0, 0:128])
                        T.tile.sub(t10_all[1, :], mat256[1, 0:128], product[0, 0:128])

                        # Exact 7 pairs: (2,3), (4,5), (6,7), (8,9), (10,11), (12,13), (14,15)
                        for pair in range(7):
                            r0 = 2 + pair * 2
                            r1 = r0 + 1
                            T.copy(l_odd[r0, :], rows[0:8, :])
                            T.copy(l_odd[r1, :], rows[8:16, :])
                            T.tile.transpose(coeff, rows)
                            if r1 <= 4:
                                T.tile.brcb_experiment(broadcast[:4, :], coeff[:4, :], 8, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:4, :], 8, 2, 16)
                                T.tile.mul(product[:4, :], mat256[:4, :], broadcast[:4, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                            elif r1 <= 8:
                                T.tile.brcb_experiment(broadcast[:8, :], coeff[:8, :], 16, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff[:8, :], 16, 2, 16)
                                T.tile.mul(product[:8, :], mat256[:8, :], broadcast[:8, :])
                                T.tile.add(product[:4, :], product[:4, :], product[4:8, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                            else:
                                T.tile.brcb_experiment(broadcast, coeff, 32, 2, 16)
                                T.tile.brcb_experiment(broadcast[0, 8:16], coeff, 32, 2, 16)
                                T.tile.mul(product, mat256, broadcast)
                                T.tile.add(product[:8, :], product[:8, :], product[8:16, :])
                                T.tile.add(product[:4, :], product[:4, :], product[4:8, :])
                                T.tile.add(product[:2, :], product[:2, :], product[2:4, :])
                                T.tile.add(product[0, :], product[0, :], product[1, :])
                            T.tile.sub(t10_all[r0, :], mat256[r0, 0:128], product[0, 0:128])
                            T.tile.sub(t10_all[r1, :], mat256[r1, 0:128], product[0, 128:256])

                        for b in T.serial(b_len):
                            T.copy(t10_all[:, b * 16 : b * 16 + 16], diag16)
                            T.copy(diag16, t_bf16[b, :, :])

                        # ONE SINGLE v->mte3 barrier for the entire 8-head batch!
                        T.set_flag("v", "mte3", 0)
                        T.wait_flag("v", "mte3", 0)
                        if vid == 0:
                            T.copy(a0_bf16, ws_a00[cid, slot, :, :, :])
                            T.copy(t_bf16, ws_t10[cid, slot, :, :, :])
                        else:
                            T.copy(a0_bf16, ws_a22[cid, slot, :, :, :])
                            T.copy(t_bf16, ws_t32[cid, slot, :, :, :])

                        for b in T.serial(b_len):
                            c_idx_o = (batch_id // groups_per_chunk) if aligned_batch else ((base_h + b) // Hv)
                            hv_o = ((batch_id % groups_per_chunk) * BATCH_H + b) if aligned_batch else ((base_h + b) % Hv)
                            T.copy(lbt_half_bf16[b, :, :], ws_lbt[cid, slot, b, vid * QTR_BT : vid * QTR_BT + QTR_BT, :])
                            if vid == 0:
                                T.copy(top_row[b, :, :], Ar[c_idx_o, hv_o, 0:QTR_BT, 0:HALF_BT])
                                T.copy(a1_bf16[b, :, :], Ar[c_idx_o, hv_o, QTR_BT:HALF_BT, QTR_BT:HALF_BT])
                                T.copy(zero32_bf16, Ar[c_idx_o, hv_o, 0:HALF_BT, HALF_BT:BT])
                            else:
                                T.copy(top_row[b, :, :], Ar[c_idx_o, hv_o, HALF_BT : HALF_BT + QTR_BT, HALF_BT:BT])
                                T.copy(a1_bf16[b, :, :], Ar[c_idx_o, hv_o, HALF_BT + QTR_BT : BT, HALF_BT + QTR_BT : BT])

                        if slot == 0:
                            T.set_cross_flag("MTE3", SEM_V2C_0)
                        else:
                            T.set_cross_flag("MTE3", SEM_V2C_1)

                        if step + 1 < num_steps:
                            T.set_flag("mte3", "v", 0)
                            T.wait_flag("mte3", "v", 0)

        return main

    return kernel_fn()


_CONST_CACHE: dict[tuple[str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_tri_consts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), QTR_BT)
    if key not in _CONST_CACHE:
        i16 = torch.eye(QTR_BT, dtype=torch.float32, device=device)
        tril16 = torch.tril(torch.ones((QTR_BT, QTR_BT), dtype=torch.float32, device=device), diagonal=-1)
        zero64x128 = torch.zeros((BT, 128), dtype=torch.bfloat16, device=device)
        _CONST_CACHE[key] = (i16, tril16, zero64x128)
    return _CONST_CACHE[key]


def flashqla_prepare_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_meta: torch.Tensor,
    use_qk_l2norm: bool = True,
    target: str = "ascendc",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Exp-006 native BSND Prepare: Vec(G_cum+Beta+L2Norm) -> Cube(KKT) -> Batch-8 Ping-Pong Solve64."""
    T_total, Hk, D = q.shape
    Hv = g.shape[1]

    Hv_buf = ((Hv + 7) // 8) * 8
    beta_is_bf16 = (Hv_buf >= 16) and (Hv_buf % 16 == 0)
    if Hv_buf != Hv:
        g_in = torch.nn.functional.pad(g, (0, Hv_buf - Hv))
        beta_in = torch.nn.functional.pad(
            beta if beta_is_bf16 else beta.to(torch.float32), (0, Hv_buf - Hv)
        )
    else:
        g_in = g
        beta_in = (
            (beta if beta.dtype == torch.bfloat16 else beta.to(torch.bfloat16))
            if beta_is_bf16
            else (beta if beta.dtype == torch.float32 else beta.to(torch.float32))
        )

    # 1. Pure-Vector Fused G_cum + Beta_pad + L2Norm(Q, K)
    prep_vec = _build_prepare_vec_kernel(
        Hk, Hv, D, Hv_buf=Hv_buf, beta_is_bf16=beta_is_bf16,
        use_qk_l2norm=use_qk_l2norm, target=target,
    )
    q_hat, k_hat, g_cum, beta_pad = prep_vec(q, k, g_in, beta_in, chunk_meta)
    if not use_qk_l2norm:
        q_hat, k_hat = q, k

    # 2. Pure-Cube K @ K^T (2x GVA reuse, zero Vector wait)
    i16, tril16, zero64x128 = _get_tri_consts(q.device)
    kkt_gemm = _build_kkt_gemm_kernel(Hk, D, target=target)
    kkt = kkt_gemm(k_hat, chunk_meta, zero64x128)

    # 3. Batch-8 Ping-Pong 64x64 Triangular Inverse
    solve_ker = _build_solve_tril_batched_kernel(Hk, Hv, target=target)
    Ar = solve_ker(kkt, beta_pad, i16, tril16)
    return q_hat, k_hat, Ar, g_cum, beta_pad
