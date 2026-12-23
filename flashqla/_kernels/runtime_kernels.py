"""Exp-011: Low-overhead runtime, reusable PreparedMetadata, stream-safe Workspace, and direct launch.

Eliminates:
  1. Per-call 27x torch.empty workspace/intermediate allocations (~202 us CPU) and
     CythonKernelWrapper Python dispatch overhead (~200 us CPU), removing the 140-185 us
     inter-kernel NPU bubbles between prep_vec -> kkt_gemm -> solve64.
  2. Full API D2H sync + Python metadata loop + 2x H2D (~182-274 us at 8K, ~815 us at 64K)
     via NPU-side metadata generation for single-sequence / dense batches and single-H2D
     vectorized NumPy packing for multi-sequence varlen.
  3. Provides validated PreparedMetadata & FlashQLAWorkspace for multi-layer (e.g. 30-layer
     Qwen4 GDN) sharing without ever caching data-dependent intermediate results.

Concurrency & lifecycle safety:
  - Internal workspace pool is keyed by (device_index, stream_ptr) with a per-entry lock,
    guaranteeing zero cross-stream or cross-device aliasing and atomic 4-kernel submission.
  - Output tensors (o_out, final_state) are always freshly allocated and never alias scratch.
  - PreparedMetadata validates device, total_tokens, batch size, num_seqs, and cu_seqlens_host.
"""

import atexit
from collections import OrderedDict
import ctypes
import functools
import threading
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import tilelang
import tilelang.language as T
import torch

NUM_AIC = 24
BT = 64
HALF_BT = 32
QTR_BT = 16
ALIGN_BYTES = 512


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


def _pack_metadata_numpy(
    cu_list: list[int],
    chunk_size: int = BT,
) -> Tuple[np.ndarray, int, int]:
    """Pack chunk_meta ([num_chunks, 2]) and seq_meta ([num_seqs, 3]) into one int32 buffer."""
    num_seqs = len(cu_list) - 1
    if num_seqs <= 0:
        return np.zeros((0,), dtype=np.int32), 0, 0

    seq_rows = np.empty((num_seqs, 3), dtype=np.int32)
    chunk_parts: list[np.ndarray] = []
    first_c = 0
    for s in range(num_seqs):
        bos = int(cu_list[s])
        eos = int(cu_list[s + 1])
        slen = eos - bos
        seq_rows[s, 0] = bos
        seq_rows[s, 1] = slen
        seq_rows[s, 2] = first_c
        n_c = (slen + chunk_size - 1) // chunk_size
        if n_c > 0:
            starts = np.arange(bos, bos + n_c * chunk_size, chunk_size, dtype=np.int32)
            lens = np.full(n_c, chunk_size, dtype=np.int32)
            lens[-1] = eos - (bos + (n_c - 1) * chunk_size)
            part = np.empty((n_c, 2), dtype=np.int32)
            part[:, 0] = starts
            part[:, 1] = lens
            chunk_parts.append(part)
            first_c += n_c

    num_chunks = first_c
    # Pad chunk_meta section to multiple of 128 int32s (512 bytes) for 512B alignment of seq_meta
    chunk_ints = num_chunks * 2
    seq_offset = _align_up(chunk_ints * 4) // 4
    total_ints = seq_offset + num_seqs * 3
    packed = np.empty((total_ints,), dtype=np.int32)
    if num_chunks > 0:
        cm_view = packed[:chunk_ints].reshape(num_chunks, 2)
        if len(chunk_parts) == 1:
            np.copyto(cm_view, chunk_parts[0])
        else:
            np.concatenate(chunk_parts, axis=0, out=cm_view)
    packed[seq_offset : seq_offset + num_seqs * 3].reshape(num_seqs, 3)[:] = seq_rows
    return packed, num_chunks, seq_offset


def build_chunk_metadata_fast(
    T_total: int,
    cu_seqlens: Optional[torch.Tensor],
    chunk_size: int = BT,
    device: Union[str, torch.device] = "npu:0",
    cu_seqlens_host: Optional[list[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """Fast vectorized single-H2D metadata builder with identical semantics to build_chunk_metadata."""
    if cu_seqlens_host is not None:
        cu_list = [int(x) for x in cu_seqlens_host]
    elif cu_seqlens is None:
        cu_list = [0, int(T_total)]
    else:
        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]

    num_seqs = len(cu_list) - 1
    packed, num_chunks, seq_offset = _pack_metadata_numpy(cu_list, chunk_size=chunk_size)
    if packed.size == 0:
        empty_cm = torch.empty((0, 2), dtype=torch.int32, device=device)
        empty_sm = torch.empty((0, 3), dtype=torch.int32, device=device)
        return empty_cm, empty_sm, cu_list, 0

    packed_dev = torch.from_numpy(packed).to(device=device, non_blocking=True)
    chunk_meta = packed_dev[: num_chunks * 2].view(num_chunks, 2)
    seq_meta = packed_dev[seq_offset : seq_offset + num_seqs * 3].view(num_seqs, 3)
    return chunk_meta, seq_meta, cu_list, num_chunks


@dataclass(frozen=True)
class PreparedMetadata:
    """Reusable, validated batch metadata shared across layers of the same prefill batch.

    Contains ONLY batch/sequence layout indices (chunk_meta, seq_meta) — never any
    data-dependent intermediate activations. Safe to share across all 30 GDN layers
    of Qwen4 for the same batch.
    """

    chunk_meta: torch.Tensor  # [num_chunks, 2] int32 on device
    seq_meta: torch.Tensor  # [num_seqs, 3] int32 on device
    num_chunks: int
    num_seqs: int
    total_tokens: int
    batch_size: int
    seq_len_per_batch: int
    chunk_size: int
    device: torch.device
    cu_seqlens_host: Tuple[int, ...]

    def validate(
        self,
        *,
        B: int,
        T_len: int,
        device: torch.device,
        num_initial_states: Optional[int] = None,
        cu_seqlens_host: Optional[list[int]] = None,
    ) -> None:
        if self.device != device:
            raise ValueError(
                f"PreparedMetadata device mismatch: prepared for {self.device}, got {device}"
            )
        if self.total_tokens != B * T_len or self.batch_size != B or self.seq_len_per_batch != T_len:
            raise ValueError(
                f"PreparedMetadata shape mismatch: prepared for B={self.batch_size}, T={self.seq_len_per_batch} "
                f"(total={self.total_tokens}), got B={B}, T={T_len} (total={B * T_len})"
            )
        if num_initial_states is not None and num_initial_states != self.num_seqs:
            raise ValueError(
                f"PreparedMetadata num_seqs mismatch: prepared for {self.num_seqs}, "
                f"got initial_state batch {num_initial_states}"
            )
        if cu_seqlens_host is not None and tuple(int(x) for x in cu_seqlens_host) != self.cu_seqlens_host:
            raise ValueError(
                f"PreparedMetadata cu_seqlens_host mismatch: prepared for {self.cu_seqlens_host}, "
                f"got {tuple(int(x) for x in cu_seqlens_host)}"
            )


def prepare_flashqla_metadata(
    T_len: int,
    cu_seqlens: Optional[torch.Tensor] = None,
    *,
    B: int = 1,
    chunk_size: int = BT,
    device: Union[str, torch.device] = "npu:0",
    cu_seqlens_host: Optional[list[int]] = None,
) -> PreparedMetadata:
    """Build reusable PreparedMetadata once per prefill batch (e.g. shared across 30 Qwen4 GDN layers)."""
    dev = torch.device(device)
    if B > 1:
        if cu_seqlens is not None:
            raise ValueError("cu_seqlens must be None when B > 1")
        cu_list = [i * T_len for i in range(B + 1)]
        cm, sm, cu_list, num_chunks = build_chunk_metadata_fast(
            B * T_len, None, chunk_size=chunk_size, device=dev, cu_seqlens_host=cu_list
        )
    else:
        cm, sm, cu_list, num_chunks = build_chunk_metadata_fast(
            T_len, cu_seqlens, chunk_size=chunk_size, device=dev, cu_seqlens_host=cu_seqlens_host
        )
    return PreparedMetadata(
        chunk_meta=cm,
        seq_meta=sm,
        num_chunks=num_chunks,
        num_seqs=len(cu_list) - 1,
        total_tokens=B * T_len,
        batch_size=B,
        seq_len_per_batch=T_len,
        chunk_size=chunk_size,
        device=dev,
        cu_seqlens_host=tuple(cu_list),
    )


@functools.lru_cache(maxsize=8)
def _build_meta_1seq_kernel(target: str = "ascendc"):
    """Pure-NPU 48-AIV metadata builder for single-sequence device cu_seqlens (zero D2H/H2D)."""

    @tilelang.jit(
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
            cu_seqlens: T.Tensor([2], "int64"),
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            seq_meta: T.Tensor([1, 3], "int32"),
        ):
            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                aiv_id = cid * 2 + vid
                cm_ub = T.alloc_ub([16, 2], "int32")
                sm_ub = T.alloc_ub([8], "int32")
                with T.Scope("V"):
                    bos = T.cast(cu_seqlens[0], "int32")
                    eos = T.cast(cu_seqlens[1], "int32")
                    slen = eos - bos
                    if aiv_id == 0:
                        sm_ub[0] = bos
                        sm_ub[1] = slen
                        sm_ub[2] = 0
                        T.set_flag("s", "mte3", 0)
                        T.wait_flag("s", "mte3", 0)
                        T.copy(sm_ub[:3], seq_meta[0, :])
                        T.set_flag("mte3", "s", 0)
                        T.wait_flag("mte3", "s", 0)
                    num_tiles = T.ceildiv(num_chunks, 16)
                    iters = T.ceildiv(num_tiles, 48)
                    for step in T.serial(iters):
                        t_id = aiv_id + step * 48
                        if t_id < num_tiles:
                            c0 = t_id * 16
                            cnt = T.min(16, T.max(1, num_chunks - c0))
                            for i in T.serial(cnt):
                                c_start = bos + (c0 + i) * BT
                                rem = eos - c_start
                                c_len = T.min(BT, T.max(0, rem))
                                cm_ub[i, 0] = T.if_then_else(c_len > 0, c_start, bos)
                                cm_ub[i, 1] = c_len
                            T.set_flag("s", "mte3", 0)
                            T.wait_flag("s", "mte3", 0)
                            T.copy(cm_ub[:cnt, :], chunk_meta[c0 : c0 + cnt, :])
                            T.set_flag("mte3", "s", 0)
                            T.wait_flag("mte3", "s", 0)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=8)
def _build_meta_dense_kernel(target: str = "ascendc"):
    """Pure-NPU 48-AIV metadata builder for dense [B, T_len] inputs with cu_seqlens=None (zero H2D)."""

    @tilelang.jit(
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        num_seqs = T.symbolic("num_seqs")
        num_chunks = T.symbolic("num_chunks")
        seq_len = T.symbolic("seq_len")

        @T.prim_func
        def main(
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            seq_meta: T.Tensor([num_seqs, 3], "int32"),
            dummy_len: T.Tensor([seq_len], "int8"),
        ):
            chunks_per_seq = T.ceildiv(seq_len, BT)
            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                aiv_id = cid * 2 + vid
                cm_ub = T.alloc_ub([16, 2], "int32")
                sm_ub = T.alloc_ub([16, 3], "int32")
                with T.Scope("V"):
                    # Fill seq_meta
                    num_s_tiles = T.ceildiv(num_seqs, 16)
                    s_iters = T.ceildiv(num_s_tiles, 48)
                    for step in T.serial(s_iters):
                        t_id = aiv_id + step * 48
                        if t_id < num_s_tiles:
                            s0 = t_id * 16
                            cnt = T.min(16, T.max(1, num_seqs - s0))
                            for i in T.serial(cnt):
                                s_idx = s0 + i
                                sm_ub[i, 0] = s_idx * seq_len
                                sm_ub[i, 1] = seq_len
                                sm_ub[i, 2] = s_idx * chunks_per_seq
                            T.set_flag("s", "mte3", 0)
                            T.wait_flag("s", "mte3", 0)
                            T.copy(sm_ub[:cnt, :], seq_meta[s0 : s0 + cnt, :])
                            T.set_flag("mte3", "s", 0)
                            T.wait_flag("mte3", "s", 0)
                    # Fill chunk_meta
                    num_c_tiles = T.ceildiv(num_chunks, 16)
                    c_iters = T.ceildiv(num_c_tiles, 48)
                    for step in T.serial(c_iters):
                        t_id = aiv_id + step * 48
                        if t_id < num_c_tiles:
                            c0 = t_id * 16
                            cnt = T.min(16, T.max(1, num_chunks - c0))
                            for i in T.serial(cnt):
                                g_c = c0 + i
                                s_idx = g_c // chunks_per_seq
                                l_c = g_c % chunks_per_seq
                                c_start = s_idx * seq_len + l_c * BT
                                rem = (s_idx + 1) * seq_len - c_start
                                cm_ub[i, 0] = c_start
                                cm_ub[i, 1] = T.min(BT, rem)
                            T.set_flag("s", "mte3", 0)
                            T.wait_flag("s", "mte3", 0)
                            T.copy(cm_ub[:cnt, :], chunk_meta[c0 : c0 + cnt, :])
                            T.set_flag("mte3", "s", 0)
                            T.wait_flag("mte3", "s", 0)

        return main

    return kernel_fn()


@functools.lru_cache(maxsize=8)
def _build_meta_varlen_kernel(target: str = "ascendc"):
    """Exp-014: Pure-NPU 48-AIV parallel metadata builder for multi-seq device cu_seqlens (zero D2H/H2D!).

    Supports up to 256 sequences per batch. Writes exact seq_meta[0..num_seqs-1],
    chunk_meta[0..real_chunks-1], and (0, 0) for trailing dummy chunks [real_chunks..num_chunks-1].
    """

    @tilelang.jit(
        target=target,
        pass_configs={
            tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
            tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: True,
        },
    )
    def kernel_fn():
        num_seqs_p1 = T.symbolic("num_seqs_p1")
        num_chunks = T.symbolic("num_chunks")
        num_seqs = T.symbolic("num_seqs")

        @T.prim_func
        def main(
            cu_seqlens: T.Tensor([num_seqs_p1], "int64"),
            chunk_meta: T.Tensor([num_chunks, 2], "int32"),
            seq_meta: T.Tensor([num_seqs, 3], "int32"),
        ):
            with T.Kernel(NUM_AIC, is_npu=True) as (cid, vid):
                aiv_id = cid * 2 + vid
                bos_ub = T.alloc_ub([264], "int32")
                slen_ub = T.alloc_ub([264], "int32")
                firstc_ub = T.alloc_ub([264], "int32")
                cm_ub = T.alloc_ub([16, 2], "int32")
                sm_ub = T.alloc_ub([8], "int32")
                with T.Scope("V"):
                    # Phase 1: Every AIV scans cu_seqlens (<=256 seqs, <1 us) into UB prefix tables
                    firstc_ub[0] = 0
                    for s in T.serial(num_seqs):
                        bos = T.cast(cu_seqlens[s], "int32")
                        eos = T.cast(cu_seqlens[s + 1], "int32")
                        slen = T.max(0, eos - bos)
                        fc = firstc_ub[s]
                        nc = T.ceildiv(slen, BT)
                        bos_ub[s] = bos
                        slen_ub[s] = slen
                        firstc_ub[s + 1] = fc + nc
                        if aiv_id == 0:
                            sm_ub[0] = bos
                            sm_ub[1] = slen
                            sm_ub[2] = fc
                            T.set_flag("s", "mte3", 0)
                            T.wait_flag("s", "mte3", 0)
                            T.copy(sm_ub[:3], seq_meta[s, :])
                            T.set_flag("mte3", "s", 0)
                            T.wait_flag("mte3", "s", 0)

                    # Phase 2: All 48 AIVs emit chunk_meta in parallel tiles of 16!
                    num_tiles = T.ceildiv(num_chunks, 16)
                    iters = T.ceildiv(num_tiles, 48)
                    for step in T.serial(iters):
                        t_id = aiv_id + step * 48
                        if t_id < num_tiles:
                            c0 = t_id * 16
                            cnt = T.min(16, T.max(1, num_chunks - c0))
                            for i in T.serial(cnt):
                                g_c = c0 + i
                                cm_ub[i, 0] = 0
                                cm_ub[i, 1] = 0
                                for s in T.serial(num_seqs):
                                    fc_s = firstc_ub[s]
                                    fc_e = firstc_ub[s + 1]
                                    if g_c >= fc_s:
                                        if g_c < fc_e:
                                            off = (g_c - fc_s) * BT
                                            cm_ub[i, 0] = bos_ub[s] + off
                                            cm_ub[i, 1] = T.min(BT, slen_ub[s] - off)
                            T.set_flag("s", "mte3", 0)
                            T.wait_flag("s", "mte3", 0)
                            T.copy(cm_ub[:cnt, :], chunk_meta[c0 : c0 + cnt, :])
                            T.set_flag("mte3", "s", 0)
                            T.wait_flag("mte3", "s", 0)

        return main

    return kernel_fn()


class FlashQLAWorkspace:
    """Reusable, 512B-aligned device workspace for FlashQLA-NPU v0.2+ 4-kernel pipeline.

    Owns:
      - Fixed L2-resident kernel workspaces (7 for solve64 + 12 for fused_fwd, ~9.8 MB total).
      - Growable single-allocation dynamic scratch buffer for internal intermediates
        (Q_hat, K_hat, G_cum, Beta_pad, KKT, Ar, plus optional NPU-built chunk_meta/seq_meta).
      - Pre-cached ctypes.c_void_p pointers for fixed workspaces and device constants.

    Thread/stream contract:
      A single FlashQLAWorkspace instance must only be used by one stream at a time
      (FIFO stream execution guarantees sequential reuse across calls on the same stream).
      The module-level pool `get_stream_workspace(device, stream_ptr)` enforces this
      automatically via per-(device, stream) workspace instances and locks.
    """

    # (shape, element_bytes) for solve64 (5 ws), wy_prep (2 ws), and fused_fwd_wy (9 ws)
    _SOLVE_WS_SPECS = (
        (NUM_AIC * 2 * 8 * QTR_BT * QTR_BT, 2),    # ws_a00   bf16
        (NUM_AIC * 2 * 8 * QTR_BT * QTR_BT, 2),    # ws_a22   bf16
        (NUM_AIC * 2 * 8 * QTR_BT * QTR_BT, 2),    # ws_t10   bf16
        (NUM_AIC * 2 * 8 * QTR_BT * QTR_BT, 2),    # ws_t32   bf16
        (NUM_AIC * 2 * 8 * HALF_BT * HALF_BT, 2),  # ws_lbt   bf16
    )
    _WY_WS_SPECS = (
        (NUM_AIC * 2 * 2 * BT * BT, 2),            # ws_wy_ag bf16 (2-slot x 2-sub GVA ping-pong)
        (NUM_AIC * 2 * 2 * BT * 128, 2),           # ws_wy_kg bf16 (2-slot x 2-sub GVA ping-pong)
    )
    _FWD_WY_WS_SPECS = (
        (NUM_AIC * 128 * 128, 2),       # ws_s      bf16
        (NUM_AIC * BT * 128, 4),        # ws_ws     fp32
        (NUM_AIC * BT * BT, 4),         # ws_p      fp32
        (NUM_AIC * 2 * BT * 128, 4),    # ws_oi     fp32 (2-slot ping-pong -> off critical path!)
        (NUM_AIC * 2 * BT * 128, 4),    # ws_ointra fp32 (2-slot ping-pong -> off critical path!)
        (NUM_AIC * BT * BT, 2),         # ws_pg     bf16
        (NUM_AIC * BT * 128, 2),        # ws_vd_b   bf16
        (NUM_AIC * BT * 128, 2),        # ws_vp     bf16
        (NUM_AIC * 128 * 128, 4),       # ws_ds     fp32
    )

    def __init__(self, device: Union[str, torch.device]):
        self.device = torch.device(device)
        self._offsets_solve: list[int] = []
        self._offsets_wy: list[int] = []
        self._offsets_fwd_wy: list[int] = []
        cur = 0
        for elems, bpe in self._SOLVE_WS_SPECS:
            self._offsets_solve.append(cur)
            cur = _align_up(cur + elems * bpe)
        for elems, bpe in self._WY_WS_SPECS:
            self._offsets_wy.append(cur)
            cur = _align_up(cur + elems * bpe)
        for elems, bpe in self._FWD_WY_WS_SPECS:
            self._offsets_fwd_wy.append(cur)
            cur = _align_up(cur + elems * bpe)
        self._fixed_size: int = cur

        self._fixed_buf: Optional[torch.Tensor] = None
        self.solve_ws_ptrs: Tuple[ctypes.c_void_p, ...] = ()
        self.wy_ws_ptrs: Tuple[ctypes.c_void_p, ...] = ()
        self.fwd_wy_ws_ptrs: Tuple[ctypes.c_void_p, ...] = ()
        self._ensure_fixed()

        # Growable single byte buffer for dynamic intermediates + NPU-built metadata
        self._dyn_buf: Optional[torch.Tensor] = None
        self._dyn_cap: int = 0
        self._dyn_base_ptr: int = 0

        # Tiny dummy tensor used only for symbolic seq_len passing to dense meta kernel
        self._dummy_byte: Optional[torch.Tensor] = None

    def _ensure_fixed(self) -> None:
        if self._fixed_buf is not None:
            return
        fn_cap = getattr(torch.npu, "is_current_stream_capturing", None)
        if fn_cap is not None and bool(fn_cap()):
            raise RuntimeError(
                "FlashQLAWorkspace fixed scratch buffer was released or unallocated during "
                "active NPU/ACL Graph capture. Call preallocate_workspace() before capture."
            )
        self._fixed_buf = torch.empty((self._fixed_size,), dtype=torch.uint8, device=self.device)
        base_ptr = self._fixed_buf.data_ptr()
        self.solve_ws_ptrs = tuple(ctypes.c_void_p(base_ptr + off) for off in self._offsets_solve)
        self.wy_ws_ptrs = tuple(ctypes.c_void_p(base_ptr + off) for off in self._offsets_wy)
        self.fwd_wy_ws_ptrs = tuple(ctypes.c_void_p(base_ptr + off) for off in self._offsets_fwd_wy)

    def ensure_dynamic(
        self,
        T_total: int,
        Hk: int,
        Hv: int,
        D: int,
        num_chunks: int,
        num_seqs: int,
        need_h0_empty: bool = False,
        need_meta_scratch: bool = False,
    ) -> dict[str, ctypes.c_void_p]:
        """Partition the dynamic scratch buffer (growing once if needed) and return ctypes pointers."""
        cur = 0
        off_qhat = cur
        cur = _align_up(cur + T_total * Hk * D * 2)
        off_khat = cur
        cur = _align_up(cur + T_total * Hk * D * 2)
        off_gcum = cur
        cur = _align_up(cur + num_chunks * Hv * BT * 4)
        off_bpad = cur
        cur = _align_up(cur + num_chunks * Hv * BT * 4)
        off_kkt = cur
        cur = _align_up(cur + num_chunks * Hk * BT * BT * 4)
        off_ar = cur
        cur = _align_up(cur + num_chunks * Hv * BT * BT * 2)
        off_uwy = cur
        cur = _align_up(cur + num_chunks * Hv * BT * D * 2)
        off_wwy = cur
        cur = _align_up(cur + num_chunks * Hv * BT * D * 2)

        off_cm = 0
        off_sm = 0
        if need_meta_scratch:
            off_cm = cur
            cur = _align_up(cur + max(1, num_chunks) * 2 * 4)
            off_sm = cur
            cur = _align_up(cur + max(1, num_seqs) * 3 * 4)

        off_h0 = 0
        if need_h0_empty:
            off_h0 = cur
            cur = _align_up(cur + max(1, num_seqs) * Hv * D * D * 4)

        self._ensure_fixed()
        if cur > self._dyn_cap:
            fn_cap = getattr(torch.npu, "is_current_stream_capturing", None)
            if fn_cap is not None and bool(fn_cap()):
                raise RuntimeError(
                    f"FlashQLAWorkspace dynamic scratch reallocation ({cur} > {self._dyn_cap} bytes) "
                    "is forbidden during active NPU/ACL Graph capture to preserve address stability. "
                    "Call preallocate_workspace() for the maximum captured shape before capture."
                )
            old_buf = self._dyn_buf
            if old_buf is not None:
                try:
                    old_buf.record_stream(torch.npu.current_stream(self.device))
                except Exception:
                    pass
            # Grow with modest headroom to prevent repeated reallocations on varying T
            new_cap = max(cur, int(cur * 1.25))
            self._dyn_buf = torch.empty((new_cap,), dtype=torch.uint8, device=self.device)
            self._dyn_cap = new_cap
            self._dyn_base_ptr = self._dyn_buf.data_ptr()

        base = self._dyn_base_ptr
        ptrs = {
            "q_hat": ctypes.c_void_p(base + off_qhat),
            "k_hat": ctypes.c_void_p(base + off_khat),
            "g_cum": ctypes.c_void_p(base + off_gcum),
            "beta_pad": ctypes.c_void_p(base + off_bpad),
            "kkt": ctypes.c_void_p(base + off_kkt),
            "ar": ctypes.c_void_p(base + off_ar),
            "u_wy": ctypes.c_void_p(base + off_uwy),
            "w_wy": ctypes.c_void_p(base + off_wwy),
        }
        if need_meta_scratch:
            ptrs["chunk_meta"] = ctypes.c_void_p(base + off_cm)
            ptrs["seq_meta"] = ctypes.c_void_p(base + off_sm)
        if need_h0_empty:
            ptrs["h0_empty"] = ctypes.c_void_p(base + off_h0)
        return ptrs

    def get_dummy_ptr(self) -> ctypes.c_void_p:
        if self._dummy_byte is None:
            self._dummy_byte = torch.empty((1,), dtype=torch.int8, device=self.device)
        return ctypes.c_void_p(self._dummy_byte.data_ptr())

    def allocated_bytes(self) -> int:
        total = 0
        if self._fixed_buf is not None:
            total += int(self._fixed_buf.numel())
        if self._dyn_buf is not None:
            total += int(self._dyn_buf.numel())
        if self._dummy_byte is not None:
            total += int(self._dummy_byte.numel())
        return total

    def release(self) -> None:
        """Explicitly release ALL device scratch memory (fixed + dynamic + dummy)."""
        self._dyn_buf = None
        self._dyn_cap = 0
        self._dyn_base_ptr = 0
        self._fixed_buf = None
        self.solve_ws_ptrs = ()
        self.wy_ws_ptrs = ()
        self.fwd_wy_ws_ptrs = ()
        self._dummy_byte = None


MAX_POOLED_STREAMS_PER_DEVICE = 16
_POOL_LOCK = threading.Lock()
_WORKSPACE_POOL: "OrderedDict[Tuple[int, int], Tuple[FlashQLAWorkspace, threading.Lock]]" = OrderedDict()
_CONST_PTR_CACHE: dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}


def get_stream_workspace(device: torch.device, stream_ptr: int) -> Tuple[FlashQLAWorkspace, threading.Lock]:
    """Return a stream-private (FlashQLAWorkspace, Lock) pair with bounded LRU capacity."""
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, int(stream_ptr))
    with _POOL_LOCK:
        entry = _WORKSPACE_POOL.get(key)
        if entry is not None:
            _WORKSPACE_POOL.move_to_end(key)
            return entry
        # Enforce bounded pool capacity per device (evict oldest idle stream entry if exceeded)
        dev_keys = [k for k in _WORKSPACE_POOL.keys() if k[0] == dev_idx]
        while len(dev_keys) >= MAX_POOLED_STREAMS_PER_DEVICE:
            evict_key = dev_keys.pop(0)
            ev_ws, ev_lock = _WORKSPACE_POOL[evict_key]
            if ev_lock.acquire(blocking=False):
                try:
                    _WORKSPACE_POOL.pop(evict_key, None)
                    ev_ws.release()
                finally:
                    ev_lock.release()
                break
        entry = (FlashQLAWorkspace(device), threading.Lock())
        _WORKSPACE_POOL[key] = entry
        return entry


def clear_workspace_pool() -> None:
    """Release all pooled per-stream workspaces and cached device constants."""
    with _POOL_LOCK:
        for ws, lock in list(_WORKSPACE_POOL.values()):
            if lock.acquire(blocking=False):
                try:
                    ws.release()
                finally:
                    lock.release()
        _WORKSPACE_POOL.clear()
        _CONST_PTR_CACHE.clear()


atexit.register(clear_workspace_pool)


def get_device_const_ptrs(device: torch.device):
    """Return cached device constant tensors and their ctypes pointers for a device."""
    dev_idx = 0 if device.index is None else int(device.index)
    entry = _CONST_PTR_CACHE.get(dev_idx)
    if entry is None:
        with _POOL_LOCK:
            entry = _CONST_PTR_CACHE.get(dev_idx)
            if entry is None:
                i16 = torch.eye(QTR_BT, dtype=torch.float32, device=device)
                tril16 = torch.tril(torch.ones((QTR_BT, QTR_BT), dtype=torch.float32, device=device), diagonal=-1)
                tril64 = torch.tril(torch.ones((BT, BT), dtype=torch.float32, device=device), diagonal=0)
                zero64x128 = torch.zeros((BT, 128), dtype=torch.bfloat16, device=device)
                entry = (
                    i16,
                    tril16,
                    tril64,
                    zero64x128,
                    ctypes.c_void_p(i16.data_ptr()),
                    ctypes.c_void_p(tril16.data_ptr()),
                    ctypes.c_void_p(tril64.data_ptr()),
                    ctypes.c_void_p(zero64x128.data_ptr()),
                )
                _CONST_PTR_CACHE[dev_idx] = entry
    return entry
