"""Production runtime execution engine for FlashQLA-NPU.

Handles:
  - Compacting empty segments (`keep_meta`) from vLLM V1 continuous batching.
  - Step-scoped `PreparedMetadata` sharing across all GDN layers of a forward step.
  - Stream/device-isolated `FlashQLAWorkspace` execution via direct ctypes launch.
  - Optional opt-in exact WY Context Parallel (`use_wy_cp=True`).
"""

from typing import Optional, Sequence, Tuple

import torch

from flashqla._kernels.cp_kernels import run_wy_cp
from flashqla._kernels.fused_kernels import run_flashqla_v02_fused
from flashqla.metadata import PreparedMetadata, get_or_build_step_metadata
from flashqla.workspace import FlashQLAWorkspace


def unpack_qkv_views(
    mixed_qkv: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    q_offset: Optional[int] = None,
    k_offset: Optional[int] = None,
    v_offset: Optional[int] = None,
    row_stride: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly zero-copy 4D BSND strided views `(q, k, v)` over a packed `mixed_qkv` buffer.

    Accepts:
      - 2D `[T, row_stride_or_dim]` (returns `[1, T, H, D]` views)
      - 3D `[B, T, row_stride_or_dim]` (returns `[B, T, H, D]` views) or `[T, H_stride, D]`
      - 4D `[B, T, H_stride, D]`

    Explicit `q_offset`, `k_offset`, `v_offset` (in elements relative to each token row start)
    and `row_stride` (in elements between consecutive tokens) are supported. Never copies data.
    """
    q_dim = int(num_k_heads) * int(head_k_dim)
    k_dim = int(num_k_heads) * int(head_k_dim)
    v_dim = int(num_v_heads) * int(head_v_dim)

    q_off = 0 if q_offset is None else int(q_offset)
    k_off = q_dim if k_offset is None else int(k_offset)
    v_off = (q_dim + k_dim) if v_offset is None else int(v_offset)
    if q_off < 0 or k_off < 0 or v_off < 0:
        raise ValueError(f"Offsets must be non-negative: q={q_off}, k={k_off}, v={v_off}")

    if mixed_qkv.ndim == 2:
        B, T_len = 1, int(mixed_qkv.shape[0])
        if mixed_qkv.stride(1) != 1:
            raise ValueError(f"Expected contiguous last dim for 2D mixed_qkv, got stride={mixed_qkv.stride()}")
        r_stride = int(mixed_qkv.stride(0)) if row_stride is None else int(row_stride)
        b_stride = T_len * r_stride
        row_width = int(mixed_qkv.shape[1])
    elif mixed_qkv.ndim == 3:
        if (
            head_k_dim == head_v_dim
            and mixed_qkv.shape[2] == head_k_dim
            and mixed_qkv.stride(2) == 1
            and mixed_qkv.stride(1) == head_k_dim
            and (row_stride is None or row_stride == mixed_qkv.stride(0))
            and mixed_qkv.shape[1] * head_k_dim >= max(q_off + q_dim, k_off + k_dim, v_off + v_dim)
        ):
            B, T_len = 1, int(mixed_qkv.shape[0])
            r_stride = int(mixed_qkv.stride(0)) if row_stride is None else int(row_stride)
            b_stride = T_len * r_stride
            row_width = int(mixed_qkv.shape[1]) * int(mixed_qkv.shape[2])
        else:
            B, T_len = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
            if mixed_qkv.stride(2) != 1:
                raise ValueError(f"Expected contiguous last dim for 3D mixed_qkv, got stride={mixed_qkv.stride()}")
            r_stride = int(mixed_qkv.stride(1)) if row_stride is None else int(row_stride)
            b_stride = int(mixed_qkv.stride(0))
            row_width = int(mixed_qkv.shape[2])
    elif mixed_qkv.ndim == 4:
        B, T_len = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
        if mixed_qkv.stride(3) != 1 or mixed_qkv.stride(2) != head_k_dim:
            raise ValueError(f"Unsupported 4D mixed_qkv stride={mixed_qkv.stride()}")
        r_stride = int(mixed_qkv.stride(1)) if row_stride is None else int(row_stride)
        b_stride = int(mixed_qkv.stride(0))
        row_width = int(mixed_qkv.shape[2]) * int(mixed_qkv.shape[3])
    else:
        raise ValueError(f"Expected 2D/3D/4D mixed_qkv, got shape={tuple(mixed_qkv.shape)}")

    min_end = max(q_off + q_dim, k_off + k_dim, v_off + v_dim)
    if r_stride < min_end:
        raise ValueError(f"row_stride ({r_stride}) < required QKV extent ({min_end})")
    if row_stride is None and row_width < min_end:
        raise ValueError(f"mixed_qkv row width ({row_width}) < required QKV extent ({min_end})")

    base_off = int(mixed_qkv.storage_offset())
    q_view = torch.as_strided(
        mixed_qkv,
        size=(B, T_len, int(num_k_heads), int(head_k_dim)),
        stride=(b_stride, r_stride, int(head_k_dim), 1),
        storage_offset=base_off + q_off,
    )
    k_view = torch.as_strided(
        mixed_qkv,
        size=(B, T_len, int(num_k_heads), int(head_k_dim)),
        stride=(b_stride, r_stride, int(head_k_dim), 1),
        storage_offset=base_off + k_off,
    )
    v_view = torch.as_strided(
        mixed_qkv,
        size=(B, T_len, int(num_v_heads), int(head_v_dim)),
        stride=(b_stride, r_stride, int(head_v_dim), 1),
        storage_offset=base_off + v_off,
    )
    return q_view, k_view, v_view


def execute_flashqla_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_host: Optional[Sequence[int]] = None,
    keep_meta: Optional[torch.Tensor] = None,
    cu_seqlens_kern: Optional[Sequence[int]] = None,
    use_qk_l2norm: bool = True,
    state_v_first: bool = True,
    prepared_meta: Optional[PreparedMetadata] = None,
    step_owner: Optional[object] = None,
    workspace: Optional[FlashQLAWorkspace] = None,
    use_wy_cp: bool = False,
    cp_segments: int = 3,
    require_zero_copy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Execute FlashQLA-NPU GDN prefill on BSND inputs `[B, T, H, D]`.

    If `keep_meta` is supplied (vLLM-Ascend empty-segment compaction):
      - Runs FlashQLA strictly on the compacted non-empty sequences (`cu_seqlens_kern`
        and `initial_state[keep_meta]`).
      - Restores `full_final_state` by preserving untouched initial states for empty
        segments and scattering updated states into `keep_meta` slots.
    """
    B, T_len, Hk, K = q.shape
    dev = q.device
    if scale is None:
        scale = K ** -0.5

    # Handle empty-segment compaction from vLLM V1 continuous batching
    eff_cu_host = cu_seqlens_host
    eff_cu_dev = cu_seqlens
    eff_initial_state = initial_state

    if keep_meta is not None:
        if cu_seqlens_kern is None:
            raise ValueError("cu_seqlens_kern must be provided whenever keep_meta is set")
        eff_cu_host = cu_seqlens_kern
        eff_cu_dev = None
        if initial_state is not None:
            eff_initial_state = initial_state[keep_meta].contiguous()
        # Degenerate case: all prefill segments were empty (total tokens == 0)
        if len(eff_cu_host) <= 1 or int(eff_cu_host[-1]) == 0:
            Hv = v.shape[2]
            V = v.shape[3]
            out_empty = torch.empty((B, T_len, Hv, V), dtype=v.dtype, device=dev)
            if initial_state is not None:
                return out_empty, initial_state.clone()
            n_st = int(keep_meta.shape[0]) if keep_meta.dtype == torch.bool else 0
            st_shape = (n_st, Hv, V, K) if state_v_first else (n_st, Hv, K, V)
            return out_empty, torch.zeros(st_shape, dtype=torch.float32, device=dev)

    # Opt-in exact WY Context Parallel path (single sequence, TP4 long prefill)
    if use_wy_cp and B == 1 and (eff_cu_host is None or len(eff_cu_host) == 2):
        h0_cp = eff_initial_state
        if h0_cp is not None and not state_v_first:
            h0_cp = h0_cp.transpose(-1, -2).contiguous()
        out, ht_vf = run_wy_cp(
            q,
            k,
            v,
            g,
            beta,
            initial_state=h0_cp,
            parts=int(cp_segments),
            use_qk_l2norm=use_qk_l2norm,
        )
        final_state = ht_vf if state_v_first else ht_vf.transpose(-1, -2).contiguous()
        if keep_meta is not None and initial_state is not None:
            full_final_state = initial_state.clone()
            full_final_state[keep_meta] = final_state.to(initial_state.dtype)
            final_state = full_final_state
        return out, final_state

    # Resolve step-scoped PreparedMetadata when step_owner + host cu_seqlens are available
    resolved_meta = prepared_meta
    if resolved_meta is None and step_owner is not None and eff_cu_host is not None:
        resolved_meta = get_or_build_step_metadata(
            step_owner,
            T_len=T_len,
            device=dev,
            cu_seqlens_host=eff_cu_host,
            B=B,
        )

    out, final_state = run_flashqla_v02_fused(
        q,
        k,
        v,
        g,
        beta,
        scale=scale,
        initial_state=eff_initial_state,
        cu_seqlens=eff_cu_dev,
        use_qk_l2norm=use_qk_l2norm,
        state_v_first=state_v_first,
        cu_seqlens_host=list(eff_cu_host) if (eff_cu_host is not None and resolved_meta is None) else None,
        prepared_meta=resolved_meta,
        workspace=workspace,
        require_zero_copy=require_zero_copy,
    )

    if keep_meta is not None and initial_state is not None:
        full_final_state = initial_state.clone()
        full_final_state[keep_meta] = final_state.to(initial_state.dtype)
        final_state = full_final_state

    return out, final_state


def execute_flashqla_prefill_packed(
    mixed_qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int = 128,
    head_v_dim: int = 128,
    q_offset: Optional[int] = None,
    k_offset: Optional[int] = None,
    v_offset: Optional[int] = None,
    row_stride: Optional[int] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_host: Optional[Sequence[int]] = None,
    keep_meta: Optional[torch.Tensor] = None,
    cu_seqlens_kern: Optional[Sequence[int]] = None,
    use_qk_l2norm: bool = True,
    state_v_first: bool = True,
    prepared_meta: Optional[PreparedMetadata] = None,
    step_owner: Optional[object] = None,
    workspace: Optional[FlashQLAWorkspace] = None,
    use_wy_cp: bool = False,
    cp_segments: int = 3,
    require_zero_copy: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy packed QKV execution entry point consuming native `mixed_qkv` buffer directly."""
    if use_wy_cp:
        q_v, k_v, v_v = unpack_qkv_views(
            mixed_qkv,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            q_offset=q_offset,
            k_offset=k_offset,
            v_offset=v_offset,
            row_stride=row_stride,
        )
        return execute_flashqla_prefill(
            q_v, k_v, v_v, g, beta,
            scale=scale, initial_state=initial_state, cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host, keep_meta=keep_meta, cu_seqlens_kern=cu_seqlens_kern,
            use_qk_l2norm=use_qk_l2norm, state_v_first=state_v_first,
            prepared_meta=prepared_meta, step_owner=step_owner, workspace=workspace,
            use_wy_cp=use_wy_cp, cp_segments=cp_segments, require_zero_copy=require_zero_copy,
        )

    Hk, Hv, K, V = int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    q_dim, k_dim, v_dim = Hk * K, Hk * K, Hv * V
    q_off = 0 if q_offset is None else int(q_offset)
    k_off = q_dim if k_offset is None else int(k_offset)
    v_off = (q_dim + k_dim) if v_offset is None else int(v_offset)
    if q_off < 0 or k_off < 0 or v_off < 0:
        raise ValueError(f"Offsets must be non-negative: q={q_off}, k={k_off}, v={v_off}")

    if mixed_qkv.ndim == 2:
        B, T_len = 1, int(mixed_qkv.shape[0])
        if mixed_qkv.stride(1) != 1:
            raise ValueError(f"Expected contiguous last dim for 2D mixed_qkv, got stride={mixed_qkv.stride()}")
        r_stride = int(mixed_qkv.stride(0)) if row_stride is None else int(row_stride)
        row_width = int(mixed_qkv.shape[1])
    elif mixed_qkv.ndim == 3 and K == V and mixed_qkv.shape[2] == K and mixed_qkv.stride(2) == 1 and mixed_qkv.stride(1) == K:
        B, T_len = 1, int(mixed_qkv.shape[0])
        r_stride = int(mixed_qkv.stride(0)) if row_stride is None else int(row_stride)
        row_width = int(mixed_qkv.shape[1]) * K
    elif mixed_qkv.ndim == 3:
        B, T_len = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
        if mixed_qkv.stride(2) != 1:
            raise ValueError(f"Expected contiguous last dim for 3D mixed_qkv, got stride={mixed_qkv.stride()}")
        r_stride = int(mixed_qkv.stride(1)) if row_stride is None else int(row_stride)
        if B > 1 and T_len > 0 and mixed_qkv.stride(0) != T_len * r_stride:
            raise ValueError(f"Non-flat batch stride for 3D mixed_qkv: stride={mixed_qkv.stride()}")
        row_width = int(mixed_qkv.shape[2])
    elif mixed_qkv.ndim == 4:
        B, T_len = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])
        if mixed_qkv.stride(3) != 1 or mixed_qkv.stride(2) != K:
            raise ValueError(f"Unsupported 4D mixed_qkv stride={mixed_qkv.stride()}")
        r_stride = int(mixed_qkv.stride(1)) if row_stride is None else int(row_stride)
        if B > 1 and T_len > 0 and mixed_qkv.stride(0) != T_len * r_stride:
            raise ValueError(f"Non-flat batch stride for 4D mixed_qkv: stride={mixed_qkv.stride()}")
        row_width = int(mixed_qkv.shape[2]) * int(mixed_qkv.shape[3])
    else:
        raise ValueError(f"Expected 2D/3D/4D mixed_qkv, got shape={tuple(mixed_qkv.shape)}")

    min_end = max(q_off + q_dim, k_off + k_dim, v_off + v_dim)
    if r_stride < min_end or (row_stride is None and row_width < min_end):
        raise ValueError(f"row_stride/width ({r_stride}/{row_width}) < required QKV extent ({min_end})")

    dev = mixed_qkv.device
    if scale is None:
        scale = K ** -0.5

    eff_cu_host = cu_seqlens_host
    eff_cu_dev = cu_seqlens
    eff_initial_state = initial_state
    if keep_meta is not None:
        if cu_seqlens_kern is None:
            raise ValueError("cu_seqlens_kern must be provided whenever keep_meta is set")
        eff_cu_host = cu_seqlens_kern
        eff_cu_dev = None
        if initial_state is not None:
            eff_initial_state = initial_state[keep_meta].contiguous()
        if len(eff_cu_host) <= 1 or int(eff_cu_host[-1]) == 0:
            out_empty = torch.empty((B, T_len, Hv, V), dtype=mixed_qkv.dtype, device=dev)
            if initial_state is not None:
                return out_empty, initial_state.clone()
            n_st = int(keep_meta.shape[0]) if keep_meta.dtype == torch.bool else 0
            st_shape = (n_st, Hv, V, K) if state_v_first else (n_st, Hv, K, V)
            return out_empty, torch.zeros(st_shape, dtype=torch.float32, device=dev)

    resolved_meta = prepared_meta
    if resolved_meta is None and step_owner is not None and eff_cu_host is not None:
        resolved_meta = get_or_build_step_metadata(
            step_owner, T_len=T_len, device=dev, cu_seqlens_host=eff_cu_host, B=B,
        )

    out, final_state = run_flashqla_v02_fused(
        mixed_qkv, mixed_qkv, mixed_qkv, g, beta,
        scale=scale,
        initial_state=eff_initial_state,
        cu_seqlens=eff_cu_dev,
        use_qk_l2norm=use_qk_l2norm,
        state_v_first=state_v_first,
        cu_seqlens_host=list(eff_cu_host) if (eff_cu_host is not None and resolved_meta is None) else None,
        prepared_meta=resolved_meta,
        workspace=workspace,
        require_zero_copy=require_zero_copy,
        packed_qkv=mixed_qkv,
        packed_spec=(B, T_len, Hk, Hv, K, V, q_off, k_off, v_off, r_stride),
    )
    if keep_meta is not None and initial_state is not None:
        full_final_state = initial_state.clone()
        full_final_state[keep_meta] = final_state.to(initial_state.dtype)
        final_state = full_final_state
    return out, final_state


__all__ = [
    "unpack_qkv_views",
    "execute_flashqla_prefill",
    "execute_flashqla_prefill_packed",
]
