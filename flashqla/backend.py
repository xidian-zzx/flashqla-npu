"""Unified production backend API for FlashQLA-NPU and vLLM-Ascend integration."""

from typing import Callable, Optional, Sequence, Tuple

import torch

from flashqla.dispatch import DispatchDecision, select_gdn_backend
from flashqla.metadata import PreparedMetadata
from flashqla.runtime import execute_flashqla_prefill, execute_flashqla_prefill_packed, unpack_qkv_views
from flashqla.workspace import FlashQLAWorkspace


def chunk_gated_delta_rule_flashqla(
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
    mode: str = "auto",
    input_layout: str = "BSND",
    allow_graph_capture: bool = False,
    enable_wy_cp: bool = False,
    require_zero_copy: bool = False,
    fallback_fn: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unified GDN prefill entry point with shape-aware dispatch and safe FLA fallback.

    Args:
        q, k: `[B, T, Hk, Dk]` BF16 tensors (BSND views or contiguous).
        v:    `[B, T, Hv, Dv]` BF16 tensor.
        g:    `[B, T, Hv]` FP32 log-decay gate (<= 0).
        beta: `[B, T, Hv]` BF16/FP32 post-sigmoid update gate in (0, 1).
        initial_state: Optional `[N, Hv, Dv, Dk]` (if `state_v_first=True`) or `[N, Hv, Dk, Dv]`.
        mode: `"auto"` | `"flashqla"` | `"fla"`.
        fallback_fn: Optional callable invoked when dispatch chooses FLA-NPU. If None and
            FLA-NPU is selected, uses `fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd`.
    """
    if q.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, H, D] inputs, got q={tuple(q.shape)}, v={tuple(v.shape)}")
    B, T_len, Hk, K = q.shape
    _, _, Hv, V = v.shape

    eff_cu_host = cu_seqlens_kern if (keep_meta is not None and cu_seqlens_kern is not None) else cu_seqlens_host
    if eff_cu_host is not None:
        num_seqs = max(0, len(eff_cu_host) - 1)
    elif cu_seqlens is not None:
        num_seqs = max(0, int(cu_seqlens.numel()) - 1)
    else:
        num_seqs = B

    decision: DispatchDecision = select_gdn_backend(
        num_k_heads=Hk,
        num_v_heads=Hv,
        head_k_dim=K,
        head_v_dim=V,
        total_tokens=B * T_len,
        num_seqs=num_seqs,
        dtype=q.dtype,
        device_type=q.device.type,
        mode=mode,
        input_layout=input_layout,
        has_prepared_meta=(prepared_meta is not None or eff_cu_host is not None),
        can_use_bnsd_conv=(input_layout.upper() == "BNSD"),
        allow_graph_capture=allow_graph_capture,
        enable_wy_cp=enable_wy_cp,
    )

    if decision.backend == "flashqla":
        return execute_flashqla_prefill(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            keep_meta=keep_meta,
            cu_seqlens_kern=cu_seqlens_kern,
            use_qk_l2norm=use_qk_l2norm,
            state_v_first=state_v_first,
            prepared_meta=prepared_meta,
            step_owner=step_owner,
            workspace=workspace,
            use_wy_cp=decision.use_wy_cp,
            cp_segments=decision.cp_segments,
            require_zero_copy=require_zero_copy,
        )

    if fallback_fn is not None:
        return fallback_fn()

    # Built-in FLA-NPU fallback when no custom fallback_fn is supplied
    from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd

    head_first = tuple(x.transpose(1, 2) for x in (q, k, v))
    if all(x.is_contiguous() for x in head_first):
        q_f, k_f, v_f = head_first
        layout = "BNSD"
    else:
        q_f, k_f, v_f = (x.contiguous() for x in (q, k, v))
        layout = "BSND"

    g_f = g.to(torch.float32).contiguous()
    b_f = beta.to(v_f.dtype).contiguous()
    h0_f = initial_state.contiguous() if initial_state is not None else None
    if keep_meta is not None and h0_f is not None:
        h0_kern = h0_f[keep_meta]
    else:
        h0_kern = h0_f

    if eff_cu_host is not None:
        cu_list = tuple(int(x) for x in eff_cu_host)
    elif cu_seqlens is not None:
        cu_list = tuple(int(x) for x in cu_seqlens.detach().cpu().tolist())
    else:
        cu_list = tuple(i * T_len for i in range(B + 1))

    chunk_indices = []
    for s in range(len(cu_list) - 1):
        n_c = (cu_list[s + 1] - cu_list[s] + 63) // 64
        for c in range(n_c):
            chunk_indices.extend((s, c))

    out, final_state, *_ = chunk_gated_delta_rule_fwd(
        q_f,
        k_f,
        v_f,
        g_f,
        b_f,
        initial_state=h0_kern,
        output_final_state=True,
        chunk_size=64,
        cu_seqlens=cu_list,
        chunk_indices=tuple(chunk_indices),
        scale=K ** -0.5 if scale is None else scale,
        layout=layout,
        use_exp2=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        disable_recompute=False,
        state_v_first=state_v_first,
    )
    if keep_meta is not None and h0_f is not None:
        full_st = h0_f.clone()
        full_st[keep_meta] = final_state.to(h0_f.dtype)
        final_state = full_st
    return out, final_state


def chunk_gated_delta_rule_flashqla_packed(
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
    mode: str = "auto",
    allow_graph_capture: bool = False,
    enable_wy_cp: bool = False,
    require_zero_copy: bool = True,
    fallback_fn: Optional[Callable[..., Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy Packed QKV entry point consuming a native flat/strided `mixed_qkv` buffer."""
    if mixed_qkv.ndim == 2:
        B, T_len = 1, int(mixed_qkv.shape[0])
    elif mixed_qkv.ndim == 3 and head_k_dim == head_v_dim and mixed_qkv.shape[2] == head_k_dim and mixed_qkv.stride(1) == head_k_dim:
        B, T_len = 1, int(mixed_qkv.shape[0])
    else:
        B, T_len = int(mixed_qkv.shape[0]), int(mixed_qkv.shape[1])

    eff_cu_host = cu_seqlens_kern if (keep_meta is not None and cu_seqlens_kern is not None) else cu_seqlens_host
    if eff_cu_host is not None:
        num_seqs = max(0, len(eff_cu_host) - 1)
    elif cu_seqlens is not None:
        num_seqs = max(0, int(cu_seqlens.numel()) - 1)
    else:
        num_seqs = B

    decision: DispatchDecision = select_gdn_backend(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        total_tokens=B * T_len,
        num_seqs=num_seqs,
        dtype=mixed_qkv.dtype,
        device_type=mixed_qkv.device.type,
        mode=mode,
        input_layout="BSND",
        has_prepared_meta=(prepared_meta is not None or eff_cu_host is not None),
        can_use_bnsd_conv=False,
        allow_graph_capture=allow_graph_capture,
        enable_wy_cp=enable_wy_cp,
    )
    if decision.backend == "flashqla":
        return execute_flashqla_prefill_packed(
            mixed_qkv,
            g,
            beta,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            q_offset=q_offset,
            k_offset=k_offset,
            v_offset=v_offset,
            row_stride=row_stride,
            scale=scale,
            initial_state=initial_state,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            keep_meta=keep_meta,
            cu_seqlens_kern=cu_seqlens_kern,
            use_qk_l2norm=use_qk_l2norm,
            state_v_first=state_v_first,
            prepared_meta=prepared_meta,
            step_owner=step_owner,
            workspace=workspace,
            use_wy_cp=decision.use_wy_cp,
            cp_segments=decision.cp_segments,
            require_zero_copy=require_zero_copy,
        )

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
    return chunk_gated_delta_rule_flashqla(
        q_v, k_v, v_v, g, beta,
        scale=scale, initial_state=initial_state, cu_seqlens=cu_seqlens,
        cu_seqlens_host=cu_seqlens_host, keep_meta=keep_meta, cu_seqlens_kern=cu_seqlens_kern,
        use_qk_l2norm=use_qk_l2norm, state_v_first=state_v_first,
        prepared_meta=prepared_meta, step_owner=step_owner, workspace=workspace,
        mode="fla", input_layout="BSND", allow_graph_capture=allow_graph_capture,
        enable_wy_cp=False, fallback_fn=fallback_fn,
    )


__all__ = [
    "chunk_gated_delta_rule_flashqla",
    "chunk_gated_delta_rule_flashqla_packed",
]
