"""Shape-aware dispatch for FlashQLA-NPU and FLA-NPU on Ascend A3.

Dispatch rules are grounded in the verified 32-shape Ascend 910_9382 matrix and
measured vLLM-Ascend `causal_conv1d_fn + layout + GDN prefill` end-to-end timings:
  - Hard eligibility gates fall back to FLA-NPU for unsupported head dims (K/V != 128),
    non-divisible GVA ratios, non-BF16 / non-NPU inputs, >256 unprepared varlen seqs,
    or unsupported graph capture states.
  - When `mode="fla"`: always selects FLA-NPU (default safe vLLM-Ascend path).
  - When `mode="flashqla"`: selects FlashQLA whenever hard-eligible, falling back to
    FLA-NPU only on hard ineligibility.
  - When `mode="auto"`: selects FlashQLA across TP2/TP4, varlen, and short/medium TP1
    (preferring flat BSND conv1d `head_num=0` to avoid BNSD->BSND copies), while routing
    single-sequence TP1 long prefill (`Hv > 24` and `T >= 8192` with zero-copy BNSD
    conv1d available) to FLA-NPU BNSD.
  - Exact WY Context Parallel (`use_wy_cp`) is strictly opt-in (`enable_wy_cp=False` by
    default) and only activates on eligible single-sequence TP4 (`Hv <= 8`) long prefills
    (`T >= 16384`) outside graph capture.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from flashqla.compatibility import (
    check_flashqla_eligibility,
    is_current_stream_capturing,
)

NUM_AIC_A3 = 24
WY_CP_MIN_TOKENS = 16384
WY_CP_DEFAULT_SEGMENTS = 3


@dataclass(frozen=True)
class DispatchDecision:
    backend: str  # "flashqla" | "fla_npu_bnsd" | "fla_npu_bsnd"
    reason: str
    prefer_flat_conv: bool = False
    use_wy_cp: bool = False
    cp_segments: int = 1


def select_gdn_backend(
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    total_tokens: int,
    num_seqs: int,
    dtype: torch.dtype,
    device_type: str,
    mode: str = "auto",
    input_layout: str = "BSND",
    has_prepared_meta: bool = False,
    can_use_bnsd_conv: bool = False,
    allow_graph_capture: bool = False,
    is_capturing: Optional[bool] = None,
    enable_wy_cp: bool = False,
    wy_cp_min_tokens: int = WY_CP_MIN_TOKENS,
    wy_cp_segments: int = WY_CP_DEFAULT_SEGMENTS,
) -> DispatchDecision:
    """Decide backend, conv layout preference, and opt-in WY-CP for a GDN prefill step."""
    norm_mode = (mode or "fla").strip().lower()
    if norm_mode not in ("fla", "flashqla", "auto"):
        return DispatchDecision(
            backend="fla_npu_bnsd" if can_use_bnsd_conv else "fla_npu_bsnd",
            reason=f"unknown_mode_{norm_mode}_fallback_fla",
        )

    if norm_mode == "fla":
        return DispatchDecision(
            backend="fla_npu_bnsd" if can_use_bnsd_conv else "fla_npu_bsnd",
            reason="explicit_mode_fla",
        )

    capturing = is_current_stream_capturing() if is_capturing is None else bool(is_capturing)
    elig = check_flashqla_eligibility(
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        dtype=dtype,
        device_type=device_type,
        num_seqs=num_seqs,
        has_prepared_meta=has_prepared_meta,
        total_tokens=total_tokens,
        allow_graph_capture=allow_graph_capture,
        is_capturing=capturing,
    )
    if not elig.eligible:
        return DispatchDecision(
            backend="fla_npu_bnsd" if can_use_bnsd_conv else "fla_npu_bsnd",
            reason=f"ineligible_{elig.reason}",
        )

    has_bnsd = (input_layout.upper() == "BNSD" or can_use_bnsd_conv)
    if norm_mode == "auto" and has_bnsd:
        # 1. Small chunks (< 1536 tokens) when zero-copy BNSD conv1d is available:
        #    Measured Qwen3.5-4B TP2 E2E (mb=512/1024) & 24L/30L _forward_core show that below
        #    ~1536 tokens the 5-kernel ctypes host-queue flush cost offsets the small device win.
        #    At T >= 1536 (mb=2048/4096/8192/unchunked), Packed Zero-Copy delivers consistent wins.
        if total_tokens < 1536:
            return DispatchDecision(
                backend="fla_npu_bnsd",
                reason=f"auto_small_chunk_bnsd_Hv{num_v_heads}_T{total_tokens}",
            )
        # 2. TP4 (Hv <= 8) small single-seq chunks (< 2048): low head occupancy favors FLA BNSD;
        #    at T >= 2048 Packed Zero-Copy FlashQLA flips to -5.5%..-8.2% win in _forward_core.
        if num_v_heads <= 8 and num_seqs == 1 and total_tokens < 2048:
            return DispatchDecision(
                backend="fla_npu_bnsd",
                reason=f"auto_tp4_small_chunk_bnsd_Hv{num_v_heads}_T{total_tokens}",
            )
        # 3. TP1 (Hv > 24, 2-wave on 24 AIC) long single-seq (>= 8192): route to FLA-NPU BNSD.
        if num_v_heads > NUM_AIC_A3 and num_seqs == 1 and total_tokens >= 8192:
            return DispatchDecision(
                backend="fla_npu_bnsd",
                reason=f"auto_tp1_2wave_bnsd_Hv{num_v_heads}_T{total_tokens}",
            )

    # Opt-in exact WY-CP for TP4 (Hv <= 8) long single-sequence prefills.
    use_cp = (
        bool(enable_wy_cp)
        and not capturing
        and num_seqs == 1
        and num_v_heads <= 8
        and total_tokens >= int(wy_cp_min_tokens)
        and (total_tokens // 64) >= int(wy_cp_segments)
    )
    if use_cp:
        return DispatchDecision(
            backend="flashqla",
            reason=f"{norm_mode}_flashqla_wy_cp_P{wy_cp_segments}_Hv{num_v_heads}_T{total_tokens}",
            prefer_flat_conv=True,
            use_wy_cp=True,
            cp_segments=int(wy_cp_segments),
        )

    return DispatchDecision(
        backend="flashqla",
        reason=f"{norm_mode}_flashqla_Hk{num_k_heads}_Hv{num_v_heads}_T{total_tokens}_N{num_seqs}",
        prefer_flat_conv=True,
    )


__all__ = [
    "NUM_AIC_A3",
    "WY_CP_MIN_TOKENS",
    "WY_CP_DEFAULT_SEGMENTS",
    "DispatchDecision",
    "select_gdn_backend",
]
