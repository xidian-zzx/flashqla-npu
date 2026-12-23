"""Environment, hardware, dtype, and NPU Graph capture compatibility checks for FlashQLA-NPU."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch


SUPPORTED_HEAD_DIM = 128
MAX_NPU_VARLEN_SEQS = 256
SUPPORTED_SOC_PREFIXES = ("Ascend910_9382",)


@dataclass(frozen=True)
class EligibilityResult:
    eligible: bool
    reason: str


def is_npu_available() -> bool:
    return hasattr(torch, "npu") and bool(torch.npu.is_available())


@lru_cache(maxsize=1)
def is_tilelang_available() -> bool:
    try:
        import tilelang  # noqa: F401
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def get_npu_device_name() -> Optional[str]:
    if not is_npu_available():
        return None
    try:
        return str(torch.npu.get_device_name(torch.npu.current_device()))
    except Exception:
        return None


def is_supported_ascend_soc() -> bool:
    name = get_npu_device_name()
    if not name:
        return False
    return any(name.startswith(prefix) for prefix in SUPPORTED_SOC_PREFIXES)


def is_current_stream_capturing(device: Optional[torch.device] = None) -> bool:
    """Return True if the current NPU stream is actively recording an ACL/NPU Graph."""
    if not is_npu_available():
        return False
    fn = getattr(torch.npu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def check_flashqla_eligibility(
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    dtype: torch.dtype,
    device_type: str,
    num_seqs: int = 1,
    has_prepared_meta: bool = False,
    total_tokens: int = 1,
    allow_graph_capture: bool = False,
    is_capturing: bool = False,
) -> EligibilityResult:
    """Check all hard constraints required to run FlashQLA-NPU safely."""
    if not is_tilelang_available():
        return EligibilityResult(False, "tilelang_unavailable")
    if device_type != "npu" or not is_npu_available():
        return EligibilityResult(False, f"non_npu_device_{device_type}")
    if not is_supported_ascend_soc():
        return EligibilityResult(False, f"unsupported_soc_{get_npu_device_name()}")
    if total_tokens <= 0 or num_seqs <= 0:
        return EligibilityResult(False, f"empty_batch_T{total_tokens}_N{num_seqs}")
    if dtype != torch.bfloat16:
        return EligibilityResult(False, f"unsupported_dtype_{dtype}")
    if head_k_dim != SUPPORTED_HEAD_DIM or head_v_dim != SUPPORTED_HEAD_DIM:
        return EligibilityResult(False, f"unsupported_head_dim_K{head_k_dim}_V{head_v_dim}")
    if num_k_heads <= 0 or num_v_heads <= 0 or (num_v_heads % num_k_heads) != 0:
        return EligibilityResult(False, f"unsupported_gva_Hk{num_k_heads}_Hv{num_v_heads}")
    if not has_prepared_meta and num_seqs > MAX_NPU_VARLEN_SEQS:
        return EligibilityResult(False, f"varlen_seqs_{num_seqs}_gt_{MAX_NPU_VARLEN_SEQS}")
    if is_capturing and not allow_graph_capture:
        return EligibilityResult(False, "acl_graph_capture_unsupported_fallback")
    return EligibilityResult(True, "eligible")


def get_environment_report() -> dict:
    """Return a structured dictionary summarizing FlashQLA runtime compatibility."""
    report = {
        "torch_version": torch.__version__,
        "npu_available": is_npu_available(),
        "device_name": get_npu_device_name(),
        "supported_soc": is_supported_ascend_soc(),
        "tilelang_available": is_tilelang_available(),
        "supported_head_dim": SUPPORTED_HEAD_DIM,
        "max_npu_varlen_seqs": MAX_NPU_VARLEN_SEQS,
    }
    try:
        import torch_npu
        report["torch_npu_version"] = getattr(torch_npu, "__version__", "unknown")
    except Exception:
        report["torch_npu_version"] = None
    try:
        import tilelang
        report["tilelang_version"] = getattr(tilelang, "__version__", "unknown")
    except Exception:
        report["tilelang_version"] = None
    return report
