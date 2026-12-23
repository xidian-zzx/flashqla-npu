"""FlashQLA-NPU: Production Gated DeltaNet Prefill backend for Huawei Ascend A3."""

from flashqla.backend import (
    chunk_gated_delta_rule_flashqla,
    chunk_gated_delta_rule_flashqla_packed,
)
from flashqla.compatibility import (
    EligibilityResult,
    check_flashqla_eligibility,
    get_environment_report,
    is_current_stream_capturing,
    is_npu_available,
    is_supported_ascend_soc,
    is_tilelang_available,
)
from flashqla.dispatch import DispatchDecision, select_gdn_backend
from flashqla.metadata import (
    PreparedMetadata,
    get_or_build_step_metadata,
    prepare_flashqla_metadata,
)
from flashqla.runtime import (
    execute_flashqla_prefill,
    execute_flashqla_prefill_packed,
    unpack_qkv_views,
)
from flashqla.workspace import (
    FlashQLAWorkspace,
    get_stream_workspace,
    preallocate_workspace,
    release_stream_workspaces,
    workspace_stats,
)

__version__ = "0.2.0rc2"

__all__ = [
    "__version__",
    "DispatchDecision",
    "EligibilityResult",
    "FlashQLAWorkspace",
    "PreparedMetadata",
    "check_flashqla_eligibility",
    "chunk_gated_delta_rule_flashqla",
    "chunk_gated_delta_rule_flashqla_packed",
    "execute_flashqla_prefill",
    "execute_flashqla_prefill_packed",
    "unpack_qkv_views",
    "get_environment_report",
    "get_or_build_step_metadata",
    "get_stream_workspace",
    "is_current_stream_capturing",
    "is_npu_available",
    "is_supported_ascend_soc",
    "is_tilelang_available",
    "preallocate_workspace",
    "prepare_flashqla_metadata",
    "release_stream_workspaces",
    "select_gdn_backend",
    "workspace_stats",
]
