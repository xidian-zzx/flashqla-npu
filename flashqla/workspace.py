"""Stream- and device-isolated scratch workspace pool for FlashQLA-NPU.

Design invariants:
  1. Scratch workspaces are strictly isolated per (device_index, stream_ptr) with a
     per-entry re-entrant lock, preventing cross-stream and cross-device data corruption.
  2. Outputs (o_out, final_state) are never aliased to scratch buffers.
  3. Workspaces grow lazily and can be explicitly released between memory-pressure
     phases or engine teardown via `release_stream_workspaces()`.
  4. When running under NPU/ACL Graph capture, callers may pre-allocate a dedicated
     `FlashQLAWorkspace` (via `ensure_dynamic(...)`) before capture so zero allocator
     calls occur inside the captured graph.
"""

from typing import Dict, Optional, Tuple

import torch

from flashqla._kernels.runtime_kernels import (
    FlashQLAWorkspace,
    _POOL_LOCK,
    _WORKSPACE_POOL,
    clear_workspace_pool,
    get_stream_workspace,
)


def preallocate_workspace(
    *,
    T_total: int,
    Hk: int,
    Hv: int,
    D: int = 128,
    num_chunks: int,
    num_seqs: int,
    device: torch.device,
    stream_ptr: Optional[int] = None,
    need_h0_empty: bool = True,
    need_meta_scratch: bool = True,
) -> FlashQLAWorkspace:
    """Pre-allocate (or grow) the stream workspace for a given shape before graph capture."""
    dev = torch.device(device)
    if stream_ptr is None:
        stream_ptr = int(torch.npu.current_stream(dev).npu_stream)
    ws, lock = get_stream_workspace(dev, stream_ptr)
    with lock:
        ws.ensure_dynamic(
            T_total=T_total,
            Hk=Hk,
            Hv=Hv,
            D=D,
            num_chunks=num_chunks,
            num_seqs=num_seqs,
            need_h0_empty=need_h0_empty,
            need_meta_scratch=need_meta_scratch,
        )
    return ws


def release_stream_workspaces(device: Optional[torch.device] = None) -> int:
    """Release cached stream workspaces (all devices, or one specific device).

    Callers should synchronize active streams on the target device before releasing.
    Returns the number of workspace entries removed.
    """
    target_idx = None if device is None else (torch.device(device).index or 0)
    removed = 0
    with _POOL_LOCK:
        keys = list(_WORKSPACE_POOL.keys())
        for key in keys:
            dev_idx, _ = key
            if target_idx is None or dev_idx == target_idx:
                ws, lock = _WORKSPACE_POOL.pop(key)
                with lock:
                    ws.release()
                removed += 1
    return removed


def workspace_stats() -> Dict[str, int]:
    """Return active workspace pool count and exact total allocated scratch bytes (fixed + dynamic + dummy)."""
    total_bytes = 0
    fixed_bytes = 0
    dyn_bytes = 0
    with _POOL_LOCK:
        entries = len(_WORKSPACE_POOL)
        for ws, _ in _WORKSPACE_POOL.values():
            fb = int(ws._fixed_buf.numel()) if ws._fixed_buf is not None else 0
            db = int(ws._dyn_buf.numel()) if ws._dyn_buf is not None else 0
            fixed_bytes += fb
            dyn_bytes += db
            total_bytes += ws.allocated_bytes()
    return {
        "entries": entries,
        "allocated_bytes": total_bytes,
        "fixed_bytes": fixed_bytes,
        "dynamic_bytes": dyn_bytes,
    }


__all__ = [
    "FlashQLAWorkspace",
    "clear_workspace_pool",
    "get_stream_workspace",
    "preallocate_workspace",
    "release_stream_workspaces",
    "workspace_stats",
]
