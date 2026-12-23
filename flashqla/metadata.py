"""Validated, step-scoped PreparedMetadata management for multi-layer GDN sharing.

Why NO global static cache:
  In continuous batching / chunked prefill, requests arrive, advance chunks, finish,
  and get preempted on every forward step. A global mutable cache keyed loosely by
  shape or pointer risks stale metadata reuse across steps or concurrent streams.

Instead, FlashQLA binds `PreparedMetadata` strictly to the lifetime of a single
per-step metadata container (e.g., vLLM-Ascend's `GDNChunkedPrefillMetadata`, which
is constructed fresh on every scheduler step and shared read-only across all 30
Qwen4 GDN layers within that step). When the step completes, the container and its
attached `PreparedMetadata` are garbage-collected automatically.
"""

from typing import Optional, Sequence, Tuple, Union

import torch

from flashqla._kernels.runtime_kernels import (
    BT,
    PreparedMetadata,
    build_chunk_metadata_fast,
    prepare_flashqla_metadata,
)


_STEP_CACHE_ATTR = "_flashqla_prepared_meta_cache"


def normalize_cu_seqlens_host(cu_seqlens_host: Sequence[int]) -> Tuple[int, ...]:
    return tuple(int(x) for x in cu_seqlens_host)


def get_or_build_step_metadata(
    step_owner: Optional[object],
    *,
    T_len: int,
    device: Union[str, torch.device],
    cu_seqlens_host: Optional[Sequence[int]] = None,
    cu_seqlens_dev: Optional[torch.Tensor] = None,
    B: int = 1,
    chunk_size: int = BT,
) -> PreparedMetadata:
    """Return a validated `PreparedMetadata` scoped strictly to `step_owner`.

    - If `step_owner` is provided (e.g., `attn_metadata.non_spec_prefill_metadata.chunk`),
      the built `PreparedMetadata` is cached on `step_owner` under key
      `(device, B, T_len, chunk_size, cu_tuple)` so layers 1..29 reuse layer 0's
      device `chunk_meta`/`seq_meta` with zero extra H2D copies.
    - Every cache hit still runs `meta.validate(...)` on `(B, T_len, device, cu_seqlens_host)`.
    - If `step_owner` is None, builds a fresh uncached `PreparedMetadata`.
    """
    dev = torch.device(device)
    cu_tuple: Optional[Tuple[int, ...]] = None
    if cu_seqlens_host is not None:
        cu_tuple = normalize_cu_seqlens_host(cu_seqlens_host)
    elif B > 1:
        cu_tuple = tuple(i * T_len for i in range(B + 1))

    cache_key = (dev.type, dev.index, int(B), int(T_len), int(chunk_size), cu_tuple)

    if step_owner is not None and cu_tuple is not None:
        cache = getattr(step_owner, _STEP_CACHE_ATTR, None)
        if isinstance(cache, dict) and cache_key in cache:
            cached: PreparedMetadata = cache[cache_key]
            cached.validate(
                B=B,
                T_len=T_len,
                device=dev,
                cu_seqlens_host=list(cu_tuple),
            )
            return cached

    meta = prepare_flashqla_metadata(
        T_len=T_len,
        cu_seqlens=None if cu_tuple is not None else cu_seqlens_dev,
        B=B,
        chunk_size=chunk_size,
        device=dev,
        cu_seqlens_host=list(cu_tuple) if cu_tuple is not None else None,
    )

    if step_owner is not None and cu_tuple is not None:
        cache = getattr(step_owner, _STEP_CACHE_ATTR, None)
        if not isinstance(cache, dict):
            cache = {}
            try:
                setattr(step_owner, _STEP_CACHE_ATTR, cache)
            except Exception:
                return meta
        cache[cache_key] = meta

    return meta


__all__ = [
    "BT",
    "PreparedMetadata",
    "build_chunk_metadata_fast",
    "prepare_flashqla_metadata",
    "get_or_build_step_metadata",
]
