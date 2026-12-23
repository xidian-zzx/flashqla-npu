# FlashQLA-NPU Architecture

## 1. End-to-End Execution Pipeline

FlashQLA-NPU implements chunked ($C = 64$) WY-fused Gated DeltaNet (GDN) prefill for Huawei Ascend Atlas A3 (`Ascend910_9382` / `DAV_2201`, 24 AI Cube / 48 AI Vector cores):

```text
mixed_qkv [T, (2*Hk + Hv)*D] (BF16, flat from causal_conv1d_fn head_num=0)
  ├── 1. prep_vec (strided zero-copy):
  │      Reads Q/K/V directly via (stride_row, q_offset, k_offset, v_offset),
  │      fuses on-chip Q/K L2Norm (eps=1e-6), computes chunk cumsum(g), beta*k, beta*v
  ├── 2. kkt_solve:
  │      Computes strictly lower-triangular A = tril((beta*K) @ K^T * exp(ΔG))
  │      and exact FP32 unit-lower-triangular 64x64 inversion A_inv = (I + A)^-1
  ├── 3. wy_prep:
  │      Computes WY factors W = A_inv @ (beta * exp(G) * K) and U = A_inv @ (beta * V)
  └── 4. fused_fwd (strided zero-copy):
         Maintains FP32 recurrent state H across chunks, computes inter-chunk +
         intra-chunk outputs (BF16) and writes FP32 final_state
```

Because `prep_vec` and `fused_fwd` address `mixed_qkv` directly with explicit row stride and column offsets, the `vllm-ascend` integration avoids splitting `mixed_qkv` into three contiguous tensors (saving ~0.19 ms/layer across 30 GDN layers).

---

## 2. Step-Scoped Metadata (`flashqla/metadata.py`)

In continuous batching and chunked prefill, batch composition changes every step (arrivals, chunk continuations, completions, preemptions). Instead of using a mutable global cache keyed by shapes or pointers, `PreparedMetadata` is attached strictly to the lifetime of the per-step metadata object (`prebuilt_meta` / `step_owner`), shared read-only across all GDN layers within that step and garbage-collected automatically when the step ends. Empty segments (`keep_meta`) are compacted cleanly without mutating excluded slots.

---

## 3. Stream-Isolated Workspace & Launch Safety (`flashqla/workspace.py`, `flashqla/_kernels/runtime_kernels.py`)

- **Bounded Per-Stream Pool**: Scratch workspaces are keyed by `(device_index, raw_stream_ptr)` with a per-entry re-entrant lock and LRU eviction (`MAX_POOLED_STREAMS_PER_DEVICE = 16`). Outputs (`o_out`, `final_state`) never alias scratch buffers.
- **Host Task Queue Synchronization**: Pool lookup uses the non-flushing raw stream query, followed by a single `torch.npu.current_stream(dev).npu_stream` flush inside `_submit()` prior to direct `ctypes` launch — ensuring all preceding asynchronous PyTorch NPU ops are enqueued on the hardware stream before kernel execution.
- **Capture & ABI Guards**: `ensure_dynamic()` raises `RuntimeError` if reallocation is attempted during stream capture; load-time C ABI parameter-count assertions validate compiled `.so` signatures.

---

## 4. Shape-Aware Dispatch (`flashqla/dispatch.py`)

- **Hard Eligibility Gates**: Requires verified Atlas A3 (`Ascend910_9382`) SOC (explicitly rejecting `Ascend910B` / A2, `Ascend950`, and `Ascend310P`) (`is_supported_ascend_soc()`), `tilelang` availability, NPU device, BF16 inputs, `head_k_dim == head_v_dim == 128`, divisible GVA (`Hv % Hk == 0`), `<= 256` unprepared varlen sequences, and non-capturing stream (`allow_graph_capture=False` in vLLM-Ascend).
- **`mode="auto"` Policy (Unified Threshold = `1536`)**:
  - Routes `total_tokens < 1536` (when zero-copy BNSD conv1d is available) to `FLA-NPU` BNSD to avoid small-chunk host launch overhead.
  - Routes TP4 (`Hv <= 8`) single-sequence `T < 2048` and TP1 (`Hv > 24`) single-sequence `T >= 8192` to `FLA-NPU` BNSD.
  - Routes all other eligible medium/long/varlen TP2/TP4 batches (`>= 1536`) to FlashQLA Packed Zero-Copy.
- **Single Compiled Variant**: Compile key `(Hk, Hv, D, l2norm, state_v_first, strided)` is invariant to `(T, N, NT)` and shared across zero-init and non-zero-state continuation chunks.
