# `flashqla_gdn_prefill` / `flashqla_gdn_prefill_packed`

> Follows `vllm_ascend/ops/tilelang/docs/tilelang_description_specification.md` (`vllm-ascend@6e0c713`).

## Description

- **Function**: High-throughput chunked Gated DeltaNet (GDN) prefill attention operator for hybrid linear-attention models (e.g., Qwen3.5, Qwen3.6-35B-A3B, Qwen4-35B-A3B), supporting both contiguous BSND `Q/K/V` tensors and zero-copy strided flat `mixed_qkv` buffers directly from `causal_conv1d_fn(..., head_num=0)`.
- **Formula**: For each sequence segment $s$ with tokens $t \in [c_s, c_{s+1})$, normalized queries/keys $\hat{q}_t = \mathrm{L2Norm}(q_t) \cdot \text{scale}$, $\hat{k}_t = \mathrm{L2Norm}(k_t)$ (broadcast across GVA group $g = H_v / H_k$), log-decay gate $g_t \le 0$, and update gate $\beta_t \in (0, 1)$:
  $$H_t = \exp(g_t)\, H_{t-1} + \hat{k}_t \left(\beta_t \left(v_t - \hat{k}_t^\top (\exp(g_t) H_{t-1})\right)\right)^\top, \qquad o_t = H_t^\top \hat{q}_t$$
  Computed in chunks of $C = 64$ using exact FP32 WY-representation: $A = (I + \mathrm{tril}(\beta (\hat{K}\hat{K}^\top) \odot \exp(\Delta G)))^{-1}$, $W = A(\beta \exp(G_{\text{cum}}) \hat{K})$, $U = A(\beta V)$, followed by fused inter-chunk state recurrence and intra-chunk output accumulation.
- **Algorithm flow**:
  - Four TileLang-Ascend kernels launched asynchronously on the active PyTorch NPU stream with a single host-task-queue flush per prefill call:
    1. **Metadata kernel** (48 AIV vector cores): computes chunk-to-sequence mapping and per-chunk lengths on-device for up to 256 variable-length sequences without D2H/H2D sync; shared across all GDN layers via step-scoped `PreparedMetadata`.
    2. **`prep_vec` + `kkt` (Cube + Vector)**: overlaps Q/K L2Norm and symbolic strided loads (`q_stride_h`, `k_stride_h`) directly from flat `mixed_qkv` (zero `.contiguous()` copies), writes normalized Q/K and lower-triangular $64 \times 64$ $K K^\top$ blocks via Cube GEMM into pooled workspace.
    3. **`solve64` (Balanced Vector-`T10` + Cube-`C2/C3/C4`)**: exact FP32 unit-lower-triangular $64 \times 64$ inversion (`A_inv`) staged through 1.5 MB workspace.
    4. **`wy_prep` + `fused_fwd_wy` (24 AIC Cube + 48 AIV Vector)**: symbolic strided V load (`v_stride_h`), GVA-reused 24-AIC WY projection, and 5-GEMM / 4-round-trip fused recurrence + 2-slot off-critical-path `O_out` drain; intermediate states stage through pooled HBM workspace (Atlas A3 `DAV_2201` does not expose A5 `T.dual_copy`).
- **Supported products**: Huawei Atlas A3 (`Ascend910_9382`, `DAV_2201`, 24 AIC / 48 AIV). Unsupported SOCs (including Atlas A2 `Ascend910B`, Ascend 950, 310P, and non-NPU) decline pre-`causal_conv1d_fn` and retain the default `FLA-NPU` / Triton backend unchanged.

## Parameters

> All output tensors are allocated and owned by the caller / PyTorch caching allocator. Pooled workspace scratch is owned by `FlashQLAWorkspace` per `(device_index, stream_ptr)` and remains valid across the stream's FIFO execution; resized or non-default-stream buffers are protected via `record_stream()`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `mixed_qkv` (packed API) | Input | Native flat output of `causal_conv1d_fn(head_num=0)` of shape `[T, (2*Hk + Hv)*D]`. | `bfloat16` | `ND` (row-contiguous) |
| `q`, `k` (unpacked API) | Input | Query and key tensors `[1, T, Hk, D]` (contiguous or 32B-aligned strided views). | `bfloat16` | `BSND` |
| `v` (unpacked API) | Input | Value tensor `[1, T, Hv, D]` (contiguous or 32B-aligned strided view). | `bfloat16` | `BSND` |
| `g` | Input | Per-token log-decay gate `[1, T, Hv]`, values $\le 0$. | `float32` | `ND` |
| `beta` | Input | Post-sigmoid update gate `[1, T, Hv]`, values in $(0, 1)$. | `bfloat16` or `float32` | `ND` |
| `initial_state` | Input (optional) | Recurrent state `[N, Hv, Dv, Dk]` (`state_v_first=True`) or `[N, Hv, Dk, Dv]`. Zero-initialized when omitted. | `float32` | `ND` |
| `cu_seqlens_host` / `cu_seqlens` | Input (optional) | Cumulative sequence lengths `[0, ..., T]` for varlen batches. Defaults to single sequence `[0, T]` when omitted. | `int64` / `Sequence[int]` | `1D` |
| `keep_meta` / `cu_seqlens_kern` | Input (optional) | Boolean mask & compacted `cu_seqlens` for empty-segment compaction; excluded state slots remain untouched. | `bool` / `Sequence[int]` | `1D` |
| `scale` | Attribute (optional) | Query scaling factor; defaults to $D^{-0.5}$ when omitted. | `float` | Scalar |
| `use_qk_l2norm` | Attribute (optional) | Apply fused L2Norm to Q/K inside `prep_vec` (default `True`). | `bool` | Scalar |
| `state_v_first` | Attribute (optional) | State layout convention (`True` = `[N, Hv, Dv, Dk]`, matching `vllm-ascend` SSM cache). | `bool` | Scalar |
| `step_owner` | Attribute (optional) | Per-step metadata owner (`GDNChunkedPrefillMetadata`) enabling cross-layer metadata reuse with automatic GC. | `object` | Python ref |
| `require_zero_copy` | Attribute (optional) | Raise `ValueError` instead of falling back to `.contiguous()` if strided preconditions fail (default `False`; `True` in `flashqla_gdn_prefill_packed`). | `bool` | Scalar |
| `output` | Output | Attention output `[1, T, Hv, Dv]`. | `bfloat16` | `BSND` |
| `final_state` | Output | Updated recurrent state matching `initial_state` layout (`[N, Hv, Dv, Dk]` when `state_v_first=True`). | `float32` | `ND` |

## Constraints

- **Shape / dtype / stride / alignment**: `q, k, v` (`mixed_qkv`) must be `bfloat16` on NPU; `head_k_dim == head_v_dim == 128`; `Hv % Hk == 0`; `q/k/v` head-last dimension contiguous (`stride(-1) == 1`), row stride 32-byte aligned and $\le 65535$ elements (`Nd2Nz` hardware bound); `<= 256` variable-length sequences for on-device metadata without pre-built metadata.
- **Persistent workspace**: Bounded LRU pool (`MAX_POOLED_STREAMS_PER_DEVICE = 16`) keyed by `(device_index, raw_stream_ptr)`, ~11 MB fixed + shape-proportional dynamic scratch (~0.49–1.14 GB peak HBM delta on 35B models at 34K context); `atexit` cleanup and explicit `clear_workspace_pool()`.
- **ACL Graph / `torch.compile`**:
  - Class 1 (standalone `NPUGraph`): supported when `preallocate_workspace()` is called beforehand; `ensure_dynamic()` raises `RuntimeError` if reallocation is attempted during active capture.
  - Class 2 (vLLM ACLGraph Decode): fully compatible (decode uses existing recurrent path).
  - Class 3 (vLLM Prefill Graph Capture): `plan_flashqla_prefill()` passes `allow_graph_capture=False` and declines cleanly before `causal_conv1d_fn` when `is_current_stream_capturing()` is `True`.
- **Eligibility & dispatch thresholds**:
  - Checked **before** `causal_conv1d_fn` (`plan_flashqla_prefill`). Declining leaves `conv_head_num = (2*Hk+Hv)//tp_size` and routes 100% unmodified to `FLA-NPU`.
  - Default mode `VLLM_ASCEND_GDN_PREFILL_BACKEND="fla"` never imports `flashqla`.
  - `mode="auto"` routes `total_tokens < 1536`, TP4 (`Hv <= 8`) single-seq `T < 2048`, and TP1 (`Hv > 24`) single-seq `T >= 8192` to `FLA-NPU` BNSD; routes medium/long/varlen TP2/TP4 shapes to FlashQLA Packed Zero-Copy.
  - Declines on checkpoint prefill (`_exports_checkpoints`, i.e., Mamba prefix caching), non-BF16 dtypes, non-head-sharded PCP, or missing `flashqla`/`tilelang`.
- **JIT specialization & recompilation risk**:
  - Compile keys specialize ONLY on `(Hk, Hv, D, use_qk_l2norm, state_v_first, is_strided)` — **NOT** on dynamic sequence length `T`, batch size `N`, or chunk count `NT`.
  - Reachable compile variants per TP deployment = **1** (`Hk, Hv, D=128, l2norm=True, state_v_first=True, strided=True`), guaranteeing **zero runtime recompilation** across variable sequence lengths and dynamic batch sizes.
- **Fallback ownership**: All fallbacks occur pre-mutation inside `plan_flashqla_prefill()`; execution-time NPU errors propagate directly and are never swallowed into `FLA-NPU`.

## Origin and Differences

- **Origin**: Algorithmic formulation derived from FlashQLA (MIT) chunked WY-fused Gated DeltaNet recurrence; clean-room TileLang-Ascend implementation for Huawei Ascend NPUs.
- **Differences**:
  - Native Atlas A3 (`DAV_2201`) Cube/Vector pipeline with exact FP32 `solve64` (`T10` + `C2/C3/C4`) and 5-GEMM WY-fused recurrence.
  - Symbolic strided `prep_vec` / `wy_prep` consuming flat `mixed_qkv` zero-copy directly from `causal_conv1d_fn(head_num=0)` (`msprof` Slice ops `45 -> 0`).
  - Integrated `keep_meta` empty-segment compaction, `state_v_first=True` zero-transpose SSM cache format, and step-scoped `PreparedMetadata` reuse across 24–30 GDN layers.

## Test Cases

- **CPU CI unit tests** (no NPU / `flashqla` / `tilelang` required): `tests/ut/ops/test_flashqla_gdn.py` (included in the 5-file patch; **20/20 PASS** on isolated `main@6e0c713` both without and with `flashqla`, exercising real `AscendGatedDeltaNetAttention._forward_core`, `additional_config` vs env precedence, KDA untouched, RecoverSSM/PCP/MTP/prefix-cache/mixed-batch mutual exclusion, single-write state checks, and the unified `1536` `auto` threshold).
- **Single-card NPU accuracy & Quality Bar elementwise precision**: `tests/test_quality_bar_precision.py` against an independent CPU FP64 sequential reference on identical quantized inputs: BF16 `output` **`100.00%` PASS** across 9/9 cases (`max_abs_err = 0.00022..0.00049 <= 1.0`); FP32 `final_state` **`FAIL / maintainer feedback required`** under strict pure-FP32 `rtol=2^-10, atol=2^-16, >=99%` (`34.62%–38.65%`, `max_abs_err = 0.001425..0.002653 <= 0.01`), matching/exceeding shipping `FLA-NPU` (`33.26%–36.49%`) due to Atlas A3 BF16 Cube GEMM operand quantization (see `QUALITY_BAR_AND_BASE_TESTS.md`).
- **Packed QKV Zero-Copy & vLLM `_forward_core` matrix**: `tests/test_packed_qkv.py` (6/6 PASS, 42/42 shapes bit-exact `0.0` vs contiguous, `conv_state = 0.0`, 4-step chunked bit-exact `0.0`, `NPUGraph` replay bit-exact `0.0`).
- **Runtime safety & 3-class ACL Graph verification**: `tests/test_runtime_safety_and_graph.py` (7/7 PASS: 100-iter host queue stress, 3-stream + 4-thread concurrency, cross-device `npu:1`, bounded pool & release, error propagation, multi-graph coexistence, Class-3 capture fallback).

```bash
# CPU CI unit test
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q --noconftest docs/upstream_pr/test_flashqla_gdn_ci.py

# Single-card Atlas A3 operator accuracy & safety suites
python tests/test_quality_bar_precision.py
python tests/test_packed_qkv.py
python tests/test_runtime_safety_and_graph.py
```

## Example

Production caller (`vllm_ascend/attention/gdn.py` in `AscendGatedDeltaNetAttention._forward_core`):
- **Accepted call** (`VLLM_ASCEND_GDN_PREFILL_BACKEND=auto`, Qwen4-35B-A3B TP2, `Hk=8, Hv=16, D=128`, `T=8192`, `BF16`, `NPU`, non-capturing, `use_checkpoint_prefill=False`): `plan_flashqla_prefill()` returns `DispatchDecision(backend="flashqla", ...)` -> `conv_head_num=0` -> `flashqla_gdn_prefill_packed()` executes zero-copy on flat `mixed_qkv` `[8192, 4096]` and updates `ssm_state` in-place via `scatter_ssm_states_`.
- **Declined call** (same layer with `T=512` under `auto`, OR active `NPUGraph` capture, OR `use_checkpoint_prefill=True` under Mamba Prefix Cache, OR `dtype=float16`): `plan_flashqla_prefill()` returns `None` **before** `causal_conv1d_fn` -> `conv_head_num=32` -> unmodified `DeviceOperator.fla_gdn_prefill` executes once with zero wasted copies.
