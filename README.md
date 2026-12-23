# FlashQLA-NPU

**FlashQLA-NPU** is a general-purpose, zero-copy packed **Gated DeltaNet (GDN) Prefill** backend for **Huawei Ascend Atlas A3** (`Ascend910_9382` / `DAV_2201`), implemented in TileLang-Ascend with optional integration for [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend).

It accelerates GDN linear-attention prefill across hybrid architectures such as **Qwen3.5**, **Qwen3.6-35B-A3B**, **Qwen4-35B-A3B**, and future GDN models while maintaining FP32 recurrent state, fused on-chip Q/K L2 normalization, varlen batching, and full non-zero `initial_state` chunked-prefill continuation.

---

## Key Capabilities

- **Zero-Copy Packed QKV Consumption**: Consumes flat packed `mixed_qkv` (`[T, (2*Hk + Hv)*D]`) directly from `causal_conv1d_fn(..., head_num=0)` via explicit `(stride_row, q_offset, k_offset, v_offset)` addressing with fused on-chip Q/K L2Norm — eliminating three `.contiguous()` HBM copies per GDN layer (`0.0` max diff vs contiguous API across tested shapes).
- **Single Compiled Binary Across Dynamic Shapes**: Compile key depends only on `(Hk, Hv, D, l2norm, state_v_first, strided)` — invariant to sequence length `T`, batch size `N`, chunk count `NT`, and zero-init vs non-zero-state continuation.
- **Step-Scoped Metadata & Stream-Isolated Workspaces**: `PreparedMetadata` binds strictly to a single forward step (no global stale cache); `FlashQLAWorkspace` uses bounded LRU pooling (`MAX_POOLED_STREAMS_PER_DEVICE=16`) with `record_stream()` and explicit capture guards.
- **Backward-Compatible Explicit Opt-In for `vllm-ascend`**: Default `vllm-ascend` path (`fla`) and existing `additional_config={"gdn_prefill_backend": "auto"}` remain untouched and never import `flashqla`.

---

## Verified Environment & Pinned Dependencies

See [`requirements-pinned.txt`](requirements-pinned.txt) for exact versions:

| Component | Tested Version / Commit |
| --- | --- |
| **Hardware** | Huawei Ascend Atlas A3 (`Ascend910_9382`, 2x logical dies, 65,536 MB HBM/die) |
| **OS / Driver / CANN** | `Linux-5.10.0-343.0.0.244.oe2203sp4.aarch64`, `npu-smi 26.2.rc1`, `CANN 9.3.0.P253` |
| **Python / PyTorch** | `Python 3.12.13`, `torch 2.10.0+cpu`, `torch_npu 2.10.0.post7`, `triton 3.6.0` |
| **TileLang-Ascend** | `tilelang-ascend 0.1.4` |
| **vLLM / vLLM-Ascend (NPU Runtime)** | `vllm 0.1.dev1+g65ada0c40`, `vllm-ascend@cd01a021ee` |
| **vLLM-Ascend (Upstream Patch & CPU UTs)** | Rebased & CPU-UT verified on `6e0c713` and `b2a5e62` *(runtime NPU E2E on latest `main` blocked by `vllm@c389fd6f` PyTorch `>= 2.11` requirement)* |

---

## Installation

```bash
git clone https://github.com/xidian-zzx/flashqla-npu flashqla-npu
cd flashqla-npu
pip install --no-build-isolation --no-deps -e .
```

Optional persistent TileLang cache directory (recommended in production; `~3.5 MB` per TP rank):

```bash
export TILELANG_CACHE_DIR=/path/to/persistent/tilelang_cache
```

---

## Quick Start

### 1. Standalone Python API (Zero-Copy Packed Input)

```python
import torch
import flashqla

out, final_state = flashqla.chunk_gated_delta_rule_flashqla_packed(
    mixed_qkv=mixed_qkv,          # [T, (2 * Hk + Hv) * 128], bfloat16 on NPU
    g=g,                          # [1, T, Hv], float32
    beta=beta,                    # [1, T, Hv], float32
    num_k_heads=Hk,
    num_v_heads=Hv,
    head_k_dim=128,
    head_v_dim=128,
    initial_state=initial_state,  # Optional [N, Hv, 128, 128], float32
    cu_seqlens=cu_seqlens,        # Optional [N + 1], int64
    use_qk_l2norm=True,
    mode="flashqla",
)
```

### 2. Optional `vllm-ascend` Opt-In Usage

Apply [`patches/vllm_ascend_main_b2a5e62_flashqla.patch`](patches/vllm_ascend_main_b2a5e62_flashqla.patch) (also applies cleanly to `6e0c713`), then explicitly opt in via environment variable or `additional_config`:

```bash
# Option 1: Ascend environment variable (shape-aware auto threshold = 1536 tokens)
export VLLM_ASCEND_GDN_PREFILL_BACKEND=auto      # or: flashqla | fla (default)

# Option 2: vLLM additional_config (explicit opt-in; existing "auto" stays on FLA)
vllm serve <MODEL> --additional-config '{"gdn_prefill_backend": "flashqla_auto"}'
```

---

## Performance Summary (Atlas A3 `Ascend910_9382`)

### Operator Benchmark: 3-Way Comparison (`reports/benchmark_3way_megagdn_fla_flashqla.json`)

Measured on the same Atlas A3 die (`D=128`, zero-init, wall-sync P50 ms):
- vs **`FLA-NPU`** (production A3 ABI, BF16 + FP32 state + fused L2Norm): **`0.7%–29.1%` faster** across all 11 tested shapes (`tp1/tp2/tp4`, `512..32768`, aligned & non-aligned varlen).
- vs **`MegaGDN-PTO`**: **`21.9%–45.5%` faster** (raw FP16 kernel) and **`30.7%–60.6%` faster** (vLLM-equivalent BF16+L2+Cast). *Note: `MegaGDN-PTO` uses FP16 activations/internal state, external L2Norm, and falls back to Triton on non-zero `initial_state`.*

| Shape (`D=128`) | `MegaGDN-PTO` (vLLM / raw FP16) | `FLA-NPU` BNSD | **`FlashQLA-NPU` Packed** | vs `FLA-NPU` |
| --- | ---: | ---: | ---: | ---: |
| `tp2_512` (`Hk=8, Hv=16`) | `0.930 / 0.671 ms` | `0.516 ms` | **`0.366 ms`** | **`-29.1%`** |
| `tp2_2048` (`Hk=8, Hv=16`) | `1.226 / 0.912 ms` | `0.798 ms` | **`0.588 ms`** | **`-26.3%`** |
| `tp2_8192` (`Hk=8, Hv=16`) | `2.539 / 2.105 ms` | `1.814 ms` | **`1.519 ms`** | **`-16.3%`** |
| `tp2_32768` (`Hk=8, Hv=16`) | `9.289 / 7.242 ms` | `6.533 ms` | **`5.324 ms`** | **`-18.5%`** |
| `tp1_8192` (`Hk=16, Hv=32`) | `4.508 / 3.714 ms` | `2.699 ms` | **`2.679 ms`** | **`-0.7%`** |
| `tp4_32768` (`Hk=4, Hv=8`) | `5.696 / 5.055 ms` | `4.652 ms` | **`3.949 ms`** | **`-15.1%`** |

### End-to-End Serving & Public Accuracy Highlights (TP2 BF16)

- **Qwen4-35B-A3B Steady-State (`auto` vs `fla`, `reports/qwen4_telemetry_and_warmup_summary.json`)**:
  - 8K / 16K / 32K TTFT P50: **`-1.92% / -1.59% / -2.07% (-35.9 ms)`**; P95: **`-2.78% / -1.39% / -2.61%`**.
  - 24-Request Concurrency-8 Online Serve: wall **`-1.76%`**, TTFT P50/P95/P99 **`-1.43% / -2.98% / -2.97%`**, ITL P50/P95/P99 **`-1.59% / -2.25% / -4.79%`**, `88.0%` call / `99.81%` token hit rate, `+736 MB` HBM.
- **Pinned Public GSM8K (`openai/grade-school-math@3101c7d5`, `0:100`, TP2 BF16)**:
  - **Qwen4-35B-A3B** (official chat template, `enable_thinking=False`, `max_tokens=2048`, `1.0%` truncation, `100%/100%` TP0 & TP1 hit rate): `fla 98.0%`, `flashqla 97.0%`, `auto 97.0%` (`97/100` exact answer match, `mean_chosen_logprob` diff `0.0096`).
  - **Qwen3.6-35B-A3B** (`max_tokens=512`): `fla 85.0%`, `flashqla 85.0%`, `auto 85.0%` (`75/75` non-truncated exact match).

---

## Operator Precision & Quality Bar Disclosure

Evaluated under unmodified `vllm-ascend` `operator_quality_bar.md` criteria (`reports/quality_bar_elementwise_precision.json`):
- **BF16 `output`**: **`100.00%` PASS** (`max_abs_err = 0.00022..0.00049 <= 1.0`) on all 7 independent CPU FP64 reference cases (including 2-step stateful chaining) and 2 long-sequence (`2K/8K`) `FLA-NPU` cross-checks.
- **FP32 `final_state`**: **`FAIL / maintainer feedback required`** under strict pure-FP32 `rtol=2^-10, atol=2^-16, >=99%`:
  - Independent CPU FP64 sequential reference (7 cases): `34.62%–38.65%` elementwise pass rate, `max_abs_err = 0.001425..0.002653 <= 0.01`, `cosine > 0.999999` (shipping `FLA-NPU`: `33.26%–36.49%`, `max = 0.001539..0.002672`).
  - Long-sequence `FLA-NPU` cross-check (2 cases, `2K/8K`): `41.47%–43.96%`, `max_abs_err = 0.002173..0.002649 <= 0.01`.
  - Root cause: Atlas A3 Cube Unit BF16 operand quantization (7-bit mantissa) in intermediate WY and state-update GEMMs (`Pure FP64 Chunked WY = 100.00%, max = 0.0`; `FP64 WY + BF16 Cube GEMMs = 43.02%`).

---

## Documentation & Artifacts

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Kernel pipeline, zero-copy packed layout, memory & stream safety.
- [`docs/OPERATOR_DOC.md`](docs/OPERATOR_DOC.md) — Operator specification & interface contract.
- [`docs/QUALITY_BAR_AND_BASE_TESTS.md`](docs/QUALITY_BAR_AND_BASE_TESTS.md) — Precision audit, 3-way benchmark, and verification scope matrix.
- [`docs/TILELANG_RUNTIME_COMPARISON.md`](docs/TILELANG_RUNTIME_COMPARISON.md) — Official `vllm-ascend` TileLang runtime audit and Option A/B/C comparison.
- [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) — Exact commands to reproduce all tests and benchmarks.
- [`docs/RFC.md`](docs/RFC.md) & [`docs/DRAFT_PR_DESCRIPTION.md`](docs/DRAFT_PR_DESCRIPTION.md) — Upstream community RFC and Draft PR texts.
- [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) — Apache-2.0 license and third-party provenance audit.
