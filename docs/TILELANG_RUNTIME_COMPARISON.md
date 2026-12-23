# TileLang Runtime Specification Audit: Upstream `vllm-ascend` (`6e0c713`) vs FlashQLA-NPU A3 Runtime

## 1. Side-by-Side Architecture Comparison

On `vllm-ascend/main` (`6e0c713`), the official TileLang runtime (`vllm_ascend/ops/tilelang/ascend_jit_warmup.py`, `docs/source/developer_guide/contribution/contributing_tilelang_operators.md`, `docs/source/developer_guide/Design_Documents/tilelang_jit_warmup.md`) was built specifically for **Ascend 950 (`950PR&950DT`)** using `TileLang + TVM FFI`. FlashQLA-NPU targets **Atlas A3 (`Ascend910_9382`, `DAV_2201`)** using `tilelang-ascend 0.1.4`.

| Dimension | Official `vllm-ascend` TileLang Runtime (`6e0c713`) | Current FlashQLA-NPU A3 Runtime (`0.2.0rc2`) | Gap / Compatibility Assessment |
| --- | --- | --- | --- |
| **Target Hardware** | Ascend 950 (`HAS_TILELANG and is_950()`) | Atlas A3 (`Ascend910_9382`, `DAV_2201`) | Complementary: upstream TileLang infra does not yet enable A3; FlashQLA accelerates shipping A3 fleets. |
| **Execution Backend** | `@tilelang.jit(target="ascend", execution_backend="tvm_ffi")` | `tilelang.compile(..., target="ascend")` -> Bisheng `.so` launched via `ctypes.CDLL` | `tilelang-ascend 0.1.4` on A3 does not ship the A5 `tvm_ffi` stream callback adapter; `ctypes` is the standard A3 launch path (also used by `huawei-csl/megagdn-pto`). |
| **PyTorch NPU Stream Sync** | TVM FFI installs PyTorch NPU stream callback automatically | Non-flushing `_npu_getCurrentRawStreamNoWait` for pool lookup + single `torch.npu.current_stream(dev).npu_stream` flush inside `_submit()` | Verified bit-exact across 100 rapid async producer iters, 3-stream & 4-thread concurrency, and cross-device `npu:1` (`test_runtime_safety_and_graph.py` 7/7 PASS). |
| **Warmup Registration** | `AscendTileLangJitKernel` + `JitWarmupRegistry` (`get_warmup_keys`, `kernel_warmup()`) | Lazy compile on first call (1 variant per TP shape, covering both zero-init and non-zero-state continuation); empirically verified TP2 warmup (`2048 >= 1536` zero-init + `4096` chunked continuation -> `365.9 ms`, 0 continuation stall, both TP workers active) | Upstream `tilelang_jit_warmup.md#custom-launchers-and-caches` explicitly permits explicit `tilelang.compile(prim_func)` wrappers implementing `compile(key)`. |
| **Workspace Ownership** | `current_workspace_manager()` pre-allocated before profiling/capture | Bounded LRU `FlashQLAWorkspace` pool (`MAX_POOLED_STREAMS_PER_DEVICE=16`) + `record_stream()` + capture realloc guard + `atexit` cleanup | Functional parity on memory safety & capture address stability; can optionally bridge to `current_workspace_manager()` if moved in-tree. |
| **ABI Safety** | Managed by TVM FFI packed-func metadata | Explicit load-time C ABI parameter-count assertions (`_assert_abi_param_count`) | Safe against TileLang signature drift; catches mismatches at compile load rather than runtime stack corruption. |
| **ACL Graph Guard** | Default launcher raises `RuntimeError` on un-warmed capture miss | `plan_flashqla_prefill()` sets `allow_graph_capture=False` (pre-conv1d fallback to FLA-NPU); standalone `ensure_dynamic()` raises `RuntimeError` on capture realloc | Matches upstream fail-safe capture contract. |
| **Packaging / Dependency** | In-tree under `vllm_ascend/ops/tilelang/`; TileLang pinned in `Dockerfile.a5` only (NOT in `Dockerfile.a3`) | Standalone optional package `flashqla-npu` (~57 KB wheel) + lazy-imported `vllm-ascend` adapter + CPU CI test (5-file patch) | Keeps `Dockerfile.a3` and default `vllm-ascend` CI completely free of TileLang/TVM build dependencies. |

---

## 2. Maintainable Integration Options for Community Maintainers

We present three concrete integration paths so `vllm-ascend` maintainers can choose the governance model best aligned with the project roadmap:

### Option A — External Optional Backend Package + Thin `vllm-ascend` Adapter (Primary Discussion Proposal for Atlas A3)
- **Structure**: `vllm-ascend` merges only the unified 5-file optional adapter + CPU CI test (`envs.py`, `ascend_config.py`, `ops/flashqla_gdn.py`, `attention/gdn.py`, `tests/ut/ops/test_flashqla_gdn.py`). `flashqla-npu` remains an external Apache-2.0 package installed only by users opting into `additional_config["gdn_prefill_backend"]` or `VLLM_ASCEND_GDN_PREFILL_BACKEND=auto|flashqla`.
- **Pros**: Zero new build/wheel dependencies in `Dockerfile.a3`; zero impact on default `fla` path (never imports `flashqla`); mirrors how `fla_npu` itself is integrated as an optional external wheel (`_get_fla_gdn_prefill_op()`).
- **Tradeoff**: Kernel code lives in an external repository rather than `vllm_ascend/ops/tilelang/`.

### Option B — In-Tree Hybrid under `vllm_ascend/ops/tilelang/gdn_prefill/` (Maintainer-Requested Alternative)
- **Structure**: Vendor the 4 production kernel files (~1,400 LOC) under `vllm_ascend/ops/tilelang/gdn_prefill/`, wrap them in an `AscendTileLangJitKernel` subclass using the documented explicit `compile(key)` path (`tilelang_jit_warmup.md#custom-launchers-and-caches`), allocate persistent scratch via `current_workspace_manager()`, and guard single-card nightly tests with `HAS_TILELANG and is_a3()`.
- **Pros**: Unified warmup registry (`JitWarmupRegistry`) eliminates the first-long-request ~2.4s warm-cache load automatically during worker startup; unified in-tree code review and CI.
- **Tradeoff**: Requires pinning a `tilelang-ascend` wheel in `Dockerfile.a3` and maintaining `ctypes` launch glue until A3 gets TVM FFI.

### Option C — Future Convergence on TVM FFI / Ascend 950 (Long-Term Roadmap)
- **Structure**: Start with Option A (or B) for immediate Atlas A3 Qwen3.5/3.6/4 production wins, then migrate the launch layer from `ctypes` to `@tilelang.jit(target="ascend", execution_backend="tvm_ffi")` once `tilelang-ascend` exposes TVM FFI on `DAV_2201` or when porting the WY-fused GDN algorithm to Ascend 950 (using `T.dual_copy` to eliminate workspace round-trips).
- **Pros**: Immediate production benefit on A3 today with a clear, zero-throwaway migration path to upstream's target TileLang runtime architecture.
