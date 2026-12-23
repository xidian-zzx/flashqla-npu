# [RFC] Optional Zero-Copy Gated DeltaNet (GDN) Prefill Backend (`FlashQLA-NPU`) for Ascend Atlas A3

- **Target**: `vllm-project/vllm-ascend` (`main`, verified patch on `6e0c713` and `b2a5e62`)
- **Scope**: General-purpose Gated DeltaNet (`chunk_gated_delta_rule`) prefill backend for Huawei Ascend **Atlas A3 (`Ascend910_9382`)**, applicable across hybrid GDN models (Qwen3.5, Qwen3.6, Qwen4, and future GDN architectures)
- **Public Reference Repo**: `https://github.com/xidian-zzx/flashqla-npu` (Apache-2.0) — [Source](https://github.com/xidian-zzx/flashqla-npu/tree/main/flashqla) | [Tests](https://github.com/xidian-zzx/flashqla-npu/tree/main/tests) | [Raw Reports](https://github.com/xidian-zzx/flashqla-npu/tree/main/reports) | [Quality Bar Audit](https://github.com/xidian-zzx/flashqla-npu/blob/main/docs/QUALITY_BAR_AND_BASE_TESTS.md)

---

## 1. Motivation

Hybrid Gated DeltaNet (GDN) models spend a growing share of long-context prefill latency in `chunk_gated_delta_rule` and surrounding Q/K/V layout transforms. On **Atlas A3 (`Ascend910_9382`, `DAV_2201`)**, the current `FLA-NPU` prefill path has higher multi-kernel launch/HBM traffic across TP2/TP4 shapes, while splitting flat `mixed_qkv` (`causal_conv1d_fn(..., head_num=0)`) into three contiguous Q/K/V tensors adds ~0.19 ms/layer. Meanwhile, `vllm-ascend`'s in-tree TileLang runtime currently targets Ascend 950 (`is_950()`, `tvm_ffi`).

We propose an **opt-in, backward-compatible** GDN prefill backend (**FlashQLA-NPU**) that consumes packed `mixed_qkv` zero-copy with fused on-chip Q/K L2Norm and FP32 recurrent state on Atlas A3, without altering the default `fla` path or adding build dependencies to `Dockerfile.a3`.

---

## 2. Proposed Architecture & Opt-In Contract

### Recommended Integration: Option A (Primary) vs Option B (Alternative)

- **Option A (Recommended)**: Merge a thin **5-file optional adapter + CPU CI test** (`vllm_ascend/envs.py`, `ascend_config.py`, `ops/flashqla_gdn.py`, `attention/gdn.py`, `tests/ut/ops/test_flashqla_gdn.py`; `+360 / -23` production LOC, `695` LOC CPU tests) into `vllm-ascend`. Keep `flashqla-npu` as an external Apache-2.0 package (mirroring how `fla_npu` is integrated). Zero changes to `Dockerfile.a3` or default CI.
- **Option B (Alternative)**: If maintainers prefer in-tree kernel ownership, place the 4 TileLang kernel files under `vllm_ascend/ops/tilelang/gdn_prefill/` behind a custom `AscendTileLangJitKernel` (`compile(key)`) + `JitWarmupRegistry` + `current_workspace_manager()` (requires pinning `tilelang-ascend` in `Dockerfile.a3`).
- *(Long-term convergence: migrate `ctypes` launch to `tvm_ffi` when `tilelang-ascend` supports TVM FFI on `DAV_2201` or on Ascend 950. Detailed comparison in `docs/TILELANG_RUNTIME_COMPARISON.md`.)*

### Backward Compatibility & Safety Invariants

1. **Strict Explicit Opt-In**:
   - Unset config/env AND existing `additional_config={"gdn_prefill_backend": "auto" | "triton" | "fla"}` **stay on the upstream `fla` path** and never import `flashqla`. `kda_prefill_backend` is untouched.
   - Users explicitly opt in via `additional_config={"gdn_prefill_backend": "flashqla" | "flashqla_auto"}` or `VLLM_ASCEND_GDN_PREFILL_BACKEND=flashqla|flashqla_auto|auto` (`additional_config` takes precedence over env).
2. **Pre-Mutation Mutual Exclusion**: Before `causal_conv1d_fn` mutates `conv_state`, `plan_flashqla_prefill()` declines cleanly on **RecoverSSM**, **PCP (`pcp_world_size > 1`)**, **MTP (`has_spec_decode`)**, **prefix-cache checkpoints**, **unsplit mixed decode-prefill**, **ACLGraph stream capture**, **unsupported SOC (only verified `Ascend910_9382` allowed; `Ascend910B` explicitly rejected)**, **missing `flashqla`/`tilelang`**, or non-BF16/non-NPU inputs.
3. **Unified `auto` Threshold (`1536`) & Single-Write Guarantee**: `auto` routes `total_tokens < 1536` (plus TP4 single-seq `< 2048` and TP1 single-seq `>= 8192`) to `FLA-NPU` BNSD; eligible batches use `head_num=0` flat conv1d and write each `conv_state`/`ssm_state` slot once. Experimental `wy_cp` is excluded from this initial PR.

---

## 3. Summary of Verified Evidence (Atlas A3 `Ascend910_9382`, CANN `9.3.0.P253`, `torch 2.10.0`)

- **3-Way Operator Benchmark (11 TP1/TP2/TP4/varlen shapes, `D=128`, `reports/benchmark_3way_megagdn_fla_flashqla.json`)**:
  - **`0.7%–29.1%` faster than shipping `FLA-NPU`** (`tp1_8192`: `-0.7%`; `tp2_8192`: `-16.3%`; `tp2_32768`: `-18.5%`; `tp2_2048`: `-26.3%`; `tp2_512`: `-29.1%`).
  - **`21.9%–45.5%` faster than `MegaGDN-PTO` raw FP16** and **`30.7%–60.6%` faster than `MegaGDN-PTO` vLLM BF16+L2+Cast** *(disclosure: `MegaGDN-PTO` uses FP16 internal state, external L2Norm, and Triton fallback on non-zero `initial_state`)*.
- **Model E2E & Public GSM8K (TP2 BF16, validated across Qwen3.5-4B, Qwen3.6-35B-A3B, and Qwen4-35B-A3B)**:
  - **Qwen4-35B-A3B Steady-State**: 8K/16K/32K TTFT P50 `-1.92% / -1.59% / -2.07% (-35.9 ms)`; 24-req conc-8 online serve wall `-1.76%`, TTFT P95 `-2.98%`, ITL P99 `-4.79%`, `88.0%` call / `99.81%` token hit rate (`+736 MB` HBM).
  - **Qwen4-35B-A3B Official-Chat GSM8K (`0:100`, `max_tokens=2048`, `1.0%` truncation, `100%` TP0 & TP1 hit rate)**: `fla 98.0%` vs `flashqla 97.0%` vs `auto 97.0%` (`97/100` exact answer match, `mean_chosen_logprob` diff `0.0096`). **Qwen3.6-35B-A3B GSM8K**: `85.0% / 85.0% / 85.0%` (`75/75` non-truncated match).
  - **Startup & TP2 Warmup**: Cold compile `39.35 s` (`3.47 MB` cache), warm single-proc load `1.26 s`, live TP2 `2048` zero-init + `4096` continuation warmup hits FlashQLA on **both TP0 and TP1 (`360/360` calls)** with zero continuation stall (`365.9 ms`). Preemption recovery correctness verified under forced `num_gpu_blocks_override=38` (`2–3` Prometheus preemptions, full recomputation).
- **Isolated Latest `main` (`6e0c713` & `b2a5e62`) Static, Format & CPU UT**: `git apply --check` PASS on both commits, official `bash format.sh ci` (`13/13` applicable Python/spelling/policy/gitleaks hooks) PASS, `tests/ut/ops/test_flashqla_gdn.py` **`26/26` PASS** (without & with `flashqla`), 7 upstream GDN CPU UT files identical `93 passed, 1 failed`. *(Runtime NPU E2E on latest `main` is currently blocked by `vllm@c389fd6f` requiring PyTorch `>= 2.11` for `torch._opaque_base`.)*

---

## 4. Proactive Disclosure: FP32 `final_state` Quality Bar Status

Under unmodified `operator_quality_bar.md` tolerances (`reports/quality_bar_elementwise_precision.json`):
- **BF16 `output`**: **`100.00%` PASS** (`max = 0.00022..0.00049 <= 1.0`) across all 7 independent CPU FP64 reference cases and 2 `FLA-NPU` long-sequence (`2K/8K`) cross-checks.
- **FP32 `final_state`**: **`FAIL / maintainer feedback required`** under strict pure-FP32 `rtol=2^-10, atol=2^-16, >= 99.0%`:
  - **7 independent CPU FP64 reference cases** (same `BF16` Q/K/V + `FP32` `g`/`beta`/`init` as FlashQLA; note shipping `FLA-NPU`'s A3 ABI additionally casts `beta` to `BF16`, which alone gives `68.05%` in FP64): **`34.62%–38.65%`** pass rate, `max = 0.001425..0.002653 <= 0.01`, `cosine > 0.999999`. Shipping `FLA-NPU` exhibits the same failure (**`33.26%–34.64%`**, `max = 0.001539..0.002672`).
  - **2 long-sequence (`2K/8K`) `FLA-NPU` cross-checks**: **`41.47%–43.96%`**, `max = 0.002173..0.002649 <= 0.01`.
  - **Root Cause**: Independent FP64 chunked WY matches sequential FP64 at `100.00%` (`max = 0.0`), while casting intermediate WY and state-update GEMMs to Atlas A3's BF16 Cube operand precision drops pass rate to `43.02%` (`max = 0.001521`).

---

## 5. Questions for Maintainers

1. **Atlas A3 Mixed-Precision FP32-State Acceptance Bar**: Because Atlas A3 Cube units execute BF16-operand GEMMs with FP32 accumulation (causing both `FlashQLA-NPU` and shipping `FLA-NPU` to sit at `~33%–39%` under pure-FP32 `atol=2^-16` while staying `<= 0.0027` vs the `0.01` ceiling), what acceptance criteria should mixed-precision A3 GDN operators satisfy for merge?
2. **Runtime Integration Model**: Do maintainers prefer **Option A** (thin optional adapter + external Apache-2.0 `flashqla-npu` package, zero `Dockerfile.a3` churn) or **Option B** (in-tree under `vllm_ascend/ops/tilelang/gdn_prefill/` with `JitWarmupRegistry`)?
3. **Opt-In Naming**: Is `additional_config["gdn_prefill_backend"] = "flashqla" | "flashqla_auto"` (keeping `"auto"` backward-compatible on FLA) + `VLLM_ASCEND_GDN_PREFILL_BACKEND` acceptable?
