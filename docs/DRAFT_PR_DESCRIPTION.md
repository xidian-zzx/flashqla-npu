# [Draft][Ops] Add optional FlashQLA-NPU zero-copy packed GDN prefill backend for Atlas A3

> **Status**: **DRAFT PR — Not ready for merge.** Opened alongside RFC (`<RFC_ISSUE_URL>`) for early code review and maintainer feedback.
> **Branch**: `feat/flashqla-gdn-a3` (rebased on `vllm-ascend/main@b2a5e62`; patch also verified with `git apply --check` on `6e0c713`).
> **Diff**: `5 files changed, 1055 insertions(+), 23 deletions(-)` (`+360 / -23` production LOC across `envs.py`, `ascend_config.py`, `ops/flashqla_gdn.py`, `attention/gdn.py` + `695` LOC CPU UTs in `tests/ut/ops/test_flashqla_gdn.py`).
> **External Optional Package (Option A)**: `https://github.com/xidian-zzx/flashqla-npu` (Apache-2.0).

---

## Summary

Adds an **explicitly opt-in, backward-compatible** general-purpose Gated DeltaNet (GDN) prefill backend (`FlashQLA-NPU`) for Huawei Ascend **Atlas A3 (`Ascend910_9382`)**, targeting hybrid GDN architectures (Qwen3.5, Qwen3.6, Qwen4, and future GDN models):

- **Backward-Compatible Opt-In (Default Path & KDA Untouched)**:
  - Unset config/env and existing `additional_config={"gdn_prefill_backend": "auto" | "triton" | "fla"}` stay on the default upstream `fla` path and never import `flashqla`. `kda_prefill_backend` is untouched.
  - Explicit opt-in via `additional_config={"gdn_prefill_backend": "flashqla" | "flashqla_auto"}` or `VLLM_ASCEND_GDN_PREFILL_BACKEND=flashqla|flashqla_auto|auto` (`additional_config` takes precedence over env).
  - Experimental WY Context Parallel (`wy_cp`) is excluded from this PR (`enable_wy_cp=False`, `use_wy_cp=False`).
- **Pre-Mutation Mutual Exclusion & Single-Write Invariants**:
  - `plan_flashqla_prefill()` runs **before** `causal_conv1d_fn`, declining cleanly on RecoverSSM, PCP (`pcp_world_size > 1`), MTP (`has_spec_decode`), prefix-cache checkpoints, unsplit mixed decode-prefill, ACLGraph stream capture, unsupported SOC (only verified `Ascend910_9382` allowed; `Ascend910B` explicitly rejected), missing `flashqla`/`tilelang`, and non-BF16/non-NPU inputs.
  - Eligible prefill batches use flat `causal_conv1d_fn(..., head_num=0)` and execute `flashqla_gdn_prefill_packed()` zero-copy, writing each `conv_state` and `ssm_state` slot once.
- **Unified `auto` Threshold**: `total_tokens >= 1536` (with TP4 single-seq `< 2048` and TP1 single-seq `>= 8192` routed to `FLA-NPU` BNSD).

---

## Unmet Merge Prerequisites (Why This PR Remains Draft)

1. **[ ] RFC / Architecture Sign-Off**: Maintainer agreement on **Option A** (external optional package + thin adapter) vs **Option B** (in-tree under `vllm_ascend/ops/tilelang/gdn_prefill/`).
2. **[ ] FP32 `final_state` Quality Bar Decision (`FAIL / maintainer feedback required`)**: Under strict unmodified `operator_quality_bar.md` pure-FP32 tolerances (`rtol=2^-10, atol=2^-16, >= 99.0%`), FP32 `final_state` reaches `34.62%–38.65%` across 7 independent CPU FP64 reference cases (`max = 0.001425..0.002653 <= 0.01`, matching shipping `FLA-NPU` `33.26%–34.64%`; note `FlashQLA-NPU` and the FP64 reference both use FP32 `beta`, whereas shipping `FLA-NPU` casts `beta` to BF16) and `41.47%–43.96%` across 2 long-sequence (`2K/8K`) `FLA-NPU` cross-checks, due to Atlas A3 BF16 Cube GEMM operand quantization. Requires maintainer guidance on A3 mixed-precision FP32-state acceptance criteria.
3. **[ ] Runtime NPU E2E on Latest `vllm-ascend/main` (`b2a5e62` + `vllm@c389fd6f`)**: Not yet executed because paired `vllm@c389fd6f` imports `torch._opaque_base` (requires PyTorch `>= 2.11`), while our current Atlas A3 environment runs `torch 2.10.0`. Full NPU E2E must be re-run on a PyTorch `>= 2.11` Ascend CI image prior to marking Ready for Review.
4. **[ ] Public Release of `flashqla-npu` Package (if Option A selected)**: Final public tag/wheel URL for optional installation.

---

## Completed Verification

### 1. Isolated Latest `main` (`6e0c713` & `b2a5e62`) Static, Format & CPU UTs
- [x] `git apply --check` PASS on both `6e0c713` and `b2a5e62`.
- [x] Official `bash format.sh ci` (`pre-commit --hook-stage manual`) in an isolated dev environment: all **13/13** applicable CI hooks PASS (`ruff-check`, `ruff-format`, `codespell`, `typos`, `gitleaks-offline-scan`, `check-filenames`, `python-init`, `check-logger`, `check-forbidden-imports`, `check-boolean-context-manager`, `check-long-functions`, `check-symbolic-meta`, `forbid-removed-fused-mc2-env`).
- [x] `tests/ut/ops/test_flashqla_gdn.py` (**26/26 PASS** both without `flashqla` and with `flashqla`), covering:
  - Default `fla` zero-import & backward-compatible `additional_config["gdn_prefill_backend"]="auto"`
  - Explicit opt-in (`"flashqla"`, `"flashqla_auto"`), env precedence, and untouched `kda_prefill_backend`
  - Missing `flashqla` real import attempt, missing `tilelang`, SOC gating (`Ascend910_9382` vs `Ascend910B`/`Ascend910B4`/`Ascend950PR`/`Ascend310P3`), and ACLGraph capture decline
  - Unified `1535/1536` `auto` threshold & `enable_wy_cp=False`
  - Mutual-exclusion guards (RecoverSSM, PCP, MTP, prefix cache, unsplit mixed)
  - Real `AscendGatedDeltaNetAttention._forward_core` zero-copy identity and per-slot `conv_state` / `ssm_state` write isolation across pure prefill, mixed decode-prefill (`split_conv=True`), and fallback paths
- [x] 7 upstream GDN CPU UT files on `b2a5e62`: identical **`93 passed, 1 failed`** on unmodified and patched trees (`test_gdn_aligned_indices.py` `triton-ascend 3.6.0` pre-existing failure).
- [x] CI auto-discovery confirmed under `.github/workflows/_selected_tests.yaml` (`tests/ut/**`).

### 2. Atlas A3 NPU Runtime Validation (`cd01a021ee + 8531e39035`, `torch 2.10.0`, CANN `9.3.0.P253`)
- **Operator Precision**: BF16 `output` **`100.00%` PASS** (`max <= 0.00049 <= 1.0`); Packed == Contiguous `0.0`; FP32 `final_state` `FAIL / maintainer feedback required` (details in `QUALITY_BAR_AND_BASE_TESTS.md`).
- **3-Way Operator Benchmark (11 shapes)**: **`0.7%–29.1%` faster than `FLA-NPU`**, `21.9%–45.5%` faster than `MegaGDN-PTO` raw FP16 (`30.7%–60.6%` vs vLLM BF16+L2+Cast).
- **Real Model E2E & Pinned GSM8K (TP2 BF16)**:
  - Qwen4-35B-A3B steady-state 8K/16K/32K TTFT P50 `-1.92% / -1.59% / -2.07% (-35.9 ms)`; 24-req conc-8 online serve TTFT P95 `-2.98%`, ITL P99 `-4.79%`, `88.0%` call / `99.81%` token hit rate (`+736 MB` HBM).
  - Qwen4-35B-A3B official-chat GSM8K (`0:100`, `max_tokens=2048`, `1.0%` truncation, `100%` TP0 & TP1 hit): `fla 98.0%` vs `flashqla 97.0%` vs `auto 97.0%` (`mean_chosen_logprob` diff `0.0096`).
  - Empirical TP2 warmup (`2048` zero-init + `4096` continuation): both TP0 & TP1 hit FlashQLA (`360/360`), `365.9 ms` continuation (zero compile stall), `1024 (< 1536)` routed to FLA (`30/30`).
  - Preemption recovery (`num_gpu_blocks_override=38`): verified recovery correctness across `2–3` Prometheus preemptions and full GDN recomputation.

---

## Release Note

```release-note
Added an optional FlashQLA-NPU zero-copy packed Gated DeltaNet (GDN) prefill backend for Ascend Atlas A3, explicitly opt-in via `additional_config={"gdn_prefill_backend": "flashqla"|"flashqla_auto"}` or `VLLM_ASCEND_GDN_PREFILL_BACKEND=flashqla|flashqla_auto|auto` (default: `fla`).
```
