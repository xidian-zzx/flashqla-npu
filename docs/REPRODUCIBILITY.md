# Reproducibility Guide: FlashQLA-NPU for vLLM-Ascend

This guide provides exact, self-contained instructions and pinned software/dataset metadata to reproduce every result in the RFC and Draft PR.

---

## 1. Exact Tested Hardware & Software Manifest

| Component | Exact Measured Version / Commit |
| --- | --- |
| **Hardware** | Huawei Ascend Atlas A3 (`Ascend910_9382`, 2x logical NPU dies, 65,536 MB HBM/die) |
| **OS / Arch** | `Linux-5.10.0-343.0.0.244.oe2203sp4.aarch64` (`aarch64`, `glibc 2.35`) |
| **NPU Driver / `npu-smi`** | `26.2.rc1` |
| **CANN** | `9.3.0.P253` |
| **Python** | `3.12.13` |
| **PyTorch / `torch_npu`** | `torch 2.10.0+cpu` / `torch_npu 2.10.0.post7` |
| **Triton** | `triton 3.6.0` (`triton-ascend`) |
| **TileLang-Ascend** | `tilelang-ascend 0.1.4` |
| **`transformers` / `numpy` / `pytest`** | `transformers 5.19.0`, `numpy 1.26.4`, `pytest 8.4.2` |
| **`flashqla-npu`** | `0.2.0rc2` (frozen verified baseline `aea1361`, Apache-2.0) |
| **`vllm` (NPU runtime verified)** | `0.1.dev1+g65ada0c40` |
| **`vllm-ascend` (NPU runtime verified)** | Base `cd01a021ee` + FlashQLA integration (`8531e39035`) |
| **`vllm-ascend` (isolated `main` patch & CPU UTs)** | `6e0c713` (`patches/vllm_ascend_main_b2a5e62_flashqla.patch (format-patch / `git am`) & patches/vllm_ascend_main_6e0c713_flashqla.patch (raw diff / `git apply`)`) |
| **Paired `vllm` (`main`)** | `c389fd6f` *(requires PyTorch `>= 2.11` for `torch._opaque_base`; not runtime-NPU executed on `torch 2.10.0`)* |

---

## 2. Installation & Patch Application

### 2.1 Optional `flashqla-npu` Package

```bash
git clone https://github.com/xidian-zzx/flashqla-npu flashqla-npu
cd flashqla-npu
pip install --no-build-isolation --no-deps -e .
```

Default `vllm-ascend` execution (`gdn_prefill_backend` unset or `"fla"`) works identically **without** `flashqla-npu` installed and never imports `flashqla`.

### 2.2 Apply the Unified 5-File Patch to `vllm-ascend` `main` (`6e0c713`)

```bash
git clone https://github.com/vllm-project/vllm-ascend.git
cd vllm-ascend
git checkout b2a5e62
# Format-patch (mbox) preserving DCO-signed commit deecc3f (use -s if adding another sign-off):
git am -s <FLASHQLA_NPU_DIR>/patches/vllm_ascend_main_b2a5e62_flashqla.patch

# Or on 6e0c713 using raw git diff:
# git checkout 6e0c713 && git apply --check <FLASHQLA_NPU_DIR>/patches/vllm_ascend_main_6e0c713_flashqla.patch
python3 -m py_compile \
  vllm_ascend/ascend_config.py \
  vllm_ascend/attention/gdn.py \
  vllm_ascend/envs.py \
  vllm_ascend/ops/flashqla_gdn.py \
  tests/ut/ops/test_flashqla_gdn.py
```

---

## 3. CPU-Only CI & Isolated `main@6e0c713` Verification

### 3.1 Formal Upstream CPU Unit Test (`tests/ut/ops/test_flashqla_gdn.py`)

Run in an isolated `vllm-ascend@6e0c713` worktree **without** `flashqla` installed, and repeat **with** `flashqla` installed:

```bash
pytest --noconftest -v tests/ut/ops/test_flashqla_gdn.py
```

Expected: **`26 passed`** in both environments, covering:
- `mode="fla"` (unset and explicit) never imports `flashqla`
- `additional_config["gdn_prefill_backend"]` vs `VLLM_ASCEND_GDN_PREFILL_BACKEND` precedence, and verification that `kda_prefill_backend` remains untouched (`("auto", "triton")`)
- Missing `flashqla` package genuinely reaches `import flashqla` (using valid `prebuilt_meta`) and falls back cleanly
- Unified `auto` shape threshold (`< 1536` -> FLA; `>= 1536` -> FlashQLA; TP1 `8192` -> FLA) and `enable_wy_cp=False`, `allow_graph_capture=False`
- Mutual exclusion before `causal_conv1d_fn`: RecoverSSM, PCP (`pcp_world_size > 1`), MTP (`has_spec_decode`), prefix-cache checkpoints, unsplit mixed decode-prefill, FP16, CPU, empty prefill
- Real `AscendGatedDeltaNetAttention._forward_core()` pure-prefill zero-copy (`head_num=0`, `data_ptr` identity, single conv & single SSM write), mixed decode+prefill disjoint single-write (`split_conv=True`), and fallback preservation (`head_num = (2*Hk+Hv)//tp`)

### 3.2 Upstream GDN CPU UT Parity on Isolated `main@6e0c713`

```bash
pytest --noconftest -q \
  tests/ut/ops/test_gdn_checkpoint_dispatch.py \
  tests/ut/ops/test_gdn_fla_compat.py \
  tests/ut/ops/test_gdn_chunk_meta.py \
  tests/ut/ops/test_gdn_decode_qkv.py \
  tests/ut/ops/test_gdn_layout.py \
  tests/ut/ops/test_gdn_window_guard.py \
  tests/ut/ops/test_gdn_aligned_indices.py
```

Expected on both unmodified and patched `6e0c713`: identical `93 passed, 1 failed` (`test_gdn_aligned_indices.py::test_kernel_has_no_pointer_tensors` due to `triton-ascend 3.6.0` `inspect.getsource(JITFunction)`).

---

## 4. Strict Operator Quality Bar Precision Audit (NPU Required — P0-1)

```bash
export TILELANG_CACHE_DIR=<CACHE_DIR>
python3 tests/test_quality_bar_precision.py
```

Outputs `reports/quality_bar_elementwise_precision.json` comparing against an **independent CPU FP64 sequential reference** on identical quantized inputs, plus a 4-stage BF16 Cube GEMM error decomposition. Official tolerances are unmodified:
- BF16 `output`: **`100.00%` PASS** (`9/9` cases, `max <= 0.00049 <= 1.0`).
- FP32 `final_state`: explicitly marked **`FAIL / maintainer feedback required`** (`34.62%–38.65% < 99.0%` under strict `rtol=2^-10, atol=2^-16`; `max = 0.001425..0.002653 <= 0.01`, matching/exceeding shipping `FLA-NPU` `33.26%–36.49%` due to Atlas A3 BF16 Cube GEMM operand quantization).

---

## 5. Fair 3-Way Operator Benchmark (`MegaGDN-PTO` vs `FLA-NPU` vs `FlashQLA-NPU`)

```bash
git clone --recursive https://github.com/huawei-csl/megagdn-pto.git <SCRATCH_DIR>/megagdn-pto
# Build mega_kernel_D128_C128_MEMORY_BASE.so in <SCRATCH_DIR>/megagdn-pto (isolated)
python3 benchmarks/bench_3way_megagdn_fla_flashqla.py \
  --megagdn-dir <SCRATCH_DIR>/megagdn-pto \
  --out-json reports/benchmark_3way_megagdn_fla_flashqla.json
```

---

## 6. Unified `auto` Threshold (`1536`), Startup Breakdown & Empirical TP2 Warmup (P0-5)

In `mode="auto"`, FlashQLA uses a **single unified threshold of `total_tokens >= 1536`** (with TP4 single-seq `T < 2048` and TP1 single-seq `T >= 8192` routed to `FLA-NPU` BNSD).

### 6.1 Startup Phase Breakdown (`reports/qwen4_35b_tp2/telemetry_and_warmup_summary.json`)

| Phase | Measured Latency | Notes |
| --- | ---: | --- |
| Cold TileLang compile (empty `TILELANG_CACHE_DIR`) | `39.346 s` | Once per `(Hk, Hv, D, flags)` tuple (`3.47 MB` disk cache) |
| Warm TileLang cache load (isolated single process) | `1.259 s` | **31.3x faster** than cold compile |
| Qwen4-35B-A3B `vllm serve` weight + ACLGraph ready | `136–265 s` | 105.9 GiB BF16 weights + Host PLE UVA + ACLGraph |
| Steady-state TP2 `2K` GDN operator | `0.452 ms` | Zero runtime recompilation across `T`, `N`, `NT` |

### 6.2 Empirical TP2 Zero-Init + Continuation Warmup (`benchmarks/bench_qwen4_tp2_warmup_verify.py`)

```bash
python3 benchmarks/bench_qwen4_tp2_warmup_verify.py
```

Verified on real `Qwen4-35B-A3B` TP2 (`mode="auto"`, `--max-num-batched-tokens 2048`, `reports/qwen4_35b_tp2/tp2_warmup_verification.json`):
- **Warmup #1 (`2048 >= 1536`, zero-init)**: `39.57 s` (one-time init across both TP workers)
- **Warmup #2 (`4096 -> 2048 zero-init + 2048 non-zero-state continuation`)**: **`365.9 ms`** (zero continuation compile stall — same compiled binary)
- **Post-warmup live `2048` requests**: `[178.4, 176.4, 178.7] ms`
- **Post-warmup live `4096` chunked continuation requests**: `[369.7, 353.1, 358.8] ms`
- **Per-worker hit telemetry**: **TP0 = `360` FlashQLA (`2048`) / `30` FLA (`1024`)**, **TP1 = `360` FlashQLA (`2048`) / `30` FLA (`1024`)** — proving **both TP workers** hit FlashQLA above `1536` and route `< 1536` to FLA.

**Production Serving Recommendation**: Mount a persistent `TILELANG_CACHE_DIR` (`~3.5 MB`/rank) and issue one `>= 1536`-token (e.g. `2048`-token) warmup request plus one `2x`-chunk continuation request (`4096` tokens when `max_num_batched_tokens=2048`) before attaching traffic.

---

## 7. Pinned Public GSM8K Evaluation (Official Chat Template & Raw Prompts)

Dataset: `openai/grade-school-math` `test.jsonl` (`commit 3101c7d5072418e28b9008a6636bde82a006892c`, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`), slice `0:100`, greedy `temperature=0.0, top_p=1.0, seed=42`, TP2 BF16.

```bash
# P0-2 Qwen4-35B-A3B official chat template (enable_thinking=False, max_tokens=2048, logprobs=5):
python3 benchmarks/bench_qwen4_gsm8k_official_chat.py --limit 100 --max-tokens 2048
```

---

## 8. Qwen4-35B-A3B Telemetry & Forced Preemption Recovery

```bash
# Repeated 8K/16K/32K TTFT + 24-request conc-8 online serving:
python3 benchmarks/bench_qwen4_telemetry_and_warmup.py --model <MODEL_DIR>/Qwen4-35B-A3B

# Forced KV-cache preemption recovery correctness & empirical telemetry (num_gpu_blocks_override=38):
python3 benchmarks/bench_qwen4_true_preemption.py
```

---

## 9. License & Third-Party Attribution

- `flashqla-npu` package: **Apache-2.0** (`LICENSE`, `NOTICE`, `pyproject.toml`).
- `vllm-ascend` integration patch & CPU CI test: **Apache-2.0** (`# SPDX-FileCopyrightText: Copyright contributors to the vLLM project`).
- External non-vendored dependencies: `tilelang-ascend` (MIT), `vllm` / `vllm-ascend` (Apache-2.0), `fla_npu` / `torch_npu` (BSD-3-Clause / CANN-OSLA-2.0), `huawei-csl/megagdn-pto` (Apache-2.0, benchmark comparator only), `openai/grade-school-math` (MIT).
