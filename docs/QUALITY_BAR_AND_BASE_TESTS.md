# Operator Contribution Quality Bar Audit, 3-Way Comparison & Verification Matrix

This document records complete, unmodified verification evidence against `vllm-ascend` (`docs/source/developer_guide/contribution/operator_quality_bar.md`). Official tolerances are **not relaxed**.

---

## 1. Operator Contribution Quality Bar Audit (`reports/quality_bar_elementwise_precision.json`)

We explicitly separate the two evaluation references:
- **Group A — Independent CPU FP64 Sequential Reference (7 cases)**: 6 single-step TP1/TP2/TP4/aligned/non-aligned/varlen shapes (`T = 256..596`) plus 1 two-step chained stateful update (`chained_2step_stateful`). The CPU FP64 reference consumes the same quantized inputs (`q_bf16`, `k_bf16`, `v_bf16`, `g_fp32`, `beta_fp32`, `init_state_fp32`) as `FlashQLA-NPU`. **Input precision note**: shipping `FLA-NPU`'s production A3 ABI casts `beta` to `BF16` (`beta.to(v.dtype)`), whereas both `FlashQLA-NPU` and the CPU FP64 reference consume `FP32` `beta` (isolating BF16 `beta` alone in FP64 gives `68.05%` pass, `max = 0.000719`, shown in the decomposition table below).
- **Group B — Long-Sequence `FLA-NPU` Cross-Check (2 cases)**: `tp2_long_2048_init` (`T = 2048`) and `tp2_long_8192_init` (`T = 8192`), compared against shipping `FLA-NPU` (exact production A3 ABI) rather than sequential CPU FP64.

| Quality Bar Check (`operator_quality_bar.md`) | Scope | Strict Status | Measured Evidence |
| --- | --- | :---: | --- |
| **BF16 `output`** (`rtol=2^-6`, `atol=2^-6`, `max <= 1.0`, `>= 99.0%`) | Group A (7 cases vs CPU FP64) & Group B (2 cases vs `FLA-NPU`) | **PASS** | **`100.00%`** pass rate across all 7 FP64 cases (`max = 0.00022..0.00033`) and both `2K/8K` `FLA-NPU` cases (`max = 0.00037..0.00049`). |
| **FP32 `final_state`** (`rtol=2^-10`, `atol=2^-16`, `max <= 0.01`, `>= 99.0%`) | Group A (7 cases vs CPU FP64) | **FAIL / maintainer feedback required** | Elementwise pass rate **`34.62%–38.65%`** (`< 99.0%`), `max_abs_err = 0.001425..0.002653 <= 0.01`, `cosine > 0.999999`. Shipping `FLA-NPU` shows the same failure on the same 6 single-step cases (**`33.26%–34.64%`**, `max = 0.001539..0.002672`). |
| **FP32 `final_state`** (`rtol=2^-10`, `atol=2^-16`, `max <= 0.01`, `>= 99.0%`) | Group B (2 long cases `2K/8K` vs `FLA-NPU`) | **FAIL / maintainer feedback required** | Elementwise agreement vs `FLA-NPU` **`41.47%–43.96%`** (`< 99.0%`), `max_abs_err = 0.002173..0.002649 <= 0.01`, `p99 = 0.000515..0.000541`. |
| **Packed Zero-Copy vs Contiguous** | All 9 cases + 42-shape matrix | **PASS** | `0.0` max diff between packed and contiguous FlashQLA APIs across all tested cases. |
| **Multi-Step Stateful Update** (`chained_2step_stateful`) | Group A (Call 2 consumes Call 1 state vs CPU FP64) | **BF16 PASS / FP32 FAIL*** | `o2` **`100.00%`** (`max = 0.00029`, PASS); `st2` `38.65% < 99.0%` (`max = 0.002653 <= 0.01`, `FAIL / maintainer feedback required`). |
| **State Isolation & Single-Write** | `test_packed_qkv.py` + `tests/ut/ops/test_flashqla_gdn.py` | **PASS** | `conv_state` diff `0.0`, `keep_meta` excluded slots `0.0`; per-slot `conv_state` / `ssm_state` write isolation verified in CPU UTs. |
| **Recompilation Risk** | Single compiled binary per TP head config | **PASS** | Compile key `(Hk, Hv, D, l2norm, state_v_first, strided)` is invariant to `T`, `N`, `NT`, and zero-init vs continuation. |

### 1.1 Independent FP64 Intermediate Error Decomposition (`tp2_256_nonzero_init_seed101`)

Using an independent CPU FP64 chunked WY simulator on the exact same quantized inputs (`q_bf16`, `k_bf16`, `v_bf16`, `g_fp32`, `beta_fp32`, `init_fp32`) and selectively casting Cube GEMM operands to BF16 (Atlas A3 Cube Unit hardware operand precision, 7-bit mantissa):

| Configuration vs Independent CPU FP64 Sequential Ref | FP32 `final_state` Pass% (`rtol=2^-10, atol=2^-16`) | `p50` | `p90` | `p99` | `max_abs_err` (`<= 0.01`) | Strict Status |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pure FP64 Chunked WY** (no BF16 GEMM cast) | **100.00%** | `0.0` | `0.0` | `0.0` | `0.000000` | **PASS** |
| **FP64 WY + BF16 KKT/WY GEMMs only** | `63.08%` | `2.38e-5` | `8.20e-5` | `1.92e-4` | `0.000636` | FAIL |
| **FP64 WY + BF16 State-Update GEMMs only** | `50.16%` | `3.23e-5` | `1.16e-4` | `2.79e-4` | `0.001085` | FAIL |
| **FP64 WY + All Cube GEMMs BF16 (A3 HW limit)** | `43.02%` | `3.91e-5` | `1.40e-4` | `3.49e-4` | `0.001521` | FAIL |
| **FP64 Seq Ref with BF16 `beta` only** (`FLA` input cast) | `68.05%` | `2.22e-5` | `7.25e-5` | `1.60e-4` | `0.000719` | FAIL |
| **`FlashQLA-NPU` (TileLang A3)** | `37.95%` | `4.52e-5` | `1.59e-4` | `3.80e-4` | `0.001276` | **FAIL / maintainer feedback required** |
| **`FLA-NPU` (Shipping AscendC prod ABI)** | `36.49%` | `4.76e-5` | `1.66e-4` | `3.95e-4` | `0.001607` | **FAIL / maintainer feedback required** |

**Conclusion**: Chunked WY is exact in FP64 (`100.00%`, `max = 0.0`). Intermediate BF16 Cube GEMM operand quantization on Atlas A3 bounds both `FlashQLA-NPU` and shipping `FLA-NPU` to `~33%–43%` elementwise pass rate under pure-FP32 `rtol=2^-10, atol=2^-16` while keeping `max_abs_err <= 0.0027 <= 0.01`.

### 1.2 Detailed Case Tables

#### Group A: vs Independent CPU FP64 Sequential Reference (7 cases)

| Case (`D=128`) | Packed == Contig | FlashQLA BF16 `output` (`pass%`, `max`) | FlashQLA FP32 `state` (`pass%`, `max`, `p99`, status) | FLA-NPU FP32 `state` (`pass%`, `max`, status) |
| --- | :---: | --- | --- | --- |
| `tp2_aligned_256_zero_init` | `0.0` | **100.00%**, `0.00022` (PASS) | `36.64%`, `0.002229`, `0.000435` (FAIL*) | `34.64%`, `0.002116` (FAIL*) |
| `tp2_aligned_512_nonzero_init` | `0.0` | **100.00%**, `0.00029` (PASS) | `35.70%`, `0.001534`, `0.000404` (FAIL*) | `34.52%`, `0.001539` (FAIL*) |
| `tp2_nonalign_333_init` | `0.0` | **100.00%**, `0.00024` (PASS) | `34.62%`, `0.001425`, `0.000415` (FAIL*) | `33.26%`, `0.001732` (FAIL*) |
| `tp2_varlen_mixed_init` | `0.0` | **100.00%**, `0.00033` (PASS) | `35.48%`, `0.002507`, `0.000430` (FAIL*) | `33.82%`, `0.001922` (FAIL*) |
| `tp1_varlen_nonalign` | `0.0` | **100.00%**, `0.00025` (PASS) | `36.09%`, `0.002399`, `0.000448` (FAIL*) | `33.77%`, `0.002573` (FAIL*) |
| `tp4_varlen_nonalign` | `0.0` | **100.00%**, `0.00025` (PASS) | `35.73%`, `0.002297`, `0.000433` (FAIL*) | `34.56%`, `0.002672` (FAIL*) |
| `chained_2step_stateful` (Step 2) | `0.0` | **100.00%**, `0.00029` (PASS) | `38.65%`, `0.002653`, — (FAIL*) | — |

#### Group B: Long-Sequence Cross-Check vs Shipping `FLA-NPU` (2 cases; not run against sequential CPU FP64)

| Case (`D=128`) | Packed == Contig | FlashQLA vs FLA BF16 `output` (`pass%`, `max`) | FlashQLA vs FLA FP32 `state` (`pass%`, `max`, `p99`, status) |
| --- | :---: | --- | --- |
| `tp2_long_2048_init` | `0.0` | **100.00%**, `0.00037` (PASS) | `43.96%`, `0.002173`, `0.000515` (FAIL*) |
| `tp2_long_8192_init` | `0.0` | **100.00%**, `0.00049` (PASS) | `41.47%`, `0.002649`, `0.000541` (FAIL*) |

*\*`FAIL / maintainer feedback required` under strict unmodified `FP32: rtol=2^-10, atol=2^-16, >= 99.0%`.*

---

## 2. Fair 3-Way Operator Comparison (`reports/benchmark_3way_megagdn_fla_flashqla.json`)

Measured on the same Atlas A3 die (`Ascend910_9382`, CANN `9.3.0.P253`, `torch 2.10.0`, wall-sync P50 ms):
- vs **`FLA-NPU`** (production A3 ABI): **`0.7%–29.1%` faster** across 11/11 tested shapes.
- vs **`MegaGDN-PTO`**: **`21.9%–45.5%` faster** (raw FP16) / **`30.7%–60.6%` faster** (vLLM-equivalent BF16+L2+Cast).

| Shape (`D=128`, Zero Init) | `MegaGDN-PTO` vLLM BF16+L2+Cast | `MegaGDN-PTO` Raw FP16 | `FLA-NPU` BNSD | **`FlashQLA-NPU` Packed** | vs FLA | vs MegaGDN (raw / vLLM) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tp2_512` | 0.930 ms | 0.671 ms | 0.516 ms | **0.366 ms** | **-29.1%** | **-45.5% / -60.6%** |
| `tp2_2048` | 1.226 ms | 0.912 ms | 0.798 ms | **0.588 ms** | **-26.3%** | **-35.5% / -52.0%** |
| `tp2_4096` | 1.628 ms | 1.276 ms | 1.112 ms | **0.885 ms** | **-20.4%** | **-30.6% / -45.6%** |
| `tp2_8192` | 2.539 ms | 2.105 ms | 1.814 ms | **1.519 ms** | **-16.3%** | **-27.8% / -40.2%** |
| `tp2_16384` | 4.496 ms | 3.717 ms | 3.251 ms | **2.693 ms** | **-17.2%** | **-27.5% / -40.1%** |
| `tp2_32768` | 9.289 ms | 7.242 ms | 6.533 ms | **5.324 ms** | **-18.5%** | **-26.5% / -42.7%** |
| `tp2_varlen_aln` | 1.521 ms | 1.196 ms | 0.968 ms | **0.818 ms** | **-15.5%** | **-31.6% / -46.2%** |
| `tp2_varlen_non` | 2.262 ms | 1.876 ms | 1.424 ms | **1.299 ms** | **-8.8%** | **-30.8% / -42.6%** |
| `tp1_8192` | 4.508 ms | 3.714 ms | 2.699 ms | **2.679 ms** | **-0.7%** | **-27.9% / -40.6%** |
| `tp4_8192` | 2.095 ms | 1.685 ms | 1.448 ms | **1.219 ms** | **-15.8%** | **-27.7% / -41.8%** |
| `tp4_32768` | 5.696 ms | 5.055 ms | 4.652 ms | **3.949 ms** | **-15.1%** | **-21.9% / -30.7%** |

*Fairness disclosure*: `MegaGDN-PTO` uses FP16 activations and FP16 internal recurrent state, external L2Norm, per-call scratch allocations, and falls back to Triton on non-zero `initial_state`. Both `FLA-NPU` and `FlashQLA-NPU` operate natively in BF16 with FP32 recurrent state, fused L2Norm, and non-zero-state continuation.

---

## 3. Verification Scope Separation Matrix

| Verification Tier | Tree / Environment | Measured Result | Limitations |
| --- | --- | --- | --- |
| **Runtime NPU & Real Model E2E** | `vllm-ascend@cd01a021ee` + integration (`8531e39035`), `vllm 0.1.dev1+g65ada0c40`, `flashqla@aea1361`, `torch 2.10.0`, CANN `9.3.0.P253` | Verified on Atlas A3 (2x `Ascend910_9382`): operator precision, 3-way benchmark, Qwen3.5/3.6/4 E2E, GSM8K, TP2 warmup, forced preemption recovery, and baseline UT parity (`4 failed, 136 passed` identical on unmodified & patched). | Older `vllm-ascend` base than latest `main`. |
| **Isolated Latest `main` Static, Format & CPU UTs** | `vllm-ascend@6e0c713` AND `vllm-ascend@b2a5e62` (branch `feat/flashqla-gdn-a3`, commit `deecc3f`) | `git apply --check` PASS on both `6e0c713` and `b2a5e62`; official `bash format.sh ci` (`13/13` applicable CI hooks) PASS; **`tests/ut/ops/test_flashqla_gdn.py` 26/26 PASS** (both without & with `flashqla`); 7 upstream GDN CPU UT files identical **`93 passed, 1 failed`** (`test_gdn_aligned_indices.py` `triton-ascend 3.6.0` pre-existing failure); CI auto-discovery under `tests/ut/**` confirmed. | CPU-only UTs (`--noconftest`); does not execute NPU kernels on latest `main`. |
| **Latest `main` Runtime NPU E2E** | `vllm-ascend@b2a5e62` + `vllm@c389fd6f` | **Not yet executed (Blocked)** | Paired `vllm@c389fd6f` requires PyTorch `>= 2.11` (`torch._opaque_base`), while the stable A3 container runs `torch 2.10.0`. |
