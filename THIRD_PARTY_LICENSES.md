# Third-Party Licenses & Code Provenance Audit

`flashqla-npu` is licensed under the **Apache License, Version 2.0** (see `LICENSE` and `NOTICE`).
No proprietary binaries, model weights, or vendored third-party kernel source files are shipped in this repository.

| Component | Relationship | License | Provenance / Audit Notes |
| --- | --- | --- | --- |
| `flashqla/` (`_kernels/`, runtime, dispatch) | Original code in this repo | **Apache-2.0** | Clean-room TileLang-Ascend implementation of chunked WY-fused Gated DeltaNet prefill for Huawei Ascend Atlas A3 (`DAV_2201`). Algorithmic formulation inspired by Gated DeltaNet (Yang et al., 2024) and FlashQLA (MIT). |
| `patches/vllm_ascend_main_*.patch` | Optional upstream adapter patch | **Apache-2.0** | Authored for `vllm-project/vllm-ascend` using upstream SPDX header `SPDX-FileCopyrightText: Copyright contributors to the vLLM project`. |
| `tilelang-ascend` (`0.1.4`) | External runtime compiler dependency (not vendored) | **MIT** | Used to JIT-compile TileLang PrimFuncs to Ascend binaries (`TILELANG_CACHE_DIR`). |
| `vllm` / `vllm-ascend` | External serving engine (not vendored) | **Apache-2.0** | Optional integration target; default `fla` path never imports `flashqla`. |
| `fla_npu` / `torch_npu` | External baseline NPU runtime (not vendored) | **BSD-3-Clause / CANN-OSLA-2.0** | Default Ascend GDN prefill baseline and PyTorch NPU runtime. |
| `huawei-csl/megagdn-pto` + `pto-isa@01666f3b` | External benchmark comparator only (not linked or required) | **Apache-2.0** | Built in an isolated scratch directory solely for the 3-way operator benchmark. |
| `openai/grade-school-math` (`GSM8K`, commit `3101c7d5`) | External public evaluation dataset (not vendored) | **MIT** | Pinned `test.jsonl` SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`. |
