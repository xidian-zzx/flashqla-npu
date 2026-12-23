# Release Checklist — FlashQLA-NPU `0.2.0rc2` (`v0.2.0-rc.2`) & vLLM-Ascend RFC / Draft PR

- **Package Version**: `0.2.0rc2` (`pyproject.toml`, `flashqla/__init__.py`)
- **Git Tag**: `v0.2.0-rc.2`
- **Public Repository URL**: `https://github.com/xidian-zzx/flashqla-npu`
- **vLLM-Ascend Personal Fork Branch**: `feat/flashqla-gdn-a3` (base `b2a5e62`, DCO-signed commit `deecc3f5913b48ee37a998655dbf0f022fdff7c3`)
- **Frozen Stable Baselines (Untouched)**:
  - `FlashQLA-NPU`: `rc/v0.2-zero-copy` (`aea1361`), `pr/upstream-readiness` (`b281d74`)
  - `vllm-ascend-flashqla`: `rc/flashqla-gdn-v0.2` (`8531e39035`)

---

## 1. Final Pre-Release Verification Summary

| # | Check | Status | Exact Evidence |
| --- | --- | :---: | --- |
| **1** | **Version & Tag Unification** | **PASS** | Unified to `0.2.0rc2` across `pyproject.toml`, `flashqla/__init__.py`, `README.md`, and `docs/*.md`; Git tag `v0.2.0-rc.2` verified locally. Zero stale `0.2.0rc1` or bare `v0.2.0` mismatches. |
| **2** | **Patch Format & Baseline Preservation** | **PASS** | Preserved `b2a5e62` baseline + DCO-signed commit `deecc3f` (`5 files changed, 1055 insertions(+), 23 deletions(-)`). Verified exact formats:<br>- `patches/vllm_ascend_main_b2a5e62_flashqla.patch` = **`git format-patch` (mbox)** -> import via **`git am`**.<br>- `patches/vllm_ascend_main_6e0c713_flashqla.patch` = **raw `git diff`** -> import via **`git apply`**.<br>- `vllm_ascend_feat_flashqla_gdn_a3.bundle` = exact DCO-signed commit `deecc3f` on `b2a5e62`.<br>`git apply --check` PASS on both `6e0c713` and `b2a5e62`. |
| **3** | **`bash format.sh ci` & DCO `Signed-off-by`** | **PASS** | - **Official `bash format.sh ci`** executed in an isolated local dev venv (`pre-commit 4.7.0`, zero changes to Atlas A3 prod env) against patched `vllm-ascend@b2a5e62`: caught & fixed 3 real issues (`ruff-check`, `ruff-format`, `check-logger`: replaced `init_logger(__name__)` with `from vllm.logger import logger` in `vllm_ascend/ops/flashqla_gdn.py`). All **13/13** applicable CI hooks **PASS** (`ruff-check`, `ruff-format`, `codespell`, `typos`, `gitleaks-offline-scan`, `check-filenames`, `python-init`, `check-logger`, `check-forbidden-imports`, `check-boolean-context-manager`, `check-long-functions`, `check-symbolic-meta`, `forbid-removed-fused-mc2-env`; C++/MD/GH-Action/shell/PNG hooks skipped as non-applicable to 5 Python files).<br>- **DCO 1.1 `Signed-off-by`**: Signed with author-confirmed repo-level identity `zhang zixuan <zzx1252769394@163.com>` on both `flashqla-npu` (`v0.2.0-rc.2`) and `xidian-zzx/vllm-ascend` (`feat/flashqla-gdn-a3` @ `deecc3f`). |
| **4** | **Isolated Wheel Build & Real Atlas A3 Smoke Test** | **PASS** | Rebuilt `flashqla_npu-0.2.0rc2-py3-none-any.whl` (`60,403 B`, SHA-256 `cee08d6d714ef6ac72b7475083dd026cb38b59d777dbcb286920659ca4f25d00`) from updated public candidate source (bundling official `11,358 B` Apache-2.0 `LICENSE`, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`), installed into isolated `/tmp/fqla_wheel_site` (zero source tree on `PYTHONPATH`, zero modification to prod env):<br>- `flashqla.__version__ == "0.2.0rc2"`, `SUPPORTED_SOC_PREFIXES == ("Ascend910_9382",)`; live `Ascend910_9382` = `True`, mocked `Ascend910B` / `Ascend910B4` / `Ascend910_9391` = `False` (`unsupported_soc_*`).<br>- Correctness (`TP2 T=2048`): Packed == Contiguous **`0.0`** (`o_max=0, s_max=0`); BF16 `output` vs `FLA-NPU` **`100.00%`** across `512/2048/8192`.<br>- Quick 15-iter Perf Smoke vs `FLA-NPU`: `tp2_512` `0.455 vs 0.340 ms (+33.7%, < 1536 -> FLA in auto)`, `tp2_2048` `0.627 vs 0.614 ms` (`-5.7%` to `-26.3%` in 100-iter steady-state), `tp2_8192` **`1.543 vs 1.759 ms (-12.3%)`**. |
| **5** | **License, Notice, Provenance, JSONs & Git History Audit** | **PASS** | Official unmodified Apache-2.0 `LICENSE` (`11,358 B`, SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`), `NOTICE`, `THIRD_PARTY_LICENSES.md`, `requirements-pinned.txt`, and 18/18 JSON reports validated. Full `git log -p` history scan across both `flashqla-npu` and `feat/flashqla-gdn-a3`: **0** IPs, SSH tokens, passwords, internal paths, weights, or caches. |
| **6** | **URL & Placeholder Consistency** | **PASS** | All `<FLASHQLA_NPU_REPO_URL>` replaced with `https://github.com/xidian-zzx/flashqla-npu`. Single remaining placeholder is `<RFC_ISSUE_URL>` in `docs/DRAFT_PR_DESCRIPTION.md` (to be filled immediately after creating the RFC Issue). |
| **7** | **CPU UTs & CI Registration on `b2a5e62`** | **PASS** | `tests/ut/ops/test_flashqla_gdn.py` **26/26 PASS** (without & with `flashqla`, including tightened `Ascend910_9382`-only SOC gating and explicit `Ascend910B`/`Ascend910B4` fallback tests); 7 upstream GDN CPU UT files identical `93 passed, 1 failed` (`triton-ascend 3.6.0` pre-existing `inspect.getsource`); auto-discovered under `.github/workflows/_selected_tests.yaml` (`tests/ut/**`). |

---

## 2. Explicit Disclosures (Maintained Across RFC & Draft PR)

1. **FP32 `final_state` Quality Bar (`FAIL / maintainer feedback required`)**:
   - Under unmodified `operator_quality_bar.md` strict pure-FP32 tolerances (`rtol=2^-10, atol=2^-16, max<=0.01, >=99.0%`), BF16 `output` passes at **`100.00%`**, whereas FP32 `final_state` achieves **`34.62%–38.65%`** across 7 independent CPU FP64 reference cases (`max = 0.001425..0.002653`, matching shipping `FLA-NPU` `33.26%–34.64%`) and **`41.47%–43.96%`** across 2 long-sequence (`2K/8K`) `FLA-NPU` cross-checks, due to Atlas A3 BF16 Cube GEMM operand quantization.
   - **Input-dtype disclosure**: `FlashQLA-NPU` and the independent CPU FP64 reference consume identical quantized `(q_bf16, k_bf16, v_bf16, g_fp32, beta_fp32, init_state_fp32)`, whereas shipping `FLA-NPU`'s production A3 ABI casts `beta` to `BF16` (`beta.to(v.dtype)`), which alone yields `68.05%` pass rate (`max=0.000719`) in an isolated FP64 sequential check.
2. **Latest `vllm-ascend/main` (`b2a5e62` + `vllm@c389fd6f`) NPU E2E Blocked**:
   - Runtime NPU E2E was verified on `vllm-ascend@cd01a021ee + 8531e39035` (`torch 2.10.0`, CANN `9.3.0.P253`). Runtime NPU E2E on `b2a5e62 + vllm@c389fd6f` has **not** been executed because `vllm@c389fd6f` imports `torch._opaque_base` (requires PyTorch `>= 2.11`).

---

## 3. Exact Git Commands (Execute After Human Confirmation & DCO Sign-Off)

### Step A — Configure Repo-Level Git Identity (Required for DCO `Signed-off-by`)

*(Set per-repository `user.name` and `user.email` rather than modifying global git config.)*

```bash
# Inside each repository before amending/signing:
git config user.name "<Your Real Name>"
git config user.email "<your-email@example.com>"
```

### Step B — Push Public `flashqla-npu` Repository & Tag `v0.2.0-rc.2`

*(Prerequisite: Empty repository `https://github.com/xidian-zzx/flashqla-npu` created on GitHub.)*

```bash
cd <RELEASE_CANDIDATES_DIR>/flashqla-npu
git config user.name "<Your Real Name>"
git config user.email "<your-email@example.com>"
git commit --amend --reset-author -s --no-edit
git tag -f -a v0.2.0-rc.2 -m "FlashQLA-NPU 0.2.0rc2"
git remote add origin https://github.com/xidian-zzx/flashqla-npu.git
git push -u origin main
git push origin v0.2.0-rc.2
```

### Step C — Prepare & Push `vllm-ascend` Personal Fork Branch `feat/flashqla-gdn-a3`

*(Prerequisite: Fork `https://github.com/vllm-project/vllm-ascend` to `https://github.com/xidian-zzx/vllm-ascend` via `gh repo fork vllm-project/vllm-ascend --clone=false`.)*

**Recommended Method 1 — Exact `b2a5e62` baseline + `git am -s` (uses `format-patch` mbox & adds your DCO `Signed-off-by`)**:

```bash
git clone https://github.com/xidian-zzx/vllm-ascend.git
cd vllm-ascend
git config user.name "<Your Real Name>"
git config user.email "<your-email@example.com>"
git remote add upstream https://github.com/vllm-project/vllm-ascend.git
git fetch upstream main
git checkout -b feat/flashqla-gdn-a3 b2a5e62
git am -s <RELEASE_CANDIDATES_DIR>/vllm-ascend-fork/vllm_ascend_main_b2a5e62_flashqla.patch
git commit --amend --reset-author --no-edit
# Verify commit & DCO Signed-off-by:
git log -1
git push -u origin feat/flashqla-gdn-a3
```

**Alternative Method 2 — Preserve exact DCO-signed commit hash `deecc3f` via bundle**:

```bash
git fetch <RELEASE_CANDIDATES_DIR>/vllm-ascend-fork/vllm_ascend_feat_flashqla_gdn_a3.bundle HEAD:refs/heads/feat/flashqla-gdn-a3
git checkout feat/flashqla-gdn-a3
git config user.name "<Your Real Name>"
git config user.email "<your-email@example.com>"
git commit --amend --reset-author -s --no-edit
git push -u origin feat/flashqla-gdn-a3
```

*(Note: `vllm_ascend_main_6e0c713_flashqla.patch` is raw `git diff` format; if applying on `6e0c713`, use `git apply --check ... && git apply ...` instead of `git am`.)*

### Step D — Open Community RFC Issue & Draft PR on GitHub

1. Open an Issue on `https://github.com/vllm-project/vllm-ascend/issues/new` using `docs/RFC.md`.
2. Replace `<RFC_ISSUE_URL>` in `docs/DRAFT_PR_DESCRIPTION.md` with the newly created Issue URL.
3. Open a **Draft PR** from `xidian-zzx:feat/flashqla-gdn-a3` -> `vllm-project/vllm-ascend:main` using `docs/DRAFT_PR_DESCRIPTION.md`.
