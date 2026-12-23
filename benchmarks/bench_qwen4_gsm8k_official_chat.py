#!/usr/bin/env python3
"""P0-2 Official Chat-Template GSM8K Evaluation on Qwen4-35B-A3B (TP2 BF16).

Fixes the high truncation rate of the earlier 512-token raw-text GSM8K run by:
  1. Using Qwen4's official `tokenizer.apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`.
  2. Providing sufficient generation length (`max_tokens=2048`).
  3. Recording per-problem outputs, exact truncation rate (`finish_reason == "length"`),
     top-5 logprobs diffs against `fla`, AND per-worker (TP0 & TP1) backend hit rates.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "public_gsm8k_qwen4_chat"
MODEL = os.environ.get("FLASHQLA_MODEL_DIR", "Qwen/Qwen4-35B-A3B")
DATASET = os.environ.get("FLASHQLA_GSM8K_PATH", "./datasets/gsm8k_test.jsonl")
CACHE_DIR = os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang")
DATASET_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"


def extract_gold(ans: str) -> str:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans)
    return m.group(1).replace(",", "").strip() if m else ""


def extract_pred(text: str) -> str:
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m2 = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""


def run_worker_eval(backend: str, limit: int, max_tokens: int) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    ds_bytes = Path(DATASET).read_bytes()
    ds_sha = hashlib.sha256(ds_bytes).hexdigest()
    rows = [json.loads(ln) for ln in ds_bytes.decode("utf-8").splitlines()[:limit]]

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    prompts = []
    for r in rows:
        user_msg = (
            "Solve the following grade-school math problem step by step. "
            "At the very end of your response, write the final numeric answer "
            "after '#### ' (for example: #### 42).\n\n"
            f"Problem: {r['question']}"
        )
        p = tok.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(p)

    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=2,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=4096,
        max_num_batched_tokens=8192,
        max_num_seqs=128,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
    )
    load_s = round(time.perf_counter() - t0, 2)

    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        seed=42,
        logprobs=5,
    )
    t1 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    wall_s = round(time.perf_counter() - t1, 3)

    records = []
    correct = 0
    truncated = 0
    tot_in = 0
    tot_out = 0
    for idx, (row, out) in enumerate(zip(rows, outs)):
        comp = out.outputs[0]
        text = comp.text
        gold = extract_gold(row["answer"])
        pred = extract_pred(text)
        ok = (pred == gold and gold != "")
        is_trunc = (comp.finish_reason == "length")
        if ok:
            correct += 1
        if is_trunc:
            truncated += 1
        n_in = len(out.prompt_token_ids)
        n_out = len(comp.token_ids)
        tot_in += n_in
        tot_out += n_out

        # Extract first-token top-5 logprobs and mean chosen-token logprob
        first_top5 = {}
        first_tid = int(comp.token_ids[0]) if n_out > 0 else -1
        first_lp = None
        chosen_lps = []
        if comp.logprobs:
            step0 = comp.logprobs[0]
            if step0:
                first_top5 = {str(tid): round(float(lp.logprob), 6) for tid, lp in step0.items()}
                if first_tid in step0:
                    first_lp = round(float(step0[first_tid].logprob), 6)
            for tid, step_lps in zip(comp.token_ids, comp.logprobs):
                if step_lps and tid in step_lps:
                    chosen_lps.append(float(step_lps[tid].logprob))

        records.append({
            "idx": idx,
            "gold": gold,
            "pred": pred,
            "correct": ok,
            "finish_reason": comp.finish_reason,
            "truncated": is_trunc,
            "in_tokens": n_in,
            "out_tokens": n_out,
            "first_token_id": first_tid,
            "first_token_logprob": first_lp,
            "first_token_top5": first_top5,
            "mean_chosen_logprob": round(sum(chosen_lps) / max(len(chosen_lps), 1), 6),
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        })

    return {
        "model_name": "Qwen4-35B-A3B",
        "backend": backend,
        "tp": 2,
        "dtype": "bfloat16",
        "chat_template": "official Qwen4Tokenizer.apply_chat_template(add_generation_prompt=True, enable_thinking=False)",
        "dataset": {
            "name": "openai/grade-school-math (GSM8K test split)",
            "commit": DATASET_COMMIT,
            "sha256": ds_sha,
            "slice": f"0:{limit}",
        },
        "sampling": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": 42,
            "logprobs": 5,
        },
        "load_s": load_s,
        "wall_s": wall_s,
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "out_tok_per_s": round(tot_out / max(wall_s, 1e-6), 1),
        "total_tok_per_s": round((tot_in + tot_out) / max(wall_s, 1e-6), 1),
        "correct": correct,
        "total": limit,
        "accuracy_pct": round(100.0 * correct / limit, 2),
        "truncated": truncated,
        "truncation_rate_pct": round(100.0 * truncated / limit, 2),
        "records": records,
    }


def run_parent(limit: int, max_tokens: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for be in ("fla", "flashqla", "auto"):
        hook_dir = f"/tmp/telemetry_hook_gsm8k_chat_{be}"
        os.makedirs(hook_dir, exist_ok=True)
        tbase = f"/tmp/telemetry_counts_gsm8k_chat_{be}.jsonl"
        for old in glob.glob(tbase + "*"):
            try:
                os.unlink(old)
            except OSError:
                pass
        with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as hf:
            hf.write(f"""
import os, json, atexit
_TBASE = {tbase!r}
_COUNTS = {{"flashqla_calls": 0, "flashqla_tokens": 0, "fla_calls": 0, "fla_tokens": 0}}
def _flush():
    if _COUNTS["flashqla_calls"] or _COUNTS["fla_calls"]:
        p = f"{{_TBASE}}.{{os.getpid()}}.json"
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            json.dump({{"pid": os.getpid(), **_COUNTS}}, f)
        os.replace(tmp, p)
atexit.register(_flush)
try:
    import vllm_ascend.ops.flashqla_gdn as _fg
    _orig_plan = _fg.plan_flashqla_prefill
    def _wrapped_plan(*args, **kwargs):
        dec = _orig_plan(*args, **kwargs)
        tok = int(kwargs.get("total_tokens", 0))
        if tok > 0:
            if dec is not None:
                _COUNTS["flashqla_calls"] += 1
                _COUNTS["flashqla_tokens"] += tok
            else:
                _COUNTS["fla_calls"] += 1
                _COUNTS["fla_tokens"] += tok
            _flush()
        return dec
    _fg.plan_flashqla_prefill = _wrapped_plan
except Exception:
    pass
""")
        out_file = OUT_DIR / f"Qwen4-35B-A3B_{be}.json"
        env = os.environ.copy()
        env["VLLM_USE_V1"] = "1"
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        env["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = be
        env["TILELANG_CACHE_DIR"] = CACHE_DIR
        env["PYTHONPATH"] = f"{hook_dir}:" + env.get("PYTHONPATH", "")
        cmd = [sys.executable, __file__, "--worker", be, "--limit", str(limit), "--max-tokens", str(max_tokens), "--out", str(out_file)]
        subprocess.run(cmd, env=env, check=True)
        time.sleep(2)
        data = json.loads(out_file.read_text())
        workers = [json.load(open(tf)) for tf in sorted(glob.glob(tbase + ".*.json"))]
        tot_fc = sum(w["flashqla_calls"] for w in workers)
        tot_ft = sum(w["flashqla_tokens"] for w in workers)
        tot_lc = sum(w["fla_calls"] for w in workers)
        tot_lt = sum(w["fla_tokens"] for w in workers)
        data["backend_hit_telemetry"] = {
            "num_workers": len(workers),
            "per_worker": workers,
            "flashqla_calls": tot_fc,
            "flashqla_tokens": tot_ft,
            "fla_calls": tot_lc,
            "fla_tokens": tot_lt,
            "flashqla_call_hit_rate_pct": round(100.0 * tot_fc / max(tot_fc + tot_lc, 1), 2),
            "flashqla_token_hit_rate_pct": round(100.0 * tot_ft / max(tot_ft + tot_lt, 1), 2),
        }
        out_file.write_text(json.dumps(data, indent=2))
        results[be] = data
        ht = data["backend_hit_telemetry"]
        print(
            f"[Qwen4 GSM8K chat {be:8s}] acc={data['accuracy_pct']:5.1f}% ({data['correct']}/{data['total']}) "
            f"trunc={data['truncation_rate_pct']:4.1f}% wall={data['wall_s']}s tot_tps={data['total_tok_per_s']} "
            f"hit={ht['flashqla_call_hit_rate_pct']}%/{ht['flashqla_token_hit_rate_pct']}% workers={ht['num_workers']}",
            flush=True,
        )

    # Pairwise comparison summary (answers, truncation, logprobs diffs)
    fla_recs = results["fla"]["records"]
    summary = {"dataset_commit": DATASET_COMMIT, "limit": limit, "max_tokens": max_tokens, "backends": {}, "vs_fla": {}}
    for be, d in results.items():
        summary["backends"][be] = {
            "accuracy_pct": d["accuracy_pct"],
            "correct": d["correct"],
            "truncated": d["truncated"],
            "truncation_rate_pct": d["truncation_rate_pct"],
            "wall_s": d["wall_s"],
            "total_tok_per_s": d["total_tok_per_s"],
            "out_tok_per_s": d["out_tok_per_s"],
            "backend_hit_telemetry": d["backend_hit_telemetry"],
        }
    for be in ("flashqla", "auto"):
        recs = results[be]["records"]
        ans_match = sum(1 for a, b in zip(fla_recs, recs) if a["pred"] == b["pred"])
        txt_match = sum(1 for a, b in zip(fla_recs, recs) if a["text_sha256"] == b["text_sha256"])
        tok0_match = sum(1 for a, b in zip(fla_recs, recs) if a["first_token_id"] == b["first_token_id"])
        both_nt = [(a, b) for a, b in zip(fla_recs, recs) if not a["truncated"] and not b["truncated"]]
        nt_ans_match = sum(1 for a, b in both_nt if a["pred"] == b["pred"])
        # Shared top-5 first-token logprob abs diffs & chosen-token first-step diff
        step0_diffs = []
        mean_lp_diffs = []
        for a, b in zip(fla_recs, recs):
            if a["mean_chosen_logprob"] is not None and b["mean_chosen_logprob"] is not None:
                mean_lp_diffs.append(abs(a["mean_chosen_logprob"] - b["mean_chosen_logprob"]))
            for tid, lpa in a["first_token_top5"].items():
                if tid in b["first_token_top5"]:
                    step0_diffs.append(abs(lpa - b["first_token_top5"][tid]))
        step0_diffs.sort()
        summary["vs_fla"][be] = {
            "answer_exact_match": f"{ans_match}/{limit}",
            "non_truncated_answer_match": f"{nt_ans_match}/{len(both_nt)}",
            "full_text_exact_match": f"{txt_match}/{limit}",
            "first_token_id_match": f"{tok0_match}/{limit}",
            "first_token_top5_shared_count": len(step0_diffs),
            "first_token_top5_logprob_mean_abs_diff": round(sum(step0_diffs) / max(len(step0_diffs), 1), 6),
            "first_token_top5_logprob_p99_abs_diff": round(step0_diffs[min(len(step0_diffs) - 1, int(0.99 * len(step0_diffs)))] if step0_diffs else 0.0, 6),
            "first_token_top5_logprob_max_abs_diff": round(max(step0_diffs) if step0_diffs else 0.0, 6),
            "mean_chosen_logprob_mean_abs_diff": round(sum(mean_lp_diffs) / max(len(mean_lp_diffs), 1), 6),
            "mean_chosen_logprob_max_abs_diff": round(max(mean_lp_diffs) if mean_lp_diffs else 0.0, 6),
        }
    sum_path = OUT_DIR / "summary.json"
    sum_path.write_text(json.dumps(summary, indent=2))
    print("=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.worker:
        res = run_worker_eval(args.worker, args.limit, args.max_tokens)
        Path(args.out).write_text(json.dumps(res, indent=2))
    else:
        run_parent(args.limit, args.max_tokens)
