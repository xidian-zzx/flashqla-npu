#!/usr/bin/env python3
"""Forced KV-cache preemption & recomputation telemetry on real Qwen4-35B-A3B TP2.

Qwen4-35B-A3B uses a 6-group hybrid KV cache with attention block_size=1152 tokens:
  - A request with 1080 prompt tokens uses 6 blocks at admission (1 attn + 4 mamba + 1 circular).
  - Crossing 1152 tokens during 200-token decode demands a 7th block.
With num_gpu_blocks_override=38 (37 usable blocks):
  - Up to 6 requests (36 blocks) run concurrently at admission.
  - At decode step ~72, all 6 active requests cross 1152 tokens and demand 42 > 37 blocks,
    forcing real scheduler preemption (vllm:num_preemptions_total > 0) and full recomputation
    (recomputed_tokens > 0) with >=1080-token prefills that engage FlashQLA in auto mode.
"""
from __future__ import annotations

import asyncio
import glob
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "reports" / "qwen4_35b_tp2"
MODEL = os.environ.get("FLASHQLA_MODEL_DIR", "Qwen/Qwen4-35B-A3B")

sys.path.insert(0, str(ROOT / "benchmarks"))
from bench_qwen4_telemetry_and_warmup import (
    fetch_metrics,
    parse_hbm_mb,
    pct,
    stream_req,
    wait_health,
)


def make_prompt_ids(n_toks: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1000, 90000) for _ in range(n_toks)]


def find_warm_cache_dir() -> str:
    for cand in [
        os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang"),
        os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang"),
        os.path.expanduser("~/.tilelang/cache"),
    ]:
        if os.path.isdir(cand) and os.listdir(cand):
            return cand
    os.makedirs(os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang"),
        os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang"), exist_ok=True)
    return os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang")


def run_one(backend: str, port: int, cache_dir: str) -> dict:
    hook_dir = f"/tmp/telemetry_hook_preempt38_{backend}"
    os.makedirs(hook_dir, exist_ok=True)
    telemetry_file = f"/tmp/telemetry_counts_preempt38_{backend}.jsonl"
    for _old in glob.glob(telemetry_file + "*"):
        try:
            os.unlink(_old)
        except OSError:
            pass
    with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as hf:
        hf.write(f"""
import os, json, atexit
_TBASE = {telemetry_file!r}
_COUNTS = {{"flashqla_calls": 0, "flashqla_tokens": 0, "fla_calls": 0, "fla_tokens": 0}}
_N = 0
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
        global _N
        dec = _orig_plan(*args, **kwargs)
        tok = int(kwargs.get("total_tokens", 0))
        if tok > 0:
            if dec is not None:
                _COUNTS["flashqla_calls"] += 1
                _COUNTS["flashqla_tokens"] += tok
            else:
                _COUNTS["fla_calls"] += 1
                _COUNTS["fla_tokens"] += tok
            _N += 1
            if _N == 1 or (_N % 15 == 0):
                _flush()
        return dec
    _fg.plan_flashqla_prefill = _wrapped_plan
except Exception:
    pass
""")

    env = os.environ.copy()
    env["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = backend
    env["VLLM_USE_V1"] = "1"
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env["TILELANG_CACHE_DIR"] = cache_dir
    env["PYTHONPATH"] = f"{hook_dir}:" + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL,
        "--tensor-parallel-size", "2",
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", "4096",
        "--max-num-batched-tokens", "2048",
        "--max-num-seqs", "16",
        "--gpu-memory-utilization", "0.80",
        "--num-gpu-blocks-override", "38",
    ]
    log_path = OUT_DIR / f"telemetry_true_preemption_{backend}.server.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    url = f"http://127.0.0.1:{port}"
    try:
        ready_s = asyncio.run(wait_health(url, timeout_s=480))
        hbm_ready = parse_hbm_mb()

        async def _drive():
            async with aiohttp.ClientSession() as sess:
                warm_res = await stream_req(sess, url, MODEL, make_prompt_ids(1200, 999), 1)
                prompts = [make_prompt_ids(1080, 700 + i) for i in range(16)]
                m0 = await fetch_metrics(url)
                t0 = time.perf_counter()
                res16 = await asyncio.gather(*[stream_req(sess, url, MODEL, p, 200) for p in prompts])
                wall_s = round(time.perf_counter() - t0, 3)
                m1 = await fetch_metrics(url)

                submitted_prompt_tokens = sum(len(p) for p in prompts)
                total_prefilled_tokens = int(m1["vllm:prompt_tokens_total"] - m0["vllm:prompt_tokens_total"])
                recomputed_tokens = max(0, total_prefilled_tokens - submitted_prompt_tokens)
                num_preemptions = int(m1["vllm:num_preemptions_total"] - m0["vllm:num_preemptions_total"])
                generated_tokens = int(m1["vllm:generation_tokens_total"] - m0["vllm:generation_tokens_total"])
                ttfts = [r["ttft_ms"] for r in res16]
                itls = [x for r in res16 for x in r["itls_ms"]]
                return {
                    "warmup_1200_ttft_ms": warm_res["ttft_ms"],
                    "preemption_16x1080_out200": {
                        "wall_s": wall_s,
                        "num_gpu_blocks_override": 38,
                        "num_requests": 16,
                        "prompt_tokens_per_req": 1080,
                        "max_tokens": 200,
                        "num_preemptions_total": num_preemptions,
                        "submitted_prompt_tokens": submitted_prompt_tokens,
                        "total_prefilled_tokens": total_prefilled_tokens,
                        "recomputed_tokens": recomputed_tokens,
                        "generated_tokens": generated_tokens,
                        "ttft_samples_ms": ttfts,
                        "ttft_p50_ms": pct(ttfts, 0.50),
                        "ttft_p95_ms": pct(ttfts, 0.95),
                        "ttft_p99_ms": pct(ttfts, 0.99),
                        "itl_p50_ms": pct(itls, 0.50),
                        "itl_p95_ms": pct(itls, 0.95),
                        "itl_p99_ms": pct(itls, 0.99),
                    },
                }

        data = asyncio.run(_drive())
        hbm_peak = parse_hbm_mb()
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()

    time.sleep(3)
    agg = {"flashqla_calls": 0, "flashqla_tokens": 0, "fla_calls": 0, "fla_tokens": 0}
    for tf in sorted(glob.glob(telemetry_file + ".*.json")):
        rec = json.load(open(tf))
        for k in agg:
            agg[k] += int(rec.get(k, 0))
    tot_c = agg["flashqla_calls"] + agg["fla_calls"]
    tot_t = agg["flashqla_tokens"] + agg["fla_tokens"]
    agg["flashqla_call_hit_rate_pct"] = round(100.0 * agg["flashqla_calls"] / max(tot_c, 1), 2)
    agg["flashqla_token_hit_rate_pct"] = round(100.0 * agg["flashqla_tokens"] / max(tot_t, 1), 2)

    log_text = log_path.read_text(errors="replace")
    data["preemption_16x1080_out200"]["server_log_preempt_mentions"] = sum(
        1 for ln in log_text.splitlines() if "preempted" in ln.lower()
    )
    # In vLLM V1, vllm:prompt_tokens_total tracks submitted prompts only; actual GDN prefill+recomputation
    # tokens executed across 30 GDN layers x 2 TP ranks = 60 layer invocations per token.
    submitted_plus_warmup = 1200 + data["preemption_16x1080_out200"]["submitted_prompt_tokens"]
    actual_gdn_toks_per_layer = tot_t // 60
    recomp_gdn_toks = max(0, actual_gdn_toks_per_layer - submitted_plus_warmup)
    data["preemption_16x1080_out200"]["recomputed_gdn_tokens"] = int(recomp_gdn_toks)
    data["preemption_16x1080_out200"]["actual_gdn_prefill_tokens_per_layer"] = int(actual_gdn_toks_per_layer)
    return {
        "backend": backend,
        "server_ready_s": ready_s,
        "hbm_ready_mb": hbm_ready,
        "hbm_peak_mb": hbm_peak,
        "backend_hit_telemetry": agg,
        **data,
    }


def main():
    cache_dir = find_warm_cache_dir()
    summary = {"model": MODEL, "cache_dir": cache_dir, "runs": {}}
    for idx, be in enumerate(["fla", "flashqla", "auto"]):
        r = run_one(be, 8030 + idx, cache_dir)
        summary["runs"][be] = r
        p = r["preemption_16x1080_out200"]
        ht = r["backend_hit_telemetry"]
        print(
            f"[{be}] ready={r['server_ready_s']}s wall={p['wall_s']}s "
            f"preemptions={p['num_preemptions_total']} (log={p['server_log_preempt_mentions']}) "
            f"recomputed_gdn_toks={p['recomputed_gdn_tokens']} "
            f"prefilled={p['total_prefilled_tokens']}/{p['submitted_prompt_tokens']} "
            f"ttft_p50/p95/p99={p['ttft_p50_ms']}/{p['ttft_p95_ms']}/{p['ttft_p99_ms']}ms "
            f"itl_p50/p95/p99={p['itl_p50_ms']}/{p['itl_p95_ms']}/{p['itl_p99_ms']}ms "
            f"hit={ht['flashqla_call_hit_rate_pct']}%/{ht['flashqla_token_hit_rate_pct']}%",
            flush=True,
        )
    out = OUT_DIR / "telemetry_true_preemption.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
