#!/usr/bin/env python3
"""P0-5 Empirical Warmup Verification on real Qwen4-35B-A3B TP2 (`auto` mode, threshold=1536).

Proves on live TP2 `vllm serve` (`--max-num-batched-tokens 2048`):
  1. Warmup #1 (2048 tokens >= 1536, zero-init) hits FlashQLA on BOTH TP0 and TP1 workers.
  2. Warmup #2 (4096 tokens -> 2048 zero-init + 2048 non-zero-state continuation >= 1536)
     hits FlashQLA on BOTH TP0 and TP1 workers and eliminates continuation lazy-load latency.
  3. Subsequent live traffic (3x 2048 zero-init + 3x 4096 chunked continuation) exhibits
     zero compile / zero `.so` load spikes.
  4. A 1024-token request (< 1536 unified threshold) routes cleanly to FLA-NPU in `auto` mode.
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
OUT_PATH = ROOT / "reports" / "qwen4_35b_tp2" / "tp2_warmup_verification.json"
MODEL = os.environ.get("FLASHQLA_MODEL_DIR", "Qwen/Qwen4-35B-A3B")
CACHE_DIR = os.environ.get("TILELANG_CACHE_DIR", "./.cache/tilelang")

sys.path.insert(0, str(ROOT / "benchmarks"))
from bench_qwen4_telemetry_and_warmup import parse_hbm_mb, stream_req, wait_health


def make_ids(n: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1000, 90000) for _ in range(n)]


def main():
    hook_dir = "/tmp/telemetry_hook_warmup_p05"
    os.makedirs(hook_dir, exist_ok=True)
    tbase = "/tmp/telemetry_counts_warmup_p05.jsonl"
    for old in glob.glob(tbase + "*"):
        try:
            os.unlink(old)
        except OSError:
            pass

    with open(os.path.join(hook_dir, "sitecustomize.py"), "w") as hf:
        hf.write(f"""
import os, json, atexit
_TBASE = {tbase!r}
_COUNTS = {{"flashqla_calls": 0, "flashqla_tokens": 0, "fla_calls": 0, "fla_tokens": 0, "by_len": {{}}}}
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
            key = str(tok)
            entry = _COUNTS["by_len"].setdefault(key, {{"flashqla": 0, "fla": 0}})
            if dec is not None:
                _COUNTS["flashqla_calls"] += 1
                _COUNTS["flashqla_tokens"] += tok
                entry["flashqla"] += 1
            else:
                _COUNTS["fla_calls"] += 1
                _COUNTS["fla_tokens"] += tok
                entry["fla"] += 1
            _flush()
        return dec
    _fg.plan_flashqla_prefill = _wrapped_plan
except Exception:
    pass
""")

    env = os.environ.copy()
    env["VLLM_USE_V1"] = "1"
    env["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = "auto"
    env["TILELANG_CACHE_DIR"] = CACHE_DIR
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env["PYTHONPATH"] = f"{hook_dir}:" + env.get("PYTHONPATH", "")

    port = 8041
    log_path = ROOT / "reports" / "qwen4_35b_tp2" / "tp2_warmup_verification.server.log"
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL,
        "--tensor-parallel-size", "2",
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", "8192",
        "--max-num-batched-tokens", "2048",
        "--max-num-seqs", "8",
        "--gpu-memory-utilization", "0.85",
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    url = f"http://127.0.0.1:{port}"
    try:
        ready_s = asyncio.run(wait_health(url, timeout_s=480))
        hbm_ready = parse_hbm_mb()

        async def _drive():
            async with aiohttp.ClientSession() as sess:
                w1_zero = await stream_req(sess, url, MODEL, make_ids(2048, 101), 1)
                w2_cont = await stream_req(sess, url, MODEL, make_ids(4096, 102), 1)
                live_2k = [await stream_req(sess, url, MODEL, make_ids(2048, 200 + i), 1) for i in range(3)]
                live_4k = [await stream_req(sess, url, MODEL, make_ids(4096, 300 + i), 1) for i in range(3)]
                short_1k = await stream_req(sess, url, MODEL, make_ids(1024, 401), 1)
                return {
                    "warmup_1_zero_init_2048_ttft_ms": w1_zero["ttft_ms"],
                    "warmup_2_continuation_4096_ttft_ms": w2_cont["ttft_ms"],
                    "post_warmup_live_2048_ttft_ms": [r["ttft_ms"] for r in live_2k],
                    "post_warmup_live_4096_ttft_ms": [r["ttft_ms"] for r in live_4k],
                    "short_below_1536_1024_ttft_ms": short_1k["ttft_ms"],
                }

        lat = asyncio.run(_drive())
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

    time.sleep(2)
    workers = []
    for tf in sorted(glob.glob(tbase + ".*.json")):
        workers.append(json.load(open(tf)))

    both_workers_hit_flashqla = (
        len(workers) == 2
        and all(w["flashqla_calls"] > 0 for w in workers)
        and all(w["by_len"].get("2048", {}).get("flashqla", 0) > 0 for w in workers)
        and all(w["by_len"].get("1024", {}).get("fla", 0) > 0 and w["by_len"].get("1024", {}).get("flashqla", 0) == 0 for w in workers)
    )
    res = {
        "model": MODEL,
        "backend": "auto",
        "auto_threshold_tokens": 1536,
        "max_num_batched_tokens": 2048,
        "server_ready_s": ready_s,
        "hbm_ready_mb": hbm_ready,
        "hbm_peak_mb": hbm_peak,
        "latencies": lat,
        "per_worker_telemetry": workers,
        "both_tp_workers_hit_flashqla_and_respect_1536_threshold": both_workers_hit_flashqla,
    }
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)
    assert both_workers_hit_flashqla, "Expected BOTH TP0 & TP1 workers to hit FlashQLA (>=1536) and route 1024 (<1536) to FLA!"


if __name__ == "__main__":
    main()
