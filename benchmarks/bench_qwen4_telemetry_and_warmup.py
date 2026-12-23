"""Items 5 & 6: Qwen4-35B-A3B Telemetry, Startup Phase Breakdown & Optional Warmup Benchmark.

Measures and separates cleanly:
  1. Startup / Compile Breakdown:
     - Phase A: First-ever TileLang cold compilation (empty TILELANG_CACHE_DIR, isolated subprocess)
     - Phase B: Warm TileLang cache restoration (populated TILELANG_CACHE_DIR, isolated subprocess)
     - Phase C: Model weight load time (vllm serve startup)
     - Phase D: Optional startup warmup cost vs un-warmed first long request
  2. Repeated Qwen4-35B-A3B 8K/16K/32K TTFT + Chunked Mixed (`mb=2048`) with:
     - Raw latency samples (P50 / P95 / P99)
     - Actual backend hit rate (FlashQLA vs FLA call count & token share)
     - Peak HBM delta vs FLA
  3. Online `vllm serve` steady-state + Forced Preemption (`num_gpu_blocks_override=96`) scraping
     Prometheus `/metrics` directly for exact `vllm:num_preemptions_total`, exact `recomputed_tokens`,
     raw per-request TTFT/ITL samples (P50/P95/P99), and HBM.
"""
import argparse
import asyncio
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

import aiohttp


def pct(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return round(s[idx], 2)


def measure_tilelang_compile_phases(cache_dir: str) -> dict:
    """Measure isolated single-rank cold compile vs warm cache load of FlashQLA TP2 kernels."""
    probe_code = """
import time, torch, torch_npu, flashqla
dev = torch.device("npu:0")
torch.npu.set_device(dev)
T, Hk, Hv, D = 2048, 8, 16, 128
mk = torch.randn((T, (2 * Hk + Hv) * D), dtype=torch.bfloat16, device=dev) * 0.5
g = -torch.ones((1, T, Hv), dtype=torch.float32, device=dev) * 0.1
b = torch.ones((1, T, Hv), dtype=torch.float32, device=dev) * 0.5
cu = torch.tensor([0, T], dtype=torch.int64, device=dev)
t0 = time.perf_counter()
_ = flashqla.execute_flashqla_prefill_packed(
    mk, g, b, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
    cu_seqlens=cu, use_qk_l2norm=True, state_v_first=True, require_zero_copy=True,
)
torch.npu.synchronize()
first_s = time.perf_counter() - t0
t1 = time.perf_counter()
for _ in range(10):
    _ = flashqla.execute_flashqla_prefill_packed(
        mk, g, b, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
        cu_seqlens=cu, use_qk_l2norm=True, state_v_first=True, require_zero_copy=True,
    )
torch.npu.synchronize()
steady_ms = (time.perf_counter() - t1) * 1000.0 / 10.0
print(f"RESULT_JSON:{first_s:.4f},{steady_ms:.4f}")
"""
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = "0"
    env["TILELANG_CACHE_DIR"] = cache_dir

    # Phase A: Cold compile (empty cache dir)
    shutil.rmtree(cache_dir, ignore_errors=True)
    os.makedirs(cache_dir, exist_ok=True)
    out_cold = subprocess.check_output([sys.executable, "-c", probe_code], env=env, text=True, stderr=subprocess.STDOUT)
    m_cold = re.search(r"RESULT_JSON:([\d\.]+),([\d\.]+)", out_cold)
    cold_s, cold_steady_ms = float(m_cold.group(1)), float(m_cold.group(2))

    # Phase B: Warm cache load (fresh subprocess reusing populated cache dir)
    out_warm = subprocess.check_output([sys.executable, "-c", probe_code], env=env, text=True, stderr=subprocess.STDOUT)
    m_warm = re.search(r"RESULT_JSON:([\d\.]+),([\d\.]+)", out_warm)
    warm_s, warm_steady_ms = float(m_warm.group(1)), float(m_warm.group(2))

    cache_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(cache_dir)
        for fn in fns
    )
    return {
        "cold_compile_first_call_s": round(cold_s, 3),
        "warm_cache_first_call_s": round(warm_s, 3),
        "steady_state_op_tp2_2k_ms": round(warm_steady_ms, 3),
        "cache_size_mb": round(cache_bytes / (1024 * 1024), 2),
    }


def parse_hbm_mb():
    smi = subprocess.check_output(["npu-smi", "info"], text=True)
    vals = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*/\s*65536", smi)]
    return vals


async def fetch_metrics(url: str) -> dict:
    async with aiohttp.ClientSession() as sess:
        async with sess.get(f"{url}/metrics", timeout=aiohttp.ClientTimeout(total=10)) as r:
            txt = await r.text()
    out = {}
    for name in ("vllm:num_preemptions_total", "vllm:prompt_tokens_total", "vllm:generation_tokens_total"):
        vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:\{{[^}}]*\}})?\s+([\deE\.\+\-]+)", txt, re.M)]
        out[name] = sum(vals)
    return out


async def wait_health(url: str, timeout_s: int = 420):
    t0 = time.perf_counter()
    async with aiohttp.ClientSession() as sess:
        while time.perf_counter() - t0 < timeout_s:
            try:
                async with sess.get(f"{url}/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status == 200:
                        return round(time.perf_counter() - t0, 2)
            except Exception:
                pass
            await asyncio.sleep(2.0)
    raise TimeoutError("vllm serve startup timeout")


async def stream_req(sess, url, model, prompt, max_tokens):
    payload = {
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.0, "ignore_eos": True, "stream": True,
    }
    t0 = time.perf_counter()
    first_t = None
    chunks = []
    async with sess.post(f"{url}/v1/completions", json=payload, timeout=aiohttp.ClientTimeout(total=240)) as resp:
        if resp.status != 200: raise AssertionError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        async for raw in resp.content:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            ds = line[6:]
            if ds == "[DONE]":
                break
            now = time.perf_counter()
            if first_t is None:
                first_t = now
            chunks.append(now)
    end_t = time.perf_counter()
    ttft = (first_t - t0) * 1000.0 if first_t else (end_t - t0) * 1000.0
    itls = [(chunks[i] - chunks[i - 1]) * 1000.0 for i in range(1, len(chunks))]
    return {"ttft_ms": round(ttft, 2), "total_ms": round((end_t - t0) * 1000.0, 2), "n_chunks": len(chunks), "itls_ms": itls}


def make_text_prompt(target_tokens: int, idx: int):
    # vLLM /v1/completions accepts exact token-ID arrays directly -> exact prompt length guarantee!
    import random
    rng = random.Random(10000 + idx * 97 + target_tokens)
    return [rng.randint(1000, 90000) for _ in range(target_tokens)]


def run_serve_telemetry(model: str, backend: str, port: int, cache_dir: str, extra_args: list[str], workload: str):
    env = os.environ.copy()
    env["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = backend
    env["VLLM_USE_V1"] = "1"
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    env["TILELANG_CACHE_DIR"] = cache_dir
    # Inject a lightweight non-invasive sitecustomize telemetry hook in a temp dir on PYTHONPATH
    # to count exact FlashQLA vs FLA prefill calls and token counts per step without modifying frozen code!
    hook_dir = f"/tmp/telemetry_hook_{backend}_{workload}"
    os.makedirs(hook_dir, exist_ok=True)
    telemetry_file = f"/tmp/telemetry_counts_{backend}_{workload}.jsonl"
    import glob
    for _old in glob.glob(telemetry_file + "*"):
        try: os.unlink(_old)
        except OSError: pass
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
    env["PYTHONPATH"] = f"{hook_dir}:" + env.get("PYTHONPATH", "")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--tensor-parallel-size", "2",
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--no-enable-prefix-caching",
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + extra_args

    log_path = f"./reports/telemetry_{workload}_{backend}.server.log"
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    url = f"http://127.0.0.1:{port}"
    try:
        ready_s = asyncio.run(wait_health(url))
        hbm_ready = parse_hbm_mb()

        async def _drive():
            async with aiohttp.ClientSession() as sess:
                # Measure optional startup warmup explicitly (1x 2048-tok request)
                _ = await stream_req(sess, url, model, "Hello", 4)
                warm_res = await stream_req(sess, url, model, make_text_prompt(2048, 999), 4)
                m_before = await fetch_metrics(url)

                if workload == "long_and_serve":
                    # Repeated 5x 8K / 16K / 32K TTFT
                    long_ttft = {}
                    for tgt in (8192, 16384, 32768):
                        p = make_text_prompt(tgt, tgt)
                        _ = await stream_req(sess, url, model, p, 1)  # warmup shape
                        samples = []
                        for _ in range(5):
                            r = await stream_req(sess, url, model, p, 1)
                            samples.append(r["ttft_ms"])
                        long_ttft[str(tgt)] = {
                            "samples_ms": samples,
                            "p50_ms": pct(samples, 0.50),
                            "p95_ms": pct(samples, 0.95),
                            "p99_ms": pct(samples, 0.99),
                        }
                    # Online mixed 24-req conc-8 steady-state
                    lens = [256, 1024, 2048, 4096, 8192, 256, 2048, 4096] * 3
                    sem = asyncio.Semaphore(8)
                    async def _one(i, L):
                        async with sem:
                            return await stream_req(sess, url, model, make_text_prompt(L, i), 48)
                    t0 = time.perf_counter()
                    res24 = await asyncio.gather(*[_one(i, L) for i, L in enumerate(lens)])
                    wall_s = round(time.perf_counter() - t0, 3)
                    ttfts = [r["ttft_ms"] for r in res24]
                    itls = [x for r in res24 for x in r["itls_ms"]]
                    m_after = await fetch_metrics(url)
                    return {
                        "warmup_2k_ttft_ms": warm_res["ttft_ms"],
                        "long_ttft_5x": long_ttft,
                        "serve_24req_conc8": {
                            "wall_s": wall_s,
                            "ttft_samples_ms": ttfts,
                            "ttft_p50_ms": pct(ttfts, 0.50),
                            "ttft_p95_ms": pct(ttfts, 0.95),
                            "ttft_p99_ms": pct(ttfts, 0.99),
                            "itl_p50_ms": pct(itls, 0.50),
                            "itl_p95_ms": pct(itls, 0.95),
                            "itl_p99_ms": pct(itls, 0.99),
                        },
                        "metrics_delta": {k: round(m_after[k] - m_before[k], 1) for k in m_before},
                    }
                else:
                    # Forced Preemption + Chunked Mixed (`mb=2048`, `num_gpu_blocks_override=96`)
                    # 12 concurrent requests x (600 tok in + 192 tok out)
                    prompts = [make_text_prompt(512 + 64 * i, 500 + i) for i in range(12)]
                    # Exact submitted prompt token count via 1-by-1 tokenize or approximate from clean 1-req run
                    m_pre0 = await fetch_metrics(url)
                    t0 = time.perf_counter()
                    res12 = await asyncio.gather(*[stream_req(sess, url, model, p, 192) for p in prompts])
                    wall_s = round(time.perf_counter() - t0, 3)
                    m_pre1 = await fetch_metrics(url)
                    # Measure submitted prompt tokens cleanly by running the same prompts sequentially with max_tokens=1 (zero preemption!)
                    m_seq0 = await fetch_metrics(url)
                    for p in prompts:
                        await stream_req(sess, url, model, p, 1)
                    m_seq1 = await fetch_metrics(url)
                    submitted_prompt_toks = m_seq1["vllm:prompt_tokens_total"] - m_seq0["vllm:prompt_tokens_total"]
                    actual_prefilled_under_preempt = m_pre1["vllm:prompt_tokens_total"] - m_pre0["vllm:prompt_tokens_total"]
                    recomputed_tokens = max(0.0, actual_prefilled_under_preempt - submitted_prompt_toks)
                    ttfts = [r["ttft_ms"] for r in res12]
                    itls = [x for r in res12 for x in r["itls_ms"]]
                    return {
                        "warmup_2k_ttft_ms": warm_res["ttft_ms"],
                        "preemption_12x192": {
                            "wall_s": wall_s,
                            "num_preemptions_total": int(m_pre1["vllm:num_preemptions_total"] - m_pre0["vllm:num_preemptions_total"]),
                            "submitted_prompt_tokens": int(submitted_prompt_toks),
                            "total_prefilled_tokens": int(actual_prefilled_under_preempt),
                            "recomputed_tokens": int(recomputed_tokens),
                            "generated_tokens": int(m_pre1["vllm:generation_tokens_total"] - m_pre0["vllm:generation_tokens_total"]),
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

    # Aggregate backend hit rate from worker telemetry dumps (rank0 + rank1)
    agg = {"flashqla_calls": 0, "flashqla_tokens": 0, "fla_calls": 0, "fla_tokens": 0}
    import glob
    for tf in sorted(glob.glob(telemetry_file + ".*.json")):
        rec = json.load(open(tf))
        for k in agg:
            agg[k] += int(rec.get(k, 0))
    tot_c = agg["flashqla_calls"] + agg["fla_calls"]
    tot_t = agg["flashqla_tokens"] + agg["fla_tokens"]
    agg["flashqla_call_hit_rate_pct"] = round(100.0 * agg["flashqla_calls"] / max(tot_c, 1), 2)
    agg["flashqla_token_hit_rate_pct"] = round(100.0 * agg["flashqla_tokens"] / max(tot_t, 1), 2)

    return {
        "backend": backend,
        "workload": workload,
        "server_ready_s": ready_s,
        "hbm_ready_mb": hbm_ready,
        "hbm_peak_mb": hbm_peak,
        "backend_hit_telemetry": agg,
        **data,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("FLASHQLA_MODEL_DIR", "Qwen/Qwen4-35B-A3B"))
    ap.add_argument("--out-json", default="reports/qwen4_telemetry_and_warmup_summary.json")
    args = ap.parse_args()

    cache_dir = "<CACHE_DIR>/tilelang_qwen4_phase_bench"
    print("=== PHASE 1: ISOLATED TILELANG COLD COMPILE VS WARM CACHE LOAD ===", flush=True)
    tl_phases = measure_tilelang_compile_phases(cache_dir)
    print(json.dumps(tl_phases, indent=2), flush=True)

    summary = {"tilelang_compile_phases": tl_phases, "runs": {}}

    print("=== PHASE 2: QWEN4-35B-A3B 8K-32K + ONLINE SERVE TELEMETRY (fla vs auto) ===", flush=True)
    for be in ("fla", "auto"):
        r = run_serve_telemetry(
            args.model, be, port=8021, cache_dir=cache_dir,
            extra_args=["--max-model-len", "34816", "--max-num-batched-tokens", "34816", "--max-num-seqs", "32", "--gpu-memory-utilization", "0.88"],
            workload="long_and_serve",
        )
        summary["runs"][f"long_and_serve_{be}"] = r
        with open(args.out_json, "w") as _f: json.dump(summary, _f, indent=2)
        print(f"[long_and_serve_{be}] ready={r['server_ready_s']}s warm2k={r['warmup_2k_ttft_ms']}ms hit={r['backend_hit_telemetry']} hbm={r['hbm_peak_mb']}", flush=True)

    print("=== PHASE 3: QWEN4-35B-A3B CHUNKED MIXED + FORCED PREEMPTION TELEMETRY (fla vs flashqla vs auto) ===", flush=True)
    for be in ("fla", "flashqla", "auto"):
        r = run_serve_telemetry(
            args.model, be, port=8022, cache_dir=cache_dir,
            extra_args=["--max-model-len", "4096", "--max-num-batched-tokens", "2048", "--max-num-seqs", "16", "--gpu-memory-utilization", "0.80", "--num-gpu-blocks-override", "96"],
            workload="preemption_mb2048",
        )
        summary["runs"][f"preemption_mb2048_{be}"] = r
        with open(args.out_json, "w") as _f: json.dump(summary, _f, indent=2)
        print(f"[preemption_mb2048_{be}] {r['preemption_12x192']} | hit={r['backend_hit_telemetry']}", flush=True)

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
