"""Fair 3-Way Operator Benchmark on Atlas A3: MegaGDN-PTO vs FLA-NPU vs FlashQLA-NPU.

Compares all three Ascend GDN prefill implementations on identical inputs across
TP1 (Hk=16,Hv=32), TP2 (Hk=8,Hv=16), and TP4 (Hk=4,Hv=8) shapes (512..32K + varlen):
  1. FLA-NPU (AscendC BNSD, BF16 inputs + FP32 state, fused Q/K L2Norm)
  2. FlashQLA-NPU 0.2.0rc2 (TileLang BSND Packed Zero-Copy, BF16 inputs + FP32 state, fused L2Norm)
  3. MegaGDN-PTO (huawei-csl/megagdn-pto `run_mega_kernel`, C=128, FP16 inputs + FP16 state):
       - `megagdn_raw_fp16`: native FP16 inputs (pre-L2Normed), no BF16/FP32 casts
       - `megagdn_vllm_bf16`: apples-to-apples vLLM contract (BF16 input + Q/K L2Norm + FP16 cast + BF16/FP32 output cast)

Also reports exact FP32 reference accuracy (Operator Quality Bar criteria) for all 3 backends.
"""
import json
import math
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

sys.path.insert(0, os.environ.get("MEGAGDN_DIR", "./third_party/megagdn-pto"))

import flashqla
from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd as fla_chunk_gdn
from megagdn_pto.mega_kernel import run_mega_kernel


def make_chunk_indices(cu_seqlens, chunk_size=64):
    cl = cu_seqlens.tolist()
    pairs = []
    for i in range(len(cl) - 1):
        n = (cl[i + 1] - cl[i] + chunk_size - 1) // chunk_size
        for c in range(n):
            pairs.extend([i, c])
    return pairs


def bench_fn(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = statistics.median(times)
    p95 = times[min(len(times) - 1, max(0, int(math.ceil(0.95 * len(times))) - 1))]
    return round(p50, 3), round(p95, 3)


def fp32_ref(q, k, v, g, beta, cu_seqlens, scale):
    _, T, Hk, D = q.shape
    Hv = v.shape[2]
    gva = Hv // Hk
    qf = F.normalize(q[0].float(), p=2, dim=-1, eps=1e-6)
    kf = F.normalize(k[0].float(), p=2, dim=-1, eps=1e-6)
    vf, gf, bf = v[0].float(), g[0].float(), beta[0].float()
    cl = cu_seqlens.tolist()
    out = torch.empty((1, T, Hv, D), dtype=torch.float32, device=q.device)
    fs = torch.zeros((len(cl) - 1, Hv, D, D), dtype=torch.float32, device=q.device)
    for si in range(len(cl) - 1):
        h = torch.zeros((Hv, D, D), dtype=torch.float32, device=q.device)
        for t in range(cl[si], cl[si + 1]):
            qt = qf[t].repeat_interleave(gva, dim=0) * scale
            kt = kf[t].repeat_interleave(gva, dim=0)
            h = h * torch.exp(gf[t]).view(Hv, 1, 1)
            delta = (vf[t] - torch.einsum("hd,hdv->hv", kt, h)) * bf[t].view(Hv, 1)
            h = h + torch.einsum("hd,hv->hdv", kt, delta)
            out[0, t] = torch.einsum("hd,hdv->hv", qt, h)
        fs[si] = h
    return out, fs


def qb_err(a, b, rtol, atol, limit):
    af, bf = a.detach().float().cpu().reshape(-1), b.detach().float().cpu().reshape(-1)
    d = (af - bf).abs()
    rate = float((d <= atol + rtol * bf.abs()).float().mean().item() * 100.0)
    mx = float(d.max().item())
    return {"pass_rate_pct": round(rate, 3), "max_abs_err": round(mx, 6), "rmse": round(float(torch.sqrt((d * d).mean()).item()), 6), "qb_pass": (rate >= 99.0 and mx <= limit)}


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    D = 128
    scale = D ** -0.5

    # 1. Accuracy check vs FP32 exact reference on TP2 T=512 (zero init, since MegaGDN vLLM patch falls back on non-zero init)
    torch.manual_seed(42)
    Hk, Hv, T = 8, 16, 512
    q_dim, v_dim = Hk * D, Hv * D
    mk = torch.randn((T, 2 * q_dim + v_dim), dtype=torch.bfloat16, device=dev) * 0.5
    q = mk[:, :q_dim].contiguous().view(1, T, Hk, D)
    k = mk[:, q_dim:2 * q_dim].contiguous().view(1, T, Hk, D)
    v = mk[:, 2 * q_dim:].contiguous().view(1, T, Hv, D)
    g = -F.softplus(torch.randn((1, T, Hv), dtype=torch.float32, device=dev) * 0.5 - 1.0)
    beta = torch.sigmoid(torch.randn((1, T, Hv), dtype=torch.float32, device=dev))
    cu64 = torch.tensor([0, T], dtype=torch.int64, device=dev)
    cu32 = cu64.to(torch.int32)
    ci = make_chunk_indices(cu64, 64)

    o_ref, st_ref = fp32_ref(q, k, v, g, beta, cu64, scale)
    o_fla, st_fla_vf = fla_chunk_gdn(q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous(), g, beta.to(v.dtype).contiguous(), initial_state=None, output_final_state=True, chunk_size=64, cu_seqlens=cu64.cpu().tolist(), chunk_indices=ci, scale=scale, layout="BNSD", use_exp2=False, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, disable_recompute=True, state_v_first=True)[:2]
    st_fla = st_fla_vf.transpose(-1, -2).contiguous()

    o_fq, st_fq = flashqla.execute_flashqla_prefill_packed(mk, g, beta, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D, scale=scale, initial_state=None, cu_seqlens=cu64, use_qk_l2norm=True, state_v_first=False, require_zero_copy=True)

    # MegaGDN-PTO (note: MegaGDN requires pre-L2Normed FP16 Q/K/V/beta; returns FP16 O and FP16 final_state [N,Hv,Dk,Dv])
    qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(torch.float16).contiguous()
    kn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(torch.float16).contiguous()
    vn = v.to(torch.float16).contiguous()
    bn = beta.to(torch.float16).contiguous()
    o_mg, st_mg = run_mega_kernel(qn, kn, vn, g, bn, cu32, chunk_size=128, scale=scale, key_heads=Hk, return_final_state=True)

    acc_cmp = {
        "shape": "TP2_T512_zero_init",
        "fla_npu": {
            "output_bf16": qb_err(o_fla, o_ref, 2**-6, 2**-6, 1.0),
            "state_fp32": qb_err(st_fla, st_ref, 2**-10, 2**-16, 0.01),
        },
        "flashqla_npu": {
            "output_bf16": qb_err(o_fq, o_ref, 2**-6, 2**-6, 1.0),
            "state_fp32": qb_err(st_fq, st_ref, 2**-10, 2**-16, 0.01),
        },
        "megagdn_pto_fp16": {
            "output_bf16_criteria": qb_err(o_mg.to(torch.bfloat16), o_ref, 2**-6, 2**-6, 1.0),
            "state_fp32_criteria": qb_err(st_mg, st_ref, 2**-10, 2**-16, 0.01),
            "state_fp16_criteria": qb_err(st_mg, st_ref, 2**-9, 2**-9, 0.1),
        },
    }
    print("=== 3-WAY ACCURACY VS EXACT FP32 REF (TP2 T=512) ===", flush=True)
    print(json.dumps(acc_cmp, indent=2), flush=True)

    # 2. 3-Way Rotated Latency Sweep
    shapes = [
        ("tp2_512",         8, 16, [512]),
        ("tp2_2048",        8, 16, [2048]),
        ("tp2_4096",        8, 16, [4096]),
        ("tp2_8192",        8, 16, [8192]),
        ("tp2_16384",       8, 16, [16384]),
        ("tp2_32768",       8, 16, [32768]),
        ("tp2_varlen_aln",  8, 16, [256, 512, 1024, 2048]),
        ("tp2_varlen_non",  8, 16, [256, 513, 1024, 1537, 384, 769, 2048, 641]),
        ("tp1_8192",       16, 32, [8192]),
        ("tp4_8192",        4,  8, [8192]),
        ("tp4_32768",       4,  8, [32768]),
    ]

    rows = []
    print("\n=== 3-WAY LATENCY BENCHMARK (P50 / P95 ms, Wall Sync) ===", flush=True)
    for name, Hk, Hv, slens in shapes:
        T = sum(slens)
        q_dim, v_dim = Hk * D, Hv * D
        mk = torch.randn((T, 2 * q_dim + v_dim), dtype=torch.bfloat16, device=dev) * 0.5
        q = mk[:, :q_dim].contiguous().view(1, T, Hk, D)
        k = mk[:, q_dim:2 * q_dim].contiguous().view(1, T, Hk, D)
        v = mk[:, 2 * q_dim:].contiguous().view(1, T, Hv, D)
        qb, kb, vb = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        g = -F.softplus(torch.randn((1, T, Hv), dtype=torch.float32, device=dev) * 0.5 - 1.0)
        beta = torch.sigmoid(torch.randn((1, T, Hv), dtype=torch.float32, device=dev))
        cu64 = torch.tensor([0] + list(torch.cumsum(torch.tensor(slens), 0).tolist()), dtype=torch.int64, device=dev)
        cu32 = cu64.to(torch.int32)
        ci = make_chunk_indices(cu64, 64)

        qn = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(torch.float16).contiguous()
        kn = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(torch.float16).contiguous()
        vn = v.to(torch.float16).contiguous()
        bn = beta.to(torch.float16).contiguous()

        iters = 15 if T <= 16384 else 8
        fla_p50, fla_p95 = bench_fn(
            lambda: fla_chunk_gdn(qb, kb, vb, g, beta.to(vb.dtype), initial_state=None, output_final_state=True, chunk_size=64, cu_seqlens=cu64.cpu().tolist(), chunk_indices=ci, scale=scale, layout="BNSD", use_exp2=False, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, disable_recompute=True, state_v_first=True),
            iters=iters,
        )
        fq_p50, fq_p95 = bench_fn(
            lambda: flashqla.execute_flashqla_prefill_packed(mk, g, beta, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D, scale=scale, initial_state=None, cu_seqlens=cu64, use_qk_l2norm=True, state_v_first=True, require_zero_copy=True),
            iters=iters,
        )

        # MegaGDN-PTO raw FP16 + MegaGDN-PTO full vLLM BF16+L2Norm+cast
        mg_raw_p50 = mg_raw_p95 = mg_vllm_p50 = mg_vllm_p95 = None
        mg_err = None
        try:
            mg_raw_p50, mg_raw_p95 = bench_fn(
                lambda: run_mega_kernel(qn, kn, vn, g, bn, cu32, chunk_size=128, scale=scale, key_heads=Hk, return_final_state=True),
                iters=iters,
            )
            def _mg_vllm():
                q_n = F.normalize(q.float(), p=2, dim=-1, eps=1e-6).to(torch.float16)
                k_n = F.normalize(k.float(), p=2, dim=-1, eps=1e-6).to(torch.float16)
                o_m, st_m = run_mega_kernel(q_n, k_n, v.to(torch.float16), g, beta.to(torch.float16), cu32, chunk_size=128, scale=scale, key_heads=Hk, return_final_state=True)
                return o_m.to(torch.bfloat16), st_m.to(torch.float32)
            mg_vllm_p50, mg_vllm_p95 = bench_fn(_mg_vllm, iters=iters)
        except Exception as e:
            mg_err = str(e)[:160]

        row = {
            "shape": name, "Hk": Hk, "Hv": Hv, "T": T, "seq_lens": slens,
            "fla_bnsd_ms": {"p50": fla_p50, "p95": fla_p95},
            "flashqla_packed_ms": {"p50": fq_p50, "p95": fq_p95},
            "megagdn_raw_fp16_ms": {"p50": mg_raw_p50, "p95": mg_raw_p95} if mg_raw_p50 is not None else None,
            "megagdn_vllm_bf16_ms": {"p50": mg_vllm_p50, "p95": mg_vllm_p95} if mg_vllm_p50 is not None else None,
            "megagdn_error": mg_err,
        }
        rows.append(row)
        mg_str = f"MG_raw={mg_raw_p50:6.3f}ms MG_vllm={mg_vllm_p50:6.3f}ms" if mg_raw_p50 is not None else f"MG_ERR={mg_err}"
        print(f"  {name:16s} | FLA_BNSD={fla_p50:6.3f}ms | FlashQLA_PK={fq_p50:6.3f}ms ({(fq_p50-fla_p50)/fla_p50*100:+6.1f}%) | {mg_str}", flush=True)

    out_path = "reports/benchmark_3way_megagdn_fla_flashqla.json"
    with open(out_path, "w") as f:
        json.dump({"accuracy_vs_fp32": acc_cmp, "latency_sweep": rows}, f, indent=2)
    print(f"\n[SAVED] {out_path}", flush=True)


if __name__ == "__main__":
    main()
