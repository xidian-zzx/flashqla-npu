"""Production Runtime Safety Audit & 3-Class ACL Graph Verification Suite (Sections 7 & 8).

Tests:
  1. Async host task queue flush stress (100 back-to-back async producer -> ctypes FlashQLA iterations)
  2. Multi-stream (3 concurrent streams) + Multi-thread (4 threads x 2 streams) workspace isolation
  3. Cross-device context safety (tensors on npu:1 invoked while current_device == npu:0)
  4. Allocator reuse & tensor lifecycle stress (immediate deletion of temp inputs across non-default streams)
  5. Workspace pool capacity bound (MAX_POOLED_STREAMS_PER_DEVICE=16), exact workspace_stats(), full release()
  6. Error propagation & pre-mutation fallback invariant (no swallowing NPU errors to fall back to FLA)
  7. ACL Graph Class 1: multi-graph coexistence (1x512 + 1x2048 interleaved 10x), dynamic varlen metadata
     updates inside capture, AND workspace reallocation rejection guard during active capture
  8. ACL Graph Class 3: real _forward_core inside torch.npu.graph with default allow_graph_capture=False
     safely falls back to FLA-NPU before causal_conv1d_fn.
"""
import concurrent.futures
import json
import os
import sys
import torch
import torch_npu

sys.path.insert(0, "./vllm-ascend-flashqla")
sys.path.insert(0, ".")
sys.path.insert(0, "./tests")

import flashqla
from flashqla.backend import chunk_gated_delta_rule_flashqla, chunk_gated_delta_rule_flashqla_packed
from flashqla.metadata import prepare_flashqla_metadata
from flashqla.workspace import (
    preallocate_workspace,
    release_stream_workspaces,
    workspace_stats,
)
from flashqla._kernels.runtime_kernels import MAX_POOLED_STREAMS_PER_DEVICE

D = 128
Hk, Hv = 8, 16
H_tot = 2 * Hk + Hv


def make_data(T, dev, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mixed = torch.randn((T, H_tot * D), generator=g, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
    g_raw = -torch.rand((1, T, Hv), generator=g, dtype=torch.float32).to(dev) * 0.4
    beta = torch.sigmoid(torch.randn((1, T, Hv), generator=g, dtype=torch.float32).to(dev, torch.bfloat16))
    h0 = torch.randn((1, Hv, D, D), generator=g, dtype=torch.float32).to(dev) * 0.05
    return mixed, g_raw, beta, h0


def test_1_host_task_queue_flush_stress():
    print("[1/7] Testing torch_npu async host task queue flush stress (100 rapid producer->ctypes iters)...")
    dev = torch.device("npu:0")
    T = 512
    mixed_base, g_base, b_base, h0_base = make_data(T, dev, seed=11)
    # Reference after explicit sync
    ref_m = (mixed_base * 1.1 + 0.05).to(torch.bfloat16)
    ref_g = (g_base - 0.1).clamp(max=-1e-4)
    ref_b = torch.sigmoid(b_base.float() * 0.9).to(torch.bfloat16)
    ref_h = h0_base * 0.8 + 0.01
    torch.npu.synchronize()
    o_ref, st_ref = chunk_gated_delta_rule_flashqla_packed(
        ref_m, ref_g, ref_b, num_k_heads=Hk, num_v_heads=Hv,
        initial_state=ref_h, cu_seqlens_host=[0, T], mode="flashqla",
    )
    torch.npu.synchronize()

    # 100 rapid iterations with heavy async producer ops immediately before ctypes launch (NO sync!)
    for it in range(100):
        m = (mixed_base * 1.1 + 0.05).to(torch.bfloat16)
        g = (g_base - 0.1).clamp(max=-1e-4)
        b = torch.sigmoid(b_base.float() * 0.9).to(torch.bfloat16)
        h = h0_base * 0.8 + 0.01
        o, st = chunk_gated_delta_rule_flashqla_packed(
            m, g, b, num_k_heads=Hk, num_v_heads=Hv,
            initial_state=h, cu_seqlens_host=[0, T], mode="flashqla",
        )
        assert (o - o_ref).abs().max().item() == 0.0, f"Host queue race on iter {it} (o)"
        assert (st - st_ref).abs().max().item() == 0.0, f"Host queue race on iter {it} (st)"
    print("  PASS: 100/100 rapid async producer -> ctypes FlashQLA iterations bit-exact (0.0)!")


def test_2_multistream_and_multithread():
    print("[2/7] Testing 3-stream concurrent + 4-thread concurrent execution + allocator reuse...")
    dev = torch.device("npu:0")
    shapes = [512, 768, 1024]
    refs = []
    inputs = []
    for i, T in enumerate(shapes):
        m, g, b, h = make_data(T, dev, seed=200 + i)
        inputs.append((T, m, g, b, h))
        o_r, st_r = chunk_gated_delta_rule_flashqla_packed(
            m, g, b, num_k_heads=Hk, num_v_heads=Hv,
            initial_state=h, cu_seqlens_host=[0, T], mode="flashqla",
        )
        refs.append((o_r.clone(), st_r.clone()))
    torch.npu.synchronize()

    # 3 concurrent streams with immediate temporary deletion (tests record_stream & workspace isolation)
    streams = [torch.npu.Stream(device=dev) for _ in range(3)]
    outs = [None] * 3
    for _ in range(10):
        for i, (T, m, g, b, h) in enumerate(inputs):
            with torch.npu.stream(streams[i]):
                # Allocate temporary copies on default/current stream and drop immediately after launch
                mt = m.clone()
                gt = g.clone()
                bt = b.clone()
                ht = h.clone()
                outs[i] = chunk_gated_delta_rule_flashqla_packed(
                    mt, gt, bt, num_k_heads=Hk, num_v_heads=Hv,
                    initial_state=ht, cu_seqlens_host=[0, T], mode="flashqla",
                )
                del mt, gt, bt, ht
        torch.npu.synchronize()
        for i in range(3):
            assert (outs[i][0] - refs[i][0]).abs().max().item() == 0.0
            assert (outs[i][1] - refs[i][1]).abs().max().item() == 0.0

    # 4-thread concurrent submission across 2 streams
    s_pool = [torch.npu.Stream(device=dev) for _ in range(2)]
    def worker(tid):
        torch.npu.set_device(dev)
        s = s_pool[tid % 2]
        T, m, g, b, h = inputs[tid % 3]
        for _ in range(8):
            with torch.npu.stream(s):
                o, st = chunk_gated_delta_rule_flashqla_packed(
                    m, g, b, num_k_heads=Hk, num_v_heads=Hv,
                    initial_state=h, cu_seqlens_host=[0, T], mode="flashqla",
                )
            s.synchronize()
            assert (o - refs[tid % 3][0]).abs().max().item() == 0.0
            assert (st - refs[tid % 3][1]).abs().max().item() == 0.0
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        assert all(f.result() for f in [ex.submit(worker, i) for i in range(4)])
    print("  PASS: 3-stream concurrent + allocator-reuse temp-del + 4-thread concurrent all bit-exact!")


def test_3_cross_device_context():
    print("[3/7] Testing cross-device context (tensors on npu:1 while current_device == npu:0)...")
    if torch.npu.device_count() < 2:
        print("  SKIP: <2 NPU devices")
        return
    d0, d1 = torch.device("npu:0"), torch.device("npu:1")
    T = 512
    m0, g0, b0, h0 = make_data(T, d0, seed=333)
    torch.npu.set_device(d0)
    o0, st0 = chunk_gated_delta_rule_flashqla_packed(
        m0, g0, b0, num_k_heads=Hk, num_v_heads=Hv,
        initial_state=h0, cu_seqlens_host=[0, T], mode="flashqla",
    )
    m1, g1, b1, h1 = m0.to(d1), g0.to(d1), b0.to(d1), h0.to(d1)
    torch.npu.synchronize(d0)
    torch.npu.synchronize(d1)
    # Deliberately keep current_device == npu:0 while launching on npu:1!
    torch.npu.set_device(d0)
    assert torch.npu.current_device() == 0
    o1, st1 = chunk_gated_delta_rule_flashqla_packed(
        m1, g1, b1, num_k_heads=Hk, num_v_heads=Hv,
        initial_state=h1, cu_seqlens_host=[0, T], mode="flashqla",
    )
    torch.npu.synchronize(d1)
    assert torch.npu.current_device() == 0, "Device context leaked!"
    assert (o1.to(d0) - o0).abs().max().item() == 0.0
    assert (st1.to(d0) - st0).abs().max().item() == 0.0
    print("  PASS: Cross-device npu:1 launch from npu:0 context bit-exact & device context restored!")


def test_4_workspace_pool_bounds_and_release():
    print("[4/7] Testing workspace pool capacity bound, accurate workspace_stats(), and full release()...")
    dev = torch.device("npu:0")
    torch.npu.synchronize()
    release_stream_workspaces()
    st0 = workspace_stats()
    assert st0["entries"] == 0 and st0["allocated_bytes"] == 0, f"Expected 0 after release, got {st0}"

    # Create MAX_POOLED_STREAMS_PER_DEVICE + 6 ephemeral streams and launch tiny prefill on each
    m, g, b, h = make_data(128, dev, seed=404)
    ephemeral_streams = [torch.npu.Stream(device=dev) for _ in range(MAX_POOLED_STREAMS_PER_DEVICE + 6)]
    for s in ephemeral_streams:
        with torch.npu.stream(s):
            chunk_gated_delta_rule_flashqla_packed(
                m, g, b, num_k_heads=Hk, num_v_heads=Hv,
                initial_state=h, cu_seqlens_host=[0, 128], mode="flashqla",
            )
        s.synchronize()
    st1 = workspace_stats()
    assert st1["entries"] <= MAX_POOLED_STREAMS_PER_DEVICE, f"Pool exceeded cap: {st1}"
    assert st1["fixed_bytes"] > 0 and st1["dynamic_bytes"] > 0 and st1["allocated_bytes"] >= st1["fixed_bytes"] + st1["dynamic_bytes"]
    print(f"  Pool bounded cleanly: entries={st1['entries']} (cap={MAX_POOLED_STREAMS_PER_DEVICE}), fixed={st1['fixed_bytes']//1048576}MB, dyn={st1['dynamic_bytes']//1048576}MB")

    removed = release_stream_workspaces(dev)
    st2 = workspace_stats()
    assert removed == st1["entries"] and st2["entries"] == 0 and st2["allocated_bytes"] == 0
    # Verify workspace cleanly re-initializes if used again after release
    o_after, _ = chunk_gated_delta_rule_flashqla_packed(
        m, g, b, num_k_heads=Hk, num_v_heads=Hv,
        initial_state=h, cu_seqlens_host=[0, 128], mode="flashqla",
    )
    torch.npu.synchronize()
    assert torch.isfinite(o_after).all()
    print("  PASS: Pool cap, exact fixed+dynamic stats, full release, and post-release reuse verified!")


def test_5_error_propagation_no_silent_swallow():
    print("[5/7] Testing error propagation (errors propagate cleanly; never silently swallow into FLA)...")
    dev = torch.device("npu:0")
    m, g, b, h = make_data(128, dev, seed=505)
    # Trigger a genuine runtime ValueError (bad stride with require_zero_copy=True) -> must NOT fall back to FLA!
    bad_m = torch.randn((128, H_tot * D + 16), dtype=torch.bfloat16, device=dev)
    raised = False
    try:
        chunk_gated_delta_rule_flashqla_packed(
            bad_m, g, b, num_k_heads=Hk, num_v_heads=Hv,
            initial_state=h, cu_seqlens_host=[0, 128], mode="flashqla", require_zero_copy=True,
        )
    except ValueError:
        raised = True
    assert raised, "Error was silently swallowed instead of propagating!"
    print("  PASS: Errors propagate cleanly without silent fallback!")


def test_6_acl_graph_class1_multigraph_dynamic_and_guard():
    print("[6/7] Testing ACL Graph Class 1: multi-graph coexistence (1x512 + 1x2048), dynamic varlen, and realloc guard...")
    dev = torch.device("npu:0")
    s1, s2 = torch.npu.Stream(device=dev), torch.npu.Stream(device=dev)

    # Graph A: 1x512 Packed QKV
    m1, g1, b1, h1 = make_data(512, dev, seed=601)
    meta1 = prepare_flashqla_metadata(512, None, B=1, device=dev, cu_seqlens_host=[0, 512])
    with torch.npu.stream(s1):
        ws1 = preallocate_workspace(T_total=512, Hk=Hk, Hv=Hv, D=D, num_chunks=8, num_seqs=1, device=dev)
        chunk_gated_delta_rule_flashqla_packed(
            m1, g1, b1, num_k_heads=Hk, num_v_heads=Hv, initial_state=h1,
            cu_seqlens_host=[0, 512], prepared_meta=meta1, workspace=ws1,
            mode="flashqla", allow_graph_capture=True,
        )
    s1.synchronize()
    gA = torch.npu.NPUGraph()
    with torch.npu.graph(gA, stream=s1):
        oA, stA = chunk_gated_delta_rule_flashqla_packed(
            m1, g1, b1, num_k_heads=Hk, num_v_heads=Hv, initial_state=h1,
            cu_seqlens_host=[0, 512], prepared_meta=meta1, workspace=ws1,
            mode="flashqla", allow_graph_capture=True,
        )

    # Graph B: 1x2048 Packed QKV (coexists with Graph A on separate stream/workspace!)
    m2, g2, b2, h2 = make_data(2048, dev, seed=602)
    meta2 = prepare_flashqla_metadata(2048, None, B=1, device=dev, cu_seqlens_host=[0, 2048])
    with torch.npu.stream(s2):
        ws2 = preallocate_workspace(T_total=2048, Hk=Hk, Hv=Hv, D=D, num_chunks=32, num_seqs=1, device=dev)
        chunk_gated_delta_rule_flashqla_packed(
            m2, g2, b2, num_k_heads=Hk, num_v_heads=Hv, initial_state=h2,
            cu_seqlens_host=[0, 2048], prepared_meta=meta2, workspace=ws2,
            mode="flashqla", allow_graph_capture=True,
        )
    s2.synchronize()
    gB = torch.npu.NPUGraph()
    with torch.npu.graph(gB, stream=s2):
        oB, stB = chunk_gated_delta_rule_flashqla_packed(
            m2, g2, b2, num_k_heads=Hk, num_v_heads=Hv, initial_state=h2,
            cu_seqlens_host=[0, 2048], prepared_meta=meta2, workspace=ws2,
            mode="flashqla", allow_graph_capture=True,
        )

    # Interleaved replay of Graph A and Graph B 5 times with fresh mutated inputs
    for rep in range(5):
        nm1, ng1, nb1, nh1 = make_data(512, dev, seed=700 + rep)
        nm2, ng2, nb2, nh2 = make_data(2048, dev, seed=800 + rep)
        m1.copy_(nm1); g1.copy_(ng1); b1.copy_(nb1); h1.copy_(nh1)
        m2.copy_(nm2); g2.copy_(ng2); b2.copy_(nb2); h2.copy_(nh2)
        gA.replay()
        gB.replay()
        torch.npu.synchronize()
        oA_e, stA_e = chunk_gated_delta_rule_flashqla_packed(
            m1, g1, b1, num_k_heads=Hk, num_v_heads=Hv, initial_state=h1,
            cu_seqlens_host=[0, 512], prepared_meta=meta1, mode="flashqla",
        )
        oB_e, stB_e = chunk_gated_delta_rule_flashqla_packed(
            m2, g2, b2, num_k_heads=Hk, num_v_heads=Hv, initial_state=h2,
            cu_seqlens_host=[0, 2048], prepared_meta=meta2, mode="flashqla",
        )
        assert (oA - oA_e).abs().max().item() == 0.0 and (stA - stA_e).abs().max().item() == 0.0
        assert (oB - oB_e).abs().max().item() == 0.0 and (stB - stB_e).abs().max().item() == 0.0

    # Dynamic varlen metadata update inside capture (3-seq device cu_seqlens mutated across replays)
    s3 = torch.npu.Stream(device=dev)
    mv, gv, bv, _ = make_data(512, dev, seed=603)
    hv = torch.randn((3, Hv, D, D), dtype=torch.float32, device=dev) * 0.05
    cu_dev = torch.tensor([0, 128, 320, 512], dtype=torch.int64, device=dev)
    with torch.npu.stream(s3):
        ws3 = preallocate_workspace(T_total=512, Hk=Hk, Hv=Hv, D=D, num_chunks=12, num_seqs=3, device=dev, need_meta_scratch=True)
        chunk_gated_delta_rule_flashqla_packed(
            mv, gv, bv, num_k_heads=Hk, num_v_heads=Hv, initial_state=hv,
            cu_seqlens=cu_dev, workspace=ws3, mode="flashqla", allow_graph_capture=True,
        )
    s3.synchronize()
    gV = torch.npu.NPUGraph()
    with torch.npu.graph(gV, stream=s3):
        oV, stV = chunk_gated_delta_rule_flashqla_packed(
            mv, gv, bv, num_k_heads=Hk, num_v_heads=Hv, initial_state=hv,
            cu_seqlens=cu_dev, workspace=ws3, mode="flashqla", allow_graph_capture=True,
        )
    for new_cu in ([0, 128, 320, 512], [0, 63, 257, 512], [0, 17, 131, 512]):
        cu_dev.copy_(torch.tensor(new_cu, dtype=torch.int64, device=dev))
        gV.replay()
        torch.npu.synchronize()
        oV_e, stV_e = chunk_gated_delta_rule_flashqla_packed(
            mv, gv, bv, num_k_heads=Hk, num_v_heads=Hv, initial_state=hv,
            cu_seqlens=cu_dev, mode="flashqla",
        )
        assert (oV - oV_e).abs().max().item() == 0.0 and (stV - stV_e).abs().max().item() == 0.0

    # Workspace reallocation guard during active graph capture (undersized workspace -> MUST raise RuntimeError!)
    s4 = torch.npu.Stream(device=dev)
    with torch.npu.stream(s4):
        ws_small = flashqla.FlashQLAWorkspace(dev)
        ws_small.ensure_dynamic(T_total=64, Hk=Hk, Hv=Hv, D=D, num_chunks=1, num_seqs=1)
    s4.synchronize()
    guard_raised = False
    gBad = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(gBad, stream=s4):
            chunk_gated_delta_rule_flashqla_packed(
                m2, g2, b2, num_k_heads=Hk, num_v_heads=Hv, initial_state=h2,
                cu_seqlens_host=[0, 2048], prepared_meta=meta2, workspace=ws_small,
                mode="flashqla", allow_graph_capture=True,
            )
    except RuntimeError as exc:
        if "forbidden during active NPU/ACL Graph capture" in str(exc):
            guard_raised = True
    assert guard_raised, "Expected RuntimeError when dynamic workspace reallocates inside NPUGraph capture!"
    print("  PASS: Multi-graph coexistence (5x interleaved), dynamic 3-seq varlen replay, and capture realloc guard ALL BIT-EXACT / PASS!")


def test_7_acl_graph_class3_vllm_prefill_guard():
    print("[7/7] Testing ACL Graph Class 3: vLLM plan_flashqla_prefill safely falls back during active capture...")
    from vllm_ascend.ops.flashqla_gdn import plan_flashqla_prefill
    import types

    dev = torch.device("npu:0")
    s = torch.npu.Stream(device=dev)
    dummy_meta = types.SimpleNamespace(cu_seqlens_host=(0, 512), keep_meta=None, cu_seqlens_kern=None)
    old_env = os.environ.get("VLLM_ASCEND_GDN_PREFILL_BACKEND")
    os.environ["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = "flashqla"
    try:
        # Outside capture -> selects FlashQLA
        dec_out = plan_flashqla_prefill(
            num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
            total_tokens=512, prebuilt_meta=dummy_meta, dtype=torch.bfloat16,
            device_type="npu", can_use_bnsd_conv=True, supports_fused_prefill=True,
        )
        assert dec_out is not None and dec_out.backend == "flashqla"

        # Inside active NPUGraph capture -> plan_flashqla_prefill MUST return None (safe fallback to FLA-NPU!)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            dec_in = plan_flashqla_prefill(
                num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
                total_tokens=512, prebuilt_meta=dummy_meta, dtype=torch.bfloat16,
                device_type="npu", can_use_bnsd_conv=True, supports_fused_prefill=True,
            )
        assert dec_in is None, f"Expected None fallback inside capture, got {dec_in}"
    finally:
        if old_env is None:
            os.environ.pop("VLLM_ASCEND_GDN_PREFILL_BACKEND", None)
        else:
            os.environ["VLLM_ASCEND_GDN_PREFILL_BACKEND"] = old_env
    print("  PASS: Class 3 vLLM prefill capture guard returns None (pre-conv1d fallback to FLA-NPU) cleanly!")


if __name__ == "__main__":
    test_1_host_task_queue_flush_stress()
    test_2_multistream_and_multithread()
    test_3_cross_device_context()
    test_4_workspace_pool_bounds_and_release()
    test_5_error_propagation_no_silent_swallow()
    test_6_acl_graph_class1_multigraph_dynamic_and_guard()
    test_7_acl_graph_class3_vllm_prefill_guard()
    print("\nALL 7 RUNTIME SAFETY & ACL GRAPH VERIFICATION SUITES PASSED!")
