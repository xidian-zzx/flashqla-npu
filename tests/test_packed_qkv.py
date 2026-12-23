"""Comprehensive verification suite for FlashQLA-NPU Packed QKV / Strided Input Zero-Copy API.

Verifies bit-exact equivalence (Packed Zero-Copy vs Contiguous FlashQLA) AND numerical
accuracy vs FLA-NPU across:
  - TP1 (16/32), TP2 (8/16), TP4 (4/8)
  - T = 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192
  - Varlen, non-aligned lengths (1, 17, 63, 65, 131, 1027)
  - Non-zero initial state (state_v_first=True & False)
  - Custom row_stride, storage_offset, non-standard q/k/v offsets, use_qk_l2norm=False
  - Mixed Decode + Prefill, keep_meta empty segments, Chunked Prefill inside real _forward_core
  - NPUGraph capture & replay on packed mixed_qkv buffer (3 mutated replays)
  - Checks output, final_state, and conv_state.
"""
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
from flashqla.workspace import preallocate_workspace
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from test_vllm_integration import _TestGDNLayer, _build_step_metadata, mock_forward_context, env_override

dev = torch.device("npu:0")
D = 128


def make_packed_inputs(T, Hk, Hv, seed=123, extra_pad_heads=0, leading_rows=0):
    g_cpu = torch.Generator(device="cpu").manual_seed(seed)
    H_tot = 2 * Hk + Hv + extra_pad_heads
    buf = torch.randn((leading_rows + T, H_tot * D), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
    mixed = buf[leading_rows:]  # non-zero storage_offset when leading_rows > 0
    g_raw = -torch.rand((1, T, Hv), generator=g_cpu, dtype=torch.float32).to(dev) * 0.4
    beta = torch.sigmoid(torch.randn((1, T, Hv), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16))
    return mixed, g_raw, beta


def test_tp_and_lengths_bit_exact():
    print("[1/6] Testing TP1/TP2/TP4 x T=[32..8192] + non-aligned [1,17,63,65,131] bit-exactness...")
    passed = 0
    for tp_name, Hk, Hv in [("tp1", 16, 32), ("tp2", 8, 16), ("tp4", 4, 8)]:
        lengths = [1, 17, 32, 63, 64, 65, 128, 131, 256, 512, 1024, 2048, 4096, 8192]
        for T in lengths:
            mixed, g_raw, beta = make_packed_inputs(T, Hk, Hv, seed=1000 + T + Hv)
            h0 = torch.randn((1, Hv, D, D), dtype=torch.float32, device=dev) * 0.05
            q_dim, v_dim = Hk * D, Hv * D
            q_p, k_p, v_p = mixed.split((q_dim, q_dim, v_dim), dim=-1)
            q_c = q_p.contiguous().view(1, T, Hk, D)
            k_c = k_p.contiguous().view(1, T, Hk, D)
            v_c = v_p.contiguous().view(1, T, Hv, D)

            o_ref, st_ref = chunk_gated_delta_rule_flashqla(
                q_c, k_c, v_c, g_raw, beta,
                scale=D**-0.5, initial_state=h0, cu_seqlens_host=[0, T],
                mode="flashqla", require_zero_copy=True,
            )
            o_pk, st_pk = chunk_gated_delta_rule_flashqla_packed(
                mixed, g_raw, beta,
                num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
                scale=D**-0.5, initial_state=h0, cu_seqlens_host=[0, T],
                mode="flashqla", require_zero_copy=True,
            )
            o_err = (o_pk - o_ref).abs().max().item()
            st_err = (st_pk - st_ref).abs().max().item()
            assert o_err == 0.0 and st_err == 0.0, f"Mismatch {tp_name} T={T}: o={o_err}, st={st_err}"
            passed += 1
    print(f"  PASS: {passed}/{passed} TP1/TP2/TP4 x lengths bit-exact (o_err=0.0, st_err=0.0)")


def test_custom_strides_offsets_and_nol2norm():
    print("[2/6] Testing explicit row_stride, storage_offset, custom q/k/v offsets, state_v_first=False, use_qk_l2norm=False...")
    Hk, Hv, T = 8, 16, 323
    # Buffer layout: [padding(2 heads) | V(16 heads) | pad(1 head) | K(8 heads) | Q(8 heads) | pad(3 heads)]
    # Total stride = 38 heads, plus leading 7 rows storage_offset!
    mixed, g_raw, beta = make_packed_inputs(T, Hk, Hv, seed=777, extra_pad_heads=6, leading_rows=7)
    row_stride = (2 * Hk + Hv + 6) * D
    v_off = 2 * D
    k_off = (2 + Hv + 1) * D
    q_off = (2 + Hv + 1 + Hk) * D
    h0_kf = torch.randn((1, Hv, D, D), dtype=torch.float32, device=dev) * 0.05

    q_v, k_v, v_v = flashqla.unpack_qkv_views(
        mixed, num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
        q_offset=q_off, k_offset=k_off, v_offset=v_off, row_stride=row_stride,
    )
    assert q_v.storage_offset() == mixed.storage_offset() + q_off
    assert k_v.storage_offset() == mixed.storage_offset() + k_off
    assert v_v.storage_offset() == mixed.storage_offset() + v_off
    assert not q_v.is_contiguous() and not k_v.is_contiguous() and not v_v.is_contiguous()

    q_c, k_c, v_c = q_v.contiguous(), k_v.contiguous(), v_v.contiguous()
    for use_l2 in (True, False):
        for svf in (True, False):
            o_ref, st_ref = chunk_gated_delta_rule_flashqla(
                q_c, k_c, v_c, g_raw, beta,
                scale=D**-0.5, initial_state=h0_kf, cu_seqlens_host=[0, T],
                use_qk_l2norm=use_l2, state_v_first=svf, mode="flashqla",
            )
            o_pk, st_pk = chunk_gated_delta_rule_flashqla_packed(
                mixed, g_raw, beta,
                num_k_heads=Hk, num_v_heads=Hv, head_k_dim=D, head_v_dim=D,
                q_offset=q_off, k_offset=k_off, v_offset=v_off, row_stride=row_stride,
                scale=D**-0.5, initial_state=h0_kf, cu_seqlens_host=[0, T],
                use_qk_l2norm=use_l2, state_v_first=svf, mode="flashqla", require_zero_copy=True,
            )
            assert (o_pk - o_ref).abs().max().item() == 0.0, f"l2={use_l2} svf={svf} o mismatch"
            assert (st_pk - st_ref).abs().max().item() == 0.0, f"l2={use_l2} svf={svf} st mismatch"
    print("  PASS: Custom offsets, padded row_stride, storage_offset, state_v_first=False, use_qk_l2norm=False bit-exact!")


def test_varlen_and_keep_meta():
    print("[3/6] Testing varlen + non-aligned + keep_meta empty segments...")
    for Hk, Hv, seqlens in [
        (16, 32, [127, 64, 300, 19]),
        (8, 16, [128, 0, 192, 0, 65]),
        (4, 8, [257, 1, 129, 63]),
    ]:
        T = sum(seqlens)
        mixed, g_raw, beta = make_packed_inputs(T, Hk, Hv, seed=2026 + T)
        cu_host = [0]
        for s in seqlens:
            cu_host.append(cu_host[-1] + s)
        keep_list = [s > 0 for s in seqlens]
        has_empty = not all(keep_list)
        keep_meta = torch.tensor(keep_list, dtype=torch.bool, device=dev) if has_empty else None
        cu_kern = None
        if has_empty:
            ck = [0]
            for s in seqlens:
                if s > 0:
                    ck.append(ck[-1] + s)
            cu_kern = tuple(ck)
        h0 = torch.randn((len(seqlens), Hv, D, D), dtype=torch.float32, device=dev) * 0.05

        q_v, k_v, v_v = flashqla.unpack_qkv_views(mixed, num_k_heads=Hk, num_v_heads=Hv)
        o_ref, st_ref = chunk_gated_delta_rule_flashqla(
            q_v.contiguous(), k_v.contiguous(), v_v.contiguous(), g_raw, beta,
            scale=D**-0.5, initial_state=h0, cu_seqlens_host=cu_host,
            keep_meta=keep_meta, cu_seqlens_kern=cu_kern, mode="flashqla",
        )
        o_pk, st_pk = chunk_gated_delta_rule_flashqla_packed(
            mixed, g_raw, beta, num_k_heads=Hk, num_v_heads=Hv,
            scale=D**-0.5, initial_state=h0, cu_seqlens_host=cu_host,
            keep_meta=keep_meta, cu_seqlens_kern=cu_kern, mode="flashqla", require_zero_copy=True,
        )
        assert (o_pk - o_ref).abs().max().item() == 0.0
        assert (st_pk - st_ref).abs().max().item() == 0.0
    print("  PASS: Varlen + keep_meta empty segments bit-exact!")


def test_forward_core_mixed_chunked_keep_meta():
    print("[4/6] Testing real AscendGatedDeltaNetAttention._forward_core (output + final_state + conv_state)...")
    init_device_properties_triton()
    cases = [
        ("tp2_aligned_512", 2, [512], [1], [False], []),
        ("tp2_nonalign_1027_init", 2, [1027], [2], [True], []),
        ("tp1_varlen_mixed", 1, [127, 64, 300, 19], [1, 2, 3, 4], [True, False, True, False], []),
        ("tp4_varlen_init", 4, [257, 129], [1, 2], [True, True], []),
        ("tp2_keep_meta_empty", 2, [128, 0, 192], [1, 2, 3], [True, True, False], []),
        ("tp2_mixed_decode_prefill", 2, [193, 64], [4, 5], [True, False], [1, 2, 3]),
    ]
    for name, tp, pf_lens, pf_slots, pf_init, dec_slots in cases:
        layer = _TestGDNLayer(tp_size=tp, device=dev, seed=42 + tp)
        Hk, Hv = 16 // tp, 32 // tp
        H_tot = 2 * Hk + Hv
        T_all = len(dec_slots) + sum(pf_lens)
        g_cpu = torch.Generator(device="cpu").manual_seed(99 + T_all)
        mixed = torch.randn((T_all, H_tot * D), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
        b = torch.randn((T_all, Hv), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
        a = torch.randn((T_all, Hv), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
        z = torch.randn((T_all, Hv, D), generator=g_cpu, dtype=torch.float32).to(dev, torch.bfloat16) * 0.2
        conv0 = torch.randn_like(layer.kv_cache[0]) * 0.05
        ssm0 = torch.randn_like(layer.kv_cache[1]) * 0.05
        meta = _build_step_metadata(
            prefill_seqlens=pf_lens, prefill_slots=pf_slots, prefill_has_init=pf_init,
            decode_slots=dec_slots, device=dev,
        )

        # Run FLA
        layer.kv_cache[0].copy_(conv0)
        layer.kv_cache[1].copy_(ssm0)
        out_fla = torch.empty((T_all, Hv, D), dtype=torch.bfloat16, device=dev)
        with env_override(VLLM_ASCEND_GDN_PREFILL_BACKEND="fla"), mock_forward_context({layer.prefix: meta}):
            layer._forward_core(mixed, b, a, out_fla, z=z)
        conv_fla = layer.kv_cache[0].clone()
        ssm_fla = layer.kv_cache[1].clone()

        # Run FlashQLA zero-copy
        layer.kv_cache[0].copy_(conv0)
        layer.kv_cache[1].copy_(ssm0)
        out_fq = torch.empty((T_all, Hv, D), dtype=torch.bfloat16, device=dev)
        with env_override(VLLM_ASCEND_GDN_PREFILL_BACKEND="flashqla"), mock_forward_context({layer.prefix: meta}):
            layer._forward_core(mixed, b, a, out_fq, z=z)
        conv_fq = layer.kv_cache[0].clone()
        ssm_fq = layer.kv_cache[1].clone()

        o_max = (out_fq - out_fla).abs().max().item()
        st_max = (ssm_fq - ssm_fla).abs().max().item()
        conv_max = (conv_fq - conv_fla).abs().max().item()
        assert o_max <= 0.02, f"{name} o_max={o_max}"
        assert st_max <= 1e-3, f"{name} st_max={st_max}"
        assert conv_max == 0.0, f"{name} conv_state mismatch: {conv_max}"
        print(f"  PASS {name:26s}: o_max={o_max:.2e} st_max={st_max:.2e} conv_max={conv_max:.1e}")

    # Chunked Prefill 4-step equivalence inside _forward_core (4 x 256 vs 1024)
    layer = _TestGDNLayer(tp_size=2, device=dev, seed=108)
    T = 1024
    mixed = torch.randn((T, 32 * D), dtype=torch.bfloat16, device=dev) * 0.2
    b = torch.randn((T, 16), dtype=torch.bfloat16, device=dev) * 0.2
    a = torch.randn((T, 16), dtype=torch.bfloat16, device=dev) * 0.2
    z = torch.randn((T, 16, D), dtype=torch.bfloat16, device=dev) * 0.2
    conv0 = torch.randn_like(layer.kv_cache[0]) * 0.05
    ssm0 = torch.randn_like(layer.kv_cache[1]) * 0.05

    layer.kv_cache[0].copy_(conv0)
    layer.kv_cache[1].copy_(ssm0)
    out_full = torch.empty((T, 16, D), dtype=torch.bfloat16, device=dev)
    meta_full = _build_step_metadata(prefill_seqlens=[T], prefill_slots=[1], prefill_has_init=[False], device=dev)
    with env_override(VLLM_ASCEND_GDN_PREFILL_BACKEND="flashqla"), mock_forward_context({layer.prefix: meta_full}):
        layer._forward_core(mixed, b, a, out_full, z=z)
    conv_full = layer.kv_cache[0].clone()
    ssm_full = layer.kv_cache[1].clone()

    layer.kv_cache[0].copy_(conv0)
    layer.kv_cache[1].copy_(ssm0)
    out_chunks = []
    for ci, (s, e) in enumerate([(0, 256), (256, 512), (512, 768), (768, 1024)]):
        oc = torch.empty((e - s, 16, D), dtype=torch.bfloat16, device=dev)
        mc = _build_step_metadata(prefill_seqlens=[e - s], prefill_slots=[1], prefill_has_init=[ci > 0], device=dev)
        with env_override(VLLM_ASCEND_GDN_PREFILL_BACKEND="flashqla"), mock_forward_context({layer.prefix: mc}):
            layer._forward_core(mixed[s:e], b[s:e], a[s:e], oc, z=z[s:e])
        out_chunks.append(oc)
    out_cat = torch.cat(out_chunks, dim=0)
    c_o = (out_cat - out_full).abs().max().item()
    c_st = (layer.kv_cache[1] - ssm_full).abs().max().item()
    c_cv = (layer.kv_cache[0] - conv_full).abs().max().item()
    assert c_o == 0.0 and c_st == 0.0 and c_cv == 0.0, f"Chunked eq fail: o={c_o} st={c_st} cv={c_cv}"
    print(f"  PASS chunked_prefill_4x256_vs_1024: o={c_o:.1e} st={c_st:.1e} conv={c_cv:.1e} (BIT-EXACT!)")


def test_packed_npu_graph_capture_replay():
    print("[5/6] Testing NPUGraph capture & 3-replay mutation on Packed QKV zero-copy...")
    Hk, Hv, T = 8, 16, 1024
    mixed, g_raw, beta = make_packed_inputs(T, Hk, Hv, seed=555)
    h0 = torch.randn((1, Hv, D, D), dtype=torch.float32, device=dev) * 0.05
    meta = prepare_flashqla_metadata(T, None, B=1, device=dev, cu_seqlens_host=[0, T])

    s = torch.npu.Stream()
    with torch.npu.stream(s):
        ws = preallocate_workspace(
            T_total=T, Hk=Hk, Hv=Hv, D=D, num_chunks=(T + 63) // 64, num_seqs=1, device=dev,
        )
        # Warmup outside capture
        for _ in range(2):
            chunk_gated_delta_rule_flashqla_packed(
                mixed, g_raw, beta, num_k_heads=Hk, num_v_heads=Hv,
                scale=D**-0.5, initial_state=h0, cu_seqlens_host=[0, T],
                prepared_meta=meta, workspace=ws, mode="flashqla",
                allow_graph_capture=True, require_zero_copy=True,
            )
    s.synchronize()

    g_graph = torch.npu.NPUGraph()
    with torch.npu.graph(g_graph, stream=s):
        o_cap, st_cap = chunk_gated_delta_rule_flashqla_packed(
            mixed, g_raw, beta, num_k_heads=Hk, num_v_heads=Hv,
            scale=D**-0.5, initial_state=h0, cu_seqlens_host=[0, T],
            prepared_meta=meta, workspace=ws, mode="flashqla",
            allow_graph_capture=True, require_zero_copy=True,
        )

    for rep in range(3):
        m_new, g_new, b_new = make_packed_inputs(T, Hk, Hv, seed=900 + rep)
        h_new = torch.randn((1, Hv, D, D), dtype=torch.float32, device=dev) * 0.05
        mixed.copy_(m_new)
        g_raw.copy_(g_new)
        beta.copy_(b_new)
        h0.copy_(h_new)
        g_graph.replay()
        torch.npu.synchronize()

        o_eager, st_eager = chunk_gated_delta_rule_flashqla_packed(
            mixed, g_raw, beta, num_k_heads=Hk, num_v_heads=Hv,
            scale=D**-0.5, initial_state=h0, cu_seqlens_host=[0, T],
            prepared_meta=meta, mode="flashqla", require_zero_copy=True,
        )
        assert (o_cap - o_eager).abs().max().item() == 0.0, f"Graph replay {rep} o mismatch"
        assert (st_cap - st_eager).abs().max().item() == 0.0, f"Graph replay {rep} st mismatch"
    print("  PASS: Packed QKV NPUGraph capture + 3 mutated replays BIT-EXACT (0.0)!")


def test_negative_zero_copy_guard():
    print("[6/6] Testing negative zero-copy guard (rejects non-strided/misaligned when require_zero_copy=True)...")
    Hk, Hv, T = 8, 16, 128
    # Misaligned stride (not multiple of D=128)
    raw = torch.randn((T, (2 * Hk + Hv) * D + 16), dtype=torch.bfloat16, device=dev)
    g_raw = -torch.rand((1, T, Hv), dtype=torch.float32, device=dev) * 0.4
    beta = torch.sigmoid(torch.randn((1, T, Hv), dtype=torch.bfloat16, device=dev))
    raised = False
    try:
        chunk_gated_delta_rule_flashqla_packed(
            raw, g_raw, beta, num_k_heads=Hk, num_v_heads=Hv,
            cu_seqlens_host=[0, T], mode="flashqla", require_zero_copy=True,
        )
    except ValueError as e:
        raised = True
    assert raised, "Expected ValueError for non-D-aligned row_stride with require_zero_copy=True"
    print("  PASS: Strict zero-copy guard rejects non-eligible strides instead of silently copying!")


if __name__ == "__main__":
    test_tp_and_lengths_bit_exact()
    test_custom_strides_offsets_and_nol2norm()
    test_varlen_and_keep_meta()
    test_forward_core_mixed_chunked_keep_meta()
    test_packed_npu_graph_capture_replay()
    test_negative_zero_copy_guard()
    print("\nALL 6 PACKED QKV ZERO-COPY VERIFICATION SUITES PASSED!")
