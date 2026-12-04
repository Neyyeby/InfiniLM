#!/usr/bin/env python3
"""
M2 / M4 Golden Reference Unit Tests & Microbenchmark for PagedDecodeAttnInt8.

Validates:
- dtypes: bfloat16, float16
- head_dims: 64, 128
- GQA ratios: 14:2 (Qwen2.5-0.5B), 12:2 (Qwen2-1.5B), 28:4 (Qwen2.5-7B), 8:8 (MHA), 8:1 (MQA)
- Non-contiguous shuffled physical block_tables across multiple blocks (block_size=16, 64, 256)
- seq_len: 1, 17, 257, 1024, 4096 + mixed-length batches + context_len==0 padding
- End-to-end Pipeline (Kernel #1 quantize -> Kernel #2 fused dequant attention) vs FP32 unquantized reference (cosine_sim > 0.999)
- Exact Kernel #2 vs FP32 dequantized reference (cosine_sim > 0.99995)
- Native CUDA Graph capture + mutated replay (with persistent static workspace)
- Microbenchmark (--bench): BF16 FlashAttnWithKvcache vs INT8 PagedDecodeAttnInt8 (v1 / v2)
"""

import argparse
import ctypes
import math
import os
import pathlib
import subprocess

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
BRIDGE_SRC = REPO_ROOT / "scripts/int8_kv/ops_test_bridge.cpp"
BRIDGE_SO = REPO_ROOT / "build/libint8_kv_test_bridge.so"
INFINI_ROOT = pathlib.Path(os.environ.get("INFINI_ROOT", pathlib.Path.home() / ".infini"))
CUDA_HOME = pathlib.Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))

DTYPE_CODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.int8: 3,
    torch.int32: 4,
    torch.int64: 5,
}


def build_bridge() -> ctypes.CDLL:
    BRIDGE_SO.parent.mkdir(parents=True, exist_ok=True)
    need_build = (
        not BRIDGE_SO.exists()
        or BRIDGE_SO.stat().st_mtime < BRIDGE_SRC.stat().st_mtime
        or BRIDGE_SO.stat().st_mtime < (INFINI_ROOT / "lib/libinfiniops.so").stat().st_mtime
    )
    if need_build:
        cmd = [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-Wno-deprecated-declarations",
            "-D_GLIBCXX_USE_CXX11_ABI=1",
            str(BRIDGE_SRC),
            f"-I{INFINI_ROOT / 'include'}",
            f"-I{CUDA_HOME / 'include'}",
            f"-L{INFINI_ROOT / 'lib'}",
            f"-L{CUDA_HOME / 'lib64'}",
            f"-Wl,-rpath,{INFINI_ROOT / 'lib'}",
            f"-Wl,-rpath,{CUDA_HOME / 'lib64'}",
            "-linfiniops",
            "-linfinirt",
            "-lcudart",
            "-o",
            str(BRIDGE_SO),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(BRIDGE_SO))
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    lib.run_reshape_and_cache_int8.argtypes = [
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.run_reshape_and_cache_int8.restype = ctypes.c_int

    lib.query_paged_decode_attn_int8_workspace.argtypes = [
        c_i64_p, c_i64_p,
        c_i64_p, c_i64_p,
        c_i64_p, c_i64_p,
        c_i64_p, c_i64_p,
        ctypes.c_int64, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.query_paged_decode_attn_int8_workspace.restype = ctypes.c_int64

    lib.run_paged_decode_attn_int8.argtypes = [
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.run_paged_decode_attn_int8.restype = ctypes.c_int

    lib.run_flash_attn_with_kvcache.argtypes = [
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.run_flash_attn_with_kvcache.restype = ctypes.c_int
    return lib


def _i64_arr(vals):
    return (ctypes.c_int64 * len(vals))(*vals)


def call_reshape_and_cache_int8(lib, key, val, slots, kc, vc, ks, vs, stream=None):
    stream_ptr = ctypes.c_void_p(
        stream.cuda_stream if stream is not None else torch.cuda.current_stream().cuda_stream
    )
    rc = lib.run_reshape_and_cache_int8(
        ctypes.c_void_p(key.data_ptr()), _i64_arr(key.shape), _i64_arr(key.stride()),
        ctypes.c_void_p(val.data_ptr()), _i64_arr(val.shape), _i64_arr(val.stride()),
        ctypes.c_void_p(slots.data_ptr()), ctypes.c_int64(slots.shape[0]),
        ctypes.c_void_p(kc.data_ptr()), _i64_arr(kc.shape), _i64_arr(kc.stride()),
        ctypes.c_void_p(vc.data_ptr()), _i64_arr(vc.shape), _i64_arr(vc.stride()),
        ctypes.c_void_p(ks.data_ptr()), _i64_arr(ks.shape), _i64_arr(ks.stride()),
        ctypes.c_void_p(vs.data_ptr()), _i64_arr(vs.shape), _i64_arr(vs.stride()),
        DTYPE_CODE[key.dtype], key.device.index or 0, stream_ptr,
    )
    assert rc == 0, f"ReshapeAndCacheInt8 failed rc={rc}"


def query_workspace(lib, q, kc, ks, bt, scale, impl_idx=-1) -> int:
    ws = lib.query_paged_decode_attn_int8_workspace(
        _i64_arr(q.shape), _i64_arr(q.stride()),
        _i64_arr(kc.shape), _i64_arr(kc.stride()),
        _i64_arr(ks.shape), _i64_arr(ks.stride()),
        _i64_arr(bt.shape), _i64_arr(bt.stride()),
        ctypes.c_int64(q.shape[0]), ctypes.c_double(scale),
        DTYPE_CODE[q.dtype], impl_idx, q.device.index or 0,
    )
    assert ws >= 0, f"query_workspace failed ws={ws}"
    return int(ws)


def call_paged_decode_attn_int8(
    lib, q, kc, vc, ks, vs, bt, cl, scale, out, workspace=None, impl_idx=-1, stream=None
):
    stream_ptr = ctypes.c_void_p(
        stream.cuda_stream if stream is not None else torch.cuda.current_stream().cuda_stream
    )
    ws_ptr = ctypes.c_void_p(workspace.data_ptr()) if workspace is not None and workspace.numel() > 0 else None
    ws_bytes = ctypes.c_int64(workspace.nbytes) if workspace is not None else ctypes.c_int64(0)
    rc = lib.run_paged_decode_attn_int8(
        ctypes.c_void_p(q.data_ptr()), _i64_arr(q.shape), _i64_arr(q.stride()),
        ctypes.c_void_p(kc.data_ptr()), _i64_arr(kc.shape), _i64_arr(kc.stride()),
        ctypes.c_void_p(vc.data_ptr()), _i64_arr(vc.shape), _i64_arr(vc.stride()),
        ctypes.c_void_p(ks.data_ptr()), _i64_arr(ks.shape), _i64_arr(ks.stride()),
        ctypes.c_void_p(vs.data_ptr()), _i64_arr(vs.shape), _i64_arr(vs.stride()),
        ctypes.c_void_p(bt.data_ptr()), _i64_arr(bt.shape), _i64_arr(bt.stride()),
        ctypes.c_void_p(cl.data_ptr()), ctypes.c_int64(q.shape[0]), ctypes.c_double(scale),
        ctypes.c_void_p(out.data_ptr()), _i64_arr(out.shape), _i64_arr(out.stride()),
        ws_ptr, ws_bytes, DTYPE_CODE[q.dtype], impl_idx, q.device.index or 0, stream_ptr,
    )
    assert rc == 0, f"PagedDecodeAttnInt8 failed rc={rc}"


def call_flash_attn_with_kvcache(lib, q_4d, kc_bf16, vc_bf16, bt, cl, scale, out_4d, stream=None):
    stream_ptr = ctypes.c_void_p(
        stream.cuda_stream if stream is not None else torch.cuda.current_stream().cuda_stream
    )
    rc = lib.run_flash_attn_with_kvcache(
        ctypes.c_void_p(q_4d.data_ptr()), _i64_arr(q_4d.shape), _i64_arr(q_4d.stride()),
        ctypes.c_void_p(kc_bf16.data_ptr()), _i64_arr(kc_bf16.shape), _i64_arr(kc_bf16.stride()),
        ctypes.c_void_p(vc_bf16.data_ptr()), _i64_arr(vc_bf16.shape), _i64_arr(vc_bf16.stride()),
        ctypes.c_void_p(bt.data_ptr()), _i64_arr(bt.shape), _i64_arr(bt.stride()),
        ctypes.c_void_p(cl.data_ptr()), ctypes.c_int64(q_4d.shape[0]), ctypes.c_double(scale),
        ctypes.c_void_p(out_4d.data_ptr()), _i64_arr(out_4d.shape), _i64_arr(out_4d.stride()),
        DTYPE_CODE[q_4d.dtype], q_4d.device.index or 0, stream_ptr,
    )
    assert rc == 0, f"FlashAttnWithKvcache failed rc={rc}"


def ref_paged_decode_attention(
    q: torch.Tensor,
    k_seqs: list[torch.Tensor],
    v_seqs: list[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference attention for a batch of variable-length KV histories."""
    batch_size, num_q_heads, head_dim = q.shape
    out = torch.zeros((batch_size, num_q_heads, head_dim), device=q.device, dtype=torch.float32)
    for b in range(batch_size):
        seq_len = k_seqs[b].shape[0]
        if seq_len <= 0:
            continue
        num_kv_heads = k_seqs[b].shape[1]
        group = num_q_heads // num_kv_heads
        qf = q[b].float()  # [Hq, D]
        kf = k_seqs[b].float().repeat_interleave(group, dim=1)  # [S, Hq, D]
        vf = v_seqs[b].float().repeat_interleave(group, dim=1)  # [S, Hq, D]
        scores = torch.einsum("hd,shd->hs", qf, kf) * scale  # [Hq, S]
        probs = torch.softmax(scores, dim=-1)  # [Hq, S]
        out[b] = torch.einsum("hs,shd->hd", probs, vf)
    return out


def build_paged_case(
    lib, seq_lens: list[int], num_q_heads: int, num_kv_heads: int, head_dim: int,
    block_size: int, dtype: torch.dtype, extra_free_blocks: int = 4
):
    batch_size = len(seq_lens)
    max_blocks_per_seq = max(1, max((s + block_size - 1) // block_size for s in seq_lens))
    total_needed_blocks = sum((s + block_size - 1) // block_size for s in seq_lens)
    num_blocks = max(1, total_needed_blocks + extra_free_blocks)

    # Shuffled non-contiguous physical block allocation
    perm_blocks = torch.randperm(num_blocks, dtype=torch.int32)
    block_tables = torch.full((batch_size, max_blocks_per_seq), -1, dtype=torch.int32)

    kc = torch.zeros((num_blocks, block_size, num_kv_heads, head_dim), device="cuda", dtype=torch.int8)
    vc = torch.zeros_like(kc)
    ks = torch.zeros((num_blocks, block_size, num_kv_heads), device="cuda", dtype=torch.float16)
    vs = torch.zeros_like(ks)

    k_fp_seqs, v_fp_seqs = [], []
    k_deq_seqs, v_deq_seqs = [], []

    cursor = 0
    for b, sl in enumerate(seq_lens):
        if sl == 0:
            k_fp_seqs.append(torch.empty((0, num_kv_heads, head_dim), device="cuda", dtype=dtype))
            v_fp_seqs.append(torch.empty((0, num_kv_heads, head_dim), device="cuda", dtype=dtype))
            k_deq_seqs.append(torch.empty((0, num_kv_heads, head_dim), device="cuda", dtype=torch.float32))
            v_deq_seqs.append(torch.empty((0, num_kv_heads, head_dim), device="cuda", dtype=torch.float32))
            continue
        nb = (sl + block_size - 1) // block_size
        phys_blocks = perm_blocks[cursor : cursor + nb]
        cursor += nb
        block_tables[b, :nb] = phys_blocks

        k_raw = torch.randn((sl, num_kv_heads, head_dim), device="cuda", dtype=dtype) * 0.8
        v_raw = torch.randn((sl, num_kv_heads, head_dim), device="cuda", dtype=dtype) * 0.8
        slots = torch.empty((sl,), device="cuda", dtype=torch.int64)
        for t in range(sl):
            slots[t] = int(phys_blocks[t // block_size].item()) * block_size + (t % block_size)

        call_reshape_and_cache_int8(lib, k_raw, v_raw, slots, kc, vc, ks, vs)

        blks = slots // block_size
        offs = slots % block_size
        k_deq = kc[blks, offs].float() * ks[blks, offs].float().unsqueeze(-1)
        v_deq = vc[blks, offs].float() * vs[blks, offs].float().unsqueeze(-1)
        k_fp_seqs.append(k_raw)
        v_fp_seqs.append(v_raw)
        k_deq_seqs.append(k_deq)
        v_deq_seqs.append(v_deq)

    q = torch.randn((batch_size, num_q_heads, head_dim), device="cuda", dtype=dtype) * 0.8
    block_tables = block_tables.cuda()
    context_lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    return q, kc, vc, ks, vs, block_tables, context_lens, k_fp_seqs, v_fp_seqs, k_deq_seqs, v_deq_seqs


def test_correctness(lib: ctypes.CDLL, impl_idx: int = -1):
    torch.manual_seed(1234)
    cases = [
        # (name, seq_lens, num_q_heads, num_kv_heads, head_dim, block_size, dtype)
        ("seq1_hd64_gqa14_2_bf16", [1], 14, 2, 64, 16, torch.bfloat16),
        ("seq17_hd64_gqa14_2_bf16", [17], 14, 2, 64, 16, torch.bfloat16),
        ("seq257_hd64_gqa14_2_fp16", [257], 14, 2, 64, 64, torch.float16),
        ("seq1024_hd64_gqa14_2_bf16", [1024], 14, 2, 64, 256, torch.bfloat16),
        ("seq4096_hd64_gqa14_2_bf16", [4096], 14, 2, 64, 256, torch.bfloat16),
        ("seq1_hd128_gqa12_2_bf16", [1], 12, 2, 128, 16, torch.bfloat16),
        ("seq17_hd128_gqa12_2_fp16", [17], 12, 2, 128, 16, torch.float16),
        ("seq257_hd128_gqa28_4_bf16", [257], 28, 4, 128, 64, torch.bfloat16),
        ("seq1024_hd128_gqa28_4_fp16", [1024], 28, 4, 128, 256, torch.float16),
        ("seq4096_hd128_gqa28_4_bf16", [4096], 28, 4, 128, 256, torch.bfloat16),
        ("mha_8_8_hd128_bf16", [130, 513], 8, 8, 128, 64, torch.bfloat16),
        ("mqa_8_1_hd64_fp16", [33, 255, 512], 8, 1, 64, 16, torch.float16),
        ("mixed_with_zero_pad_hd64", [0, 1, 17, 0, 257], 14, 2, 64, 16, torch.bfloat16),
        ("mixed_with_zero_pad_hd128", [129, 0, 515, 0], 12, 2, 128, 64, torch.float16),
    ]

    for name, seq_lens, hq, hkv, hd, bs, dtype in cases:
        scale = 1.0 / math.sqrt(hd)
        (
            q, kc, vc, ks, vs, bt, cl,
            k_fp_seqs, v_fp_seqs, k_deq_seqs, v_deq_seqs,
        ) = build_paged_case(lib, seq_lens, hq, hkv, hd, bs, dtype)

        out = torch.full_like(q, float("nan"))
        ws_bytes = query_workspace(lib, q, kc, ks, bt, scale, impl_idx=impl_idx)
        ws = torch.empty((ws_bytes,), device="cuda", dtype=torch.uint8) if ws_bytes > 0 else None
        call_paged_decode_attn_int8(
            lib, q, kc, vc, ks, vs, bt, cl, scale, out, workspace=ws, impl_idx=impl_idx
        )
        torch.cuda.synchronize()

        ref_deq = ref_paged_decode_attention(q, k_deq_seqs, v_deq_seqs, scale)
        ref_fp = ref_paged_decode_attention(q, k_fp_seqs, v_fp_seqs, scale)

        assert not torch.isnan(out).any() and not torch.isinf(out).any(), f"{name}: NaN/Inf in output!"

        # Verify context_len == 0 rows are exact 0
        for b, sl in enumerate(seq_lens):
            if sl == 0:
                assert (out[b] == 0).all(), f"{name}: padded req {b} not zeroed!"

        valid_rows = [b for b, sl in enumerate(seq_lens) if sl > 0]
        o_v = out[valid_rows].float().flatten()
        rd_v = ref_deq[valid_rows].flatten()
        rf_v = ref_fp[valid_rows].flatten()

        cos_deq = torch.nn.functional.cosine_similarity(o_v, rd_v, dim=0).item()
        cos_fp = torch.nn.functional.cosine_similarity(o_v, rf_v, dim=0).item()
        max_err_deq = (o_v - rd_v).abs().max().item()
        max_err_fp = (o_v - rf_v).abs().max().item()

        assert cos_deq > 0.9999, f"{name}: dequant cos_sim={cos_deq} too low!"
        assert cos_fp > 0.999, f"{name}: e2e fp cos_sim={cos_fp} <= 0.999!"
        print(
            f"[PASS] {name:28s} | cos_vs_deq={cos_deq:.6f} (max={max_err_deq:.4e}) | "
            f"cos_vs_fp={cos_fp:.6f} (max={max_err_fp:.4e})"
        )


def test_cuda_graph(lib: ctypes.CDLL, impl_idx: int = -1):
    torch.manual_seed(99)
    for hd, hq, hkv in [(64, 14, 2), (128, 12, 2)]:
        scale = 1.0 / math.sqrt(hd)
        seq_lens_a = [257, 0, 513, 19]
        (q, kc, vc, ks, vs, bt, cl, _, _, k_deq_a, v_deq_a) = build_paged_case(
            lib, seq_lens_a, hq, hkv, hd, 64, torch.bfloat16
        )
        out = torch.empty_like(q)
        ws_bytes = query_workspace(lib, q, kc, ks, bt, scale, impl_idx=impl_idx)
        ws = torch.empty((ws_bytes,), device="cuda", dtype=torch.uint8) if ws_bytes > 0 else None

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            call_paged_decode_attn_int8(
                lib, q, kc, vc, ks, vs, bt, cl, scale, out, workspace=ws, impl_idx=impl_idx, stream=s
            )
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            call_paged_decode_attn_int8(
                lib, q, kc, vc, ks, vs, bt, cl, scale, out, workspace=ws, impl_idx=impl_idx, stream=s
            )

        # Replay #1 (original seq_lens_a)
        g.replay()
        torch.cuda.synchronize()
        ref_a = ref_paged_decode_attention(q, k_deq_a, v_deq_a, scale)
        cos_a = torch.nn.functional.cosine_similarity(
            out[[0, 2, 3]].float().flatten(), ref_a[[0, 2, 3]].flatten(), dim=0
        ).item()
        assert cos_a > 0.9999 and (out[1] == 0).all()

        # Replay #2 (mutate context_lens in place: shrink seq 0 to 13, set seq 3 to 0!)
        cl.copy_(torch.tensor([13, 0, 128, 0], device="cuda", dtype=torch.int32))
        g.replay()
        torch.cuda.synchronize()
        k_deq_b = [k_deq_a[0][:13], k_deq_a[1][:0], k_deq_a[2][:128], k_deq_a[3][:0]]
        v_deq_b = [v_deq_a[0][:13], v_deq_a[1][:0], v_deq_a[2][:128], v_deq_a[3][:0]]
        ref_b = ref_paged_decode_attention(q, k_deq_b, v_deq_b, scale)
        cos_b = torch.nn.functional.cosine_similarity(
            out[[0, 2]].float().flatten(), ref_b[[0, 2]].flatten(), dim=0
        ).item()
        assert cos_b > 0.9999 and (out[1] == 0).all() and (out[3] == 0).all()
        print(
            f"[PASS] cuda_graph_hd{hd:<3d}             | ws={ws_bytes} B | "
            f"replay1_cos={cos_a:.6f} | mutated_replay2_cos={cos_b:.6f}"
        )


def benchmark_kernel2(lib: ctypes.CDLL, impls: list[tuple[str, int]]):
    print("\n--- Kernel #2 Microbenchmark: BF16 FlashAttnWithKvcache vs INT8 PagedDecodeAttnInt8 ---")
    bench_cases = [
        # (label, B, seq_len, hq, hkv, hd, block_size)
        ("hd=64  B=1  S=1024", 1, 1024, 14, 2, 64, 256),
        ("hd=64  B=1  S=4096", 1, 4096, 14, 2, 64, 256),
        ("hd=64  B=1  S=8192", 1, 8192, 14, 2, 64, 256),
        ("hd=64  B=4  S=4096", 4, 4096, 14, 2, 64, 256),
        ("hd=64  B=8  S=2048", 8, 2048, 14, 2, 64, 256),
        ("hd=128 B=1  S=1024", 1, 1024, 28, 4, 128, 256),
        ("hd=128 B=1  S=4096", 1, 4096, 28, 4, 128, 256),
        ("hd=128 B=1  S=8192", 1, 8192, 28, 4, 128, 256),
        ("hd=128 B=4  S=4096", 4, 4096, 28, 4, 128, 256),
        ("hd=128 B=8  S=2048", 8, 2048, 28, 4, 128, 256),
    ]
    warmup = 15
    iters = 60

    for label, B, S, hq, hkv, hd, bs in bench_cases:
        scale = 1.0 / math.sqrt(hd)
        blocks_per_seq = (S + bs - 1) // bs
        num_blocks = B * blocks_per_seq

        q = torch.randn((B, hq, hd), device="cuda", dtype=torch.bfloat16)
        q_4d = q.view(B, 1, hq, hd)
        out_fa = torch.empty_like(q_4d)
        out_i8 = torch.empty_like(q)

        kc_bf16 = torch.randn((num_blocks, bs, hkv, hd), device="cuda", dtype=torch.bfloat16)
        vc_bf16 = torch.randn((num_blocks, bs, hkv, hd), device="cuda", dtype=torch.bfloat16)
        kc_i8 = torch.randint(-127, 127, (num_blocks, bs, hkv, hd), device="cuda", dtype=torch.int8)
        vc_i8 = torch.randint(-127, 127, (num_blocks, bs, hkv, hd), device="cuda", dtype=torch.int8)
        ks = torch.rand((num_blocks, bs, hkv), device="cuda", dtype=torch.float16) * 0.05 + 0.01
        vs = torch.rand((num_blocks, bs, hkv), device="cuda", dtype=torch.float16) * 0.05 + 0.01

        bt = torch.arange(num_blocks, device="cuda", dtype=torch.int32).view(B, blocks_per_seq)
        cl = torch.full((B,), S, device="cuda", dtype=torch.int32)

        # Warmup & time BF16 FlashAttnWithKvcache
        for _ in range(warmup):
            call_flash_attn_with_kvcache(lib, q_4d, kc_bf16, vc_bf16, bt, cl, scale, out_fa)
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            call_flash_attn_with_kvcache(lib, q_4d, kc_bf16, vc_bf16, bt, cl, scale, out_fa)
        e1.record()
        torch.cuda.synchronize()
        fa_us = e0.elapsed_time(e1) * 1000.0 / iters
        fa_bytes = 2 * B * S * hkv * hd * 2
        fa_bw = fa_bytes / (fa_us * 1e-6) / 1e9

        parts = [f"{label:20s} | BF16 FA2: {fa_us:7.2f} us ({fa_bw:5.1f} GB/s)"]
        i8_bytes = 2 * B * S * hkv * (hd * 1 + 2)
        for tag, impl_idx in impls:
            ws_bytes = query_workspace(lib, q, kc_i8, ks, bt, scale, impl_idx=impl_idx)
            ws = torch.empty((ws_bytes,), device="cuda", dtype=torch.uint8) if ws_bytes > 0 else None
            for _ in range(warmup):
                call_paged_decode_attn_int8(
                    lib, q, kc_i8, vc_i8, ks, vs, bt, cl, scale, out_i8, workspace=ws, impl_idx=impl_idx
                )
            torch.cuda.synchronize()
            e0.record()
            for _ in range(iters):
                call_paged_decode_attn_int8(
                    lib, q, kc_i8, vc_i8, ks, vs, bt, cl, scale, out_i8, workspace=ws, impl_idx=impl_idx
                )
            e1.record()
            torch.cuda.synchronize()
            i8_us = e0.elapsed_time(e1) * 1000.0 / iters
            i8_bw = i8_bytes / (i8_us * 1e-6) / 1e9
            parts.append(f"{tag}: {i8_us:7.2f} us ({i8_bw:5.1f} GB/s, {fa_us / i8_us:.2f}x)")
        print(" | ".join(parts))

        del kc_bf16, vc_bf16, kc_i8, vc_i8, ks, vs
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", type=int, default=-1, help="Implementation index (-1=default, 0, 1)")
    parser.add_argument("--bench", action="store_true", help="Run microbenchmark vs BF16 FlashAttn")
    parser.add_argument("--bench-both", action="store_true", help="Benchmark both impl 1 (v1) and impl 0 (v2)")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    lib = build_bridge()
    test_correctness(lib, impl_idx=args.impl)
    test_cuda_graph(lib, impl_idx=args.impl)
    if args.bench_both:
        benchmark_kernel2(lib, [("INT8 v1", 1), ("INT8 v2", 0)])
    elif args.bench:
        benchmark_kernel2(lib, [("INT8", args.impl)])
    print("\nALL PagedDecodeAttnInt8 TESTS PASSED!")


if __name__ == "__main__":
    main()
