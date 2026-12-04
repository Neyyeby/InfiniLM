#!/usr/bin/env python3
"""
M1 Golden Reference Unit Tests & Microbenchmark for ReshapeAndCacheInt8.

Validates:
- dtypes: bfloat16, float16
- head_dims: 64, 128 (and generic fallback 96)
- Decode (S=1), Prefill (S=128), non-contiguous packed-QKV slices
- CUDA Graph padding slots (slot == -1) leave cache & scales untouched
- All-zero vectors produce scale == fp16(1e-6) and q == 0 without NaN/Inf
- Outlier / dynamic range quantization accuracy: max_abs_diff <= 1 LSB vs PyTorch
- Native CUDA Graph capture & replay compatibility
"""

import ctypes
import os
import pathlib
import subprocess
import sys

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
    lib.run_reshape_and_cache_flash.argtypes = [
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_void_p, c_i64_p, c_i64_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.run_reshape_and_cache_flash.restype = ctypes.c_int
    return lib


def _i64_arr(vals):
    arr = (ctypes.c_int64 * len(vals))(*vals)
    return arr


def call_reshape_and_cache_int8(
    lib: ctypes.CDLL,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
    stream: torch.cuda.Stream | None = None,
):
    stream_ptr = (
        ctypes.c_void_p(stream.cuda_stream)
        if stream is not None
        else ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    )
    rc = lib.run_reshape_and_cache_int8(
        ctypes.c_void_p(key.data_ptr()),
        _i64_arr(key.shape),
        _i64_arr(key.stride()),
        ctypes.c_void_p(value.data_ptr()),
        _i64_arr(value.shape),
        _i64_arr(value.stride()),
        ctypes.c_void_p(slot_mapping.data_ptr()),
        ctypes.c_int64(slot_mapping.shape[0]),
        ctypes.c_void_p(key_cache.data_ptr()),
        _i64_arr(key_cache.shape),
        _i64_arr(key_cache.stride()),
        ctypes.c_void_p(value_cache.data_ptr()),
        _i64_arr(value_cache.shape),
        _i64_arr(value_cache.stride()),
        ctypes.c_void_p(key_scales.data_ptr()),
        _i64_arr(key_scales.shape),
        _i64_arr(key_scales.stride()),
        ctypes.c_void_p(value_scales.data_ptr()),
        _i64_arr(value_scales.shape),
        _i64_arr(value_scales.stride()),
        DTYPE_CODE[key.dtype],
        key.device.index or 0,
        stream_ptr,
    )
    assert rc == 0, f"ReshapeAndCacheInt8 failed with rc={rc}"


def call_reshape_and_cache_flash(
    lib: ctypes.CDLL,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
):
    stream_ptr = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = lib.run_reshape_and_cache_flash(
        ctypes.c_void_p(key.data_ptr()),
        _i64_arr(key.shape),
        _i64_arr(key.stride()),
        ctypes.c_void_p(value.data_ptr()),
        _i64_arr(value.shape),
        _i64_arr(value.stride()),
        ctypes.c_void_p(slot_mapping.data_ptr()),
        ctypes.c_int64(slot_mapping.shape[0]),
        ctypes.c_void_p(key_cache.data_ptr()),
        _i64_arr(key_cache.shape),
        _i64_arr(key_cache.stride()),
        ctypes.c_void_p(value_cache.data_ptr()),
        _i64_arr(value_cache.shape),
        _i64_arr(value_cache.stride()),
        DTYPE_CODE[key.dtype],
        key.device.index or 0,
        stream_ptr,
    )
    assert rc == 0, f"ReshapeAndCacheFlash failed with rc={rc}"


def ref_quantize_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    value_scales: torch.Tensor,
):
    block_size = key_cache.shape[1]
    kf = key.float()
    vf = value.float()
    for t in range(slot_mapping.shape[0]):
        slot = int(slot_mapping[t].item())
        if slot < 0:
            continue
        blk = slot // block_size
        off = slot % block_size

        k_absmax = kf[t].abs().amax(dim=-1)
        k_scale = torch.clamp(k_absmax / 127.0, min=1e-6)
        k_q = torch.clamp(torch.round(kf[t] / k_scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        key_cache[blk, off] = k_q
        key_scales[blk, off] = k_scale.to(torch.float16)

        v_absmax = vf[t].abs().amax(dim=-1)
        v_scale = torch.clamp(v_absmax / 127.0, min=1e-6)
        v_q = torch.clamp(torch.round(vf[t] / v_scale.unsqueeze(-1)), -127.0, 127.0).to(torch.int8)
        value_cache[blk, off] = v_q
        value_scales[blk, off] = v_scale.to(torch.float16)


def test_correctness(lib: ctypes.CDLL):
    torch.manual_seed(42)
    configs = [
        # (name, num_tokens, num_kv_heads, head_dim, num_blocks, block_size, dtype, non_contig)
        ("decode_hd64_bf16", 1, 2, 64, 8, 16, torch.bfloat16, False),
        ("decode_hd64_fp16", 1, 2, 64, 8, 16, torch.float16, False),
        ("decode_hd128_bf16", 1, 4, 128, 8, 256, torch.bfloat16, False),
        ("decode_hd128_fp16", 1, 4, 128, 8, 256, torch.float16, False),
        ("prefill_hd64_bf16", 128, 2, 64, 16, 16, torch.bfloat16, False),
        ("prefill_hd128_bf16", 128, 4, 128, 16, 64, torch.bfloat16, False),
        ("prefill_hd128_fp16", 128, 8, 128, 16, 256, torch.float16, False),
        ("packed_qkv_strided_hd64_bf16", 64, 2, 64, 8, 32, torch.bfloat16, True),
        ("packed_qkv_strided_hd128_fp16", 64, 4, 128, 8, 64, torch.float16, True),
        ("generic_fallback_hd96_bf16", 17, 2, 96, 8, 16, torch.bfloat16, False),
    ]

    for name, num_tokens, num_kv_heads, head_dim, num_blocks, block_size, dtype, non_contig in configs:
        if non_contig:
            # Simulate [num_tokens, (n_q + 2*n_kv), head_dim] packed QKV output slices
            n_q = num_kv_heads * 4
            qkv = torch.randn(num_tokens, n_q + 2 * num_kv_heads, head_dim, device="cuda", dtype=dtype) * 3.5
            key = qkv[:, n_q : n_q + num_kv_heads, :]
            value = qkv[:, n_q + num_kv_heads :, :]
        else:
            key = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=dtype) * 3.5
            value = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=dtype) * 3.5

        # Inject edge cases: all-zero head, huge outlier head, tiny sub-1e-6 values
        key[0, 0].zero_()
        value[0, 0].zero_()
        if num_tokens > 1:
            key[1, 0, 7] = 50.0
            value[1, 0, 13] = -42.5
        if num_tokens > 2:
            key[2, 0].fill_(1e-7)
            value[2, 0].fill_(-1e-7)

        # Random non-contiguous unique slots + negative padding slots (-1)
        total_slots = num_blocks * block_size
        perm = torch.randperm(total_slots, device="cuda", dtype=torch.int64)[:num_tokens]
        if num_tokens >= 4:
            perm[3] = -1
            perm[-1] = -1

        # Initialize caches with sentinel canary values so untouched slots (and slot==-1) are checked!
        k_cache = torch.full((num_blocks, block_size, num_kv_heads, head_dim), 77, device="cuda", dtype=torch.int8)
        v_cache = torch.full((num_blocks, block_size, num_kv_heads, head_dim), -66, device="cuda", dtype=torch.int8)
        k_scales = torch.full((num_blocks, block_size, num_kv_heads), 1.25, device="cuda", dtype=torch.float16)
        v_scales = torch.full((num_blocks, block_size, num_kv_heads), 2.5, device="cuda", dtype=torch.float16)

        ref_k_cache = k_cache.clone()
        ref_v_cache = v_cache.clone()
        ref_k_scales = k_scales.clone()
        ref_v_scales = v_scales.clone()

        call_reshape_and_cache_int8(lib, key, value, perm, k_cache, v_cache, k_scales, v_scales)
        torch.cuda.synchronize()
        ref_quantize_and_cache(key, value, perm, ref_k_cache, ref_v_cache, ref_k_scales, ref_v_scales)

        k_diff = (k_cache.to(torch.int32) - ref_k_cache.to(torch.int32)).abs().max().item()
        v_diff = (v_cache.to(torch.int32) - ref_v_cache.to(torch.int32)).abs().max().item()
        ks_diff = (k_scales.float() - ref_k_scales.float()).abs().max().item()
        vs_diff = (v_scales.float() - ref_v_scales.float()).abs().max().item()

        assert not torch.isnan(k_scales).any() and not torch.isinf(k_scales).any()
        assert not torch.isnan(v_scales).any() and not torch.isinf(v_scales).any()
        assert k_diff <= 1, f"{name}: k_cache max_abs_diff={k_diff} > 1 LSB"
        assert v_diff <= 1, f"{name}: v_cache max_abs_diff={v_diff} > 1 LSB"
        assert ks_diff <= 1e-4, f"{name}: k_scales max_abs_diff={ks_diff}"
        assert vs_diff <= 1e-4, f"{name}: v_scales max_abs_diff={vs_diff}"

        # Verify dequantization reconstruction quality on valid tokens
        valid_mask = perm >= 0
        valid_slots = perm[valid_mask]
        blks = valid_slots // block_size
        offs = valid_slots % block_size
        k_deq = k_cache[blks, offs].float() * k_scales[blks, offs].float().unsqueeze(-1)
        v_deq = v_cache[blks, offs].float() * v_scales[blks, offs].float().unsqueeze(-1)
        k_cos = torch.nn.functional.cosine_similarity(
            k_deq.flatten(), key[valid_mask].float().flatten(), dim=0
        ).item()
        v_cos = torch.nn.functional.cosine_similarity(
            v_deq.flatten(), value[valid_mask].float().flatten(), dim=0
        ).item()
        assert k_cos > 0.9999 and v_cos > 0.9999, f"{name}: low dequant cos sim {k_cos}, {v_cos}"
        print(
            f"[PASS] {name:30s} | int8 max_diff=(K:{k_diff}, V:{v_diff}) LSB | "
            f"scale_diff=(K:{ks_diff:.2e}, V:{vs_diff:.2e}) | dequant_cos=(K:{k_cos:.6f}, V:{v_cos:.6f})"
        )


def test_all_padding_and_cuda_graph(lib: ctypes.CDLL):
    # Test all slot==-1 + CUDA Graph capture & replay
    num_tokens, num_kv_heads, head_dim = 8, 2, 128
    num_blocks, block_size = 4, 16
    key = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    val = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
    slots = torch.full((num_tokens,), -1, device="cuda", dtype=torch.int64)
    k_cache = torch.full((num_blocks, block_size, num_kv_heads, head_dim), 42, device="cuda", dtype=torch.int8)
    v_cache = torch.full((num_blocks, block_size, num_kv_heads, head_dim), -42, device="cuda", dtype=torch.int8)
    k_scales = torch.full((num_blocks, block_size, num_kv_heads), 3.0, device="cuda", dtype=torch.float16)
    v_scales = torch.full((num_blocks, block_size, num_kv_heads), 4.0, device="cuda", dtype=torch.float16)

    # Warmup on side stream before CUDA graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        call_reshape_and_cache_int8(lib, key, val, slots, k_cache, v_cache, k_scales, v_scales, stream=s)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    assert (k_cache == 42).all() and (v_cache == -42).all()
    assert (k_scales == 3.0).all() and (v_scales == 4.0).all()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        call_reshape_and_cache_int8(lib, key, val, slots, k_cache, v_cache, k_scales, v_scales, stream=s)

    # Now mutate slots in-place and replay graph!
    new_slots = torch.tensor([0, 1, -1, 17, 33, -1, 63, 12], device="cuda", dtype=torch.int64)
    slots.copy_(new_slots)
    g.replay()
    torch.cuda.synchronize()

    ref_kc = torch.full_like(k_cache, 42)
    ref_vc = torch.full_like(v_cache, -42)
    ref_ks = torch.full_like(k_scales, 3.0)
    ref_vs = torch.full_like(v_scales, 4.0)
    ref_quantize_and_cache(key, val, new_slots, ref_kc, ref_vc, ref_ks, ref_vs)
    assert (k_cache.to(torch.int32) - ref_kc.to(torch.int32)).abs().max().item() <= 1
    assert (v_cache.to(torch.int32) - ref_vc.to(torch.int32)).abs().max().item() <= 1
    assert (k_scales.float() - ref_ks.float()).abs().max().item() <= 1e-4
    print("[PASS] all_padding_and_cuda_graph     | CUDA Graph capture + mutated replay verified")


def benchmark_kernel1(lib: ctypes.CDLL):
    print("\n--- Kernel #1 Microbenchmark: ReshapeAndCacheInt8 vs ReshapeAndCacheFlash (BF16) ---")
    cases = [
        ("Decode B=1  hd=64  n_kv=2", 1, 2, 64),
        ("Decode B=16 hd=128 n_kv=4", 16, 4, 128),
        ("Prefill S=512 hd=64 n_kv=2", 512, 2, 64),
        ("Prefill S=512 hd=128 n_kv=4", 512, 4, 128),
        ("Prefill S=2048 hd=128 n_kv=4", 2048, 4, 128),
    ]
    iters = 100
    warmup = 20
    for label, num_tokens, num_kv_heads, head_dim in cases:
        block_size = 256
        num_blocks = max(16, (num_tokens + block_size - 1) // block_size + 2)
        key = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        val = torch.randn(num_tokens, num_kv_heads, head_dim, device="cuda", dtype=torch.bfloat16)
        slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

        kc_bf16 = torch.empty((num_blocks, block_size, num_kv_heads, head_dim), device="cuda", dtype=torch.bfloat16)
        vc_bf16 = torch.empty_like(kc_bf16)
        kc_i8 = torch.empty((num_blocks, block_size, num_kv_heads, head_dim), device="cuda", dtype=torch.int8)
        vc_i8 = torch.empty_like(kc_i8)
        ks = torch.empty((num_blocks, block_size, num_kv_heads), device="cuda", dtype=torch.float16)
        vs = torch.empty_like(ks)

        for _ in range(warmup):
            call_reshape_and_cache_flash(lib, key, val, slots, kc_bf16, vc_bf16)
            call_reshape_and_cache_int8(lib, key, val, slots, kc_i8, vc_i8, ks, vs)
        torch.cuda.synchronize()

        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            call_reshape_and_cache_flash(lib, key, val, slots, kc_bf16, vc_bf16)
        e1.record()
        torch.cuda.synchronize()
        bf16_us = e0.elapsed_time(e1) * 1000.0 / iters

        e0.record()
        for _ in range(iters):
            call_reshape_and_cache_int8(lib, key, val, slots, kc_i8, vc_i8, ks, vs)
        e1.record()
        torch.cuda.synchronize()
        int8_us = e0.elapsed_time(e1) * 1000.0 / iters

        bytes_bf16 = 2 * 2 * num_tokens * num_kv_heads * head_dim * 2
        bytes_int8 = 2 * num_tokens * num_kv_heads * (head_dim * 2 + head_dim * 1 + 2)
        bw_bf16 = bytes_bf16 / (bf16_us * 1e-6) / 1e9
        bw_int8 = bytes_int8 / (int8_us * 1e-6) / 1e9
        print(
            f"{label:30s} | BF16: {bf16_us:6.2f} us ({bw_bf16:5.1f} GB/s) | "
            f"INT8: {int8_us:6.2f} us ({bw_int8:5.1f} GB/s) | ratio={bf16_us / int8_us:.2f}x"
        )


def main():
    assert torch.cuda.is_available(), "CUDA required"
    lib = build_bridge()
    test_correctness(lib)
    test_all_padding_and_cuda_graph(lib)
    if "--bench" in sys.argv:
        benchmark_kernel1(lib)
    print("\nALL M1 ReshapeAndCacheInt8 TESTS PASSED!")


if __name__ == "__main__":
    main()
