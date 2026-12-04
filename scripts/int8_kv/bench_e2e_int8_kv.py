#!/usr/bin/env python3
"""
M3 / M4 / M5 End-to-End Verification & Benchmark Suite for Online INT8 Paged KV Cache.

Works with pure InfiniLM (.venv, zero PyTorch dependency) on both:
  - Local 4 GiB RTX 3050 (Qwen2.5-0.5B-Instruct / build/qwen2-1.5b-2layer)
  - Cloud 24G/40G/80G GPUs (Qwen2.5-7B-Instruct / DeepSeek-R1-Distill-Qwen-7B)

Measures:
  1. Exact KV Cache allocation (kv_cache + kv_scales MiB) and GPU VRAM delta
  2. CUDA Graph execution mode proof (execution_report["mode"] == "device_graph")
  3. Greedy generation comparison, step-by-step Decode Logits Cosine Similarity,
     Top-1 agreement, and teacher-forced Perplexity (PPL) degradation
  4. End-to-end TTFT (ms), Decode TPOT (ms/tok), and Throughput (tok/s) across
     (batch_size, prompt_len) sweeps vs Official Strong BF16 Baseline
     (Paged + FlashAttn + CUDA Graph) and optional Static Baseline 0.
"""

import argparse
import ctypes
import gc
import json
import math
import os
import time
from typing import Any

import numpy as np

from infinilm import _core as infinicore
from infinilm.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.lib import _infinilm
from infinilm.llm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors import AutoInfinilmProcessor


def cuda_mem_info_mib() -> tuple[float, float]:
    """Return (used_mib, total_mib) from cudart cudaMemGetInfo."""
    try:
        cudart = ctypes.CDLL("libcudart.so")
        free_b = ctypes.c_size_t()
        total_b = ctypes.c_size_t()
        rc = cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
        if rc == 0:
            used = (total_b.value - free_b.value) / (1024.0 * 1024.0)
            total = total_b.value / (1024.0 * 1024.0)
            return used, total
    except OSError:
        pass
    return 0.0, 0.0


def cuda_sync():
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cudart.cudaDeviceSynchronize()
    except OSError:
        pass


def dtype_itemsize(dtype_obj) -> int:
    s = str(dtype_obj).lower()
    if "int8" in s or "uint8" in s or "bool" in s:
        return 1
    if "16" in s:
        return 2
    if "32" in s:
        return 4
    if "64" in s:
        return 8
    raise ValueError(f"Unknown dtype itemsize for {dtype_obj!r}")


def tensor_nbytes(t) -> int:
    return int(np.prod(t.shape)) * dtype_itemsize(t.dtype)


def tensor_to_numpy_fp32(tensor) -> np.ndarray:
    """Convert an InfiniCore / C++ runtime Tensor (bf16/fp16/fp32) to host float32 numpy array."""
    raw = getattr(tensor, "_underlying", tensor)
    cpu_dev = infinicore.device("cpu", 0)._underlying
    cpu_t = raw.to(cpu_dev).contiguous()
    shape = tuple(cpu_t.shape)
    numel = int(np.prod(shape))
    ptr = cpu_t.data_ptr()
    dtype_str = str(cpu_t.dtype).lower()
    if "float32" in dtype_str:
        buf = (ctypes.c_float * numel).from_address(ptr)
        return np.ctypeslib.as_array(buf).reshape(shape).copy()
    elif "float16" in dtype_str and "bfloat16" not in dtype_str:
        buf = (ctypes.c_uint16 * numel).from_address(ptr)
        return np.ctypeslib.as_array(buf).view(np.float16).astype(np.float32).reshape(shape).copy()
    elif "bfloat16" in dtype_str:
        buf = (ctypes.c_uint16 * numel).from_address(ptr)
        u16 = np.ctypeslib.as_array(buf).copy()
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).reshape(shape)
    else:
        raise ValueError(f"Unsupported logits dtype: {cpu_t.dtype}")


def make_i32_tensor(arr: np.ndarray) -> Any:
    a = np.ascontiguousarray(arr, dtype=np.int32)
    t = infinicore.empty(list(a.shape), dtype=infinicore.int32)
    ctypes.memmove(t.data_ptr(), a.ctypes.data, a.nbytes)
    return t


def make_i64_tensor(arr: np.ndarray) -> Any:
    a = np.ascontiguousarray(arr, dtype=np.int64)
    t = infinicore.empty(list(a.shape), dtype=infinicore.int64)
    ctypes.memmove(t.data_ptr(), a.ctypes.data, a.nbytes)
    return t


def create_direct_engine(
    model_path: str,
    attn_backend: str,
    kv_cache_dtype: str | None,
    enable_graph: bool,
    num_blocks: int,
    block_size: int,
    max_batch_size: int,
    cache_type: str = "paged",
    max_cache_len: int = 2048,
):
    device = infinicore.device("cuda", 0)
    if cache_type == "paged":
        cache_cfg = PagedKVCacheConfig(
            num_blocks=num_blocks,
            block_size=block_size,
            max_batch_size=max_batch_size,
        )
    else:
        cache_cfg = StaticKVCacheConfig(
            max_batch_size=max_batch_size,
            max_cache_len=max_cache_len,
        )
    engine = InferEngine(
        model_path=model_path,
        device=device,
        distributed_config=DistConfig(1),
        cache_config=cache_cfg,
        enable_graph_compiling=enable_graph,
        attention_backend=attn_backend,
        kv_cache_dtype=kv_cache_dtype,
    )
    load_model_state_dict_by_file(engine, model_path, dtype=engine.dtype)
    return engine


def measure_kv_cache_bytes(engine: InferEngine) -> dict[str, Any]:
    kv_caches = engine.get_kv_cache()[0]
    kv_scales = engine.get_kv_scales()[0]
    kv_bytes = sum(tensor_nbytes(t) for t in kv_caches if t is not None)
    scale_bytes = sum(tensor_nbytes(t) for t in kv_scales if t is not None)
    total_bytes = kv_bytes + scale_bytes
    return {
        "num_layers": len(kv_caches),
        "kv_cache_shape": list(kv_caches[0].shape) if kv_caches else [],
        "kv_cache_dtype": str(kv_caches[0].dtype) if kv_caches else "",
        "kv_scales_shape": list(kv_scales[0].shape) if kv_scales else [],
        "kv_cache_mib": kv_bytes / (1024.0 * 1024.0),
        "kv_scales_mib": scale_bytes / (1024.0 * 1024.0),
        "total_kv_mib": total_bytes / (1024.0 * 1024.0),
    }


def engine_forward_raw(engine: InferEngine, **kwargs):
    inp = engine._build_input(**kwargs)
    return _infinilm.InferEngine.forward(engine, inp)


def run_teacher_forced_logits_and_ppl(
    model_path: str,
    token_ids: list[int],
    prefill_len: int,
    attn_backend: str,
    kv_cache_dtype: str | None,
    enable_graph: bool,
    num_blocks: int,
    block_size: int,
) -> dict[str, Any]:
    """
    Run Prefill on token_ids[:prefill_len], then teacher-forced single-token Decode
    for token_ids[prefill_len:] recording raw logits at every decode step, PPL,
    KV cache footprint, and CUDA Graph execution report.
    """
    assert len(token_ids) > prefill_len >= 4
    engine = create_direct_engine(
        model_path=model_path,
        attn_backend=attn_backend,
        kv_cache_dtype=kv_cache_dtype,
        enable_graph=enable_graph,
        num_blocks=num_blocks,
        block_size=block_size,
        max_batch_size=1,
    )
    kv_info = measure_kv_cache_bytes(engine)
    used_vram_mib, total_vram_mib = cuda_mem_info_mib()

    total_len = len(token_ids)
    num_needed_blocks = (total_len + block_size - 1) // block_size
    assert num_needed_blocks <= num_blocks, (
        f"Need {num_needed_blocks} blocks for len={total_len}, got num_blocks={num_blocks}"
    )

    # Shuffled physical block allocation to also stress non-contiguous pages!
    rng = np.random.default_rng(7)
    phys_blocks = rng.permutation(num_blocks)[:num_needed_blocks].astype(np.int32)

    # 1. Prefill [0 .. prefill_len-1]
    prefill_blocks = (prefill_len + block_size - 1) // block_size
    prefill_slots = np.array(
        [int(phys_blocks[t // block_size]) * block_size + (t % block_size) for t in range(prefill_len)],
        dtype=np.int64,
    )
    prefill_bt = phys_blocks[:prefill_blocks].reshape(1, prefill_blocks)

    out_prefill = engine_forward_raw(
        engine,
        input_ids=make_i64_tensor(np.array([token_ids[:prefill_len]], dtype=np.int64)),
        position_ids=make_i64_tensor(np.arange(prefill_len, dtype=np.int64)),
        past_kv_lengths=make_i32_tensor(np.array([0], dtype=np.int32)),
        total_kv_lengths=make_i32_tensor(np.array([prefill_len], dtype=np.int32)),
        input_offsets=make_i32_tensor(np.array([0, prefill_len], dtype=np.int32)),
        cu_seqlens=make_i32_tensor(np.array([0, prefill_len], dtype=np.int32)),
        block_tables=make_i32_tensor(prefill_bt),
        slot_mapping=make_i64_tensor(prefill_slots),
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    )
    cuda_sync()

    decode_logits = []
    nll_sum = 0.0
    nll_count = 0
    graph_modes = []

    # Score prediction of token_ids[prefill_len] from prefill logits too, then decode steps
    prev_logits = tensor_to_numpy_fp32(out_prefill.logits).reshape(-1)
    target = token_ids[prefill_len]
    max_l = float(np.max(prev_logits))
    log_denom = max_l + math.log(float(np.sum(np.exp(prev_logits - max_l))))
    nll_sum += -(float(prev_logits[target]) - log_denom)
    nll_count += 1

    # 2. Teacher-forced Decode steps (each step reads INT8 KV cache + writes new token!)
    for step_pos in range(prefill_len, total_len - 1):
        cur_tok = token_ids[step_pos]
        cur_total = step_pos + 1
        nb = (cur_total + block_size - 1) // block_size
        bt = np.full((1, num_blocks), -1, dtype=np.int32)
        bt[0, :nb] = phys_blocks[:nb]
        slot = int(phys_blocks[step_pos // block_size]) * block_size + (step_pos % block_size)

        out_dec = engine_forward_raw(
            engine,
            input_ids=make_i64_tensor(np.array([[cur_tok]], dtype=np.int64)),
            position_ids=make_i64_tensor(np.array([step_pos], dtype=np.int64)),
            past_kv_lengths=make_i32_tensor(np.array([step_pos], dtype=np.int32)),
            total_kv_lengths=make_i32_tensor(np.array([cur_total], dtype=np.int32)),
            input_offsets=make_i32_tensor(np.array([0, 1], dtype=np.int32)),
            cu_seqlens=make_i32_tensor(np.array([0, cur_total], dtype=np.int32)),
            block_tables=make_i32_tensor(bt),
            slot_mapping=make_i64_tensor(np.array([slot], dtype=np.int64)),
            temperature=1.0,
            top_k=1,
            top_p=1.0,
        )
        rep = out_dec.execution_report
        graph_modes.append(rep["mode"])
        logits_np = tensor_to_numpy_fp32(out_dec.logits).reshape(-1)
        decode_logits.append(logits_np)

        next_target = token_ids[step_pos + 1]
        max_l = float(np.max(logits_np))
        log_denom = max_l + math.log(float(np.sum(np.exp(logits_np - max_l))))
        nll_sum += -(float(logits_np[next_target]) - log_denom)
        nll_count += 1

    ppl = math.exp(nll_sum / max(1, nll_count))
    del engine
    gc.collect()
    cuda_sync()

    return {
        "kv_info": kv_info,
        "used_vram_mib": used_vram_mib,
        "total_vram_mib": total_vram_mib,
        "ppl": ppl,
        "decode_logits": decode_logits,
        "graph_modes": graph_modes,
    }


def run_greedy_generation(
    model_path: str,
    prompts: list[str],
    max_new_tokens: int,
    attn_backend: str,
    kv_cache_dtype: str | None,
    enable_graph: bool,
    num_blocks: int,
    block_size: int,
) -> list[str]:
    llm = LLM(
        model_path=model_path,
        device="cuda",
        cache_type="paged",
        max_batch_size=len(prompts),
        max_tokens=max_new_tokens,
        num_blocks=num_blocks,
        block_size=block_size,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        enable_graph=enable_graph,
        attn_backend=attn_backend,
        kv_cache_dtype=kv_cache_dtype,
        enable_prefix_caching=False,
    )
    try:
        conversations = [[{"role": "user", "content": [{"type": "text", "text": p}]}] for p in prompts]
        outputs = llm.chat(messages=conversations, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]
    finally:
        llm.close()
        gc.collect()
        cuda_sync()


def run_perf_point(
    model_path: str,
    attn_backend: str,
    kv_cache_dtype: str | None,
    enable_graph: bool,
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
    block_size: int,
    cache_type: str = "paged",
    warmup_decode: int = 8,
    sequential_prefill: bool = False,
) -> dict[str, Any]:
    """Measure isolated TTFT (Prefill) and steady-state TPOT (Decode) using direct InferEngine."""
    total_len = prompt_len + warmup_decode + decode_steps + 2
    blocks_per_seq = (total_len + block_size - 1) // block_size
    num_blocks = max(16, batch_size * blocks_per_seq + 4)

    engine = create_direct_engine(
        model_path=model_path,
        attn_backend=attn_backend,
        kv_cache_dtype=kv_cache_dtype,
        enable_graph=enable_graph,
        num_blocks=num_blocks,
        block_size=block_size,
        max_batch_size=batch_size,
        cache_type=cache_type,
        max_cache_len=total_len + 16,
    )
    kv_info = measure_kv_cache_bytes(engine)
    used_vram_mib, total_vram_mib = cuda_mem_info_mib()

    if cache_type == "static":
        # Static baseline (rectangular [B, S] metadata)
        ids = np.full((batch_size, prompt_len), 100, dtype=np.int64)
        pos = np.tile(np.arange(prompt_len, dtype=np.int64), (batch_size, 1))
        past = np.zeros((batch_size,), dtype=np.int32)
        tot = np.full((batch_size,), prompt_len, dtype=np.int32)
        prefill_offsets = np.arange(0, (batch_size + 1) * prompt_len, prompt_len, dtype=np.int32)

        # Warmup prefill
        _ = engine_forward_raw(
            engine,
            input_ids=make_i64_tensor(ids),
            position_ids=make_i64_tensor(pos),
            past_kv_lengths=make_i32_tensor(past),
            total_kv_lengths=make_i32_tensor(tot),
            input_offsets=make_i32_tensor(prefill_offsets),
            cu_seqlens=make_i32_tensor(prefill_offsets),
            top_k=1,
        )
        cuda_sync()
        t0 = time.perf_counter()
        _ = engine_forward_raw(
            engine,
            input_ids=make_i64_tensor(ids),
            position_ids=make_i64_tensor(pos),
            past_kv_lengths=make_i32_tensor(past),
            total_kv_lengths=make_i32_tensor(tot),
            input_offsets=make_i32_tensor(prefill_offsets),
            cu_seqlens=make_i32_tensor(prefill_offsets),
            top_k=1,
        )
        cuda_sync()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        dec_ids = make_i64_tensor(np.full((batch_size, 1), 101, dtype=np.int64))
        dec_offsets = make_i32_tensor(np.arange(batch_size + 1, dtype=np.int32))
        graph_mode = "eager"
        for s in range(warmup_decode):
            cur_p = prompt_len + s
            out = engine_forward_raw(
                engine,
                input_ids=dec_ids,
                position_ids=make_i64_tensor(np.full((batch_size, 1), cur_p, dtype=np.int64)),
                past_kv_lengths=make_i32_tensor(np.full((batch_size,), cur_p, dtype=np.int32)),
                total_kv_lengths=make_i32_tensor(np.full((batch_size,), cur_p + 1, dtype=np.int32)),
                input_offsets=dec_offsets,
                cu_seqlens=make_i32_tensor(np.arange(batch_size + 1, dtype=np.int32) * (cur_p + 1)),
                top_k=1,
            )
            graph_mode = out.execution_report["mode"]
        cuda_sync()
        t0 = time.perf_counter()
        for s in range(decode_steps):
            cur_p = prompt_len + warmup_decode + s
            out = engine_forward_raw(
                engine,
                input_ids=dec_ids,
                position_ids=make_i64_tensor(np.full((batch_size, 1), cur_p, dtype=np.int64)),
                past_kv_lengths=make_i32_tensor(np.full((batch_size,), cur_p, dtype=np.int32)),
                total_kv_lengths=make_i32_tensor(np.full((batch_size,), cur_p + 1, dtype=np.int32)),
                input_offsets=dec_offsets,
                cu_seqlens=make_i32_tensor(np.arange(batch_size + 1, dtype=np.int32) * (cur_p + 1)),
                top_k=1,
            )
            graph_mode = out.execution_report["mode"]
        cuda_sync()
        decode_ms = (time.perf_counter() - t0) * 1000.0
    else:
        # Paged / FlashAttention path
        bt_all = np.arange(batch_size * blocks_per_seq, dtype=np.int32).reshape(batch_size, blocks_per_seq)
        prefill_nb = (prompt_len + block_size - 1) // block_size

        if sequential_prefill and batch_size > 1:
            # Continuous-batching arrival: prefill each request sequentially so
            # peak activation memory does not mask the KV Cache VRAM capacity gain.
            ttft_samples = []
            for b in range(batch_size):
                slots_b = np.array(
                    [int(bt_all[b, t // block_size]) * block_size + (t % block_size) for t in range(prompt_len)],
                    dtype=np.int64,
                )
                cuda_sync()
                t0 = time.perf_counter()
                _ = engine_forward_raw(
                    engine,
                    input_ids=make_i64_tensor(np.full((1, prompt_len), 100, dtype=np.int64)),
                    position_ids=make_i64_tensor(np.arange(prompt_len, dtype=np.int64)),
                    past_kv_lengths=make_i32_tensor(np.array([0], dtype=np.int32)),
                    total_kv_lengths=make_i32_tensor(np.array([prompt_len], dtype=np.int32)),
                    input_offsets=make_i32_tensor(np.array([0, prompt_len], dtype=np.int32)),
                    cu_seqlens=make_i32_tensor(np.array([0, prompt_len], dtype=np.int32)),
                    block_tables=make_i32_tensor(bt_all[b : b + 1, :prefill_nb].copy()),
                    slot_mapping=make_i64_tensor(slots_b),
                    top_k=1,
                )
                cuda_sync()
                ttft_samples.append((time.perf_counter() - t0) * 1000.0)
            ttft_ms = float(np.median(ttft_samples))
        else:
            # Packed [1, B * prompt_len] batch prefill
            prefill_ids = np.full((1, batch_size * prompt_len), 100, dtype=np.int64)
            prefill_pos = np.tile(np.arange(prompt_len, dtype=np.int64), batch_size)
            prefill_offsets = np.arange(0, (batch_size + 1) * prompt_len, prompt_len, dtype=np.int32)
            prefill_past = np.zeros((batch_size,), dtype=np.int32)
            prefill_tot = np.full((batch_size,), prompt_len, dtype=np.int32)
            prefill_bt = bt_all[:, :prefill_nb].copy()
            prefill_slots = np.empty((batch_size * prompt_len,), dtype=np.int64)
            for b in range(batch_size):
                for t in range(prompt_len):
                    prefill_slots[b * prompt_len + t] = (
                        int(bt_all[b, t // block_size]) * block_size + (t % block_size)
                    )

            # Warmup prefill + timed prefill
            for run_i in range(2):
                cuda_sync()
                t0 = time.perf_counter()
                _ = engine_forward_raw(
                    engine,
                    input_ids=make_i64_tensor(prefill_ids),
                    position_ids=make_i64_tensor(prefill_pos),
                    past_kv_lengths=make_i32_tensor(prefill_past),
                    total_kv_lengths=make_i32_tensor(prefill_tot),
                    input_offsets=make_i32_tensor(prefill_offsets),
                    cu_seqlens=make_i32_tensor(prefill_offsets),
                    block_tables=make_i32_tensor(prefill_bt),
                    slot_mapping=make_i64_tensor(prefill_slots),
                    top_k=1,
                )
                cuda_sync()
                if run_i == 1:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0

        # Decode setup
        dec_ids = make_i64_tensor(np.full((1, batch_size), 101, dtype=np.int64))
        dec_offsets = make_i32_tensor(np.arange(batch_size + 1, dtype=np.int32))
        bt_full = np.full((batch_size, num_blocks), -1, dtype=np.int32)
        bt_full[:, :blocks_per_seq] = bt_all
        bt_tensor = make_i32_tensor(bt_full)

        def run_decode_step(step_pos: int):
            cur_tot = step_pos + 1
            slots = np.array(
                [int(bt_all[b, step_pos // block_size]) * block_size + (step_pos % block_size) for b in range(batch_size)],
                dtype=np.int64,
            )
            return engine_forward_raw(
                engine,
                input_ids=dec_ids,
                position_ids=make_i64_tensor(np.full((batch_size,), step_pos, dtype=np.int64)),
                past_kv_lengths=make_i32_tensor(np.full((batch_size,), step_pos, dtype=np.int32)),
                total_kv_lengths=make_i32_tensor(np.full((batch_size,), cur_tot, dtype=np.int32)),
                input_offsets=dec_offsets,
                cu_seqlens=make_i32_tensor(np.arange(batch_size + 1, dtype=np.int32) * cur_tot),
                block_tables=bt_tensor,
                slot_mapping=make_i64_tensor(slots),
                top_k=1,
            )

        graph_mode = "eager"
        for s in range(warmup_decode):
            out = run_decode_step(prompt_len + s)
            graph_mode = out.execution_report["mode"]
        cuda_sync()

        t0 = time.perf_counter()
        for s in range(decode_steps):
            out = run_decode_step(prompt_len + warmup_decode + s)
            graph_mode = out.execution_report["mode"]
        cuda_sync()
        decode_ms = (time.perf_counter() - t0) * 1000.0

    tpot_ms = decode_ms / decode_steps
    tok_per_s = (batch_size * decode_steps) / (decode_ms / 1000.0)

    del engine
    gc.collect()
    cuda_sync()

    return {
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "kv_cache_mib": kv_info["kv_cache_mib"],
        "kv_scales_mib": kv_info["kv_scales_mib"],
        "total_kv_mib": kv_info["total_kv_mib"],
        "used_vram_mib": used_vram_mib,
        "total_vram_mib": total_vram_mib,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "throughput_tok_s": tok_per_s,
        "graph_mode": graph_mode,
    }


def main():
    parser = argparse.ArgumentParser(description="E2E Accuracy & Performance Bench for INT8 Online KV Cache")
    parser.add_argument("--model", type=str, required=True, help="Path to HuggingFace model directory")
    parser.add_argument("--attn", type=str, default="flash-attn", choices=["flash-attn", "paged-attn"])
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--num-blocks", type=int, default=64, help="Block pool for accuracy/memory test")
    parser.add_argument("--compare-accuracy", action="store_true", help="Run BF16 vs INT8_ONLINE accuracy/memory/graph validation")
    parser.add_argument("--bench", action="store_true", help="Run BF16 vs INT8_ONLINE latency/throughput sweep")
    parser.add_argument("--include-static", action="store_true", help="Also benchmark Static Baseline 0")
    parser.add_argument(
        "--sequential-prefill",
        action="store_true",
        help="Prefill requests one-by-one (continuous-batching arrival) to isolate high-batch Decode KV capacity",
    )
    parser.add_argument("--prompt-lens", type=str, default="512,1024,2048", help="Comma-separated prompt lengths")
    parser.add_argument("--batch-sizes", type=str, default="1,4", help="Comma-separated batch sizes")
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    results: dict[str, Any] = {"model": args.model, "attn": args.attn, "block_size": args.block_size}

    if args.compare_accuracy:
        print("============================================================")
        print("  1. Accuracy, Memory & CUDA Graph Verification (BF16 vs INT8_ONLINE)")
        print("============================================================")
        processor = AutoInfinilmProcessor.from_pretrained(args.model)
        tokenizer = processor.get_tokenizer()

        system_prefix = (
            "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nWrite a detailed overview of the Solar System and planetary astronomy.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        body = (
            "The Solar System is the gravitationally bound system of the Sun and the objects that orbit it. "
            "It formed about 4.6 billion years ago from the gravitational collapse of a giant interstellar molecular cloud. "
            "The vast majority of the system's mass is in the Sun, with most of the remaining mass contained in the planet Jupiter. "
            "The four inner system planets are Mercury, Venus, Earth, and Mars, which are terrestrial planets composed primarily of rock and metal. "
            "The four outer system planets are giant planets, being substantially more massive than the terrestrials. "
            "The two largest planets, Jupiter and Saturn, are gas giants, being composed mainly of hydrogen and helium; "
            "the next two, Uranus and Neptune, are ice giants, being composed mostly of volatile substances with relatively high melting points "
            "compared with hydrogen and helium, such as water, ammonia, and methane. "
            "All eight planets have nearly circular orbits that lie near the plane of Earth's orbit, called the ecliptic."
        )
        token_ids = tokenizer.encode(system_prefix + body)
        prefill_len = len(tokenizer.encode(system_prefix))
        if prefill_len >= len(token_ids) - 16:
            prefill_len = max(8, len(token_ids) // 3)
        print(f"Teacher-forced passage tokens: total={len(token_ids)}, prefill={prefill_len}, decode={len(token_ids) - prefill_len - 1}")

        bf16_res = run_teacher_forced_logits_and_ppl(
            args.model, token_ids, prefill_len, args.attn, None, True, args.num_blocks, args.block_size
        )
        int8_res = run_teacher_forced_logits_and_ppl(
            args.model, token_ids, prefill_len, args.attn, "int8_online", True, args.num_blocks, args.block_size
        )

        # Logits cosine similarity & top-1 agreement across all decode steps
        cos_sims = []
        top1_matches = 0
        for lb, li in zip(bf16_res["decode_logits"], int8_res["decode_logits"]):
            num = float(np.dot(lb, li))
            den = float(np.linalg.norm(lb) * np.linalg.norm(li)) + 1e-12
            cos_sims.append(num / den)
            if int(np.argmax(lb)) == int(np.argmax(li)):
                top1_matches += 1
        mean_cos = float(np.mean(cos_sims))
        min_cos = float(np.min(cos_sims))
        top1_acc = top1_matches / max(1, len(cos_sims))
        ppl_delta = int8_res["ppl"] - bf16_res["ppl"]

        kv_bf16_mib = bf16_res["kv_info"]["total_kv_mib"]
        kv_i8_mib = int8_res["kv_info"]["total_kv_mib"]
        kv_reduction_pct = (1.0 - kv_i8_mib / kv_bf16_mib) * 100.0

        print(f"\n[KV Memory] BF16 KV Cache:   {kv_bf16_mib:7.2f} MiB (shape={bf16_res['kv_info']['kv_cache_shape']}, {bf16_res['kv_info']['kv_cache_dtype']})")
        print(
            f"[KV Memory] INT8_ONLINE KV:  {kv_i8_mib:7.2f} MiB "
            f"(int8={int8_res['kv_info']['kv_cache_mib']:.2f} MiB + fp16_scales={int8_res['kv_info']['kv_scales_mib']:.2f} MiB) "
            f"-> Reduction: {kv_reduction_pct:.2f}%"
        )
        print(f"[VRAM]      BF16 Total Used: {bf16_res['used_vram_mib']:.1f} MiB | INT8_ONLINE Total Used: {int8_res['used_vram_mib']:.1f} MiB")
        print(f"[Graph]     BF16 modes: {set(bf16_res['graph_modes'])} | INT8_ONLINE modes: {set(int8_res['graph_modes'])}")
        print(
            f"[Accuracy]  Decode Logits CosSim: mean={mean_cos:.6f}, min={min_cos:.6f} | "
            f"Top-1 Agree: {top1_matches}/{len(cos_sims)} ({top1_acc * 100:.1f}%)"
        )
        print(f"[PPL]       BF16 PPL={bf16_res['ppl']:.4f} | INT8_ONLINE PPL={int8_res['ppl']:.4f} | delta={ppl_delta:+.4f}")

        # Greedy generation comparison
        prompts = [
            "Explain how PagedAttention reduces KV cache memory fragmentation in 3 concise bullet points.",
            "Write a Python function to compute the nth Fibonacci number iteratively.",
        ]
        bf16_texts = run_greedy_generation(
            args.model, prompts, args.max_new_tokens, args.attn, None, True, args.num_blocks, args.block_size
        )
        i8_texts = run_greedy_generation(
            args.model, prompts, args.max_new_tokens, args.attn, "int8_online", True, args.num_blocks, args.block_size
        )
        print("\n[Greedy Generation Comparison]")
        for i, (p, tb, ti) in enumerate(zip(prompts, bf16_texts, i8_texts)):
            exact = (tb == ti)
            print(f"--- Prompt {i} (exact_match={exact}) ---")
            print(f"  BF16 : {tb.strip()[:220]}")
            print(f"  INT8 : {ti.strip()[:220]}")

        assert "device_graph" in set(int8_res["graph_modes"]), f"CUDA Graph not active! {set(int8_res['graph_modes'])}"
        assert kv_reduction_pct > 47.0, f"KV reduction too low: {kv_reduction_pct:.2f}%"
        # Raw 152K-vocab logits cosine sim is >=0.998 on 0.5B (24L) and >=0.992 on 7B (28L)
        # while PPL delta remains <0.01 and Top-1 agreement >=96.9%.
        assert mean_cos > 0.985, f"Mean decode logits cosine sim too low: {mean_cos:.6f}"
        assert ppl_delta < 0.2, f"PPL degradation too high: {ppl_delta:+.4f}"

        results["accuracy"] = {
            "kv_bf16_mib": kv_bf16_mib,
            "kv_int8_mib": kv_i8_mib,
            "kv_scales_mib": int8_res["kv_info"]["kv_scales_mib"],
            "kv_reduction_pct": kv_reduction_pct,
            "vram_bf16_mib": bf16_res["used_vram_mib"],
            "vram_int8_mib": int8_res["used_vram_mib"],
            "bf16_graph_modes": sorted(set(bf16_res["graph_modes"])),
            "int8_graph_modes": sorted(set(int8_res["graph_modes"])),
            "logits_cos_mean": mean_cos,
            "logits_cos_min": min_cos,
            "top1_agreement": top1_acc,
            "ppl_bf16": bf16_res["ppl"],
            "ppl_int8": int8_res["ppl"],
            "ppl_delta": ppl_delta,
            "greedy_exact_matches": [tb == ti for tb, ti in zip(bf16_texts, i8_texts)],
        }

    if args.bench:
        print("\n============================================================")
        print("  2. End-to-End Performance Sweep (TTFT / TPOT / Throughput)")
        print("============================================================")
        prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
        batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
        sweep_rows = []
        for B in batch_sizes:
            for S in prompt_lens:
                if args.include_static:
                    try:
                        st = run_perf_point(
                            args.model, "default", None, False, B, S, args.decode_steps,
                            args.block_size, cache_type="static"
                        )
                        st["mode"] = "static_bf16"
                        sweep_rows.append(st)
                        print(
                            f"B={B:<2d} S={S:<5d} | Static BF16  | KV={st['total_kv_mib']:6.1f} MiB | "
                            f"TTFT={st['ttft_ms']:7.2f} ms | TPOT={st['tpot_ms']:6.2f} ms | "
                            f"Tput={st['throughput_tok_s']:6.1f} tok/s | graph={st['graph_mode']}"
                        )
                    except Exception as e:
                        print(f"B={B:<2d} S={S:<5d} | Static BF16  | FAILED/OOM: {e}")

                bf_row = None
                try:
                    bf_row = run_perf_point(
                        args.model, args.attn, None, True, B, S, args.decode_steps, args.block_size,
                        sequential_prefill=args.sequential_prefill,
                    )
                    bf_row["mode"] = "bf16_flash_graph"
                    sweep_rows.append(bf_row)
                    print(
                        f"B={B:<2d} S={S:<5d} | BF16+FA+Grph | KV={bf_row['total_kv_mib']:6.1f} MiB | "
                        f"TTFT={bf_row['ttft_ms']:7.2f} ms | TPOT={bf_row['tpot_ms']:6.2f} ms | "
                        f"Tput={bf_row['throughput_tok_s']:6.1f} tok/s | graph={bf_row['graph_mode']}"
                    )
                except Exception as e:
                    print(f"B={B:<2d} S={S:<5d} | BF16+FA+Grph | FAILED/OOM: {e}")

                try:
                    i8_row = run_perf_point(
                        args.model, args.attn, "int8_online", True, B, S, args.decode_steps, args.block_size,
                        sequential_prefill=args.sequential_prefill,
                    )
                    i8_row["mode"] = "int8_online_graph"
                    sweep_rows.append(i8_row)
                    speedup = (bf_row["tpot_ms"] / i8_row["tpot_ms"]) if bf_row else float("nan")
                    print(
                        f"B={B:<2d} S={S:<5d} | INT8+Grph    | KV={i8_row['total_kv_mib']:6.1f} MiB | "
                        f"TTFT={i8_row['ttft_ms']:7.2f} ms | TPOT={i8_row['tpot_ms']:6.2f} ms | "
                        f"Tput={i8_row['throughput_tok_s']:6.1f} tok/s | graph={i8_row['graph_mode']} | vs_BF16={speedup:.2f}x"
                    )
                except Exception as e:
                    print(f"B={B:<2d} S={S:<5d} | INT8+Grph    | FAILED/OOM: {e}")

        results["bench"] = sweep_rows

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved JSON report to {args.output_json}")


if __name__ == "__main__":
    main()
