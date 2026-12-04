#!/usr/bin/env python3
"""
M5 Cloud Comparison Script: vLLM FP16/BF16 (and optional FP8) vs InfiniLM.

Runs identical (batch_size, prompt_len, decode_steps) sweeps using vLLM's offline
LLM engine so cloud benchmark numbers can be compared apples-to-apples against
`scripts/int8_kv/bench_e2e_int8_kv.py`.
"""

import argparse
import gc
import json
import os
import time
from typing import Any


def main():
    parser = argparse.ArgumentParser(description="vLLM benchmark comparison for M5 cloud sweep")
    parser.add_argument("--model", type=str, required=True, help="Path or HF ID of model (e.g., Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--kv-cache-dtype", type=str, default="auto", choices=["auto", "fp8", "fp8_e4m3", "fp8_e5m2"])
    parser.add_argument("--prompt-lens", type=str, default="1024,4096,8192,16384")
    parser.add_argument("--batch-sizes", type=str, default="1,4,8,16,32")
    parser.add_argument("--decode-steps", type=int, default=64)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=17000)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    try:
        import torch
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise SystemExit(
            f"vLLM or PyTorch is not installed in this Python environment: {exc}\n"
            "Install vLLM on your cloud GPU machine (e.g. `uv pip install vllm`) and re-run."
        )

    prompt_lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]

    print(f"Loading vLLM model={args.model} kv_cache_dtype={args.kv_cache_dtype} max_model_len={args.max_model_len}")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        kv_cache_dtype=args.kv_cache_dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enforce_eager=False,  # Enable CUDA Graph for fair strong-baseline comparison
        enable_prefix_caching=False,
    )

    rows: list[dict[str, Any]] = []
    for B in batch_sizes:
        for S in prompt_lens:
            if S + args.decode_steps + 16 > args.max_model_len:
                continue
            prompt_token_ids = [[100] * S for _ in range(B)]
            # 1) TTFT probe (max_tokens=1)
            sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
            # 2) Full generation probe (max_tokens=decode_steps)
            sp_gen = SamplingParams(temperature=0.0, max_tokens=args.decode_steps, ignore_eos=True)

            try:
                # Warmup
                _ = llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=sp_ttft, use_tqdm=False)
                torch.cuda.synchronize()

                t0 = time.perf_counter()
                _ = llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=sp_ttft, use_tqdm=False)
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                _ = llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=sp_gen, use_tqdm=False)
                torch.cuda.synchronize()
                total_ms = (time.perf_counter() - t0) * 1000.0

                decode_ms = max(1e-3, total_ms - ttft_ms)
                tpot_ms = decode_ms / max(1, args.decode_steps - 1)
                throughput_tok_s = (B * max(1, args.decode_steps - 1)) / (decode_ms / 1000.0)
                used_mib = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

                row = {
                    "engine": f"vllm_{args.kv_cache_dtype}",
                    "batch_size": B,
                    "prompt_len": S,
                    "decode_steps": args.decode_steps,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "throughput_tok_s": throughput_tok_s,
                    "used_vram_mib": used_mib,
                }
                rows.append(row)
                print(
                    f"B={B:<2d} S={S:<5d} | vLLM({args.kv_cache_dtype:4s}) | "
                    f"TTFT={ttft_ms:7.2f} ms | TPOT={tpot_ms:6.2f} ms | "
                    f"Tput={throughput_tok_s:7.1f} tok/s"
                )
            except Exception as e:
                print(f"B={B:<2d} S={S:<5d} | vLLM({args.kv_cache_dtype:4s}) | FAILED/OOM: {e}")
                rows.append({"engine": f"vllm_{args.kv_cache_dtype}", "batch_size": B, "prompt_len": S, "error": str(e)})
                torch.cuda.empty_cache()

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w") as f:
            json.dump({"model": args.model, "kv_cache_dtype": args.kv_cache_dtype, "bench": rows}, f, indent=2)
        print(f"Saved vLLM comparison JSON to {args.output_json}")

    del llm
    gc.collect()


if __name__ == "__main__":
    main()
