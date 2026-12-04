#!/usr/bin/env bash
# ==============================================================================
# M5 Cloud One-Click Reproduction & Benchmark Script
# Online Dynamic INT8 Paged KV Cache vs BF16 Strong Baseline vs vLLM
#
# Recommended Hardware:
#   - NVIDIA A100 40G/80G (GPU_ARCH=80)
#   - NVIDIA RTX 4090 24G (GPU_ARCH=89)
#   - NVIDIA H100 80G     (GPU_ARCH=90)
#
# Usage:
#   MODEL_PATH=/path/to/Qwen2.5-7B-Instruct GPU_ARCH=80 bash scripts/int8_kv/run_cloud_7b_bench.sh
#   # Optional overrides:
#   #   SKIP_BUILD=1                (skip CMake / xmake rebuild)
#   #   TORCH_PYTHON=python3        (Python env with PyTorch CUDA for Kernel #1/#2 microbench)
#   #   INFINILM_PYTHON=.venv/bin/python
#   #   VLLM_PYTHON=python3         (Python env with vllm installed; skipped if unavailable)
#   #   PROMPT_LENS="1024,4096,8192,16384"
#   #   BATCH_SIZES="1,4,8,16,32,64"
#   #   BUILD_JOBS=4                (increase to 8 on >=32GB RAM cloud hosts)
#   #   RUN_PROFILE=1               (capture nsys + ncu reports if admin counters enabled)
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export INFINI_ROOT="${INFINI_ROOT:-${HOME}/.infini}"
export INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}"

MODEL_PATH="${MODEL_PATH:-}"
GPU_ARCH="${GPU_ARCH:-80}"
BUILD_JOBS="${BUILD_JOBS:-4}"
SKIP_BUILD="${SKIP_BUILD:-0}"
RUN_PROFILE="${RUN_PROFILE:-1}"
INFINILM_PYTHON="${INFINILM_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
TORCH_PYTHON="${TORCH_PYTHON:-${INFINILM_PYTHON}}"
VLLM_PYTHON="${VLLM_PYTHON:-${TORCH_PYTHON}}"
PROMPT_LENS="${PROMPT_LENS:-1024,4096,8192,16384}"
BATCH_SIZES="${BATCH_SIZES:-1,4,8,16,32,64}"
DECODE_STEPS="${DECODE_STEPS:-64}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/cloud_7b_results}"

mkdir -p "${OUT_DIR}"

echo "=================================================================="
echo "  M5 Cloud Benchmark Suite — Online INT8 Paged KV Cache"
echo "  Repo:       ${REPO_ROOT}"
echo "  GPU Arch:   sm_${GPU_ARCH}"
echo "  Model:      ${MODEL_PATH:-<not set: microbench only>}"
echo "  Out Dir:    ${OUT_DIR}"
echo "=================================================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee "${OUT_DIR}/gpu_info.txt"

# ------------------------------------------------------------------------------
# Step 1: Rebuild InfiniOps (FlashAttn + INT8 KV Kernels) & InfiniLM
# ------------------------------------------------------------------------------
if [[ "${SKIP_BUILD}" != "1" ]]; then
  echo ""
  echo "[Step 1/5] Building InfiniOps (sm_${GPU_ARCH}, FlashInference=ON, -j ${BUILD_JOBS})..."
  OPS_JSON="${OPS_JSON:-${REPO_ROOT}/build/ops_nvidia_local.json}"
  if [[ ! -f "${OPS_JSON}" && -f "${REPO_ROOT}/scripts/int8_kv/ops_nvidia_cloud.json" ]]; then
    OPS_JSON="${REPO_ROOT}/scripts/int8_kv/ops_nvidia_cloud.json"
  fi
  if [[ ! -f "${OPS_JSON}" ]]; then
    echo "ERROR: ${OPS_JSON} not found. Generate it from InfiniOps nvidia ops.json with flash_attn_*=[0] and reshape_and_cache_int8/paged_decode_attn_int8=all."
    exit 1
  fi

  cmake -S third_party/InfiniCore/submodules/InfiniOps \
        -B build/infiniops \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${INFINI_ROOT}" \
        -DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH}" \
        -DBUILD_NVIDIA_FLASH_INFERENCE=ON \
        -DBUILD_NVIDIA_W4_MARLIN=OFF \
        -DINFINI_OPS_OPS="${OPS_JSON}"
  cmake --build build/infiniops -j "${BUILD_JOBS}"
  cmake --install build/infiniops

  echo "[Step 1/5] Building InfiniLM C++ runtime & pybind extension (-j ${BUILD_JOBS})..."
  xmake build -j "${BUILD_JOBS}" infinilm_runtime
  xmake build -j "${BUILD_JOBS}" _infinilm
  uv pip install --python "${INFINILM_PYTHON}" -e . --no-build-isolation
fi

# ------------------------------------------------------------------------------
# Step 2: Standalone CUDA Kernel Unit Tests & Microbenchmarks (BF16 FA2 vs v1 vs v2)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2/5] Running Kernel #1 & Kernel #2 Golden Tests + Microbenchmarks..."
if "${TORCH_PYTHON}" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  "${TORCH_PYTHON}" scripts/int8_kv/test_reshape_and_cache_int8.py --bench \
    | tee "${OUT_DIR}/kernel1_microbench.log"
  "${TORCH_PYTHON}" scripts/int8_kv/test_paged_decode_attn_int8.py --impl 0 --bench-both \
    | tee "${OUT_DIR}/kernel2_microbench.log"
else
  echo "WARN: PyTorch CUDA not found in ${TORCH_PYTHON}; skipping standalone PyTorch kernel tests."
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo ""
  echo "MODEL_PATH is empty; stopping after kernel microbenchmarks."
  echo "Re-run with MODEL_PATH=/path/to/Qwen2.5-7B-Instruct to run E2E 7B + vLLM sweeps."
  exit 0
fi

# ------------------------------------------------------------------------------
# Step 3: InfiniLM E2E Accuracy, Memory, CUDA Graph & (B, S) Sweep (BF16 vs INT8 v2)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 3/5] Running InfiniLM E2E 7B Accuracy + Memory + (B, S) Sweep..."
"${INFINILM_PYTHON}" scripts/int8_kv/bench_e2e_int8_kv.py \
  --model "${MODEL_PATH}" \
  --attn flash-attn \
  --block-size 256 \
  --num-blocks 128 \
  --compare-accuracy \
  --bench \
  --sequential-prefill \
  --prompt-lens "${PROMPT_LENS}" \
  --batch-sizes "${BATCH_SIZES}" \
  --decode-steps "${DECODE_STEPS}" \
  --output-json "${OUT_DIR}/infinilm_7b_e2e.json" \
  | tee "${OUT_DIR}/infinilm_7b_e2e.log"

# ------------------------------------------------------------------------------
# Step 4: Optional vLLM Same-GPU Comparison
# ------------------------------------------------------------------------------
echo ""
echo "[Step 4/5] Checking for vLLM..."
if "${VLLM_PYTHON}" -c "import vllm" 2>/dev/null; then
  "${VLLM_PYTHON}" scripts/int8_kv/bench_vllm_compare.py \
    --model "${MODEL_PATH}" \
    --kv-cache-dtype auto \
    --prompt-lens "${PROMPT_LENS}" \
    --batch-sizes "${BATCH_SIZES}" \
    --decode-steps "${DECODE_STEPS}" \
    --output-json "${OUT_DIR}/vllm_7b_bf16.json" \
    | tee "${OUT_DIR}/vllm_7b_bf16.log"
else
  echo "INFO: vLLM not installed in ${VLLM_PYTHON}; skipping vLLM comparison."
fi

# ------------------------------------------------------------------------------
# Step 5: Optional nsys & ncu Hardware Roofline Profiling (Cloud Root/Admin)
# ------------------------------------------------------------------------------
if [[ "${RUN_PROFILE}" == "1" ]]; then
  echo ""
  echo "[Step 5/5] Capturing nsys node-level CUDA Graph profile (B=8, S=4096)..."
  if command -v nsys >/dev/null 2>&1; then
    nsys profile --force-overwrite=true --cuda-graph-trace=node \
      -o "${OUT_DIR}/cloud_7b_e2e_b8_s4096" \
      "${INFINILM_PYTHON}" scripts/int8_kv/bench_e2e_int8_kv.py \
        --model "${MODEL_PATH}" --attn flash-attn --bench \
        --prompt-lens 4096 --batch-sizes 8 --decode-steps 32
    nsys stats --report cuda_gpu_kern_sum "${OUT_DIR}/cloud_7b_e2e_b8_s4096.nsys-rep" \
      | tee "${OUT_DIR}/nsys_kern_sum.txt"
  fi

  if command -v ncu >/dev/null 2>&1 && "${TORCH_PYTHON}" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "[Step 5/5] Running ncu Roofline & Memory Bandwidth Audit on Kernel #2..."
    ncu --set full --kernel-name-base demangled \
      --kernel-name regex:"PagedDecodeAttnInt8|flash_fwd_splitkv|ReshapeAndCacheInt8" \
      --launch-skip 10 --launch-count 6 \
      -o "${OUT_DIR}/cloud_kernel2_ncu" \
      "${TORCH_PYTHON}" scripts/int8_kv/test_paged_decode_attn_int8.py --impl 0 --bench \
      || echo "WARN: ncu failed (likely requires CAP_SYS_ADMIN / RmProfilingAdminOnly=0)."
  fi
fi

echo ""
echo "=================================================================="
echo "  M5 Cloud Benchmark Complete! Artifacts saved under: ${OUT_DIR}"
echo "=================================================================="
