#!/usr/bin/env bash
# ==============================================================================
# Zero-to-End Cloud GPU Bootstrap & M5 Benchmark Script
#
# Runs EVERYTHING from a freshly cloned InfiniLM repo on a brand-new cloud GPU:
#   1. Ensures build tools (cmake, ninja, xmake, patch, pybind11)
#   2. Auto-detects GPU compute capability (sm_80 / sm_89 / sm_90 / sm_120)
#   3. Builds & installs all 3 InfiniCore submodules:
#        InfiniRT -> InfiniCCL -> InfiniOps (FlashInference=ON + INT8 KV Kernels)
#   4. Builds & installs InfiniLM C++ runtime + Python bindings (in active Python)
#   5. Downloads Qwen/Qwen2.5-7B-Instruct (via ModelScope / HF mirror) if missing
#   6. Runs Kernel #1/#2 microbenchmarks, 7B E2E sweep (BF16 vs INT8 v2),
#      same-GPU vLLM comparison, and nsys/ncu hardware profiling!
#
# Optional overrides:
#   GPU_ARCH=120|89|80|89-virtual   (default: auto-detected from nvidia-smi)
#   BUILD_JOBS=8                    (default: min(nproc, 8))
#   MODEL_DIR=/path/to/Qwen2.5-7B-Instruct
#   PROMPT_LENS="1024,4096,8192,16384"
#   BATCH_SIZES="1,4,8,16,32"
#   OUT_DIR=./build/cloud_7b_results
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${HOME}/.local/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export CPATH="${CUDA_HOME}/include:${CPATH:-}"
export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-${CUDA_HOME}/bin/ptxas}"
export INFINI_ROOT="${INFINI_ROOT:-${HOME}/.infini}"
export INFINILM_CXX11_ABI="${INFINILM_CXX11_ABI:-1}"
export XMAKE_ROOT=y
export PIP_BREAK_SYSTEM_PACKAGES=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
NPROC="$(nproc)"
BUILD_JOBS="${BUILD_JOBS:-$(( NPROC > 8 ? 8 : NPROC ))}"
OPS_JSON="${REPO_ROOT}/scripts/int8_kv/ops_nvidia_cloud.json"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/build/cloud_7b_results}"
MODEL_DIR="${MODEL_DIR:-$(dirname "${REPO_ROOT}")/models/Qwen2.5-7B-Instruct}"
PROMPT_LENS="${PROMPT_LENS:-1024,4096,8192,16384}"
BATCH_SIZES="${BATCH_SIZES:-1,4,8,16,32}"
DECODE_STEPS="${DECODE_STEPS:-64}"

# Auto-detect GPU SM architecture (e.g. 8.9 -> 89, 12.0 -> 120)
if [[ -z "${GPU_ARCH:-}" ]]; then
  RAW_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
  GPU_ARCH="${RAW_CC:-89}"
fi

mkdir -p "${OUT_DIR}" "${INFINI_ROOT}"

echo "=================================================================="
echo "  InfiniLM Online INT8 KV Cache — Cloud Zero-to-End Runner"
echo "  Repo:       ${REPO_ROOT}"
echo "  Python:     ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
echo "  GPU:        $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -n 1)"
echo "  GPU_ARCH:   ${GPU_ARCH} | BUILD_JOBS: ${BUILD_JOBS}"
echo "  Model Dir:  ${MODEL_DIR}"
echo "  Out Dir:    ${OUT_DIR}"
echo "=================================================================="

# ------------------------------------------------------------------------------
# Step 0: Verify / Install lightweight build dependencies
# ------------------------------------------------------------------------------
echo ""
echo "[Step 0/6] Checking build tools (cmake, ninja, patch, xmake, pybind11)..."
MISSING_APT=()
command -v cmake >/dev/null 2>&1 || MISSING_APT+=(cmake)
command -v ninja >/dev/null 2>&1 || MISSING_APT+=(ninja-build)
command -v patch >/dev/null 2>&1 || MISSING_APT+=(patch)
command -v curl  >/dev/null 2>&1 || MISSING_APT+=(curl)
[[ -f /usr/include/x86_64-linux-gnu/openmpi/mpi.h || -f /usr/include/mpi/mpi.h ]] || MISSING_APT+=(libopenmpi-dev)
if [[ ${#MISSING_APT[@]} -gt 0 ]]; then
  apt-get update -y && apt-get install -y "${MISSING_APT[@]}"
fi

if ! command -v xmake >/dev/null 2>&1; then
  echo "Installing xmake..."
  curl -fsSL https://xmake.io/shget.text | bash || \
    curl -fsSL https://gitee.com/tboox/xmake/raw/master/scripts/get.sh | bash
  export PATH="${HOME}/.local/bin:${PATH}"
fi

# Install lightweight build/download helpers WITHOUT upgrading vllm/torch/transformers
"${PYTHON_BIN}" -m pip install -q setuptools wheel pybind11 modelscope

# Use pip-installed pybind11 headers directly so xmake never downloads via xrepo
export PYBIND11_INCLUDE="$("${PYTHON_BIN}" -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
echo "PYBIND11_INCLUDE=${PYBIND11_INCLUDE}"
echo "PYTHON_INCLUDE_DIR=${PYTHON_INCLUDE_DIR}"

# ------------------------------------------------------------------------------
# Step 1: Build & Install InfiniRT (with CUDA 13.4 overloaded MemcpyAsync fix)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 1/6] Building & installing InfiniRT..."
"${PYTHON_BIN}" - << 'PYEOF'
p = "third_party/InfiniCore/submodules/InfiniRT/src/native/cuda/nvidia/runtime_.h"
s = open(p).read()
changed = False
for name, fn in [("MemcpyAsync", "cudaMemcpyAsync"), ("Memcpy", "cudaMemcpy"), ("Memset", "cudaMemset")]:
    old = f"static constexpr auto {name} = {fn};"
    new = f"static constexpr auto {name} = [](auto&&... args) {{ return {fn}(std::forward<decltype(args)>(args)...); }};"
    if old in s:
        s = s.replace(old, new, 1)
        changed = True
if changed:
    open(p, "w").write(s)
    print("Patched InfiniRT runtime_.h for CUDA 13.4+ overload compatibility.")
PYEOF
cmake -S third_party/InfiniCore/submodules/InfiniRT \
      -B build/infinirt \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${INFINI_ROOT}" \
      -DWITH_CPU=ON \
      -DWITH_NVIDIA=ON \
      -DAUTO_DETECT_DEVICES=OFF \
      -DINFINI_RT_BUILD_TESTING=OFF
cmake --build build/infinirt -j "${BUILD_JOBS}"
cmake --install build/infinirt

# ------------------------------------------------------------------------------
# Step 2: Build & Install InfiniCCL
# ------------------------------------------------------------------------------
echo ""
echo "[Step 2/6] Building & installing InfiniCCL..."
cmake -S third_party/InfiniCore/submodules/InfiniCCL \
      -B build/infiniccl \
      -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="${INFINI_ROOT}" \
      -DWITH_NVIDIA=ON \
      -DWITH_NCCL=OFF \
      -DWITH_OMPI=OFF \
      -DAUTO_DETECT_DEVICES=OFF \
      -DBUILD_EXAMPLES=OFF
cmake --build build/infiniccl -j "${BUILD_JOBS}"
cmake --install build/infiniccl

# ------------------------------------------------------------------------------
# Step 3: Build & Install InfiniOps (FlashInference=ON + INT8 KV Kernels)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 3/6] Building & installing InfiniOps (GPU_ARCH=${GPU_ARCH}, FlashInference=ON)..."
build_infiniops() {
  local arch="$1"
  cmake -S third_party/InfiniCore/submodules/InfiniOps \
        -B build/infiniops \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${INFINI_ROOT}" \
        -DCMAKE_CUDA_ARCHITECTURES="${arch}" \
        -DWITH_CPU=ON \
        -DWITH_NVIDIA=ON \
        -DWITH_TORCH=OFF \
        -DWITH_NINETOOTHED=OFF \
        -DBUILD_NVIDIA_FLASH_INFERENCE=ON \
        -DBUILD_NVIDIA_W4_MARLIN=OFF \
        -DINFINI_OPS_OPS="${OPS_JSON}"
  cmake --build build/infiniops -j "${BUILD_JOBS}"
  cmake --install build/infiniops
}

if ! build_infiniops "${GPU_ARCH}"; then
  if [[ "${GPU_ARCH}" == "120" ]]; then
    echo "WARN: sm_120 native build hit an issue (likely pinned CUTLASS 3.5); retrying with PTX forward-compat 89-virtual..."
    rm -rf build/infiniops
    GPU_ARCH="89-virtual"
    build_infiniops "${GPU_ARCH}"
  else
    exit 1
  fi
fi

# ------------------------------------------------------------------------------
# Step 4: Build & Install InfiniLM
# ------------------------------------------------------------------------------
echo ""
echo "[Step 4/6] Building & installing InfiniLM C++ runtime & Python extension..."
xmake f -m release --cxx11-abi=1 -y
xmake build -j "${BUILD_JOBS}" infinilm_runtime
xmake build -j "${BUILD_JOBS}" _infinilm
"${PYTHON_BIN}" -m pip install --no-build-isolation -e .

# ------------------------------------------------------------------------------
# Step 5: Download Qwen2.5-7B-Instruct (ModelScope first for China cloud speed)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 5/6] Checking model at ${MODEL_DIR}..."
if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  mkdir -p "${MODEL_DIR}"
  echo "Downloading Qwen/Qwen2.5-7B-Instruct via ModelScope..."
  "${PYTHON_BIN}" - << PYEOF
import os
from modelscope.hub.snapshot_download import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir="${MODEL_DIR}")
print("Model downloaded to ${MODEL_DIR}")
PYEOF
fi

# Ensure OpenMPI C/C++ symbol resolution when container ships alternate libmpi
if ! "${PYTHON_BIN}" -c "import infinilm" 2>/dev/null; then
  if [[ -f /lib/x86_64-linux-gnu/libmpi.so.40 ]]; then
    export LD_PRELOAD="/lib/x86_64-linux-gnu/libmpi.so.40${LD_PRELOAD:+:${LD_PRELOAD}}"
  fi
fi

# ------------------------------------------------------------------------------
# Step 6: Run Full M5 Benchmark Suite (Kernel #1/#2 + 7B E2E + vLLM + nsys/ncu)
# ------------------------------------------------------------------------------
echo ""
echo "[Step 6/6] Launching M5 Benchmark Suite..."
SKIP_BUILD=1 \
MODEL_PATH="${MODEL_DIR}" \
GPU_ARCH="${GPU_ARCH}" \
INFINILM_PYTHON="${PYTHON_BIN}" \
TORCH_PYTHON="${PYTHON_BIN}" \
VLLM_PYTHON="${PYTHON_BIN}" \
PROMPT_LENS="${PROMPT_LENS}" \
BATCH_SIZES="${BATCH_SIZES}" \
DECODE_STEPS="${DECODE_STEPS}" \
OUT_DIR="${OUT_DIR}" \
bash "${REPO_ROOT}/scripts/int8_kv/run_cloud_7b_bench.sh"
