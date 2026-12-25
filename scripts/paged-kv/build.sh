#!/usr/bin/env bash
# Build Basalt with Modular MAX-style Paged-KV, Blackwell sm_120a/sm_121a PTX FP4,
# and FlashAttention-2 Cascade Tensor-Core Shared-Prefix Decode Attention.
#
# Environment overrides:
#   BUILD_DIR   (default: <repo>/build)
#   CUDA_ARCH   (default: auto -> 121 on Arm64, 120 on x86_64)
#   NVCC        (default: /usr/local/cuda/bin/nvcc or nvcc in PATH)
#   JOBS        (default: nproc)
#   MODELS      (default: inkling2; pass "all" to build all Basalt models)
#   RUN_TESTS   (default: 0; set 1 or pass --test to run CPU + GPU parity tests)
#   SETUP_VENV  (default: 0; set 1 to run `uv sync` for the OpenAI API server .venv)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

BUILD_DIR="${BUILD_DIR:-${REPO_ROOT}/build}"
JOBS="${JOBS:-$(nproc)}"
MODELS="${MODELS:-inkling2}"
RUN_TESTS="${RUN_TESTS:-0}"
SETUP_VENV="${SETUP_VENV:-0}"

for arg in "$@"; do
    case "${arg}" in
        --test) RUN_TESTS=1 ;;
        --venv) SETUP_VENV=1 ;;
        --all-models) MODELS="all" ;;
        *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

if [[ -z "${NVCC:-}" ]]; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
        NVCC=/usr/local/cuda/bin/nvcc
    else
        NVCC="$(command -v nvcc)"
    fi
fi

CMAKE_ARGS=(
    -S "${REPO_ROOT}"
    -B "${BUILD_DIR}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_COMPILER="${NVCC}"
    -DBASALT_MODELS="${MODELS}"
    -DBASALT_PYTHON_ENV=OFF
    -DBUILD_TESTING=ON
    -DBASALT_BUILD_BENCH=ON
)
if [[ -n "${CUDA_ARCH:-}" ]]; then
    CMAKE_ARGS+=("-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH}")
fi

echo "[build] Configuring (${MODELS}) with ${NVCC}..."
cmake "${CMAKE_ARGS[@]}"

TARGETS=(basalt paged_kv_manager_test)
if [[ "${MODELS}" == "all" || "${MODELS}" == *"inkling2"* ]]; then
    TARGETS+=(inkling2_paged_kv_parity inkling2_roofline_probe)
fi

echo "[build] Compiling targets: ${TARGETS[*]} (-j ${JOBS})..."
cmake --build "${BUILD_DIR}" --target "${TARGETS[@]}" -j "${JOBS}"

if [[ "${SETUP_VENV}" == "1" ]]; then
    if command -v uv >/dev/null 2>&1; then
        echo "[build] Syncing Python server environment (.venv) with uv..."
        (cd "${REPO_ROOT}" && uv sync)
    else
        echo "[build] WARNING: 'uv' not found; install uv (https://docs.astral.sh/uv/) and run 'uv sync'." >&2
    fi
fi

if [[ "${RUN_TESTS}" == "1" ]]; then
    echo "[build] Running paged_kv_manager_test (unit + 10K-step invariant fuzz)..."
    "${BUILD_DIR}/paged_kv_manager_test"
    if [[ -x "${BUILD_DIR}/inkling2_paged_kv_parity" ]]; then
        echo "[build] Running inkling2_paged_kv_parity (FP16/FP8/INT8/NVFP4 + Cascade GPU parity)..."
        "${BUILD_DIR}/inkling2_paged_kv_parity"
    fi
fi

echo "[build] Ready: ${REPO_ROOT}/bin/basalt"
