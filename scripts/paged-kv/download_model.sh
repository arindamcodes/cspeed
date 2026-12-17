#!/usr/bin/env bash
# Download the Inkling-2-Mini (26B MoE, NVFP4-MX8) model pack from Hugging Face.
# Configurable via environment variables:
#   HF_REPO     (default: jesdga/Inkling-2-Mini-Basalt)
#   MODEL_FILE  (default: Inkling-2-Mini-NVFP4-MX8.basalt)
#   MODEL_DIR   (default: <repo>/models)
#   HF_TOKEN    (optional Hugging Face token for faster/authenticated downloads)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

HF_REPO="${HF_REPO:-jesdga/Inkling-2-Mini-Basalt}"
MODEL_FILE="${MODEL_FILE:-Inkling-2-Mini-NVFP4-MX8.basalt}"
MODEL_DIR="${MODEL_DIR:-${REPO_ROOT}/models}"
OUT_PATH="${MODEL_DIR}/${MODEL_FILE}"

mkdir -p "${MODEL_DIR}"

if [[ -f "${OUT_PATH}" ]]; then
    echo "[download_model] Model already exists: ${OUT_PATH} ($(du -h "${OUT_PATH}" | cut -f1))"
    echo "[download_model] Delete it or set MODEL_DIR to re-download."
    exit 0
fi

echo "[download_model] Downloading ${HF_REPO}/${MODEL_FILE} -> ${OUT_PATH}"

if command -v hf >/dev/null 2>&1; then
    hf download "${HF_REPO}" "${MODEL_FILE}" --local-dir "${MODEL_DIR}"
elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "${HF_REPO}" "${MODEL_FILE}" --local-dir "${MODEL_DIR}"
elif command -v curl >/dev/null 2>&1; then
    URL="https://huggingface.co/${HF_REPO}/resolve/main/${MODEL_FILE}"
    AUTH_ARGS=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
        AUTH_ARGS=(-H "Authorization: Bearer ${HF_TOKEN}")
    fi
    curl -fL -C - "${AUTH_ARGS[@]}" "${URL}" -o "${OUT_PATH}.part"
    mv "${OUT_PATH}.part" "${OUT_PATH}"
elif command -v wget >/dev/null 2>&1; then
    URL="https://huggingface.co/${HF_REPO}/resolve/main/${MODEL_FILE}"
    AUTH_ARGS=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
        AUTH_ARGS=(--header="Authorization: Bearer ${HF_TOKEN}")
    fi
    wget -c "${AUTH_ARGS[@]}" "${URL}" -O "${OUT_PATH}.part"
    mv "${OUT_PATH}.part" "${OUT_PATH}"
else
    echo "ERROR: Install 'hf'/'huggingface-cli', 'curl', or 'wget' to download the model." >&2
    exit 1
fi

echo "[download_model] Done: ${OUT_PATH} ($(du -h "${OUT_PATH}" | cut -f1))"
