#!/usr/bin/env bash
# Launch Inkling-2-Mini-MLX-3bit + DFlash2 via oMLX v0.8.9 + cspeed-metal on Apple M5 24 GB.
set -euo pipefail

ROOT="/Users/arindamsarkarcogitx/Desktop/local_model_exps"
VENV="${ROOT}/.venv"
MODELS_DIR="${ROOT}/models"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

export PYTHONPATH="${ROOT}/cspeed-metal/python:${ROOT}/omlx:${PYTHONPATH:-}"
export MLX_METAL_FAST_SYNCH=1

echo "========================================================================"
echo "  cspeed-metal + oMLX v0.8.9 Server | Apple M5 24 GB Unified Memory"
echo "  Models Dir : ${MODELS_DIR}"
echo "  Endpoint   : http://${HOST}:${PORT}/v1"
echo "========================================================================"

exec "${VENV}/bin/python3" -m omlx.cli serve \
  --model-dir "${MODELS_DIR}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-concurrent-requests "${MAX_CONCURRENT:-8}" \
  --initial-cache-blocks "${CACHE_BLOCKS:-512}"
