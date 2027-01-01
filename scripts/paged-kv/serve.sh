#!/usr/bin/env bash
# Launch the OpenAI-compatible inference server with Paged-KV + Blackwell PTX + Cascade Tensor-Core attention.
#
# All settings are configurable via environment variables:
#   PORT                (default: 8000)         HTTP port to listen on
#   HOST                (default: 127.0.0.1)    Bind address (use 0.0.0.0 for LAN/container access)
#   MODEL_PATH          (default: <repo>/models/Inkling-2-Mini-NVFP4-MX8.basalt)
#   MODEL_ALIAS         (default: cogitx-slm-moe) OpenAI model ID exposed at /v1/models
#   KV_FORMAT           (default: fp8)          KV cache precision: fp8 | nvfp4 | int8 | fp16
#   MAX_CONTEXT         (default: 131072)       Max context length per sequence (128K)
#   MAX_RUNNING         (default: 16)           Max concurrent active sequences
#   MAX_QUEUE           (default: 64)           Max queued HTTP requests
#   PAGED_KV            (default: true)         Enable Modular MAX-style PagedKVCacheManager + Cascade
#   PAGED_KV_EVICTION   (default: lru)          Radix Trie leaf eviction policy: lru | lfu
#   PAGED_KV_BLOCKS     (default: 0)            Fixed 32-token block count (0 = auto from VRAM pool)
#   PAGED_KV_SNAPSHOT_MIB (default: 0)          Host RAM cap in MiB for hybrid boundary snapshots (0 = auto 25% RAM, 2..32 GiB)
#   REASONING_EFFORT    (default: none)         Default reasoning_effort: none|minimal|low|medium|high|max
#   CONVERSATION_CACHE_MIB (default: 98304 qwen4) Host RAM conversation cache in MiB
#   CHECKPOINT_POOL_MIB    (default: 16384 qwen4) Page-locked GDN checkpoint pool in MiB (fits 3/slot at C=64)
#   GPU_INDEX           (default: 0)            CUDA GPU index
#   VRAM_RESERVE_MIB    (default: 2048)         VRAM headroom reserved for OS/graphics
#   RAM_RESERVE_MIB     (default: 2048)         System RAM headroom reserved
#   API_KEY             (optional)              Require Bearer token if non-empty
#   BASALT_BIN          (default: <repo>/bin/basalt)
#   PYTHON_BIN          (default: <repo>/.venv/bin/python, or auto-detected)
#   CONFIG_OUT          (default: /tmp/basalt-paged-kv-${PORT}.json)
#
# Example:
#   PORT=8000 KV_FORMAT=fp8 ./scripts/paged-kv/serve.sh
#   PORT=8080 HOST=0.0.0.0 KV_FORMAT=nvfp4 MAX_RUNNING=32 ./scripts/paged-kv/serve.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
GPU_INDEX="${GPU_INDEX:-0}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-2048}"
RAM_RESERVE_MIB="${RAM_RESERVE_MIB:-2048}"
API_KEY="${API_KEY:-}"
BASALT_BIN="${BASALT_BIN:-${REPO_ROOT}/bin/basalt}"
CONFIG_OUT="${CONFIG_OUT:-/tmp/basalt-paged-kv-${PORT}.json}"

if [[ -z "${MODEL_PATH:-}" ]]; then
    if [[ "${MODEL_FAMILY:-}" == "qwen4" ]] || [[ -f "${REPO_ROOT}/models/Qwen4-35B-A3B-NVFP4.basalt" && ! -f "${REPO_ROOT}/models/Inkling-2-Mini-NVFP4-MX8.basalt" ]]; then
        MODEL_PATH="${REPO_ROOT}/models/Qwen4-35B-A3B-NVFP4.basalt"
    elif [[ -f "${REPO_ROOT}/models/Inkling-2-Mini-NVFP4-MX8.basalt" ]]; then
        MODEL_PATH="${REPO_ROOT}/models/Inkling-2-Mini-NVFP4-MX8.basalt"
    elif [[ -f "${HOME}/models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt" ]]; then
        MODEL_PATH="${HOME}/models/basalt/Inkling-2-Mini-NVFP4-MX8.basalt"
    else
        MODEL_PATH="${REPO_ROOT}/models/Inkling-2-Mini-NVFP4-MX8.basalt"
    fi
fi

# Auto-detect model family from MODEL_PATH unless explicitly overridden via MODEL_FAMILY=inkling2|qwen4
if [[ -z "${MODEL_FAMILY:-}" ]]; then
    if [[ "${MODEL_PATH,,}" == *"qwen4"* ]]; then
        MODEL_FAMILY="qwen4"
    else
        MODEL_FAMILY="inkling2"
    fi
fi

if [[ "${MODEL_FAMILY}" == "qwen4" ]]; then
    MODEL_ALIAS="${MODEL_ALIAS:-cogitx-moe-slm}"
    KV_FORMAT="${KV_FORMAT:-nvfp4}"
    MAX_CONTEXT="${MAX_CONTEXT:-262144}"
    MAX_RUNNING="${MAX_RUNNING:-64}"
    MAX_QUEUE="${MAX_QUEUE:-256}"
    KV_POOL="${KV_POOL:-auto}"
    DRAFTER="${DRAFTER:-dflash2}"
    PLE_IO="${PLE_IO:-ram}"
    CONVERSATION_CACHE_MIB="${CONVERSATION_CACHE_MIB:-98304}"
    CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-16384}"
    REASONING_EFFORT="${REASONING_EFFORT:-medium}"
    PAGED_KV="${PAGED_KV:-false}"
    PAGED_KV_EVICTION="${PAGED_KV_EVICTION:-lru}"
    PAGED_KV_BLOCKS="${PAGED_KV_BLOCKS:-0}"
    PAGED_KV_SNAPSHOT_MIB="${PAGED_KV_SNAPSHOT_MIB:-0}"
else
    MODEL_ALIAS="${MODEL_ALIAS:-cogitx-slm-moe}"
    KV_FORMAT="${KV_FORMAT:-fp8}"
    MAX_CONTEXT="${MAX_CONTEXT:-131072}"
    MAX_RUNNING="${MAX_RUNNING:-16}"
    MAX_QUEUE="${MAX_QUEUE:-64}"
    KV_POOL="${KV_POOL:-}"
    DRAFTER="${DRAFTER:-}"
    PLE_IO="${PLE_IO:-}"
    CONVERSATION_CACHE_MIB="${CONVERSATION_CACHE_MIB:-0}"
    CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-0}"
    REASONING_EFFORT="${REASONING_EFFORT:-none}"
    PAGED_KV="${PAGED_KV:-true}"
    PAGED_KV_EVICTION="${PAGED_KV_EVICTION:-lru}"
    PAGED_KV_BLOCKS="${PAGED_KV_BLOCKS:-0}"
    PAGED_KV_SNAPSHOT_MIB="${PAGED_KV_SNAPSHOT_MIB:-0}"
fi
ANSWER_ROOM="${ANSWER_ROOM:-}"

if [[ ! -x "${BASALT_BIN}" ]]; then
    echo "ERROR: Basalt binary not found at ${BASALT_BIN}. Run ./scripts/paged-kv/build.sh first." >&2
    exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "ERROR: Model file not found at ${MODEL_PATH}." >&2
    echo "Run ./scripts/paged-kv/download_model.sh or set MODEL_PATH=/path/to/model.basalt" >&2
    exit 1
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
    elif [[ -x "${HOME}/basalt/.venv/bin/python" ]]; then
        PYTHON_BIN="${HOME}/basalt/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3)"
    fi
fi

export MODEL_FAMILY MODEL_PATH MODEL_ALIAS GPU_INDEX KV_FORMAT MAX_CONTEXT MAX_RUNNING REASONING_EFFORT ANSWER_ROOM
export VRAM_RESERVE_MIB RAM_RESERVE_MIB PAGED_KV PAGED_KV_EVICTION PAGED_KV_BLOCKS PAGED_KV_SNAPSHOT_MIB HOST PORT MAX_QUEUE API_KEY
export KV_POOL DRAFTER PLE_IO CONVERSATION_CACHE_MIB CHECKPOINT_POOL_MIB
# Re-run config writer with exported env vars
python3 - "${CONFIG_OUT}" <<'PYEOF'
import json, os, sys

out_path = sys.argv[1]
def as_bool(v: str) -> bool:
    return v.strip().lower() in ("1", "true", "yes", "on")

family = os.environ["MODEL_FAMILY"]
model_entry = {
    "model": os.environ["MODEL_PATH"],
    "alias": os.environ["MODEL_ALIAS"],
    "gpu": int(os.environ["GPU_INDEX"]),
    "kv": os.environ["KV_FORMAT"],
    "max-context": int(os.environ["MAX_CONTEXT"]),
    "max-running": int(os.environ["MAX_RUNNING"]),
    "fit-max-tokens": True,
    "reasoning-effort": os.environ["REASONING_EFFORT"],
    "vram-reserve-mib": int(os.environ["VRAM_RESERVE_MIB"]),
    "ram-reserve-mib": int(os.environ["RAM_RESERVE_MIB"]),
}
if family == "qwen4":
    if os.environ.get("KV_POOL"):
        model_entry["kv-pool"] = os.environ["KV_POOL"]
    if os.environ.get("DRAFTER"):
        model_entry["drafter"] = os.environ["DRAFTER"]
    if os.environ.get("PLE_IO"):
        model_entry["ple-io"] = os.environ["PLE_IO"]
    cc_mib = int(os.environ.get("CONVERSATION_CACHE_MIB", "0"))
    if cc_mib > 0:
        model_entry["conversation-cache-mib"] = cc_mib
    cp_mib = int(os.environ.get("CHECKPOINT_POOL_MIB", "0"))
    if cp_mib > 0:
        model_entry["checkpoint-pool-mib"] = cp_mib
else:
    model_entry["paged-kv"] = as_bool(os.environ["PAGED_KV"])
    model_entry["paged-kv-eviction"] = os.environ["PAGED_KV_EVICTION"]
    blocks = int(os.environ["PAGED_KV_BLOCKS"])
    if blocks > 0:
        model_entry["paged-kv-blocks"] = blocks
    snap_mib = int(os.environ["PAGED_KV_SNAPSHOT_MIB"])
    if snap_mib > 0:
        model_entry["paged-kv-snapshot-mib"] = snap_mib
if os.environ.get("ANSWER_ROOM"):
    ar = os.environ["ANSWER_ROOM"].strip()
    model_entry["answer-room"] = int(ar) if ar.isdigit() else ar

server_cfg = {
    "host": os.environ["HOST"],
    "port": int(os.environ["PORT"]),
    "max-queue": int(os.environ["MAX_QUEUE"]),
}
if os.environ.get("API_KEY"):
    server_cfg["api-key"] = os.environ["API_KEY"]

cfg = {
    "version": 2,
    "models": [model_entry],
    "server": server_cfg,
}
with open(out_path, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")
PYEOF

echo "============================================================"
echo " OpenAI-Compatible Inference Server (${MODEL_FAMILY})"
echo "  Endpoint:   http://${HOST}:${PORT}/v1"
echo "  Health:     http://${HOST}:${PORT}/health"
echo "  Model ID:   ${MODEL_ALIAS}"
if [[ "${MODEL_FAMILY}" == "qwen4" ]]; then
echo "  KV Format:  ${KV_FORMAT} | kv-pool=${KV_POOL} | drafter=${DRAFTER} | ple-io=${PLE_IO}"
else
echo "  KV Format:  ${KV_FORMAT} | paged-kv=${PAGED_KV} (${PAGED_KV_EVICTION})"
fi
echo "  Limits:     max-context=${MAX_CONTEXT} | max-running=${MAX_RUNNING} | reasoning=${REASONING_EFFORT}"
echo "  Config:     ${CONFIG_OUT}"
echo "============================================================"

exec "${BASALT_BIN}" serve --config "${CONFIG_OUT}" --python "${PYTHON_BIN}"
