#!/usr/bin/env bash
# cspeed-metal OpenAI-compatible Pure Metal 4 C++20 API server launcher
# Mirrors cspeed/scripts/paged-kv/serve.sh environment ergonomics.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MODEL_ALIAS="${MODEL_ALIAS:-inkling2-mini}"
PACK="${PACK:-q4e3-v2}"               # q4e3-v2 (Basalt Superblock v2 3-bit MoE, default), q4e3-v1, q4e2, or path
DFLASH2="${DFLASH2:-true}"            # true | false | /path/to/dflash2.cspeed
NGRAM="${NGRAM:-true}"                # Basalt zero-compute N-gram lookup drafter
VERIFY_K="${VERIFY_K:-4}"             # speculative tokens verified per step (2..4)
DRAFT_BLOCK="${DRAFT_BLOCK:-8}"       # DFlash2 block size
MAX_CONTEXT="${MAX_CONTEXT:-16384}"   # KV cache sequence length (use 65536 with KV_FORMAT=nvfp4 -> 0.78 GiB)
KV_FORMAT="${KV_FORMAT:-nvfp4}"       # nvfp4 (fastest winner: 60.5 avg / 66.2 peak tok/s, 64K in 0.78 GiB) | int8 | fp16
API_KEY="${API_KEY:-}"

ARGS=(
    serve
    --host "${HOST}"
    --port "${PORT}"
    --model-alias "${MODEL_ALIAS}"
    --pack "${PACK}"
    --verify-k "${VERIFY_K}"
    --draft-block "${DRAFT_BLOCK}"
    --max-context "${MAX_CONTEXT}"
    --kv-format "${KV_FORMAT}"
)

if [[ "${DFLASH2}" == "false" || "${DFLASH2}" == "0" || "${DFLASH2}" == "none" ]]; then
    ARGS+=(--no-dflash2)
elif [[ "${DFLASH2}" != "true" && "${DFLASH2}" != "1" ]]; then
    ARGS+=(--dflash-pack "${DFLASH2}")
fi

if [[ "${NGRAM}" == "false" || "${NGRAM}" == "0" ]]; then
    ARGS+=(--no-ngram)
fi

if [[ -n "${API_KEY}" ]]; then
    ARGS+=(--api-key "${API_KEY}")
fi

exec "${ROOT_DIR}/bin/cspeed-metal" "${ARGS[@]}" "$@"
