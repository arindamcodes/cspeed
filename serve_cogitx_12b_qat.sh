#!/usr/bin/env bash
set -euo pipefail
exec /root/cspeed/bin/basalt serve /root/cspeed-models/Gemma-4-12B-it-QAT-F8.basalt \
  --alias cogitx-gemma4-12b \
  --port 8001 \
  --host 0.0.0.0 \
  --allowed-host "*" \
  --kv fp8 \
  --kv-pool auto \
  --max-context 131072 \
  --max-running 64 \
  --max-queue 256 \
  --fit-max-tokens \
  --conversation-cache-mib 65536 \
  --checkpoint-pool-mib 32768 \
  --session-headers X-Session-Id \
  --reasoning-effort none \
  --no-grammar \
  --spec 4
