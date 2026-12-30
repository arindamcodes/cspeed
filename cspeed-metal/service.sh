#!/usr/bin/env bash
# cspeed-metal background service controller (start | stop | restart | status | logs)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${ROOT_DIR}/run"
PID_FILE="${RUN_DIR}/cspeed-metal.pid"
LOG_FILE="${RUN_DIR}/cspeed-metal.log"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

mkdir -p "${RUN_DIR}"

is_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

cmd_start() {
    if is_running; then
        echo "[cspeed-metal] Already running (PID $(cat "${PID_FILE}")) on http://${HOST}:${PORT}/v1"
        return 0
    fi

    echo "[cspeed-metal] Starting service on http://${HOST}:${PORT}/v1 ..."
    HOST="${HOST}" PORT="${PORT}" nohup "${ROOT_DIR}/serve.sh" >> "${LOG_FILE}" 2>&1 < /dev/null &
    local pid=$!
    echo "${pid}" > "${PID_FILE}"

    # Wait up to 45s for /health to respond
    local i
    for ((i = 0; i < 180; i++)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            echo "[cspeed-metal] Failed to start! Last 20 log lines:" >&2
            tail -n 20 "${LOG_FILE}" >&2 || true
            rm -f "${PID_FILE}"
            return 1
        fi
        if curl -sf "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
            echo "[cspeed-metal] Ready! PID=${pid} | URL=http://${HOST}:${PORT}/v1 | Log=${LOG_FILE}"
            curl -s "http://${HOST}:${PORT}/health"
            echo ""
            return 0
        fi
        sleep 0.25
    done
    echo "[cspeed-metal] Timed out waiting for /health (PID=${pid}); check ${LOG_FILE}" >&2
    return 1
}

cmd_stop() {
    if ! is_running; then
        rm -f "${PID_FILE}"
        # Also check if a foreground instance is listening on PORT
        local port_pid
        port_pid="$(lsof -tiTCP:${PORT} -sTCP:LISTEN 2>/dev/null || true)"
        if [[ -n "${port_pid}" ]]; then
            echo "[cspeed-metal] Stopping listener on port ${PORT} (PID ${port_pid})..."
            kill -TERM ${port_pid} 2>/dev/null || true
            sleep 1
            kill -0 ${port_pid} 2>/dev/null && kill -KILL ${port_pid} 2>/dev/null || true
            echo "[cspeed-metal] Stopped."
        else
            echo "[cspeed-metal] Not running."
        fi
        return 0
    fi

    local pid
    pid="$(cat "${PID_FILE}")"
    echo "[cspeed-metal] Stopping PID ${pid}..."
    kill -TERM "${pid}" 2>/dev/null || true
    local i
    for ((i = 0; i < 40; i++)); do
        if ! kill -0 "${pid}" 2>/dev/null; then
            rm -f "${PID_FILE}"
            echo "[cspeed-metal] Stopped cleanly."
            return 0
        fi
        sleep 0.25
    done
    echo "[cspeed-metal] Force-killing PID ${pid}..."
    kill -KILL "${pid}" 2>/dev/null || true
    rm -f "${PID_FILE}"
    echo "[cspeed-metal] Stopped."
}

cmd_status() {
    if is_running; then
        local pid
        pid="$(cat "${PID_FILE}")"
        echo "[cspeed-metal] RUNNING (PID ${pid})"
        curl -s "http://${HOST}:${PORT}/health" || echo "(health endpoint unreachable on ${HOST}:${PORT})"
        echo ""
        curl -s "http://${HOST}:${PORT}/metrics" || true
        echo ""
        return 0
    else
        echo "[cspeed-metal] STOPPED"
        return 1
    fi
}

cmd_logs() {
    if [[ ! -f "${LOG_FILE}" ]]; then
        echo "[cspeed-metal] No log file yet at ${LOG_FILE}"
        return 0
    fi
    tail -n "${LINES:-80}" -f "${LOG_FILE}"
}

case "${1:-}" in
    start)   cmd_start ;;
    stop)    cmd_stop ;;
    restart) cmd_stop; cmd_start ;;
    status)  cmd_status ;;
    logs)    cmd_logs ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs}"
        echo "Env overrides: HOST=127.0.0.1 PORT=8000 PACK=q4e3-v2 KV_FORMAT=int8 MAX_CONTEXT=16384 API_KEY=..."
        exit 2
        ;;
esac
