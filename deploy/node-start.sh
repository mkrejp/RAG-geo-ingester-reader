#!/usr/bin/env bash
# Supervise optional Qdrant server + a FastAPI RAG node in one container.
# Default QDRANT_MODE=embedded does not start Qdrant (no behaviour change).
# Set QDRANT_MODE=server (or QDRANT_START_SERVER=1) to launch the binary first.
# RAG_NODE_ENTRY selects reader_main.py, ingester_main.py, or main.py.
set -euo pipefail

RAG_NODE_ENTRY="${RAG_NODE_ENTRY:-reader_main.py}"
QDRANT_MODE="${QDRANT_MODE:-embedded}"
QDRANT_START_SERVER="${QDRANT_START_SERVER:-0}"
QDRANT_READY_TIMEOUT="${QDRANT_READY_TIMEOUT:-120}"
QDRANT_READY_URL="${QDRANT_READY_URL:-http://127.0.0.1:6333/readyz}"
QDRANT_SERVER_DIR="${QDRANT_SERVER_DIR:-/data/qdrant-server}"

ENTRY_BASE="$(basename "${RAG_NODE_ENTRY}")"
case "${ENTRY_BASE}" in
  reader_main.py|ingester_main.py|main.py) ;;
  *)
    echo "unsupported RAG_NODE_ENTRY: ${RAG_NODE_ENTRY}" >&2
    exit 1
    ;;
esac

if [[ -z "${QDRANT_CONFIG_PATH:-}" ]]; then
  if [[ "${ENTRY_BASE}" == "ingester_main.py" ]]; then
    QDRANT_CONFIG_PATH="/app/deploy/qdrant-ingester.yaml"
  else
    QDRANT_CONFIG_PATH="/app/deploy/qdrant-reader.yaml"
  fi
fi

QDRANT_PID=""
APP_PID=""

_lc() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

term_all() {
  if [[ -n "${APP_PID}" ]] && kill -0 "${APP_PID}" 2>/dev/null; then
    kill -TERM "${APP_PID}" 2>/dev/null || true
  fi
  if [[ -n "${QDRANT_PID}" ]] && kill -0 "${QDRANT_PID}" 2>/dev/null; then
    kill -TERM "${QDRANT_PID}" 2>/dev/null || true
  fi
}

trap term_all TERM INT

start_qdrant=0
mode_lc="$(_lc "${QDRANT_MODE}")"
flag_lc="$(_lc "${QDRANT_START_SERVER}")"
if [[ "${mode_lc}" == "server" || "${flag_lc}" == "1" || "${flag_lc}" == "true" || "${flag_lc}" == "yes" || "${flag_lc}" == "on" ]]; then
  start_qdrant=1
fi

if [[ "${start_qdrant}" -eq 1 ]]; then
  mkdir -p "${QDRANT_SERVER_DIR}/storage" "${QDRANT_SERVER_DIR}/snapshots"
  qdrant --config-path "${QDRANT_CONFIG_PATH}" &
  QDRANT_PID=$!
  waited=0
  until curl -sf "${QDRANT_READY_URL}" >/dev/null; do
    if ! kill -0 "${QDRANT_PID}" 2>/dev/null; then
      echo "qdrant exited before becoming ready" >&2
      exit 1
    fi
    waited=$((waited + 1))
    if [[ "${waited}" -ge "${QDRANT_READY_TIMEOUT}" ]]; then
      echo "qdrant ${QDRANT_READY_URL} timeout after ${QDRANT_READY_TIMEOUT}s" >&2
      exit 1
    fi
    sleep 1
  done
fi

python "/app/${ENTRY_BASE}" &
APP_PID=$!

set +e
wait -n
exit_code=$?
set -e
term_all
wait || true
exit "${exit_code}"
