#!/usr/bin/env bash
# Supervise optional Qdrant server + the FastAPI reader in one container.
# Default QDRANT_MODE=embedded does not start Qdrant (no behaviour change).
# Set QDRANT_MODE=server (or QDRANT_START_SERVER=1) to launch the binary first.
set -euo pipefail

QDRANT_MODE="${QDRANT_MODE:-embedded}"
QDRANT_START_SERVER="${QDRANT_START_SERVER:-0}"
QDRANT_READY_TIMEOUT="${QDRANT_READY_TIMEOUT:-120}"
QDRANT_CONFIG_PATH="${QDRANT_CONFIG_PATH:-/app/deploy/qdrant-reader.yaml}"
QDRANT_READY_URL="${QDRANT_READY_URL:-http://127.0.0.1:6333/readyz}"
QDRANT_SERVER_DIR="${QDRANT_SERVER_DIR:-/data/qdrant-server}"

QDRANT_PID=""
READER_PID=""

_lc() {
  printf '%s' "$1" | tr '[:upper:]' '[:lower:]'
}

term_all() {
  if [[ -n "${READER_PID}" ]] && kill -0 "${READER_PID}" 2>/dev/null; then
    kill -TERM "${READER_PID}" 2>/dev/null || true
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

python reader_main.py &
READER_PID=$!

set +e
wait -n
exit_code=$?
set -e
term_all
wait || true
exit "${exit_code}"
