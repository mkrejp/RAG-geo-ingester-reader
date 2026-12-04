#!/usr/bin/env bash
# Thin wrapper: reader entry + reader Qdrant config, then generic supervisor.
set -euo pipefail
export RAG_NODE_ENTRY="${RAG_NODE_ENTRY:-reader_main.py}"
export QDRANT_CONFIG_PATH="${QDRANT_CONFIG_PATH:-/app/deploy/qdrant-reader.yaml}"
exec "$(cd "$(dirname "$0")" && pwd)/node-start.sh" "$@"
