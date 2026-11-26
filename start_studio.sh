#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  if ! command -v uv >/dev/null 2>&1; then
    echo "[Error] .venv not found and 'uv' is not installed. Install uv first: https://docs.astral.sh/uv/"
    exit 1
  fi
  echo "[Init] Installing dependencies via uv sync..."
  uv sync
fi

echo "Starting RAGDoctor Studio at http://127.0.0.1:7860 ..."
exec .venv/bin/python -m ragdoctor.cli studio "$@"
