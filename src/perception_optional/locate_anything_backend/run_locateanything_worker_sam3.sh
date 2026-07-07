#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR"

PYTHONPATH="$ROOT_DIR:${PYTHONPATH:-}" \
python -m src.perception_optional.locate_anything_backend.server \
  --host "${SVLR_LOCATEANYTHING_HOST:-127.0.0.1}" \
  --port "${SVLR_LOCATEANYTHING_PORT:-7869}" \
  --model "${SVLR_LOCATEANYTHING_MODEL:-nvidia/LocateAnything-3B}" \
  --generation-mode "${SVLR_LOCATEANYTHING_GENERATION_MODE:-hybrid}" \
  --mask-backend sam3 \
  --sam3-server-url "${SVLR_SAM3_SERVER_URL:-http://127.0.0.1:7868}"
