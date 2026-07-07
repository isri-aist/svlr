#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR"

PYTHONPATH="$ROOT_DIR:${SVLR_SAM3_REPO_PATH:-$HOME/Documents/sam3}:${PYTHONPATH:-}" \
python -m src.perception_optional.sam3_backend.server \
  --host "${SVLR_SAM3_HOST:-127.0.0.1}" \
  --port "${SVLR_SAM3_PORT:-7868}" \
  --repo-path "${SVLR_SAM3_REPO_PATH:-$HOME/Documents/sam3}"
