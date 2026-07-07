#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR"

PYTHONPATH="$ROOT_DIR:${SVLR_GROUNDED_SAM2_REPO:-$HOME/Documents/Grounded-SAM-2}:${PYTHONPATH:-}" \
python -m src.perception_optional.locate_anything_backend.server \
  --host "${SVLR_LOCATEANYTHING_HOST:-127.0.0.1}" \
  --port "${SVLR_LOCATEANYTHING_PORT:-7869}" \
  --model "${SVLR_LOCATEANYTHING_MODEL:-nvidia/LocateAnything-3B}" \
  --generation-mode "${SVLR_LOCATEANYTHING_GENERATION_MODE:-hybrid}" \
  --mask-backend sam2 \
  --sam2-repo-path "${SVLR_GROUNDED_SAM2_REPO:-$HOME/Documents/Grounded-SAM-2}" \
  --sam2-checkpoint "${SVLR_SAM2_CHECKPOINT:-$HOME/Documents/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt}" \
  --sam2-config "${SVLR_SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}"
