#!/usr/bin/env bash
set -euo pipefail

# Compatibility wrapper: Grounded-SAM2 is now the default RMBench path.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SVLR_SEGMENTATION_BACKEND="${SVLR_SEGMENTATION_BACKEND:-grounded_sam2}"
exec "$SCRIPT_DIR/run_svlr_rmbench.sh" "$@"
