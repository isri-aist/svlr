#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SVLR_INSTANCE_ID="press_button"
export SVLR_ROBOT_PORT="${SVLR_ROBOT_PORT:-65503}"
export SVLR_GRADIO_PORT="${SVLR_GRADIO_PORT:-7863}"
export SVLR_RUNTIME_DIR="${SVLR_RUNTIME_DIR:-/tmp/svlr-rmbench/press_button/svlr}"
export SVLR_GROUNDED_SAM2_REPO="${SVLR_GROUNDED_SAM2_REPO:-$SCRIPT_DIR/third_party/Grounded-SAM-2}"
export SVLR_SEGMENTATION_USE_VLM_IMAGE="${SVLR_SEGMENTATION_USE_VLM_IMAGE:-1}"
export SVLR_DEBUG_BBOX="${SVLR_DEBUG_BBOX:-1}"

echo "Running SVLR for RM-Bench: press_button ${SVLR_GROUNDED_SAM2_REPO}"
cd "$SCRIPT_DIR"
mkdir -p "$SVLR_RUNTIME_DIR"
bash "$SCRIPT_DIR/run_svlr_rmbench.sh" \
  "$@" \
  --no-llm-thinking \
  --no-enable-candidate-vlm-refinement \
  2>&1 | tee "$SVLR_RUNTIME_DIR/svlr.log"
