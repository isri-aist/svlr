#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export SVLR_INSTANCE_ID="blocks_ranking_try"
export SVLR_ROBOT_PORT="${SVLR_ROBOT_PORT:-65508}"
export SVLR_GRADIO_PORT="${SVLR_GRADIO_PORT:-7868}"
export SVLR_LLM_NUM_CTX="${SVLR_LLM_NUM_CTX:-16384}"
export SVLR_LLM_NUM_PREDICT="${SVLR_LLM_NUM_PREDICT:-4096}"
export SVLR_LLM_TIMEOUT_SECONDS="${SVLR_LLM_TIMEOUT_SECONDS:-300}"
export SVLR_RUNTIME_DIR="${SVLR_RUNTIME_DIR:-/tmp/svlr-rmbench/blocks_ranking_try/svlr}"
export SVLR_GROUNDED_SAM2_REPO="${SVLR_GROUNDED_SAM2_REPO:-$SCRIPT_DIR/third_party/Grounded-SAM-2}"
export SVLR_SEGMENTATION_USE_VLM_IMAGE="${SVLR_SEGMENTATION_USE_VLM_IMAGE:-1}"
export SVLR_DEBUG_BBOX="${SVLR_DEBUG_BBOX:-1}"

cd "$SCRIPT_DIR"
mkdir -p "$SVLR_RUNTIME_DIR"
bash "$SCRIPT_DIR/run_svlr_rmbench.sh" \
  "$@" \
  --no-llm-thinking \
  --enable-vlm-known-object-context \
  --no-enable-candidate-vlm-refinement \
  2>&1 | tee "$SVLR_RUNTIME_DIR/svlr.log"
