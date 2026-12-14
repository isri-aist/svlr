#!/usr/bin/env bash
# Run SVLR on the UR7e through its robot server (webserver/pixi_ur_rtde),
# without mc_rtc. Every setting below can be overridden from the environment.
# Usage: SVLR_HTTP_SERVER=<robot-ip> ./run_svlr_ur_rtde.sh [main.py args...]
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export SVLR_INSTANCE_ID="${SVLR_INSTANCE_ID:-ur7e}"
export SVLR_RUNTIME_DIR="${SVLR_RUNTIME_DIR:-/tmp/svlr-rmbench/${SVLR_INSTANCE_ID}/svlr}"
export SVLR_SEGMENTATION_USE_VLM_IMAGE="${SVLR_SEGMENTATION_USE_VLM_IMAGE:-1}"
export SVLR_DEBUG_BBOX="${SVLR_DEBUG_BBOX:-1}"
export SVLR_MAX_TASK_CYCLES="${SVLR_MAX_TASK_CYCLES:-8}"
export SVLR_DISABLE_AUTO_REOBSERVE="${SVLR_DISABLE_AUTO_REOBSERVE:-0}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HTTP_SERVER="${SVLR_HTTP_SERVER:?Set SVLR_HTTP_SERVER to the robot server address}"

mkdir -p "${SVLR_RUNTIME_DIR}"

bash "${SCRIPT_DIR}/run_svlr_rmbench.sh" \
    --llm_name qwen3.5:27b \
    --vlm_name qwen3.5:27b \
    --vlm_object_preset none \
    --robot_name UR7e \
    --no-enable-candidate-vlm-refinement \
    --enable-manual-control \
    --enable-llm-retry \
    --http_server "${HTTP_SERVER}" \
    "$@" \
2>&1 | tee "${SVLR_RUNTIME_DIR}/svlr.log"
