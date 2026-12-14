#!/usr/bin/env bash
set -euo pipefail

# Convenience launcher for using this SVLR checkout as the brain for RMBench.
# EdgeTAM tracking is disabled for RMBench because one-shot RGB-D perception is
# enough for the bridge and avoids CUDA instability in long Gradio video loops.
export SVLR_DISABLE_EDGETAM_TRACKING="${SVLR_DISABLE_EDGETAM_TRACKING:-1}"

# Base RMBench perception path:
# RGB -> Grounded-SAM-2 bbox/mask -> RGB-D/world_xyz -> SVLR action.
# RMBench can provide a cleaner RGB render for VLM than the default RGB-D path;
# keep Grounded-SAM-2 on that same image unless explicitly disabled.
export SVLR_SEGMENTATION_USE_VLM_IMAGE="${SVLR_SEGMENTATION_USE_VLM_IMAGE:-1}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GSAM2_REPO="${SVLR_GROUNDED_SAM2_REPO:-$SCRIPT_DIR/third_party/Grounded-SAM-2}"
# Checkpoint paths below are derived from $GSAM2_REPO; keep it absolute so the
# backend never re-joins a relative path onto the repo root (doubled paths).
case "$GSAM2_REPO" in
  /*) ;;
  *) GSAM2_REPO="$(cd -- "$GSAM2_REPO" 2>/dev/null && pwd)" || GSAM2_REPO="$SCRIPT_DIR/$SVLR_GROUNDED_SAM2_REPO" ;;
esac
export SVLR_GROUNDED_SAM2_REPO="$GSAM2_REPO"
REGION_PROMPT="${SVLR_CANDIDATE_REFINEMENT_PROMPT_FILE:-$SCRIPT_DIR/config/rmbench_candidate_region_prompt.txt}"
CONTEXT_PROMPT="${SVLR_CANDIDATE_CONTEXT_PROMPT_FILE:-$SCRIPT_DIR/config/rmbench_candidate_context_prompt.txt}"
AUDIT_PROMPT="${SVLR_CANDIDATE_AUDIT_PROMPT_FILE:-$SCRIPT_DIR/config/rmbench_candidate_audit_prompt.txt}"
INSTANCE_ID="${SVLR_INSTANCE_ID:-default}"
ROBOT_PORT="${SVLR_ROBOT_PORT:-65500}"
GRADIO_PORT="${SVLR_GRADIO_PORT:-7860}"
RUNTIME_DIR="${SVLR_RUNTIME_DIR:-/tmp/svlr-rmbench/$INSTANCE_ID/svlr}"

mkdir -p \
  "$RUNTIME_DIR/tmp" \
  "$RUNTIME_DIR/gradio" \
  "$RUNTIME_DIR/perception_inputs" \
  "$RUNTIME_DIR/perception_lab"
export TMPDIR="${SVLR_TMPDIR:-$RUNTIME_DIR/tmp}"
export GRADIO_TEMP_DIR="${SVLR_GRADIO_TEMP_DIR:-$RUNTIME_DIR/gradio}"
export SVLR_PERCEPTION_OVERLAY_DEBUG_PATH="${SVLR_PERCEPTION_OVERLAY_DEBUG_PATH:-$RUNTIME_DIR/last_perception_overlay.png}"
export SVLR_PERCEPTION_INPUT_DEBUG_DIR="${SVLR_PERCEPTION_INPUT_DEBUG_DIR:-$RUNTIME_DIR/perception_inputs}"
export SVLR_PERCEPTION_LABO_DIR="${SVLR_PERCEPTION_LABO_DIR:-$RUNTIME_DIR/perception_lab}"

echo "[SVLR instance] id=$INSTANCE_ID robot_port=$ROBOT_PORT gradio_port=$GRADIO_PORT runtime=$RUNTIME_DIR"

if command -v fuser >/dev/null 2>&1 && fuser -s "${GRADIO_PORT}/tcp"; then
  echo "Port ${GRADIO_PORT} is already in use. Stop the matching SVLR instance before re-running." >&2
  exit 1
fi

cd -- "$SCRIPT_DIR"

# Unbuffered stdout is part of the validation trace contract: tee must retain
# the final raw VLM/LLM output even when the long-lived server is stopped after
# RMBench has emitted its verdict.
python -u main.py \
  --robot_name RMBENCH \
  --http_server 127.0.0.1 \
  --port "$ROBOT_PORT" \
  --gradio-port "$GRADIO_PORT" \
  --llm_provider Ollama \
  --llm_name qwen3.5:27b \
  --vlm_provider Ollama \
  --vlm_name qwen3.5:27b \
  --vlm_object_preset rmbench \
  --disable-startup-init-pose \
  --segmentation-backend "${SVLR_SEGMENTATION_BACKEND:-grounded_sam2}" \
  --grounded-sam2-repo-path "$GSAM2_REPO" \
  --grounded-sam2-sam2-checkpoint "${SVLR_SAM2_CHECKPOINT:-$GSAM2_REPO/checkpoints/sam2.1_hiera_large.pt}" \
  --grounded-sam2-sam2-config "${SVLR_SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}" \
  --grounded-sam2-grounding-dino-config "${SVLR_GROUNDING_DINO_CONFIG:-$GSAM2_REPO/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py}" \
  --grounded-sam2-grounding-dino-checkpoint "${SVLR_GROUNDING_DINO_CHECKPOINT:-$GSAM2_REPO/gdino_checkpoints/groundingdino_swint_ogc.pth}" \
  --grounded-sam2-box-threshold "${SVLR_GROUNDED_SAM2_BOX_THRESHOLD:-0.25}" \
  --grounded-sam2-text-threshold "${SVLR_GROUNDED_SAM2_TEXT_THRESHOLD:-0.20}" \
  --enable-depth-mask-validation \
  --depth-mask-outlier-threshold-m "${SVLR_DEPTH_MASK_OUTLIER_THRESHOLD_M:-0.02}" \
  --enable-candidate-vlm-refinement \
  --candidate-grounding-query-mode "${SVLR_CANDIDATE_GROUNDING_QUERY_MODE:-combined}" \
  --candidate-refinement-prompt-file "$REGION_PROMPT" \
  --candidate-context-prompt-file "$CONTEXT_PROMPT" \
  --candidate-audit-prompt-file "$AUDIT_PROMPT" \
  --separate-nested-candidates \
  --enable-scene-graph \
  --scene-graph-near-distance-m "${SVLR_SCENE_GRAPH_NEAR_DISTANCE_M:-0.16}" \
  --scene-graph-max-relations-per-entity "${SVLR_SCENE_GRAPH_MAX_RELATIONS_PER_ENTITY:-12}" \
  --debug-rgbd-perception \
  "$@"
