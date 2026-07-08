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
GSAM2_REPO="${SVLR_GROUNDED_SAM2_REPO:-$HOME/Documents/Grounded-SAM-2}"

python main.py \
  --robot_name RMBENCH \
  --http_server 127.0.0.1 \
  --port 65500 \
  --llm_provider Ollama \
  --llm_name qwen3.5:4b \
  --vlm_provider Ollama \
  --vlm_name qwen3-vl:8b \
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
  --enable-scene-graph \
  --scene-graph-near-distance-m "${SVLR_SCENE_GRAPH_NEAR_DISTANCE_M:-0.16}" \
  --scene-graph-max-relations-per-entity "${SVLR_SCENE_GRAPH_MAX_RELATIONS_PER_ENTITY:-12}" \
  --debug-rgbd-perception \
  "$@"
