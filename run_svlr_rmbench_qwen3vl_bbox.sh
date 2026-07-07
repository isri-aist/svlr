#!/usr/bin/env bash
set -euo pipefail

# Keep SAM2 importable if Grounded-SAM-2 is not installed globally.
export PYTHONPATH="$HOME/Documents/Grounded-SAM-2:$HOME/Documents/Grounded-SAM-2/grounding_dino:${PYTHONPATH:-}"

python main.py \
  --robot_name RMBENCH \
  --http_server 127.0.0.1 \
  --port 65500 \
  --llm_provider Ollama \
  --llm_name qwen3.5:2b \
  --vlm_provider Ollama \
  --vlm_name qwen3.5:9b \
  --vlm_object_preset rmbench \
  --disable-startup-init-pose \
  --segmentation-backend qwen3_vl_sam2 \
  --grounded-sam2-repo-path "$HOME/Documents/Grounded-SAM-2" \
  --grounded-sam2-sam2-checkpoint "$HOME/Documents/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt" \
  --grounded-sam2-sam2-config configs/sam2.1/sam2.1_hiera_l.yaml \
  --qwen3-vl-bbox-provider ollama \
  --qwen3-vl-bbox-model "${SVLR_QWEN3_VL_MODEL:-qwen3-vl:8b}" \
  --qwen3-vl-bbox-ollama-url "${SVLR_QWEN3_VL_OLLAMA_URL:-http://127.0.0.1:11434}" \
  --qwen3-vl-bbox-coordinate-mode qwen_relative_1000 \
  --debug-rgbd-perception
