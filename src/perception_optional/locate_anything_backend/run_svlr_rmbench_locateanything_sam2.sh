#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR"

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
  --segmentation-backend locateanything_sam2 \
  --locateanything-provider http \
  --locateanything-server-url "${SVLR_LOCATEANYTHING_SERVER_URL:-http://127.0.0.1:7869}" \
  --locateanything-mask-backend sam2 \
  --grounded-sam2-repo-path "${SVLR_GROUNDED_SAM2_REPO:-$HOME/Documents/Grounded-SAM-2}" \
  --grounded-sam2-sam2-checkpoint "${SVLR_SAM2_CHECKPOINT:-$HOME/Documents/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt}" \
  --grounded-sam2-sam2-config "${SVLR_SAM2_CONFIG:-configs/sam2.1/sam2.1_hiera_l.yaml}" \
  --enable-depth-mask-validation \
  --enable-scene-graph \
  --debug-rgbd-perception
