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
  --segmentation-backend qwen3_vl_sam3 \
  --qwen3-vl-bbox-provider ollama \
  --qwen3-vl-bbox-model "${SVLR_QWEN3_VL_MODEL:-qwen3-vl:8b}" \
  --qwen3-vl-bbox-ollama-url "${SVLR_QWEN3_VL_OLLAMA_URL:-http://127.0.0.1:11434}" \
  --qwen3-vl-bbox-coordinate-mode qwen_relative_1000 \
  --sam3-provider http \
  --sam3-server-url "${SVLR_SAM3_SERVER_URL:-http://127.0.0.1:7868}" \
  --enable-depth-mask-validation \
  --enable-scene-graph \
  --debug-rgbd-perception
