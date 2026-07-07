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
  --segmentation-backend locateanything_sam3 \
  --locateanything-provider http \
  --locateanything-server-url "${SVLR_LOCATEANYTHING_SERVER_URL:-http://127.0.0.1:7869}" \
  --locateanything-mask-backend sam3 \
  --sam3-provider http \
  --sam3-server-url "${SVLR_SAM3_SERVER_URL:-http://127.0.0.1:7868}" \
  --enable-depth-mask-validation \
  --enable-scene-graph \
  --debug-rgbd-perception
