#!/bin/bash
set -euo pipefail

# Convenience launcher for using this SVLR checkout as the brain for RMBench.
# EdgeTAM tracking is disabled for RMBench because one-shot RGB-D perception is
# enough for the bridge and avoids CUDA instability in long Gradio video loops.
export SVLR_DISABLE_EDGETAM_TRACKING="${SVLR_DISABLE_EDGETAM_TRACKING:-1}"

python main.py   --robot_name RMBENCH   --http_server 127.0.0.1   --port 65500   --llm_provider Ollama   --llm_name qwen3.5:2b   --vlm_provider Ollama   --vlm_name qwen3.5:9b   --vlm_object_preset rmbench   --disable-startup-init-pose
