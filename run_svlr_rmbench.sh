#!/bin/bash
set -euo pipefail

# Convenience launcher for using this SVLR checkout as the brain for RMBench.
# Start RMBench eval in another terminal after this Gradio app is listening.
# Uses the RMBENCH robot profile so sim coordinates/home/gripper are not mixed
# with the real Panda + RealSense calibration.

python main.py \
  --robot_name RMBENCH \
  --http_server 127.0.0.1 \
  --port 65500 \
  --llm_provider Ollama \
  --llm_name qwen3.5:2b \
  --vlm_provider Ollama \
  --vlm_name granite3.2-vision \
  --disable-startup-init-pose
