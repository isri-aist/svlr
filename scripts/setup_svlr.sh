#!/usr/bin/env bash
set -euo pipefail

# One-shot setup helper for the SVLR side of the RMBench bridge.
# Run this inside the Python environment that will launch SVLR.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GSAM2_REPO="third_party/Grounded-SAM-2"

cd "$ROOT_DIR"

if [ ! -f "$GSAM2_REPO/checkpoints/sam2.1_hiera_large.pt" ]; then
  echo "[SVLR setup] downloading SAM2 checkpoints"
  (cd "$GSAM2_REPO/checkpoints" && bash download_ckpts.sh)
else
  echo "[SVLR setup] SAM2 checkpoint already present"
fi

if [ ! -f "$GSAM2_REPO/gdino_checkpoints/groundingdino_swint_ogc.pth" ]; then
  echo "[SVLR setup] downloading GroundingDINO checkpoint"
  (cd "$GSAM2_REPO/gdino_checkpoints" && bash download_ckpts.sh)
else
  echo "[SVLR setup] GroundingDINO checkpoint already present"
fi

if ! command -v ollama >/dev/null 2>&1; then
    echo "[SVLR setup] WARNING: ollama command not found. Installing Ollama..."
    mkdir -p "$ROOT_DIR/vendor" && cd "$ROOT_DIR/vendor" && curl -fsSL 'https://ollama.com/download/ollama-linux-amd64.tar.zst?version=0.40.15' -o ollama.tgz && tar -xf ollama.tgz
    echo "[SVLR setup] Ollama installed to $ROOT_DIR/vendor/ollama"
    export PATH="$ROOT_DIR/vendor/bin:$PATH" 
else
    echo "[SVLR setup] Ollama found"
fi

# Pull only missing models: keeps the tested build and works offline.
# qwen3-vl:8b is only used by --segmentation-backend qwen3_vl_sam2 (bbox grounding).
for model in qwen3-vl:8b qwen3.5:27b qwen3.8:27b-q4_K_M; do
    if ollama show "$model" >/dev/null 2>&1; then
        echo "[SVLR setup] $model already present"
    else
        ollama pull "$model"
    fi
done
# ollama pull qwen3.8:27b-instruct-q4_K_M

cat <<EOF

[SVLR setup] done.

Start SVLR with:
  cd "$ROOT_DIR"
  SVLR_SEGMENTATION_USE_VLM_IMAGE=1 SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench.sh

Grounded-SAM-2 path:
  $GSAM2_REPO
EOF
