#!/usr/bin/env bash
set -euo pipefail

# One-shot setup helper for the SVLR side of the RMBench bridge.
# Run this inside the Python environment that will launch SVLR.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GSAM2_REPO="${SVLR_GROUNDED_SAM2_REPO:-$HOME/Documents/Grounded-SAM-2}"
PULL_OLLAMA_MODELS="${SVLR_SETUP_PULL_OLLAMA:-0}"

cd "$ROOT_DIR"

echo "[SVLR setup] installing Python requirements"
"$PYTHON_BIN" -m pip install -r requirements.txt

if [ ! -d "$GSAM2_REPO/.git" ]; then
  echo "[SVLR setup] cloning Grounded-SAM-2 into $GSAM2_REPO"
  mkdir -p "$(dirname "$GSAM2_REPO")"
  git clone https://github.com/IDEA-Research/Grounded-SAM-2.git "$GSAM2_REPO"
else
  echo "[SVLR setup] Grounded-SAM-2 already exists at $GSAM2_REPO"
fi

echo "[SVLR setup] installing Grounded-SAM-2"
"$PYTHON_BIN" -m pip install -e "$GSAM2_REPO"
"$PYTHON_BIN" -m pip install --no-build-isolation -e "$GSAM2_REPO/grounding_dino"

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

if command -v ollama >/dev/null 2>&1; then
  echo "[SVLR setup] Ollama found"
  if [ "$PULL_OLLAMA_MODELS" = "1" ]; then
    ollama pull qwen3-vl:8b
    ollama pull qwen3.5:4b
  else
    echo "[SVLR setup] not pulling Ollama models automatically"
    echo "             set SVLR_SETUP_PULL_OLLAMA=1 to pull qwen3-vl:8b and qwen3.5:4b"
  fi
else
  echo "[SVLR setup] WARNING: ollama command not found. Install Ollama before running SVLR."
fi

echo "[SVLR setup] validating local Python files"
"$PYTHON_BIN" -m py_compile main.py control_loop.py src/vlm.py actions/RMBENCH_actions.py

cat <<EOF

[SVLR setup] done.

Start SVLR with:
  cd "$ROOT_DIR"
  SVLR_SEGMENTATION_USE_VLM_IMAGE=1 SVLR_DEBUG_BBOX=1 bash run_svlr_rmbench.sh

Grounded-SAM-2 path:
  $GSAM2_REPO
EOF
