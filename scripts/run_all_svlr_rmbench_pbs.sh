#!/usr/bin/env bash
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -P gae50891
#PBS -J 1-9
#PBS -v USE_SSH=1

set -eo pipefail

cd "${PBS_O_WORKDIR}"

source /etc/profile.d/modules.sh
module load cuda/12.2/12.2.2

# Some cluster bashrc files reference unset guard variables.
# Source it before enabling nounset.
set +u
source ~/.bashrc
set -u

# Convert from 1-based PBS index to 0-based bash index
IDX=$((PBS_ARRAY_INDEX - 1))

# Task list (must match #PBS -J range)
TASKS=(
  "battery_try"
  "blocks_ranking_try"
  "cover_blocks"
  "observe_and_pickup"
  "press_button"
  "put_back_block"
  "rearrange_blocks"
  "swap_blocks"
  "swap_T"
)

TASK_NAME="${TASKS[$IDX]}"

OUTPUT_DIR="/groups/gae50891/rdruon/SVLR_OUTPUT/"
EPISODE_NUM=50
RENDER_FREQ=0

# Per-array unique ports to avoid collisions when jobs share a node.
PORT_OFFSET=$((PBS_ARRAY_INDEX - 1))
export OLLAMA_HOST="127.0.0.1:$((11434 + PORT_OFFSET))"
export SVLR_OLLAMA_URL="http://${OLLAMA_HOST}"
export SVLR_QWEN3_VL_OLLAMA_URL="${SVLR_OLLAMA_URL}"
export SVLR_ROBOT_PORT="$((65100 + PORT_OFFSET))"
export SVLR_GRADIO_PORT="$((7910 + PORT_OFFSET))"

pixi run ollama serve > "ollama_${PBS_ARRAY_INDEX}.log" 2>&1 &
OLLAMA_PID=$!

cleanup() {
  kill "${OLLAMA_PID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

OUTPUT_DIR="${OUTPUT_DIR}" EPISODE_NUM="${EPISODE_NUM}" RENDER_FREQ="${RENDER_FREQ}" \
  pixi run bash run_svlr_and_rmbench.sh "${TASK_NAME}" \
  > "run_${TASK_NAME}.pbs.log" 2>&1
