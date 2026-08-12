#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: run_svlr_and_rmbench.sh <task_name>

Start the matching SVLR task launcher and RMBench evaluation together.

Examples:
  ./run_svlr_and_rmbench.sh swap_blocks
  EPISODE_NUM=10 ./run_svlr_and_rmbench.sh cover_blocks
  RMBENCH_ROOT="$HOME/RMBench_SVLR" \
    SVLR_RMBENCH_MAX_CYCLES=4 \
    ./run_svlr_and_rmbench.sh blocks_ranking_try

Optional environment variables:
  RMBENCH_ROOT                 RMBench checkout to execute
                               (default: benchmark/RMBENCH submodule).
  RMBENCH_SEED                 Evaluation seed (default: 0).
  RMBENCH_TASK_CONFIG          RMBench task config (default: demo_clean_franka).
  EPISODE_NUM                  Number of episodes (default: 1).
  RENDER_FREQ                  RMBench render frequency (default: 1).
  RMBENCH_PYTHON               Optional preinstalled RMBench Python interpreter.
  SIM_HOME_CONTROLLED          Pre-VLM xyz/quaternion/gripper home pose
                               (default: 0,-0.15,1.4,0.5,-0.5,0.5,0.5,1.0).
  SVLR_RMBENCH_MAX_CYCLES      VLM/LLM/action cycles per episode (default: 1).
                               Values above 1 enable closed-loop replanning.
  SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS
                               Maximum wait for one action batch (default: 300).
  SVLR_START_TIMEOUT_SECONDS   Gradio startup timeout (default: 300).
  SVLR_LOG                     SVLR output log path
                               (default: <runtime>/svlr.log).
  RMBENCH_LOG                  RMBench output log path
                               (default: <runtime>/rmbench.log).
  SVLR_RMBENCH_DRY_RUN=1       Resolve and print launchers without starting them.
EOF
}

if [[ $# -ne 1 ]]; then
  usage >&2
  exit 2
fi

TASK_NAME="$1"
if [[ ! "$TASK_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "Invalid task name: $TASK_NAME" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SVLR_LAUNCHER="$SCRIPT_DIR/run_svlr_${TASK_NAME}.sh"

if [[ ! -f "$SVLR_LAUNCHER" ]]; then
  echo "No SVLR launcher found for task '$TASK_NAME'." >&2
  echo "Expected: $SVLR_LAUNCHER" >&2
  exit 2
fi

RMBENCH_ROOT="${RMBENCH_ROOT:-$SCRIPT_DIR/benchmark/RMBENCH}"
if [[ ! -d "$RMBENCH_ROOT" ]]; then
  echo "RMBench checkout not found: $RMBENCH_ROOT" >&2
  exit 2
fi
RMBENCH_ROOT="$(cd -- "$RMBENCH_ROOT" && pwd)"
RMBENCH_EVALUATOR="$RMBENCH_ROOT/script/eval_svlr.py"
RMBENCH_POLICY_CONFIG="$RMBENCH_ROOT/policy/SVLR/deploy_policy.yml"
for required_path in \
  "$RMBENCH_ROOT/pixi.toml" \
  "$RMBENCH_EVALUATOR" \
  "$RMBENCH_POLICY_CONFIG" \
  "$RMBENCH_ROOT/description/task_instruction/$TASK_NAME.json"
do
  if [[ ! -f "$required_path" ]]; then
    echo "RMBench file not found: $required_path" >&2
    echo "Set RMBENCH_ROOT to a complete RMBench checkout." >&2
    exit 2
  fi
done

# Launchers declare ports either literally ("7864") or as an overridable
# default ("${SVLR_GRADIO_PORT:-7864}"); accept both spellings.
read_launcher_port() {
  local var_name="$1"
  local pattern='^export '"$var_name"'="(\$\{'"$var_name"':-)?([0-9]+)\}?"$'
  sed -nE "s/$pattern/\2/p" "$SVLR_LAUNCHER" | head -n 1
}

GRADIO_PORT="${SVLR_GRADIO_PORT:-}"
if [[ -z "$GRADIO_PORT" ]]; then
  GRADIO_PORT="$(read_launcher_port SVLR_GRADIO_PORT)"
fi
if [[ ! "$GRADIO_PORT" =~ ^[0-9]+$ ]]; then
  echo "Could not read SVLR_GRADIO_PORT from $SVLR_LAUNCHER" >&2
  exit 2
fi

ROBOT_PORT="${SVLR_ROBOT_PORT:-}"
if [[ -z "$ROBOT_PORT" ]]; then
  ROBOT_PORT="$(read_launcher_port SVLR_ROBOT_PORT)"
fi
if [[ ! "$ROBOT_PORT" =~ ^[0-9]+$ ]]; then
  echo "Could not read SVLR_ROBOT_PORT from $SVLR_LAUNCHER" >&2
  exit 2
fi

RMBENCH_SEED="${RMBENCH_SEED:-0}"
RMBENCH_TASK_CONFIG="${RMBENCH_TASK_CONFIG:-demo_clean_franka}"
EPISODE_COUNT="${EPISODE_NUM:-1}"
RMBENCH_RENDER_FREQ="${RENDER_FREQ:-1}"
SIM_HOME_CONTROLLED="${SIM_HOME_CONTROLLED:-0,-0.15,1.4,0.5,-0.5,0.5,0.5,1.0}"
export SVLR_RMBENCH_MAX_CYCLES="${SVLR_RMBENCH_MAX_CYCLES:-1}"
export SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS="${SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS:-300}"
if [[ ! "$RMBENCH_SEED" =~ ^[0-9]+$ ]]; then
  echo "RMBENCH_SEED must be a non-negative integer." >&2
  exit 2
fi
if [[ ! "$RMBENCH_TASK_CONFIG" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "RMBENCH_TASK_CONFIG contains invalid characters." >&2
  exit 2
fi
if [[ ! "$EPISODE_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "EPISODE_NUM must be a positive integer." >&2
  exit 2
fi
if [[ ! "$RMBENCH_RENDER_FREQ" =~ ^[0-9][0-9]*$ ]]; then
  echo "RENDER_FREQ must be a positive integer." >&2
  exit 2
fi
if [[ ! "$SVLR_RMBENCH_MAX_CYCLES" =~ ^[1-9][0-9]*$ ]]; then
  echo "SVLR_RMBENCH_MAX_CYCLES must be a positive integer." >&2
  exit 2
fi
if [[ ! "$SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ \
      || ! "$SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS" =~ [1-9] ]]; then
  echo "SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS must be a positive number." >&2
  exit 2
fi

RUN_STAMP="$(date +%Y%m%dT%H%M%S)"
RUN_NAME="${TASK_NAME}_${EPISODE_COUNT}ep_${SVLR_RMBENCH_MAX_CYCLES}cycles_${RUN_STAMP}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/svlr-rmbench}"
RMBENCH_RUNTIME_DIR="${RMBENCH_RUNTIME_DIR:-$OUTPUT_DIR/$TASK_NAME/rmbench/$RUN_NAME}"
RMBENCH_TMP_DIR="$RMBENCH_RUNTIME_DIR/tmp"
RMBENCH_DEBUG_DIR="$RMBENCH_RUNTIME_DIR/debug_images"
RMBENCH_EVAL_DIR="$RMBENCH_RUNTIME_DIR/eval_result"
SVLR_LOG="${SVLR_LOG:-$RMBENCH_RUNTIME_DIR/svlr.log}"
RMBENCH_LOG="${RMBENCH_LOG:-$RMBENCH_RUNTIME_DIR/rmbench.log}"

if [[ -n "${RMBENCH_PYTHON:-}" ]]; then
  if [[ ! -x "$RMBENCH_PYTHON" ]]; then
    echo "RMBENCH_PYTHON is not executable: $RMBENCH_PYTHON" >&2
    exit 2
  fi
  RMBENCH_PYTHON_COMMAND=("$RMBENCH_PYTHON")
  RMBENCH_ENV_ASSIGNMENTS=("PATH=${RMBENCH_PYTHON%/*}:$PATH")
else
  RMBENCH_PYTHON_COMMAND=(pixi run -e svlr python)
  RMBENCH_ENV_ASSIGNMENTS=()
fi

RMBENCH_COMMAND=(
  env -u CUDA_VISIBLE_DEVICES
  "${RMBENCH_ENV_ASSIGNMENTS[@]}"
  PYTHONUNBUFFERED=1
  "TMPDIR=$RMBENCH_TMP_DIR"
  "SIM_HOME_CONTROLLED=$SIM_HOME_CONTROLLED"
  "${RMBENCH_PYTHON_COMMAND[@]}"
  script/eval_svlr.py
  --config policy/SVLR/deploy_policy.yml
  --overrides
  --task_name "$TASK_NAME"
  --task_config "$RMBENCH_TASK_CONFIG"
  --policy_name SVLR
  --ckpt_setting "$RUN_NAME"
  --seed "$RMBENCH_SEED"
  --instruction_type unseen
  --episode_num "$EPISODE_COUNT"
  --sim_port "$ROBOT_PORT"
  --svlr_url "http://127.0.0.1:$GRADIO_PORT"
  --sim_debug_dir "$RMBENCH_DEBUG_DIR"
  --eval_output_dir "$RMBENCH_EVAL_DIR"
  --sim_camera_key right_camera
  --sim_vlm_camera_shader_dir minimal
  --sim_save_debug_images true
  --sim_drive true
  --sim_home true
  --sim_arm right
  --sim_mirror_single_arm auto
  --sim_keep_alive_after_actions false
  --render_freq "$RMBENCH_RENDER_FREQ"
  --skip_expert_check true
)

echo "[unified launcher] task=$TASK_NAME"
echo "[unified launcher] SVLR=$SVLR_LAUNCHER"
echo "[unified launcher] RMBench=$RMBENCH_ROOT"
echo "[unified launcher] evaluator=$RMBENCH_EVALUATOR"
echo "[unified launcher] sim_port=$ROBOT_PORT seed=$RMBENCH_SEED episodes=$EPISODE_COUNT"
echo "[unified launcher] max_cycles=$SVLR_RMBENCH_MAX_CYCLES batch_timeout=${SVLR_RMBENCH_BATCH_TIMEOUT_SECONDS}s"
echo "[unified launcher] sim_home_controlled=$SIM_HOME_CONTROLLED"
echo "[unified launcher] Gradio=http://127.0.0.1:$GRADIO_PORT"
echo "[unified launcher] SVLR log=$SVLR_LOG"
echo "[unified launcher] RMBench log=$RMBENCH_LOG"

if [[ "${SVLR_RMBENCH_DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

START_TIMEOUT="${SVLR_START_TIMEOUT_SECONDS:-300}"
if [[ ! "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  echo "SVLR_START_TIMEOUT_SECONDS must be a positive integer." >&2
  exit 2
fi

SVLR_PID=""
RMBENCH_PID=""
SVLR_PROCESS_GROUP=false
RMBENCH_PROCESS_GROUP=false

process_is_alive() {
  local pid="$1"
  local use_group="${2:-false}"
  if [[ -z "$pid" ]]; then
    return 1
  fi
  if [[ "$use_group" == "true" ]]; then
    kill -0 -- "-$pid" 2>/dev/null
  else
    kill -0 "$pid" 2>/dev/null
  fi
}

terminate_process() {
  local pid="$1"
  local use_group="$2"
  local attempt

  if ! process_is_alive "$pid" "$use_group"; then
    return
  fi

  if [[ "$use_group" == "true" ]]; then
    kill -TERM -- "-$pid" 2>/dev/null || true
  else
    kill -TERM "$pid" 2>/dev/null || true
  fi

  for attempt in {1..50}; do
    if ! process_is_alive "$pid" "$use_group"; then
      return
    fi
    sleep 0.1
  done

  if [[ "$use_group" == "true" ]]; then
    kill -KILL -- "-$pid" 2>/dev/null || true
  else
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  local status=$?
  trap - EXIT INT TERM

  terminate_process "$RMBENCH_PID" "$RMBENCH_PROCESS_GROUP"
  terminate_process "$SVLR_PID" "$SVLR_PROCESS_GROUP"
  [[ -z "$RMBENCH_PID" ]] || wait "$RMBENCH_PID" 2>/dev/null || true
  [[ -z "$SVLR_PID" ]] || wait "$SVLR_PID" 2>/dev/null || true
  return "$status"
}

on_signal() {
  exit 130
}

trap cleanup EXIT
trap on_signal INT TERM

mkdir -p \
  "$RMBENCH_TMP_DIR" \
  "$RMBENCH_DEBUG_DIR" \
  "$RMBENCH_EVAL_DIR"
mkdir -p \
  "$(dirname -- "$SVLR_LOG")" \
  "$(dirname -- "$RMBENCH_LOG")"

# Start each run with fresh logs even when custom log paths are reused.
: >"$SVLR_LOG"
: >"$RMBENCH_LOG"

start_rmbench() {
  if command -v setsid >/dev/null 2>&1; then
    setsid bash -c '
      rmbench_root="$1"
      log_file="$2"
      shift 2
      cd -- "$rmbench_root"
      "$@" \
        > >(sed -u "s/^/[RMBENCH] /" | tee -a "$log_file") \
        2> >(sed -u "s/^/[RMBENCH] /" | tee -a "$log_file" >&2)
    ' bash "$RMBENCH_ROOT" "$RMBENCH_LOG" "${RMBENCH_COMMAND[@]}" &
    RMBENCH_PID=$!
    RMBENCH_PROCESS_GROUP=true
    return
  fi

  (
    cd -- "$RMBENCH_ROOT"
    "${RMBENCH_COMMAND[@]}" \
      > >(sed -u "s/^/[RMBENCH] /" | tee -a "$RMBENCH_LOG") \
      2> >(sed -u "s/^/[RMBENCH] /" | tee -a "$RMBENCH_LOG" >&2)
  ) &
  RMBENCH_PID=$!
}

if command -v setsid >/dev/null 2>&1; then
  setsid bash -c '
    svlr_launcher="$1"
    log_file="$2"
    bash "$svlr_launcher" \
      > >(sed -u "s/^/[SVLR] /" | tee -a "$log_file") \
      2> >(sed -u "s/^/[SVLR] /" | tee -a "$log_file" >&2)
  ' bash "$SVLR_LAUNCHER" "$SVLR_LOG" &
  SVLR_PID=$!
  SVLR_PROCESS_GROUP=true
else
  bash "$SVLR_LAUNCHER" \
    > >(sed -u "s/^/[SVLR] /" | tee -a "$SVLR_LOG") \
    2> >(sed -u "s/^/[SVLR] /" | tee -a "$SVLR_LOG" >&2) &
  SVLR_PID=$!
fi

start_rmbench

echo "[unified launcher] started SVLR pid=$SVLR_PID and RMBench pid=$RMBENCH_PID"

gradio_is_ready() {
  if command -v curl >/dev/null 2>&1; then
    curl --fail --silent --show-error --max-time 1 \
      "http://127.0.0.1:$GRADIO_PORT/" >/dev/null 2>&1
    return
  fi

  (exec 3<>"/dev/tcp/127.0.0.1/$GRADIO_PORT") 2>/dev/null
}

deadline=$((SECONDS + START_TIMEOUT))
while ! gradio_is_ready; do
  if ! process_is_alive "$SVLR_PID"; then
    set +e
    wait "$SVLR_PID"
    svlr_status=$?
    set -e
    SVLR_PID=""
    echo "SVLR exited before Gradio became ready (status=$svlr_status)." >&2
    if (( svlr_status == 0 )); then
      exit 1
    fi
    exit "$svlr_status"
  fi
  if ! process_is_alive "$RMBENCH_PID"; then
    set +e
    wait "$RMBENCH_PID"
    rmbench_status=$?
    set -e
    RMBENCH_PID=""
    echo "RMBench exited before SVLR became ready (status=$rmbench_status)." >&2
    exit "$rmbench_status"
  fi
  if (( SECONDS >= deadline )); then
    echo "SVLR did not become ready within ${START_TIMEOUT}s." >&2
    exit 1
  fi
  sleep 1
done

echo "[unified launcher] SVLR Gradio is ready; RMBench evaluation is running"

set +e
wait "$RMBENCH_PID"
rmbench_status=$?
set -e
RMBENCH_PID=""

echo "[unified launcher] RMBench exited with status=$rmbench_status"
exit "$rmbench_status"
