#!/usr/bin/env bash
# Run SVLR on a Franka Panda through its robot server
# (webserver/pixi_panda_ros2/crisp_panda_webserver.py).
# Usage: SVLR_HTTP_SERVER=<robot-ip> ./run_svlr_panda.sh [main.py args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HTTP_SERVER="${SVLR_HTTP_SERVER:?Set SVLR_HTTP_SERVER to the robot server address}"

cd -- "$SCRIPT_DIR"
python -u main.py \
    --robot_name PANDA \
    --http_server "${HTTP_SERVER}" \
    --port "${SVLR_ROBOT_PORT:-65500}" \
    "$@"
