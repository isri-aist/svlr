#!/usr/bin/env bash
# Run SVLR on an SO-100 arm through lerobot_webserver.py, started on the robot
# computer (see "Webserver controller" in README.md).
# Usage: SVLR_HTTP_SERVER=<robot-ip> ./run_svlr_so100.sh [main.py args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HTTP_SERVER="${SVLR_HTTP_SERVER:?Set SVLR_HTTP_SERVER to the robot server address}"

cd -- "$SCRIPT_DIR"
python -u main.py \
    --robot_name SO100 \
    --http_server "${HTTP_SERVER}" \
    --port "${SVLR_ROBOT_PORT:-8000}" \
    "$@"
