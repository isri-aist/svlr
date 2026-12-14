#!/usr/bin/env bash
# Run SVLR on a UR10 through a ROS controller that listens on the actions topic
# and reports the end of each action (see "ROS controller" in README.md).
# Usage: ./run_svlr_ur10.sh [main.py args...]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

cd -- "$SCRIPT_DIR"
python -u main.py \
    --robot_name UR10 \
    --ros_publisher "${SVLR_ROS_PUBLISHER:-/svlr/actions}" \
    --ros_subscriber "${SVLR_ROS_SUBSCRIBER:-/svlr/end_action}" \
    --camera_topic "${SVLR_CAMERA_TOPIC:-/camera/camera/color/image_raw}" \
    "$@"
