"""Exercise a robot server the way SVLR does, without starting SVLR.

    pixi run serve          # terminal 1
    pixi run smoke          # terminal 2

Run it against your own server before wiring SVLR up: it checks the parts of
../ROBOT_SERVER_API.md that a browser cannot, and points at the specific rule
that was broken when something fails.
"""

from __future__ import annotations

import argparse
import base64
import math
import sys
import time
from io import BytesIO

import numpy as np
import requests

failures: list[str] = []


def check(condition: bool, message: str) -> bool:
    print(f"  {'ok  ' if condition else 'FAIL'}  {message}")
    if not condition:
        failures.append(message)
    return condition


def check_robot_pose(base_url: str) -> None:
    print("GET /robot_pose")
    pose = requests.get(f"{base_url}/robot_pose", timeout=1.0).json().get("pose")
    if not check(isinstance(pose, list), "pose is a list"):
        return
    check(len(pose) == 7, f"pose has 7 values [x,y,z,qx,qy,qz,qw] (got {len(pose)})")
    check(
        all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose),
        "every pose value is finite",
    )
    if len(pose) == 7:
        norm = math.sqrt(sum(float(v) ** 2 for v in pose[3:7]))
        check(abs(norm - 1.0) < 1e-3, f"quaternion is normalised (|q| = {norm:.4f})")


def check_action_cycle(base_url: str, timeout_s: float) -> None:
    print("POST /send_action -> GET /end_action -> POST /reset_end_action")
    requests.post(f"{base_url}/reset_end_action", timeout=1.0).raise_for_status()
    before = (
        requests.get(f"{base_url}/end_action", timeout=1.0).json().get("end_action")
    )
    check(before is False, "end_action is false after reset")

    # Quaternion is wxyz in a command, xyzw in /robot_pose.
    action = {
        "pos_end_effector": [0.35, 0.0, 0.58, 1.0, 0.0, 0.0, 0.0],
        "gripper": 0.08,
    }
    sent_at = time.monotonic()
    response = requests.post(f"{base_url}/send_action", json=action, timeout=1.0)
    check(response.ok, f"/send_action answered {response.status_code}")
    check(
        time.monotonic() - sent_at < 1.0,
        "/send_action returned without waiting for the motion",
    )

    deadline = time.monotonic() + timeout_s
    completed = False
    while time.monotonic() < deadline:
        if requests.get(f"{base_url}/end_action", timeout=1.0).json().get("end_action"):
            completed = True
            break
        time.sleep(0.1)
    check(completed, f"end_action turned true within {timeout_s:.0f}s")
    requests.post(f"{base_url}/reset_end_action", timeout=1.0).raise_for_status()


def check_camera(base_url: str) -> None:
    print("GET /camera/rgbd")
    import cv2 as cv

    data = requests.get(f"{base_url}/camera/rgbd", timeout=10.0).json()
    check(data.get("ok") is not False, "payload is not ok=false")

    jpg_b64 = data.get("color_bgr_jpeg_b64") or data.get("rgb_jpeg_b64")
    if not check(bool(jpg_b64), "colour JPEG is present"):
        return
    color = cv.imdecode(
        np.frombuffer(base64.b64decode(jpg_b64), np.uint8), cv.IMREAD_COLOR
    )
    if not check(color is not None, "colour JPEG decodes"):
        return
    height, width = color.shape[:2]
    print(f"        colour {width}x{height}")

    depth_b64 = data.get("depth_npy_b64")
    if depth_b64:
        depth = np.load(BytesIO(base64.b64decode(depth_b64)), allow_pickle=False)
        check(depth.ndim == 2, f"depth is HxW (got {depth.shape})")
        check(
            depth.shape[:2] == (height, width),
            "depth resolution matches the colour image",
        )
        valid = depth[np.isfinite(depth) & (depth > 0)]
        if valid.size:
            median = float(np.median(valid))
            print(f"        depth median {median:.3f}")
            check(
                median < 10.0,
                f"depth is in metres, not millimetres (median {median:.3f})",
            )
        else:
            check(False, "depth has at least one positive finite value")
    else:
        print(
            "  --    no depth: the geometry pipeline needs --use_depth_camera elsewhere"
        )

    intrinsics = data.get("intrinsics") or {}
    if check(bool(intrinsics), "intrinsics are present"):
        fx, fy = float(intrinsics.get("fx", 0)), float(intrinsics.get("fy", 0))
        check(
            fx > 1.0 and fy > 1.0,
            f"fx/fy look like real focal lengths in pixels (fx={fx}, fy={fy})",
        )


def check_status(base_url: str) -> None:
    print("GET /status")
    status = requests.get(f"{base_url}/status", timeout=1.0).json()
    check(isinstance(status, dict), "status is a JSON object")
    if isinstance(status, dict) and "episode_id" in status:
        check(
            isinstance(status["episode_id"], int), "episode_id is an int when published"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test an SVLR robot server")
    parser.add_argument("--base-url", default="http://127.0.0.1:65500")
    parser.add_argument(
        "--action-timeout",
        type=float,
        default=30.0,
        help="seconds to wait for end_action (default: 30)",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    print(f"Testing {base_url}\n")
    try:
        check_robot_pose(base_url)
        check_action_cycle(base_url, args.action_timeout)
        check_camera(base_url)
        check_status(base_url)
    except requests.RequestException as exc:
        print(f"\nTransport error: {type(exc).__name__}: {exc}")
        return 2

    print()
    if failures:
        print(f"{len(failures)} check(s) failed:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
