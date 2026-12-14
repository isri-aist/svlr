"""Noop SVLR robot server — a runnable skeleton of the HTTP API.

Implements every endpoint of ../ROBOT_SERVER_API.md with the hardware calls
replaced by no-ops:

  * motion        -> the commanded pose is stored and echoed back as "measured"
  * gripper       -> the commanded width is stored
  * camera        -> a synthetic BGR gradient plus a flat depth plane

That is enough to run the whole SVLR stack end to end (perception, LLM planning,
action execution) without a robot, and it is the file to copy when bringing up a
new arm: replace the four methods marked NOOP in NoopRobotService and the API
contract is already satisfied.

Usage
-----
    pixi run serve                     # 0.0.0.0:65500
    pixi run serve --action-duration 0.5
    python noop_robot_server.py --port 8000 --width 1280 --height 720

Then point SVLR at it:

    pixi run python main.py --robot_name PANDA --http_server 127.0.0.1 --port 65500
"""

from __future__ import annotations

import argparse
import base64
import threading
import time
from io import BytesIO
from typing import Any

import cv2 as cv
import numpy as np
import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import JSONResponse

# Identity pose of the tool frame: 7 floats, quaternion xyzw (see /robot_pose).
DEFAULT_POSE = [0.35, 0.0, 0.58, 0.0, 0.0, 0.0, 1.0]


def command_pose_to_measured_pose(command_pose: Any) -> list[float] | None:
    """Convert a `pos_end_effector` command into a `/robot_pose` style pose.

    Commands carry the quaternion as wxyz, /robot_pose publishes xyzw. A real
    server does not need this function -- it reads the pose back from the robot.
    The noop server has no robot, so it performs the reorder by hand rather than
    echoing the command and quietly serving a rotated pose.
    """
    try:
        values = [float(v) for v in command_pose]
    except (TypeError, ValueError):
        return None
    if len(values) < 7:
        return None
    x, y, z = values[:3]
    w, qx, qy, qz = values[3:7]
    return [x, y, z, qx, qy, qz, w]


def normalize_gripper_width(value: Any, open_width_m: float) -> float | None:
    """Accept the gripper representations SVLR robot profiles can produce."""
    if value is None:
        return None
    if isinstance(value, bool):
        return open_width_m if value else 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"open", "opened"}:
            return open_width_m
        if text in {"close", "closed", "grasp"}:
            return 0.0
    try:
        width = float(value)
    except (TypeError, ValueError):
        return None
    if width > 1.0:  # millimetres
        width *= 0.001
    return float(min(max(width, 0.0), open_width_m))


def npy_b64(array: np.ndarray) -> str:
    """base64 of a numpy.save buffer -- the encoding the client decodes."""
    buffer = BytesIO()
    np.save(buffer, np.asarray(array, dtype=np.float32))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def jpeg_b64(image_bgr: np.ndarray, quality: int) -> str:
    ok, jpg = cv.imencode(
        ".jpg", image_bgr, [int(cv.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("failed to JPEG-encode the colour frame")
    return base64.b64encode(jpg.tobytes()).decode("ascii")


class NoopRobotService:
    """All server state, guarded by one lock."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()

        self.pose = list(DEFAULT_POSE)
        self.gripper_width_m = float(args.gripper_open_width)
        self.end_action = False
        self.busy = False
        self.action_count = 0
        self.last_action: dict[str, Any] | None = None
        self.last_error = ""
        self.started_at = time.time()
        self.stop_requested = False

    # -- POST /send_action ------------------------------------------------

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Accept one action and execute it in the background.

        Returning ok=false while busy is what tells SVLR the command was
        rejected; queuing it instead would let a second waypoint start before
        the first has settled.
        """
        with self.lock:
            if self.busy:
                return {
                    "ok": False,
                    "busy": True,
                    "detail": "robot is already executing an action",
                }
            self.busy = True
            self.end_action = False
            self.last_error = ""
            self.action_count += 1
            self.last_action = dict(action)

        threading.Thread(
            target=self.execute_action, args=(dict(action),), daemon=True
        ).start()
        return {"ok": True, "accepted": True, "end_action": False}

    def execute_action(self, action: dict[str, Any]) -> None:
        try:
            print(f"[noop] action: {action}", flush=True)
            self.execute_pose(action)
            self.execute_gripper(action)
        except Exception as exc:  # a hardware error must not wedge the server
            with self.lock:
                self.last_error = f"{type(exc).__name__}: {exc}"
            print(f"[noop] action failed: {self.last_error}", flush=True)
        finally:
            # end_action goes true only once motion AND gripper have settled.
            with self.lock:
                self.busy = False
                self.end_action = True

    def execute_pose(self, action: dict[str, Any]) -> None:
        """NOOP: replace with the real motion command + settling wait."""
        command = (
            action.get("pos_end_effector")
            or action.get("pose")
            or action.get("target_pose")
        )
        if command is None:
            return  # gripper-only action: the arm must not move

        pose = command_pose_to_measured_pose(command)
        if pose is None:
            raise ValueError(
                f"pos_end_effector must be 7 floats [x,y,z,qw,qx,qy,qz], got {command!r}"
            )

        time.sleep(max(0.0, float(self.args.action_duration)))
        with self.lock:
            self.pose = pose

    def execute_gripper(self, action: dict[str, Any]) -> None:
        """NOOP: replace with the real open/close + width settling wait."""
        width = normalize_gripper_width(
            action.get("gripper"), float(self.args.gripper_open_width)
        )
        if width is None:
            return

        time.sleep(max(0.0, float(self.args.gripper_duration)))
        with self.lock:
            self.gripper_width_m = width

    # -- GET /robot_pose, /end_action, /status ----------------------------

    def robot_pose(self) -> dict[str, Any]:
        """NOOP: replace `self.pose` with a fresh read of the measured TCP."""
        with self.lock:
            return {
                "ok": True,
                "pose": list(self.pose),
                "gripper": self.gripper_width_m,
            }

    def end_action_status(self) -> dict[str, Any]:
        with self.lock:
            return {"ok": True, "end_action": self.end_action, "busy": self.busy}

    def reset_end_action(self) -> dict[str, Any]:
        with self.lock:
            self.end_action = False
        return {"ok": True, "end_action": False}

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "ok": True,
                "mode": "noop",
                "robot_name": self.args.robot_name,
                "robot_connected": False,
                "gripper_connected": False,
                "camera_connected": True,
                "end_action": self.end_action,
                "busy": self.busy,
                "action_count": self.action_count,
                "current_action": self.last_action,
                "pose": list(self.pose),
                "gripper": self.gripper_width_m,
                "last_error": self.last_error,
                "stop_requested": self.stop_requested,
                "uptime_s": round(time.time() - self.started_at, 3),
            }
            # Episode-driven servers add episode_id / done / success here.

    # -- GET /camera/rgbd -------------------------------------------------

    def synthetic_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """NOOP: replace with the newest frame from the camera grab thread.

        The gradient is not a placeholder in the API sense (see the
        `placeholder` field): it is a real, decodable frame, it simply shows
        nothing a VLM can act on.
        """
        width, height = int(self.args.width), int(self.args.height)
        rows = np.linspace(0, 255, height, dtype=np.float32)[:, None]
        cols = np.linspace(0, 255, width, dtype=np.float32)[None, :]
        color_bgr = np.stack(
            [
                np.broadcast_to(cols, (height, width)),
                np.broadcast_to(rows, (height, width)),
                np.full((height, width), 128.0, dtype=np.float32),
            ],
            axis=-1,
        ).astype(np.uint8)

        depth_m = np.full((height, width), float(self.args.depth_m), dtype=np.float32)
        return color_bgr, depth_m

    def camera_rgbd(self) -> dict[str, Any]:
        color_bgr, depth_m = self.synthetic_frame()
        height, width = color_bgr.shape[:2]

        payload = {
            "ok": True,
            "color_bgr_jpeg_b64": jpeg_b64(color_bgr, self.args.jpeg_quality),
            "depth_npy_b64": None if self.args.no_depth else npy_b64(depth_m),
            "intrinsics": {
                "width": width,
                "height": height,
                # NOOP: publish the real colour-stream intrinsics. The client's
                # fallback (fx=fy=1) decodes fine and yields nonsense geometry.
                "fx": float(self.args.fx if self.args.fx > 0 else width),
                "fy": float(self.args.fy if self.args.fy > 0 else width),
                "ppx": width / 2.0,
                "ppy": height / 2.0,
                "model": "none",
                "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            },
            # Empty: the commanded frame IS the TCP here, so SVLR falls back to
            # command_to_tcp_local_m from the robot JSON. Publish the measured
            # offset instead when the two frames differ.
            "control_metadata": {},
            "camera_name": "noop_camera",
            "timestamp_s": time.time(),
        }
        return payload

    # -- POST /stop -------------------------------------------------------

    def stop(self) -> dict[str, Any]:
        """NOOP: replace with motion stop + device shutdown."""
        with self.lock:
            self.stop_requested = True
            self.busy = False
            self.end_action = True
        print("[noop] stop requested", flush=True)
        return {"ok": True, "message": "stopped"}


def create_app(service: NoopRobotService) -> FastAPI:
    app = FastAPI(title="Noop SVLR robot server", version="1.0.0")

    @app.get("/status")
    async def status():
        return service.status()

    @app.get("/robot_pose")
    async def robot_pose():
        return service.robot_pose()

    @app.get("/end_action")
    async def end_action():
        return service.end_action_status()

    @app.post("/reset_end_action")
    async def reset_end_action():
        return service.reset_end_action()

    @app.post("/send_action")
    async def send_action(action: dict[str, Any] = Body(...)):
        return service.send_action(action)

    @app.get("/camera/rgbd")
    async def camera_rgbd():
        try:
            return JSONResponse(service.camera_rgbd())
        except Exception as exc:
            raise HTTPException(
                status_code=503, detail=f"{type(exc).__name__}: {exc}"
            ) from exc

    @app.get("/instruction")
    async def instruction():
        # Benchmark harnesses only; a plain robot server has no task string.
        return {"instruction": ""}

    @app.post("/segment_entity")
    async def segment_entity(payload: dict[str, Any] = Body(...)):
        # Legacy: WebRobotController never calls this. Perception runs in SVLR.
        return {"found": False, "name": payload.get("name", "")}

    @app.post("/stop")
    async def stop():
        return service.stop()

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Noop SVLR robot server")
    p.add_argument("--host", default="0.0.0.0", help="bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=65500, help="bind port (default: 65500)")
    p.add_argument("--robot-name", default="PANDA", help="label reported by /status")

    p.add_argument(
        "--action-duration",
        type=float,
        default=0.5,
        help="simulated seconds a motion takes before end_action flips (default: 0.5)",
    )
    p.add_argument(
        "--gripper-duration",
        type=float,
        default=0.3,
        help="simulated seconds a gripper command takes (default: 0.3)",
    )
    p.add_argument(
        "--gripper-open-width",
        type=float,
        default=0.08,
        help="fully open width in metres (default: 0.08, the Panda hand)",
    )

    p.add_argument("--width", type=int, default=640, help="synthetic frame width")
    p.add_argument("--height", type=int, default=480, help="synthetic frame height")
    p.add_argument(
        "--depth-m",
        type=float,
        default=0.5,
        help="constant depth of the synthetic plane, in metres (default: 0.5)",
    )
    p.add_argument(
        "--no-depth",
        action="store_true",
        help="serve colour only, as an RGB camera would",
    )
    p.add_argument(
        "--fx", type=float, default=0.0, help="focal x in pixels (default: image width)"
    )
    p.add_argument(
        "--fy", type=float, default=0.0, help="focal y in pixels (default: image width)"
    )
    p.add_argument(
        "--jpeg-quality", type=int, default=90, help="colour JPEG quality (default: 90)"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    service = NoopRobotService(args)
    print(f"[noop] serving on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(create_app(service), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
