from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from io import BytesIO
from typing import Any
from urllib.parse import urlparse

import cv2
import numpy as np
import requests

try:
    import pyrealsense2 as rs
except Exception:
    rs = None


@dataclass
class CameraFrame:
    """Common camera payload returned by every RobotController."""

    color_bgr: Any | None = None
    depth_image_m: Any | None = None
    depth_frame: Any | None = None
    intrinsics: Any | None = None
    world_xyz_image_m: Any | None = None
    vlm_color_bgr: Any | None = None
    control_metadata: dict[str, Any] | None = None
    camera_name: str = ""


class SimpleIntrinsics:
    """Minimal RealSense-like intrinsics object used by RGB-D camera clients."""

    def __init__(self, width, height, fx, fy, ppx, ppy, model="none", coeffs=None):
        self.width = int(width)
        self.height = int(height)
        self.fx = float(fx)
        self.fy = float(fy)
        self.ppx = float(ppx)
        self.ppy = float(ppy)
        self.model = model or "none"
        self.coeffs = list(coeffs or [0.0, 0.0, 0.0, 0.0, 0.0])


class RemoteRGBDDepthFrame:
    """RealSense-like depth frame backed by a float32 depth image in meters."""

    def __init__(self, depth_m):
        self.depth_m = np.asarray(depth_m, dtype=np.float32)

    def get_width(self):
        return int(self.depth_m.shape[1])

    def get_height(self):
        return int(self.depth_m.shape[0])

    def get_distance(self, u, v):
        u = int(u)
        v = int(v)
        if v < 0 or v >= self.depth_m.shape[0] or u < 0 or u >= self.depth_m.shape[1]:
            return 0.0
        value = float(self.depth_m[v, u])
        if not np.isfinite(value) or value <= 0.0:
            return 0.0
        return value


class StaticImageFrameSource:
    """Static image source used by the simulation dummy controller."""

    def __init__(self, image_path: str):
        self.image_path = image_path
        self._frame = None

    def read(self) -> CameraFrame:
        if self._frame is None:
            self._frame = cv2.imread(self.image_path)
        if self._frame is None:
            print(f"Failed to read simulation image: {self.image_path}")
            return CameraFrame(camera_name="simulation_image")
        return CameraFrame(color_bgr=self._frame.copy(), camera_name="simulation_image")

    def close(self):
        pass


class LocalVideoFrameSource:
    """Lazy OpenCV camera wrapper for /dev/videoX or video files."""

    def __init__(self, camera_device="/dev/video0", width=640, height=480):
        self.camera_device = camera_device
        self.width = int(width) if width else None
        self.height = int(height) if height else None
        self._cap = None

    def _open(self):
        if self._cap is not None:
            return
        self._cap = cv2.VideoCapture(self.camera_device)
        if self.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if not self._cap.isOpened():
            print(f"Failed to open local camera device: {self.camera_device}")

    def read(self) -> CameraFrame:
        self._open()
        if self._cap is None or not self._cap.isOpened():
            return CameraFrame(camera_name=str(self.camera_device))
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return CameraFrame(camera_name=str(self.camera_device))
        return CameraFrame(color_bgr=frame, camera_name=str(self.camera_device))

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class IntelRealSenseFrameSource:
    """Local Intel RealSense RGB-D source using pyrealsense2."""

    def __init__(self, width=640, height=480, fps=30, serial=""):
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 is not available. Install it to use a local Intel RealSense camera."
            )

        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = str(serial or "").strip()

        self.pipeline = rs.pipeline()
        self.config = rs.config()
        if self.serial:
            self.config.enable_device(self.serial)
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)

        self.profile = self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color)

        device = self.profile.get_device()
        self.device_name = device.get_info(rs.camera_info.name)
        self.device_serial = device.get_info(rs.camera_info.serial_number)
        depth_sensor = device.first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())

        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        self.depth_frame = None
        self.depth_image_m = None

        print(f"Using Intel RealSense camera: {self.device_name} | serial={self.device_serial}")

    def read(self) -> CameraFrame:
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            return CameraFrame(camera_name="intel_realsense")

        color_bgr = np.asanyarray(color_frame.get_data())
        self.depth_frame = depth_frame
        self.depth_image_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        return CameraFrame(
            color_bgr=color_bgr,
            depth_image_m=self.depth_image_m,
            depth_frame=self.depth_frame,
            intrinsics=self.intrinsics,
            camera_name="intel_realsense",
        )

    def close(self):
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass


class RemoteRGBDFrameSource:
    """HTTP client for a remote /camera/rgbd endpoint."""

    def __init__(
        self,
        url: str = "http://localhost:8000/camera/rgbd",
        timeout: float = 10.0,
        min_interval_s: float = 0.12,
    ):
        self.base_url, self.endpoint = self._split_url(url)
        self.timeout = float(timeout)
        self.min_interval_s = float(min_interval_s)
        self.session = requests.Session()

        self._last_http_read_time = 0.0
        self._last_frame: CameraFrame | None = None
        self._last_warning_time = 0.0

    @staticmethod
    def _split_url(url: str) -> tuple[str, str]:
        clean = str(url or "").strip() or "http://localhost:8000/camera/rgbd"
        if not clean.startswith(("http://", "https://")):
            clean = f"http://{clean}"
        parsed = urlparse(clean)
        if not parsed.netloc:
            raise ValueError(f"Invalid remote RGB-D server URL: {url!r}")
        endpoint = parsed.path or "/camera/rgbd"
        if endpoint == "/":
            endpoint = "/camera/rgbd"
        base_url = f"{parsed.scheme}://{parsed.netloc}"
        return base_url.rstrip("/"), endpoint

    def _warn_read_failure(self, exc: Exception) -> None:
        now = time.time()
        if now - self._last_warning_time > 2.0:
            print(
                f"[remote_rgbd_camera] {self.base_url}{self.endpoint} read failed "
                f"({type(exc).__name__}: {exc}); keeping last valid frame if available"
            )
            self._last_warning_time = now

    def _decode_npy_array(self, value, *, expected_ndim: int | None = None):
        if not value:
            return None
        raw = base64.b64decode(str(value).encode("ascii"))
        arr = np.load(BytesIO(raw), allow_pickle=False).astype(np.float32)
        if expected_ndim is not None and arr.ndim != expected_ndim:
            raise RuntimeError(
                f"Remote RGB-D array expected ndim={expected_ndim}, got shape {arr.shape}"
            )
        return arr

    def _decode_jpeg_bgr(self, value, *, label: str):
        if not value:
            return None
        jpg = base64.b64decode(str(value).encode("ascii"))
        jpg_np = np.frombuffer(jpg, dtype=np.uint8)
        image = cv2.imdecode(jpg_np, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode remote {label} JPEG")
        return image

    def _decode_depth_npy(self, value) -> tuple[Any | None, Any | None]:
        if not value:
            return None, None
        depth = self._decode_npy_array(value)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            raise RuntimeError(f"Remote RGB-D depth array must be HxW, got shape {depth.shape}")
        valid = depth[np.isfinite(depth) & (depth > 0)]
        # Be tolerant of servers that still send millimeters.
        if valid.size and float(np.nanmedian(valid)) > 10.0:
            depth = depth * 0.001
        return depth.astype(np.float32, copy=False), RemoteRGBDDepthFrame(depth)

    def _decode_world_xyz_npy(self, value) -> Any | None:
        if not value:
            return None
        world = self._decode_npy_array(value, expected_ndim=3)
        if world.shape[-1] != 3:
            raise RuntimeError(f"Remote world XYZ array must be HxWx3, got shape {world.shape}")
        return world.astype(np.float32, copy=False)

    def _make_intrinsics(self, data: dict, image_shape) -> SimpleIntrinsics:
        intr = data.get("intrinsics") or {}
        height, width = image_shape[:2]
        return SimpleIntrinsics(
            width=intr.get("width", width),
            height=intr.get("height", height),
            fx=intr.get("fx", 1.0),
            fy=intr.get("fy", 1.0),
            ppx=intr.get("ppx", float(width) / 2.0),
            ppy=intr.get("ppy", float(height) / 2.0),
            model=intr.get("model", "none"),
            coeffs=intr.get("coeffs") or [0.0, 0.0, 0.0, 0.0, 0.0],
        )

    def read(self) -> CameraFrame:
        now = time.time()
        if self._last_frame is not None and now - self._last_http_read_time < self.min_interval_s:
            return self._last_frame

        try:
            response = self.session.get(f"{self.base_url}{self.endpoint}", timeout=self.timeout)
            response.raise_for_status()
            data = response.json()

            if data.get("ok") is False:
                raise RuntimeError(str(data.get("detail") or "remote RGB-D server returned ok=false"))

            jpg_b64 = data.get("color_bgr_jpeg_b64") or data.get("rgb_jpeg_b64")
            if not jpg_b64:
                raise RuntimeError("Remote RGB-D payload missing color JPEG")

            color_bgr = self._decode_jpeg_bgr(jpg_b64, label="RGB")
            vlm_color_bgr = self._decode_jpeg_bgr(
                data.get("vlm_color_bgr_jpeg_b64"),
                label="VLM RGB",
            )

            depth_image_m, depth_frame = self._decode_depth_npy(data.get("depth_npy_b64"))
            world_xyz_image_m = self._decode_world_xyz_npy(data.get("world_xyz_npy_b64"))
            frame = CameraFrame(
                color_bgr=color_bgr,
                depth_image_m=depth_image_m,
                depth_frame=depth_frame,
                intrinsics=self._make_intrinsics(data, color_bgr.shape),
                world_xyz_image_m=world_xyz_image_m,
                vlm_color_bgr=vlm_color_bgr,
                control_metadata=data.get("control_metadata") or {},
                camera_name=data.get("camera_name") or "remote_rgbd",
            )
            if bool(data.get("placeholder")):
                # RMBench intentionally serves a black bootstrap frame before
                # its first scene observation. It is transport-valid but must
                # never become the min-interval cache entry used by an explicit
                # VLM refresh after the scene has been published. Keep polling
                # immediately; if a real prior frame exists, expose that rather
                # than replacing it with the placeholder.
                self._last_http_read_time = 0.0
                return self._last_frame or frame

            self._last_http_read_time = time.time()
            self._last_frame = frame
            return frame

        except Exception as exc:
            self._warn_read_failure(exc)
            return self._last_frame or CameraFrame(camera_name="remote_rgbd")

    def close(self):
        try:
            self.session.close()
        except Exception:
            pass


def create_local_frame_source(
    camera_device="/dev/video0",
    width=640,
    height=480,
    use_depth_camera=False,
    realsense_serial="",
):
    if use_depth_camera:
        return IntelRealSenseFrameSource(
            width=width,
            height=height,
            serial=realsense_serial,
        )
    return LocalVideoFrameSource(
        camera_device=camera_device,
        width=width,
        height=height,
    )
