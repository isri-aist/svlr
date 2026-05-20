from __future__ import annotations

import base64
import time
from io import BytesIO
from urllib.parse import urlparse

import cv2 as cv
import numpy as np
import requests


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


class WebRGBDCamera:
    """HTTP client for a remote RGB-D camera server.

    Expected JSON payload from GET /camera/rgbd:
    {
      "ok": true,
      "color_bgr_jpeg_b64": "...",
      "depth_npy_b64": "...",          # optional for RGB-only endpoints
      "intrinsics": {"width": 640, "height": 480, "fx": ..., "fy": ..., "ppx": ..., "ppy": ...}
    }

    The color image is decoded as BGR because the existing SVLR camera pipeline
    uses OpenCV BGR frames internally. The depth image, when present, is float32
    meters.
    """

    def __init__(
        self,
        url: str = "http://localhost:65520/camera/rgbd",
        timeout: float = 10.0,
        min_interval_s: float = 0.12,
    ):
        self.base_url, self.endpoint = self._split_url(url)
        self.timeout = float(timeout)
        self.min_interval_s = float(min_interval_s)
        self.session = requests.Session()

        self.color_image = None
        self.depth_image_m = None
        self.depth_frame = None
        self.intrinsics = None
        self.camera_name = None

        self._last_http_read_time = 0.0
        self._last_color_image = None
        self._last_depth_image_m = None
        self._last_depth_frame = None
        self._last_intrinsics = None
        self._last_camera_name = None
        self._last_warning_time = 0.0

    @staticmethod
    def _split_url(url: str) -> tuple[str, str]:
        clean = str(url or "").strip() or "http://localhost:65520/camera/rgbd"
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

    def _decode_depth_npy(self, depth_npy_b64: str | None):
        if not depth_npy_b64:
            return None
        raw = base64.b64decode(depth_npy_b64.encode("ascii"))
        depth = np.load(BytesIO(raw), allow_pickle=False).astype(np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            raise RuntimeError(f"Remote RGB-D depth array must be HxW, got shape {depth.shape}")
        return depth

    def _make_intrinsics(self, data: dict, color_image=None):
        intr = data.get("intrinsics") or {}
        required = ("width", "height", "fx", "fy", "ppx", "ppy")
        if all(key in intr for key in required):
            return SimpleIntrinsics(
                width=intr["width"],
                height=intr["height"],
                fx=intr["fx"],
                fy=intr["fy"],
                ppx=intr["ppx"],
                ppy=intr["ppy"],
                model=intr.get("model", "none"),
                coeffs=intr.get("coeffs") or [0.0, 0.0, 0.0, 0.0, 0.0],
            )
        if color_image is None:
            return None
        height, width = color_image.shape[:2]
        return SimpleIntrinsics(
            width=width,
            height=height,
            fx=1.0,
            fy=1.0,
            ppx=width / 2.0,
            ppy=height / 2.0,
        )

    def _restore_last_frame(self):
        if self._last_color_image is None:
            return False, None
        self.color_image = self._last_color_image.copy()
        self.depth_image_m = None if self._last_depth_image_m is None else self._last_depth_image_m.copy()
        self.depth_frame = self._last_depth_frame
        self.intrinsics = self._last_intrinsics
        self.camera_name = self._last_camera_name
        return True, self.color_image

    def _warn_read_failure(self, exc: Exception) -> None:
        now = time.time()
        if now - self._last_warning_time > 2.0:
            print(
                f"[web_rgbd_camera] {self.base_url}{self.endpoint} read failed "
                f"({type(exc).__name__}: {exc}); keeping last valid frame if available"
            )
            self._last_warning_time = now

    def read(self):
        now = time.time()
        if self._last_color_image is not None and now - self._last_http_read_time < self.min_interval_s:
            return self._restore_last_frame()

        try:
            response = self.session.get(f"{self.base_url}{self.endpoint}", timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            self._last_http_read_time = time.time()

            if data.get("ok") is False:
                raise RuntimeError(str(data.get("detail") or "remote RGB-D server returned ok=false"))

            color_b64 = data.get("color_bgr_jpeg_b64") or data.get("image_bgr_jpeg_b64")
            if not color_b64:
                raise RuntimeError("Remote RGB-D payload is missing color_bgr_jpeg_b64")

            jpg = base64.b64decode(color_b64.encode("ascii"))
            jpg_np = np.frombuffer(jpg, dtype=np.uint8)
            color_image = cv.imdecode(jpg_np, cv.IMREAD_COLOR)
            if color_image is None:
                raise RuntimeError("Could not decode remote RGB JPEG")

            depth_image_m = self._decode_depth_npy(data.get("depth_npy_b64"))
            self.color_image = color_image
            self.depth_image_m = depth_image_m
            self.depth_frame = None if depth_image_m is None else RemoteRGBDDepthFrame(depth_image_m)
            self.intrinsics = self._make_intrinsics(data, color_image=color_image)
            self.camera_name = data.get("camera_name") or "remote_rgbd"

            self._last_color_image = self.color_image.copy()
            self._last_depth_image_m = None if self.depth_image_m is None else self.depth_image_m.copy()
            self._last_depth_frame = self.depth_frame
            self._last_intrinsics = self.intrinsics
            self._last_camera_name = self.camera_name
            return True, self.color_image

        except Exception as exc:
            self._warn_read_failure(exc)
            return self._restore_last_frame()

    def read_rgbd(self):
        ret, color_bgr = self.read()
        if not ret:
            return None, None, None
        return color_bgr, self.depth_image_m, self.intrinsics

    def get_depth_at_pixel(self, u, v):
        if self.depth_frame is None:
            return None
        return self.depth_frame.get_distance(int(u), int(v))

    def pixel_to_camera_point(self, u, v, depth_m):
        if self.intrinsics is None:
            return None
        z = float(depth_m)
        return [
            (float(u) - float(self.intrinsics.ppx)) / float(self.intrinsics.fx) * z,
            (float(v) - float(self.intrinsics.ppy)) / float(self.intrinsics.fy) * z,
            z,
        ]

    def force_next_read(self):
        self._last_http_read_time = 0.0
        return self.read()

    def close(self):
        try:
            self.session.close()
        except Exception:
            pass
