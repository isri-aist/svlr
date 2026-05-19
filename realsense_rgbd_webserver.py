from __future__ import annotations

import argparse
import base64
import contextlib
import os
import threading
import time
from io import BytesIO
from typing import Any

import cv2 as cv
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from src.realsense_camera import RealSenseCamera


class RealSenseRGBDService:
    """HTTP service exposing aligned RealSense RGB-D frames as JSON."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial: str | None = None,
        jpeg_quality: int = 90,
        min_interval_s: float = 0.05,
    ):
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.serial = str(serial or "").strip() or None
        self.jpeg_quality = int(np.clip(int(jpeg_quality), 50, 100))
        self.min_interval_s = float(max(0.0, min_interval_s))

        self.camera = RealSenseCamera(
            width=self.width,
            height=self.height,
            fps=self.fps,
            serial=self.serial,
        )
        self._lock = threading.Lock()
        self._last_payload: dict[str, Any] | None = None
        self._last_read_time = 0.0
        self._frame_count = 0
        self._last_error = ""
        self._started_at = time.time()

    def _intrinsics_payload(self) -> dict[str, Any]:
        intr = self.camera.intrinsics
        coeffs = getattr(intr, "coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])
        return {
            "width": int(getattr(intr, "width", self.width)),
            "height": int(getattr(intr, "height", self.height)),
            "fx": float(intr.fx),
            "fy": float(intr.fy),
            "ppx": float(intr.ppx),
            "ppy": float(intr.ppy),
            "model": str(getattr(intr, "model", "none")),
            "coeffs": [float(value) for value in coeffs],
        }

    def read_payload(self) -> dict[str, Any]:
        with self._lock:
            now = time.time()
            if self._last_payload is not None and now - self._last_read_time < self.min_interval_s:
                cached = dict(self._last_payload)
                cached["stale"] = True
                cached["stale_reason"] = "server throttle"
                return cached

            ok, color_bgr = self.camera.read()
            if not ok or color_bgr is None or self.camera.depth_image_m is None:
                self._last_error = "RealSense returned no aligned RGB-D frame"
                if self._last_payload is not None:
                    cached = dict(self._last_payload)
                    cached["stale"] = True
                    cached["stale_reason"] = self._last_error
                    return cached
                raise RuntimeError(self._last_error)

            ok_jpg, jpg = cv.imencode(
                ".jpg",
                color_bgr,
                [int(cv.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
            )
            if not ok_jpg:
                raise RuntimeError("Failed to encode RealSense RGB frame as JPEG")

            depth_buffer = BytesIO()
            np.save(depth_buffer, self.camera.depth_image_m.astype(np.float32))

            self._frame_count += 1
            payload = {
                "ok": True,
                "color_bgr_jpeg_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
                "depth_npy_b64": base64.b64encode(depth_buffer.getvalue()).decode("ascii"),
                "intrinsics": self._intrinsics_payload(),
                "camera_name": "remote_realsense_rgbd",
                "stale": False,
                "frame_count": self._frame_count,
                "timestamp_s": time.time(),
                "depth_scale": float(getattr(self.camera, "depth_scale", 0.0)),
            }
            self._last_payload = payload
            self._last_read_time = time.time()
            self._last_error = ""
            return payload

    def status(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "remote_realsense_rgbd_service",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "serial": self.serial or "auto",
            "frame_count": self._frame_count,
            "uptime_s": round(time.time() - self._started_at, 3),
            "last_error": self._last_error,
            "has_cached_frame": self._last_payload is not None,
        }

    def shutdown(self) -> None:
        self.camera.stop()


def create_app(service: RealSenseRGBDService) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        service.shutdown()

    app = FastAPI(
        title="SVLR remote RealSense RGB-D server",
        description="Aligned RealSense RGB-D proxy for SVLR.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health():
        return {"ok": True, "mode": "remote_realsense_rgbd_service"}

    @app.get("/status")
    async def status():
        return service.status()

    @app.get("/camera/rgbd")
    async def camera_rgbd():
        try:
            return JSONResponse(service.read_payload())
        except Exception as exc:
            print(f"[realsense_rgbd_webserver] /camera/rgbd failed: {type(exc).__name__}: {exc}")
            raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}")

    @app.post("/stop")
    async def stop():
        service.shutdown()
        return {"ok": True}

    return app


def parser_args():
    parser = argparse.ArgumentParser(description="Run SVLR remote RealSense RGB-D webserver")
    parser.add_argument("--host", type=str, default=os.environ.get("SVLR_RGBD_SERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SVLR_RGBD_SERVER_PORT", "65520")))
    parser.add_argument("--width", type=int, default=int(os.environ.get("SVLR_CAMERA_WIDTH", "640")))
    parser.add_argument("--height", type=int, default=int(os.environ.get("SVLR_CAMERA_HEIGHT", "480")))
    parser.add_argument("--fps", type=int, default=int(os.environ.get("SVLR_REALSENSE_FPS", "30")))
    parser.add_argument("--serial", type=str, default=os.environ.get("REALSENSE_SERIAL", os.environ.get("SVLR_REALSENSE_SERIAL", "")))
    parser.add_argument("--jpeg_quality", type=int, default=int(os.environ.get("SVLR_RGBD_JPEG_QUALITY", "90")))
    parser.add_argument("--min_interval_s", type=float, default=float(os.environ.get("SVLR_RGBD_MIN_INTERVAL_S", "0.05")))
    return parser.parse_args()


def main():
    args = parser_args()
    print("[realsense_rgbd_webserver] Starting SVLR remote RealSense RGB-D server")
    print(f"  URL:       http://{args.host}:{args.port}")
    print("  Endpoint:  /camera/rgbd")
    print(f"  Size:      {args.width}x{args.height}@{args.fps}")
    print(f"  Serial:    {args.serial or 'auto'}")
    print("")

    service = RealSenseRGBDService(
        width=args.width,
        height=args.height,
        fps=args.fps,
        serial=args.serial,
        jpeg_quality=args.jpeg_quality,
        min_interval_s=args.min_interval_s,
    )
    app = create_app(service)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
