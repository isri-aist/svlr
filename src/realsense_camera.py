from __future__ import annotations

import os

import numpy as np

try:
    import pyrealsense2 as rs
except Exception:
    rs = None


class RealSenseCamera:
    """Small aligned RGB-D RealSense wrapper.

    It returns OpenCV BGR color frames and keeps the aligned depth image in meters
    in ``depth_image_m`` for the remote RGB-D web server.
    """

    def __init__(self, width=640, height=480, fps=30, serial=None):
        if rs is None:
            raise RuntimeError(
                "pyrealsense2 is not available. Install it on the machine that "
                "physically owns the RealSense camera, or use --remote_rgbd_server "
                "from the PC client."
            )

        self.pipeline = rs.pipeline()
        self.config = rs.config()

        serial = serial or os.environ.get("REALSENSE_SERIAL")
        self.serial = str(serial).strip() if serial else ""
        if self.serial:
            self.config.enable_device(self.serial)

        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)

        self.profile = self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color)

        device = self.profile.get_device()
        device_name = device.get_info(rs.camera_info.name)
        device_serial = device.get_info(rs.camera_info.serial_number)
        print(f"Using RealSense device: {device_name} | serial={device_serial}")

        depth_sensor = device.first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        print(f"RealSense depth scale: {self.depth_scale:.8f} m/unit")

        color_stream = self.profile.get_stream(rs.stream.color)
        self.intrinsics = color_stream.as_video_stream_profile().get_intrinsics()

        self.color_image = None
        self.depth_frame = None
        self.depth_image_m = None

    def read(self):
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)

        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            return False, None

        self.color_image = np.asanyarray(color_frame.get_data())
        self.depth_frame = depth_frame
        self.depth_image_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * self.depth_scale
        return True, self.color_image

    def get_depth_at_pixel(self, u, v):
        if self.depth_frame is None:
            return None
        return self.depth_frame.get_distance(int(u), int(v))

    def pixel_to_camera_point(self, u, v, depth_m):
        if rs is None:
            return None
        return rs.rs2_deproject_pixel_to_point(
            self.intrinsics,
            [float(u), float(v)],
            float(depth_m),
        )

    def stop(self):
        try:
            self.pipeline.stop()
        except RuntimeError:
            pass
