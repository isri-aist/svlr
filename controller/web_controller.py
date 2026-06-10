import json

import requests

from controller.action_transport import ActionSendGate, normalize_action_payload

from controller.camera import CameraFrame, RemoteRGBDFrameSource, create_local_frame_source
from controller.controller import RobotController


class WebRobotController(RobotController):
    """
    HTTP client that mirrors the ROS2 node interface.

    The camera stream is owned by the controller layer:
    - local camera source when use_local_camera=True
    - REST /camera/rgbd endpoint otherwise
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        camera_device: str = "/dev/video0",
        camera_width: int = 640,
        camera_height: int = 480,
        use_local_camera: bool = False,
        use_depth_camera: bool = False,
        realsense_serial: str = "",
        remote_rgbd_server: str = "",
        remote_rgbd_timeout: float = 10.0,
        remote_rgbd_min_interval: float = 0.12,
    ):
        self.base_url = base_url.rstrip("/")
        self._end_action = False
        self._action_send_gate = ActionSendGate()

        if use_local_camera:
            self.camera_source = create_local_frame_source(
                camera_device=camera_device,
                width=camera_width,
                height=camera_height,
                use_depth_camera=use_depth_camera,
                realsense_serial=realsense_serial,
            )
        else:
            rgbd_url = str(remote_rgbd_server or "").strip()
            if not rgbd_url:
                rgbd_url = f"{self.base_url}/camera/rgbd"
            self.camera_source = RemoteRGBDFrameSource(
                url=rgbd_url,
                timeout=remote_rgbd_timeout,
                min_interval_s=remote_rgbd_min_interval,
            )

    # ------------------------------------------------------------------
    # Mirrored node interface
    # ------------------------------------------------------------------

    def end_action_received(self) -> bool:
        try:
            r = requests.get(f"{self.base_url}/end_action", timeout=1.0)
            r.raise_for_status()
            return r.json().get("end_action", False)
        except requests.RequestException:
            return False

    def reset_end_action(self) -> None:
        self.clear_action_send_gate()
        try:
            requests.post(f"{self.base_url}/reset_end_action", timeout=1.0)
        except requests.RequestException:
            pass

    def get_robot_pose(self, timeout_sec: float = 0.1):
        try:
            r = requests.get(
                f"{self.base_url}/robot_pose", timeout=max(timeout_sec, 0.2)
            )
            r.raise_for_status()
            data = r.json()
            # Return None if the server has no pose yet
            return data.get("pose")
        except requests.RequestException:
            return None

    def send_actions(self, action):
        """Send one normalized REST action payload, skipping pending duplicates."""
        payload = normalize_action_payload(action)
        if payload is None:
            return None

        if self._action_send_gate.is_duplicate(payload):
            return {"ok": True, "duplicate_skipped": True}

        try:
            response = requests.post(
                f"{self.base_url}/send_action", json=payload, timeout=1.0
            )
            response.raise_for_status()
        except requests.RequestException as e:
            self._action_send_gate.clear()
            print(f"Failed to send action: {e}")
            return {"ok": False, "error": str(e)}

        self._action_send_gate.mark_sent(payload)
        return {"ok": True, "duplicate_skipped": False}

    def clear_action_send_gate(self) -> None:
        """Forget the last REST payload used by the duplicate-send guard."""
        self._action_send_gate.clear()

    def get_last_frame(self, timeout_sec: float = 0.1) -> CameraFrame:
        return self.camera_source.read()

    def close(self) -> None:
        if hasattr(self.camera_source, "close"):
            self.camera_source.close()
