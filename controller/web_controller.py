import requests

from controller.action_transport import ActionSendGate, normalize_action_payload

from controller.camera import (
    CameraFrame,
    RemoteRGBDFrameSource,
    create_local_frame_source,
)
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
        self._action_send_gate = ActionSendGate()
        self._remote_episode_id = None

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
        except (requests.RequestException, ValueError):
            return None

    def get_gripper_state(self):
        """Gripper state from the bridge, or None (no gripper, no bridge, error)."""
        try:
            r = requests.get(f"{self.base_url}/gripper", timeout=1.0)
            r.raise_for_status()
            state = r.json()
            return state if isinstance(state, dict) and state else None
        except (requests.RequestException, ValueError):
            return None

    def get_episode_status(self):
        try:
            response = requests.get(f"{self.base_url}/status", timeout=1.0)
            response.raise_for_status()
            status = response.json()
            if not isinstance(status, dict):
                self._remote_episode_id = None
                return None
            try:
                self._remote_episode_id = int(status["episode_id"])
            except (KeyError, TypeError, ValueError):
                self._remote_episode_id = None
            return status
        except (requests.RequestException, ValueError):
            return None

    def request_episode_stop(self):
        try:
            response = requests.post(f"{self.base_url}/stop", timeout=1.0)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            return {"ok": False, "error": str(exc)}

    def send_actions(self, action):
        """Send one normalized REST action payload, skipping pending duplicates."""
        payload = normalize_action_payload(action)
        if payload is None:
            return None
        payload = dict(payload)
        if self._remote_episode_id is not None:
            payload["episode_id"] = self._remote_episode_id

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

        try:
            result = response.json()
        except ValueError:
            # Older compatible robot servers may acknowledge with an empty 2xx
            # response. Keep accepting those while honoring explicit ok=false.
            result = None
        if isinstance(result, dict) and result.get("ok") is False:
            self._action_send_gate.clear()
            return result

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
