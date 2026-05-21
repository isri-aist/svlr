import json

import requests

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

    def send_actions(self, action) -> None:
        if action is None:
            return
        try:
            # Handle list of actions - take the first one
            if isinstance(action, list):
                if len(action) == 0:
                    return
                payload = action[0]  # Extract the dict from the list
            elif isinstance(action, dict):
                payload = action
            elif isinstance(action, str):
                # Try to parse JSON string
                try:
                    payload = json.loads(action)
                    if isinstance(payload, list) and len(payload) > 0:
                        payload = payload[0]
                except json.JSONDecodeError:
                    print(f"Warning: Failed to parse action string as JSON: {action}")
                    return
            else:
                print(f"Warning: Unexpected action type: {type(action)}")
                return

            requests.post(f"{self.base_url}/send_action", json=payload, timeout=1.0)
        except requests.RequestException as e:
            print(f"Failed to send action: {e}")

    def get_last_frame(self, timeout_sec: float = 0.1) -> CameraFrame:
        return self.camera_source.read()

    def close(self) -> None:
        if hasattr(self.camera_source, "close"):
            self.camera_source.close()
