import threading

from controller.camera import (
    CameraFrame,
    StaticImageFrameSource,
    create_local_frame_source,
)
from controller.controller import RobotController


class SimulationController(RobotController):
    """
    Dummy robot controller used in simulation mode.

    Camera frames can either come from the static simulation image or from a
    local camera source when --use_camera_in_simulation is enabled.
    """

    def __init__(
        self,
        camera_device="/dev/video0",
        camera_width=640,
        camera_height=480,
        use_camera=False,
        use_depth_camera=False,
        realsense_serial="",
        simulation_image_path="",
        simulation_depth_path="",
        simulation_intrinsics=None,
        calibration_path="",
    ):
        self._end_action = False
        if use_camera:
            self.camera_source = create_local_frame_source(
                camera_device=camera_device,
                width=camera_width,
                height=camera_height,
                use_depth_camera=use_depth_camera,
                realsense_serial=realsense_serial,
            )
        else:
            self.camera_source = StaticImageFrameSource(
                simulation_image_path,
                depth_path=simulation_depth_path,
                intrinsics=simulation_intrinsics,
                calibration_path=calibration_path,
            )

    # ------------------------------------------------------------------
    # Mirrored node interface
    # ------------------------------------------------------------------

    def end_action_received(self) -> bool:
        return self._end_action

    def reset_end_action(self) -> None:
        self._end_action = False

    def get_robot_pose(self, timeout_sec: float = 0.1):
        return [0, 0, 0, 1.0, 0.0, 0.0, 0.0]  # Dummy pose (x, y, z, qw, qx, qy, qz)

    def send_actions(self, _action) -> None:
        def set_done():
            self._end_action = True

        timer = threading.Timer(1.0, set_done)
        timer.start()

    def get_last_frame(self, timeout_sec: float = 0.1) -> CameraFrame:
        return self.camera_source.read()

    def close(self) -> None:
        self.camera_source.close()
