from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import time

import cv2

if TYPE_CHECKING:
    from control_loop import ControlLoop


@dataclass
class CameraFrame:
    """Common camera payload returned by every RobotController.

    color_bgr keeps the existing SVLR/OpenCV convention. Depth is optional
    because local RGB webcams and ROS RGB topics may not provide it.
    """

    color_bgr: Any | None = None
    depth_image_m: Any | None = None
    depth_frame: Any | None = None
    intrinsics: Any | None = None
    camera_name: str = ""


class LocalVideoFrameSource:
    """Small lazy OpenCV camera wrapper shared by all controllers."""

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


class RobotController(ABC):
    """
    Common robot controller interface.

    Action methods are used by the control loop. get_last_frame() is the common
    camera entry point used by the Gradio/perception side. Each concrete
    controller decides whether frames come from a local camera, a ROS topic, or
    a REST RGB-D endpoint.
    """

    @abstractmethod
    def end_action_received(self) -> bool:
        pass

    @abstractmethod
    def reset_end_action(self) -> None:
        pass

    @abstractmethod
    def get_robot_pose(self, timeout_sec: float = 0.1):
        pass

    @abstractmethod
    def send_actions(self, action) -> None:
        pass

    @abstractmethod
    def get_last_frame(self, timeout_sec: float = 0.1) -> CameraFrame:
        pass

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Controller class (replaces the ROS-based one)
# ---------------------------------------------------------------------------


class Controller:
    """
    Replacement for the ROS2 controller loop.
    Uses HTTP polling instead of rclpy.spin_once / subscriber callbacks.
    """

    def __init__(self, controller: "ControlLoop", robot_controller: RobotController):
        self.controller = controller
        self.node = robot_controller

        self.time_step: float = 0.05  # seconds between loop ticks
        self.max_try_to_find_entity: int = 3

        # Shared state (same names as the original)
        self.user_prompt: str = ""
        self.language_pipeline_has_run: bool = False
        self.perception_pipeline_has_run: bool = False
        self.end_action_received: bool = False
        self.robot_is_idle: bool = True
        self.robot_searching_for_entity: bool = False
        self.entity_to_find = None
        self.counter_try_to_find_entity: int = 0
        self.objects_found: list = []
        self.final_action = None
        self.action_size: int = 0
        self.action_counter: int = 0
        self.action_progress: str = ""

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def control(self):
        try:
            while True:
                time.sleep(self.time_step)

                if self.user_prompt == "stop":
                    return

                if not self.language_pipeline_has_run:
                    continue

                # --- Synchronise: end-of-action + robot idle ---
                if self.end_action_received and self.robot_is_idle:
                    print("Web controller ready to synchronise and send actions")
                    self.robot_is_idle = False
                    self.action_size, self.action_counter = (
                        self.controller.action_counter()
                    )
                    print(
                        f"Action size: {self.action_size}, "
                        f"Action counter: {self.action_counter + 1}"
                    )
                    self.node.reset_end_action()
                    self.end_action_received = False

                # --- Poll for end-of-action from the robot ---
                if not self.robot_searching_for_entity and not self.end_action_received:
                    if self.node.end_action_received():
                        print("End of action received from web server")
                        self.end_action_received = True
                        self.node.reset_end_action()
                        self.action_size, self.action_counter = (
                            self.controller.action_counter()
                        )
                        print(
                            f"Action size: {self.action_size}, "
                            f"Action counter: {self.action_counter + 1}"
                        )
                        all_steps_successful = self.controller.action_step_success()
                        print("Ready for next action")
                        if all_steps_successful:
                            print("All actions are done")
                            self.controller.perception.reset_all_session()
                            self.language_pipeline_has_run = False
                            self.robot_is_idle = True
                            self.end_action_received = True
                            self.perception_pipeline_has_run = False
                            continue

                # --- Update robot pose ---
                if not self.robot_is_idle:
                    robot_pose = self.node.get_robot_pose(timeout_sec=0.1)
                    if robot_pose:
                        self.controller.set_robot_pose(robot_pose)

                # --- Action tracking / entity search ---
                if not self.robot_searching_for_entity:
                    action_is_tracked, self.objects_found = (
                        self.controller.action_tracking(self.objects_found)
                    )
                    for entity in self.objects_found:
                        if entity.need_to_be_tracked and not entity.tracked:
                            print(
                                f"Entity {entity.name} needs to be tracked "
                                "but is not, trying to find it again..."
                            )
                            self.entity_to_find = entity
                            self.counter_try_to_find_entity = 0
                            self.robot_searching_for_entity = True
                            self.node.reset_end_action()
                            self.end_action_received = True
                            self.controller.action.robot_action_class.current_action_step -= (
                                1
                            )
                            break
                    if not self.robot_searching_for_entity:
                        self.final_action = self.controller.get_current_action()
                        self.end_action_received = False
                else:
                    self.node.reset_end_action()
                    self.end_action_received = True
                    if self.counter_try_to_find_entity < self.max_try_to_find_entity:
                        print(
                            f"Trying to find entity {self.entity_to_find.name} "
                            f"({self.counter_try_to_find_entity + 1}/"
                            f"{self.max_try_to_find_entity})..."
                        )
                        entity_found = self.controller.perception.segment_one_entity(
                            self.entity_to_find.name
                        )
                        if entity_found:
                            self.objects_found = (
                                self.controller.perception.environment_description_list
                            )
                            print(f"Entity {self.entity_to_find.name} found again.")
                            self.robot_searching_for_entity = False
                            self.entity_to_find = None
                            self.counter_try_to_find_entity = 0
                        else:
                            self.counter_try_to_find_entity += 1

                # --- Send current action ---
                self.action_size, self.action_counter = self.controller.action_counter()
                self.action_progress = (
                    f"Sending action {self.action_counter + 1}/{self.action_size}:\n"
                    f" {self.controller.get_readable_current_low_level_action()}"
                )
                self.node.send_actions(self.final_action)

        except KeyboardInterrupt:
            print("Keyboard interrupt detected. Shutting down.")
        finally:
            if hasattr(self.node, "close"):
                self.node.close()
            print("Web controller shut down.")
