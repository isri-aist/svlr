from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING
import time

from controller.camera import CameraFrame
from src.grasp_check import EMPTY, evaluate_grasp, width_text

if TYPE_CHECKING:
    from control_loop import ControlLoop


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

    def get_episode_status(self):
        return None

    def get_gripper_state(self):
        """Gripper width and object status, or None when it cannot be read.

        Expected keys: ``position``, ``closed_position`` and ``object_status``
        (see src/grasp_check.py).
        """
        return None

    def request_episode_stop(self):
        return {"ok": False, "supported": False}


# ---------------------------------------------------------------------------
# Controller class (replaces the ROS-based one)
# ---------------------------------------------------------------------------


class Controller:
    """
    Replacement for the ROS2 controller loop.
    Uses HTTP polling instead of rclpy.spin_once / subscriber callbacks.
    """

    def __init__(
        self,
        controller: "ControlLoop",
        robot_controller: RobotController,
        batch_completion_callback=None,
    ):
        self.controller = controller
        self.node = robot_controller
        self.batch_completion_callback = batch_completion_callback

        self.time_step: float = 0.05  # seconds between loop ticks
        self.held_object_poll_period_s: float = 1.0
        self._last_held_object_poll: float = 0.0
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
        # Set from the UI thread, acted on by the control loop between motions.
        self.cancel_requested: bool = False

        # Let the action layer verify grasps with this robot's gripper.
        self.controller.action.gripper_state_provider = self.node.get_gripper_state

    def _check_held_object(self) -> None:
        """Notice a held object that slipped out of the gripper.

        Only polled while the robot is idle, when no gripper command is in
        flight, so a closing or opening gripper is never mistaken for a loss.
        """
        action = self.controller.action
        held_name = action.world_memory.held_object
        if not held_name or not self.robot_is_idle:
            return
        now = time.monotonic()
        if now - self._last_held_object_poll < self.held_object_poll_period_s:
            return
        self._last_held_object_poll = now

        state = self.node.get_gripper_state()
        if evaluate_grasp(state) != EMPTY:
            return
        action.world_memory.release_held_object()
        action.notify(
            f"Lost {held_name} while holding it: the gripper closed on nothing "
            f"({width_text(state)})."
        )

    def request_cancel(self) -> str:
        """Ask the loop to drop the rest of the running batch.

        Only a flag is set here: the loop thread cancels at its next safe point,
        so the motion in flight always finishes and no state is changed under
        the loop's feet.
        """
        if not self.language_pipeline_has_run:
            return "Nothing to cancel: no action batch is running."
        self.cancel_requested = True
        return "Cancel requested: the current move finishes, then the remaining actions are dropped."

    def _between_motions(self) -> bool:
        """True when no command is in flight: before the first send or after an ack."""
        return self.robot_is_idle or self.end_action_received

    def _cancel_batch(self) -> None:
        """Drop the remaining actions of the batch; the loop thread only."""
        self.cancel_requested = False
        action = self.controller.action
        robot_actions = action.robot_action_class
        done = int(getattr(robot_actions, "current_action_step", 0))
        total = int(getattr(robot_actions, "action_step", 0))
        # Only a complete batch is recorded in world memory.
        action.pending_memory_updates = []
        robot_actions.reset_actions()
        self.controller.perception.reset_all_session()
        self.language_pipeline_has_run = False
        self.perception_pipeline_has_run = False
        self.robot_is_idle = True
        self.end_action_received = True
        self.robot_searching_for_entity = False
        self.entity_to_find = None
        self.counter_try_to_find_entity = 0
        self.final_action = None
        self.action_progress = ""
        action.notify(
            f"Cancelled: {done} of {total} actions done. World memory was not "
            "updated; re-run perception before the next command."
        )
        if self.batch_completion_callback is not None:
            self.batch_completion_callback()

    def refresh_robot_pose(self, timeout_sec: float = 1.0) -> bool:
        """Fetch and store a fresh TCP pose before a perception observation."""
        try:
            pose = self.node.get_robot_pose(timeout_sec=timeout_sec)
        except Exception as exc:
            print(f"[perception] robot pose refresh failed: {exc}")
            return False

        if pose is None:
            print("[perception] robot pose refresh returned no pose")
            return False

        try:
            normalized_pose = [float(value) for value in pose]
        except (TypeError, ValueError):
            print(f"[perception] invalid robot pose received: {pose!r}")
            return False

        if len(normalized_pose) != 7 or not all(
            math.isfinite(value) for value in normalized_pose
        ):
            print(
                "[perception] robot pose must be seven finite values "
                f"[x,y,z,qx,qy,qz,qw], received: {pose!r}"
            )
            return False

        self.controller.set_robot_pose(normalized_pose)
        print(
            "[perception] refreshed robot pose before VLM: "
            f"{[round(value, 5) for value in normalized_pose]}"
        )
        return True

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def control(self):
        try:
            while True:
                time.sleep(self.time_step)

                if self.user_prompt == "stop":
                    return

                self._check_held_object()

                if not self.language_pipeline_has_run:
                    self.cancel_requested = False
                    continue

                if self.cancel_requested and self._between_motions():
                    self._cancel_batch()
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
                        self.node.reset_end_action()
                        self.action_size, self.action_counter = (
                            self.controller.action_counter()
                        )
                        print(
                            f"Action size: {self.action_size}, "
                            f"Action counter: {self.action_counter + 1}"
                        )

                        if self.robot_is_idle:
                            # RMBench publishes end_action=True as a READY signal before
                            # the first command of an episode. Do not count that as a
                            # completed low-level action, otherwise SVLR skips waypoint 0.
                            print("Web server ready; starting first action")
                            self.robot_is_idle = False
                            self.end_action_received = False
                        else:
                            print("End of action received from web server")
                            self.end_action_received = True
                            all_steps_successful = self.controller.action_step_success()
                            print("Ready for next action")
                            if all_steps_successful:
                                print("All actions are done")
                                self.controller.perception.reset_all_session()
                                self.language_pipeline_has_run = False
                                self.robot_is_idle = True
                                self.end_action_received = True
                                self.perception_pipeline_has_run = False
                                if self.batch_completion_callback is not None:
                                    self.batch_completion_callback()
                                continue
                            if self.cancel_requested:
                                # The next action would be sent below.
                                self._cancel_batch()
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
