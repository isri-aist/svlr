"""Manual (non-LLM) robot control driven from the Gradio interface.

Click-to-move and the home button send commands outside the control loop, so
what protects the arm here is not the planner: it is the idle guard, the shared
command-frame conversion and the reachable-range clamp.
"""

import sys
import types

import numpy as np
import pytest

from actions.PANDA_actions import PANDAActions
from main import MANUAL_MOVE_DEFAULT_Z_OFFSET_M, SVLR, parser_args


class _Transport:
    """Robot transport that acknowledges every command immediately."""

    def __init__(self):
        self.sent = []
        self.gate_cleared = 0

    def clear_action_send_gate(self):
        self.gate_cleared += 1

    def reset_end_action(self):
        return None

    def end_action_received(self):
        return True

    def send_actions(self, action):
        self.sent.append(action)
        return {"ok": True}


class _RobotController:
    def __init__(self):
        self.language_pipeline_has_run = False
        self.robot_is_idle = True
        self.pose_refreshed = 0

    def refresh_robot_pose(self, timeout_sec=1.0):
        self.pose_refreshed += 1
        return True


class _Camera:
    def __init__(self, world_pose=None, deprojected=None):
        self.world_pose = world_pose
        self.deprojected = deprojected
        self.projection_depths = []

    def pixel_to_sim_world_robot_pose(self, _pixel):
        return self.world_pose

    def pixel_to_robot(self, _pixel, projection_depth_m=None):
        self.projection_depths.append(projection_depth_m)
        return self.deprojected


def _panda_actions():
    actions = PANDAActions()
    actions.perception = None
    return actions


def _svlr(
    world_pose=None,
    deprojected=None,
    depth_image_m=None,
    simulation=True,
    manual_control_enabled=True,
):
    instance = SVLR.__new__(SVLR)
    instance.manual_control_enabled = manual_control_enabled
    instance.simulation_mode = simulation
    instance.perception_pipeline_is_running = False
    instance.robot_controller = _RobotController()
    instance.camera_controller = _Transport()
    instance.depth_image_m = depth_image_m
    instance.camera_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    robot_actions = _panda_actions()
    instance.controller = types.SimpleNamespace(
        perception=types.SimpleNamespace(
            robot_camera=_Camera(world_pose=world_pose, deprojected=deprojected)
        ),
        action=types.SimpleNamespace(robot_action_class=robot_actions),
        robot_info=robot_actions.robot_info,
    )
    instance._refresh_camera_frame_once = lambda timeout_sec=None: True
    return instance


class _Select:
    def __init__(self, index):
        self.index = index


def test_manual_waypoint_applies_the_offset_and_the_reachable_range_clamp():
    actions = _panda_actions()

    waypoint = actions.low_level_go_world_point([0.45, 0.05, 0.10], tcp_z_offset_m=0.05)
    pose = waypoint[0]["pos_end_effector"]

    assert pose[:3] == pytest.approx([0.45, 0.05, 0.15])
    assert pose[3:] == actions.init_quaternion
    # A manual move keeps the gripper where it is.
    assert "gripper" not in waypoint[0]

    minimum, maximum = actions.command_z_bounds_m
    assert (
        actions.low_level_go_world_point([0.45, 0.05, -5.0])[0]["pos_end_effector"][2]
        == minimum
    )
    assert (
        actions.low_level_go_world_point([0.45, 0.05, 5.0])[0]["pos_end_effector"][2]
        == maximum
    )


def test_click_moves_to_the_dense_world_point_under_the_pixel():
    instance = _svlr(world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0])

    status = instance.move_to_clicked_pixel(True, 0.05, _Select([120, 90]))

    assert len(instance.camera_controller.sent) == 1
    assert instance.camera_controller.sent[0][0]["pos_end_effector"] == pytest.approx(
        [0.45, 0.05, 0.15, 1.0, 0.0, 0.0, 0.0]
    )
    # Two clicks on the same point are two requests, not a duplicate resend.
    assert instance.camera_controller.gate_cleared == 1
    assert "Moved to pixel (120, 90)" in status
    assert "completed" in status


def test_click_falls_back_to_single_pixel_depth_without_a_dense_cloud():
    depth = np.full((240, 320), 0.42, dtype=np.float32)
    instance = _svlr(
        world_pose=None,
        deprojected=[0.30, 0.10, 0.20, 1.0, 0.0, 0.0, 0.0],
        depth_image_m=depth,
    )

    status = instance.move_to_clicked_pixel(True, 0.02, _Select([160, 120]))

    assert (
        instance.controller.perception.robot_camera.projection_depths
        == pytest.approx([0.42])
    )
    assert instance.camera_controller.sent[0][0]["pos_end_effector"][
        :3
    ] == pytest.approx([0.30, 0.10, 0.22])
    assert "single-pixel depth" in status


def test_click_without_any_depth_sends_nothing():
    instance = _svlr(world_pose=None, depth_image_m=None)

    status = instance.move_to_clicked_pixel(True, 0.05, _Select([160, 120]))

    assert instance.camera_controller.sent == []
    assert "no valid depth" in status


def test_click_is_inert_until_it_is_armed():
    instance = _svlr(world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0])

    status = instance.move_to_clicked_pixel(False, 0.05, _Select([120, 90]))

    assert instance.camera_controller.sent == []
    assert "disabled" in status


def test_manual_commands_are_refused_while_the_robot_is_working():
    busy_states = (
        ("perception_pipeline_is_running", True, "perception is running"),
        ("language_pipeline_has_run", True, "LLM action batch"),
        ("robot_is_idle", False, "robot is busy"),
    )

    for attribute, value, expected in busy_states:
        instance = _svlr(world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0])
        if attribute == "perception_pipeline_is_running":
            instance.perception_pipeline_is_running = value
        else:
            setattr(instance.robot_controller, attribute, value)

        click_status = instance.move_to_clicked_pixel(True, 0.05, _Select([120, 90]))
        home_status = instance.reset_to_home()
        gripper_status = instance.open_gripper()

        assert instance.camera_controller.sent == []
        assert expected in click_status
        assert expected in home_status
        assert expected in gripper_status


def test_manual_commands_are_refused_without_the_flag():
    instance = _svlr(
        world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0],
        manual_control_enabled=False,
    )

    click_status = instance.move_to_clicked_pixel(True, 0.05, _Select([120, 90]))
    home_status = instance.reset_to_home()
    gripper_status = instance.open_gripper()

    assert instance.camera_controller.sent == []
    assert "--enable-manual-control" in click_status
    assert "--enable-manual-control" in home_status
    assert "--enable-manual-control" in gripper_status


def test_manual_control_flag_defaults_to_off(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--simulation"])
    assert parser_args().enable_manual_control is False

    monkeypatch.setenv("SVLR_ENABLE_MANUAL_CONTROL", "1")
    assert parser_args().enable_manual_control is True

    monkeypatch.setattr(
        sys, "argv", ["main.py", "--simulation", "--no-enable-manual-control"]
    )
    assert parser_args().enable_manual_control is False


def test_invalid_offset_falls_back_to_the_default():
    instance = _svlr(world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0])

    status = instance.move_to_clicked_pixel(True, "", _Select([10, 10]))

    commanded_z = instance.camera_controller.sent[0][0]["pos_end_effector"][2]
    assert commanded_z == pytest.approx(0.10 + MANUAL_MOVE_DEFAULT_Z_OFFSET_M)
    assert f"{MANUAL_MOVE_DEFAULT_Z_OFFSET_M:+.3f}" in status


def test_click_on_a_real_robot_reprojects_from_a_fresh_pose():
    """The camera is eye-in-hand, so a stale TCP pose moves every pixel."""
    instance = _svlr(
        world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0], simulation=False
    )

    instance.move_to_clicked_pixel(True, 0.05, _Select([120, 90]))

    assert instance.robot_controller.pose_refreshed == 1

    instance.robot_controller.refresh_robot_pose = lambda timeout_sec=1.0: False
    instance.camera_controller.sent.clear()
    status = instance.move_to_clicked_pixel(True, 0.05, _Select([120, 90]))

    assert instance.camera_controller.sent == []
    assert "fresh robot pose" in status


def test_home_button_sends_the_configured_init_pose_and_gripper():
    instance = _svlr(world_pose=[0.45, 0.05, 0.10, 1.0, 0.0, 0.0, 0.0])
    robot_actions = instance.controller.action.robot_action_class

    status = instance.reset_to_home()

    assert instance.camera_controller.sent == [
        [
            {
                "pos_end_effector": robot_actions.init_pose,
                "gripper": robot_actions.init_gripper,
            }
        ]
    ]
    assert "Home pose" in status


def test_open_gripper_sends_only_the_configured_open_width():
    instance = _svlr()
    open_width = instance.controller.robot_info["gripper"]["open"]

    status = instance.open_gripper()

    assert instance.camera_controller.sent == [[{"gripper": open_width}]]
    assert "Gripper opened" in status


def test_open_gripper_forgets_the_held_object():
    instance = _svlr()
    notifications = []
    world_memory = types.SimpleNamespace(held_object="pink coin", held_entity=object())

    def release_held_object():
        world_memory.held_object = None
        world_memory.held_entity = None

    world_memory.release_held_object = release_held_object
    instance.controller.action.world_memory = world_memory
    instance.controller.action.notify = notifications.append

    instance.open_gripper()

    assert world_memory.held_object is None
    assert notifications == ["Released pink coin: the gripper was opened."]
