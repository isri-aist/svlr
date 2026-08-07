"""Pins the eye-in-hand camera-to-robot transform.

``camera_to_robot`` is about to be refactored so a vectorised depth
reprojection can reuse the exact same matrix chain. These tests fix its output
first, so the extraction can be proven to be a pure move, and they document the
quaternion convention at the seam where the two orderings meet.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tools.read_json import read_robot_json
from tools.robot_tool import (
    RobotCamera,
    _command_pose_to_xyzw_pose,
    _pose_to_matrix,
)

IDENTITY_TCP_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # xyzw


@pytest.fixture
def camera():
    """A RobotCamera wired to the real PANDA calibration, without ROS."""
    instance = object.__new__(RobotCamera)
    instance.args = SimpleNamespace()
    instance.robot_name = "PANDA"
    instance.robot_info = read_robot_json("PANDA")
    instance.robot_last_pose = list(IDENTITY_TCP_POSE)
    return instance


def expected_point(camera, camera_point):
    """The documented chain: p_base = T_base_tcp @ T_tcp_camera @ p_camera + offset."""
    calibration = camera.robot_info["eye_in_hand"]
    translation = calibration["translation"]
    rotation = calibration["rotation"]
    tcp_camera = _pose_to_matrix(
        [
            translation["x"],
            translation["y"],
            translation["z"],
            rotation["x"],
            rotation["y"],
            rotation["z"],
            rotation["w"],
        ]
    )
    base_tcp = _pose_to_matrix(camera.robot_last_pose)
    point = base_tcp @ tcp_camera @ np.array([*camera_point, 1.0], dtype=float)
    offset = calibration["offset"]
    return [
        point[0] + offset["x"],
        point[1] + offset["y"],
        point[2] + offset["z"],
    ]


@pytest.mark.parametrize(
    "camera_point",
    [(0.0, 0.0, 0.30), (0.05, -0.02, 0.42), (-0.11, 0.07, 0.65)],
)
def test_camera_to_robot_follows_the_calibration_chain(camera, camera_point):
    pose = camera.camera_to_robot(list(camera_point))

    assert pose[:3] == pytest.approx(expected_point(camera, camera_point))


def test_camera_to_robot_returns_the_fixed_command_orientation(camera):
    """Position comes from the camera; orientation is always the init pose."""
    pose = camera.camera_to_robot([0.0, 0.0, 0.30])

    assert len(pose) == 7
    assert pose[3:] == pytest.approx(
        camera.robot_info["init_pose"]["pos_end_effector"][3:]
    )


def test_camera_to_robot_tracks_the_live_tcp_pose(camera):
    """Moving the arm must move the deprojected point with it."""
    at_origin = camera.camera_to_robot([0.0, 0.0, 0.30])
    camera.robot_last_pose = [0.10, -0.05, 0.20, 0.0, 0.0, 0.0, 1.0]

    shifted = camera.camera_to_robot([0.0, 0.0, 0.30])

    assert shifted[0] == pytest.approx(at_origin[0] + 0.10)
    assert shifted[1] == pytest.approx(at_origin[1] - 0.05)
    assert shifted[2] == pytest.approx(at_origin[2] + 0.20)


def test_the_shared_matrix_is_what_camera_to_robot_applies(camera):
    """One definition of the chain, so the vectorised form cannot drift."""
    camera_point = np.array([0.05, -0.02, 0.42], dtype=float)

    base_camera = camera._base_from_camera_matrix()
    through_matrix = (
        base_camera @ np.array([*camera_point, 1.0], dtype=float)
    )[:3] + camera._eye_in_hand_offset()

    assert camera.camera_to_robot(list(camera_point))[:3] == pytest.approx(
        through_matrix
    )


def test_the_inverse_round_trips(camera):
    camera_point = [0.05, -0.02, 0.42]

    robot_position = camera.camera_to_robot(camera_point)[:3]

    assert camera._robot_to_camera_position(robot_position) == pytest.approx(
        camera_point
    )


def test_a_profile_without_eye_in_hand_reports_it(camera):
    """UR10 and SO100 used to raise a bare KeyError from inside the transform."""
    camera.robot_info = dict(camera.robot_info)
    camera.robot_info.pop("eye_in_hand")

    assert camera._base_from_camera_matrix() is None
    with pytest.raises(ValueError, match="eye_in_hand"):
        camera.camera_to_robot([0.0, 0.0, 0.30])


def test_a_short_camera_point_is_rejected(camera):
    with pytest.raises(ValueError):
        camera.camera_to_robot([0.0, 0.0])


def test_a_short_robot_pose_is_rejected(camera):
    camera.robot_last_pose = [0.0, 0.0, 0.0]

    with pytest.raises(ValueError):
        camera.camera_to_robot([0.0, 0.0, 0.30])


# ---------------------------------------------------------------------------
# Quaternion convention at the command/pose seam


def test_pose_to_matrix_reads_xyzw():
    """A 180 deg turn about Z, written xyzw, must come back as one."""
    matrix = _pose_to_matrix([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    assert matrix[:3, :3] == pytest.approx(np.diag([-1.0, -1.0, 1.0]), abs=1e-12)


def test_the_init_pose_quaternion_is_a_wxyz_command():
    """PANDA's init orientation is the identity, written w-first.

    ``controller/ros_controller.py`` maps ``pos_end_effector[3]`` onto
    ``orientation.w``, so every quaternion in a robot JSON init pose is wxyz.
    """
    seed = read_robot_json("PANDA")["init_pose"]["pos_end_effector"]

    assert seed[3:] == [1.0, 0.0, 0.0, 0.0]
    w, x, y, z = seed[3:]
    assert _pose_to_matrix([*seed[:3], x, y, z, w])[:3, :3] == pytest.approx(
        np.eye(3), abs=1e-12
    )


def test_a_command_pose_is_reordered_before_it_seeds_robot_last_pose():
    """The seed must survive the wxyz command / xyzw pose boundary.

    Read straight through, PANDA's identity command ``[1, 0, 0, 0]`` becomes a
    180 degree turn about X, which flips every deprojected point until a live
    ``/robot_pose`` replaces the seed -- and nothing replaces it under
    ``--simulation``.
    """
    command = read_robot_json("PANDA")["init_pose"]["pos_end_effector"]

    assert _pose_to_matrix(command)[:3, :3] == pytest.approx(
        np.diag([1.0, -1.0, -1.0]), abs=1e-12
    ), "the misreading this reorder exists to prevent"

    seeded = _command_pose_to_xyzw_pose(command)

    assert seeded[:3] == pytest.approx(command[:3])
    assert _pose_to_matrix(seeded)[:3, :3] == pytest.approx(np.eye(3), abs=1e-12)


@pytest.mark.parametrize(
    "robot_name", ["PANDA", "RMBENCH", "UR10", "SO100"]
)
def test_every_profile_seeds_a_usable_pose(robot_name):
    command = read_robot_json(robot_name)["init_pose"]["pos_end_effector"]

    seeded = _command_pose_to_xyzw_pose(command)

    assert len(seeded) == 7
    assert _pose_to_matrix(seeded).shape == (4, 4)


def test_a_short_command_pose_is_passed_through():
    assert _command_pose_to_xyzw_pose([0.1, 0.2]) == [0.1, 0.2]
