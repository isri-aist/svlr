"""Reprojecting a real depth frame into the dense world XYZ the geometry wants.

The RMBench bridge sends per-pixel world XYZ directly. A depth camera has the
same information, so it is reprojected rather than left as a simulation-only
capability. The load-bearing property is that the per-pixel form agrees with the
single-point transform exactly -- otherwise the placement geometry and the
overlay would disagree about where an object is.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tools.read_json import read_robot_json
from tools.robot_tool import RobotCamera, _command_pose_to_xyzw_pose

INTRINSICS = SimpleNamespace(fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)
SHAPE = (24, 32)


def make_camera(depth=None, *, enabled=True, tcp_pose=None):
    camera = object.__new__(RobotCamera)
    camera.robot_name = "PANDA"
    camera.robot_info = read_robot_json("PANDA")
    if not enabled:
        camera.robot_info = dict(camera.robot_info)
        camera.robot_info["depth_world_xyz"] = {"enabled": False}
    camera.robot_last_pose = tcp_pose or _command_pose_to_xyzw_pose(
        camera.robot_info["init_pose"]["pos_end_effector"]
    )
    camera.args = SimpleNamespace(
        camera_intrinsics=INTRINSICS,
        depth_image_m=depth,
        camera_world_xyz_image_m=None,
    )
    return camera


def flat_depth(value=0.4):
    return np.full(SHAPE, value, dtype=np.float32)


# ---------------------------------------------------------------------------
# Agreement with the single-point transform


def test_every_pixel_matches_camera_to_robot():
    """The anti-drift test: per-pixel and per-point must be the same chain."""
    depth = flat_depth()
    camera = make_camera(depth)

    world = camera._depth_world_xyz_image()

    assert world.shape == (*SHAPE, 3)
    for row in (0, SHAPE[0] // 2, SHAPE[0] - 1):
        for column in (0, SHAPE[1] // 2, SHAPE[1] - 1):
            expected = camera.camera_to_robot(
                camera._runtime_intrinsics_point(
                    [float(column), float(row)],
                    projection_depth_m=float(depth[row, column]),
                )
            )[:3]
            assert world[row, column] == pytest.approx(expected, abs=1e-5)


def test_a_varying_depth_field_still_matches():
    depth = np.linspace(0.2, 0.9, SHAPE[0] * SHAPE[1], dtype=np.float32).reshape(SHAPE)
    camera = make_camera(depth)

    world = camera._depth_world_xyz_image()

    for row, column in ((3, 7), (11, 20), (23, 31)):
        expected = camera.camera_to_robot(
            camera._runtime_intrinsics_point(
                [float(column), float(row)],
                projection_depth_m=float(depth[row, column]),
            )
        )[:3]
        assert world[row, column] == pytest.approx(expected, abs=1e-5)


def test_moving_the_arm_moves_the_cloud():
    """The cloud is anchored to the base, so translating the TCP translates it."""
    depth = flat_depth()
    start = make_camera(depth)
    start_translation = np.asarray(start.robot_last_pose[:3], dtype=float)
    delta = np.array([0.10, -0.05, 0.20])

    at_start = start._depth_world_xyz_image().copy()
    moved = make_camera(
        depth,
        tcp_pose=[*(start_translation + delta), *start.robot_last_pose[3:]],
    )._depth_world_xyz_image()

    assert moved[5, 5] == pytest.approx(at_start[5, 5] + delta, abs=1e-5)


# ---------------------------------------------------------------------------
# Invalid depth


@pytest.mark.parametrize("value", [0.0, np.nan, 0.01, 5.0, -1.0])
def test_out_of_range_depth_becomes_nan_not_zero(value):
    """A zero here would drag every percentile toward the robot base."""
    depth = flat_depth()
    depth[4, 4] = value
    camera = make_camera(depth)

    world = camera._depth_world_xyz_image()

    assert np.isnan(world[4, 4]).all()
    assert np.isfinite(world[5, 5]).all()


def test_the_valid_range_is_configurable():
    depth = flat_depth(0.9)
    camera = make_camera(depth)
    camera.robot_info = dict(camera.robot_info)
    camera.robot_info["depth_world_xyz"] = {
        "enabled": True,
        "min_range_m": 0.05,
        "max_range_m": 0.5,
    }

    assert np.isnan(camera._depth_world_xyz_image()).all()


def test_a_nonsensical_range_falls_back_to_the_default():
    camera = make_camera(flat_depth())
    camera.robot_info = dict(camera.robot_info)
    camera.robot_info["depth_world_xyz"] = {
        "enabled": True,
        "min_range_m": 2.0,
        "max_range_m": 1.0,
    }

    assert camera._depth_world_xyz_range_m() == (0.05, 1.5)


# ---------------------------------------------------------------------------
# Gating and wiring


def test_the_reprojection_is_opt_in():
    assert make_camera(flat_depth(), enabled=False)._depth_world_xyz_image() is None


@pytest.mark.parametrize(
    "broken",
    [
        {"depth_image_m": None},
        {"camera_intrinsics": None},
        {"camera_intrinsics": SimpleNamespace(fx=0.0, fy=600.0, ppx=1.0, ppy=1.0)},
        {"camera_intrinsics": SimpleNamespace(fy=600.0)},
    ],
)
def test_missing_inputs_yield_no_cloud(broken):
    camera = make_camera(flat_depth())
    for name, value in broken.items():
        setattr(camera.args, name, value)

    assert camera._depth_world_xyz_image() is None


def test_a_profile_without_calibration_yields_no_cloud():
    camera = make_camera(flat_depth())
    camera.robot_info = dict(camera.robot_info)
    camera.robot_info.pop("eye_in_hand")

    assert camera._depth_world_xyz_image() is None


def test_the_bridge_image_wins_when_present():
    """RMBench keeps sending its own; the reprojection is only a fallback."""
    camera = make_camera(flat_depth())
    bridge = np.zeros((*SHAPE, 3), dtype=np.float32)
    camera.args.camera_world_xyz_image_m = bridge

    assert camera._current_world_xyz_image() is bridge


def test_the_reprojection_is_used_when_the_bridge_is_silent():
    camera = make_camera(flat_depth())

    world = camera._current_world_xyz_image()

    assert world is not None
    assert world.shape == (*SHAPE, 3)


def test_the_cloud_is_cached_per_frame_and_pose():
    camera = make_camera(flat_depth())

    first = camera._depth_world_xyz_image()
    assert camera._depth_world_xyz_image() is first

    camera.robot_last_pose = [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    assert camera._depth_world_xyz_image() is not first


# ---------------------------------------------------------------------------
# The point of all this


def box_on_a_table(table_m=0.44, top_m=0.40):
    """A raised patch on a flat surface, as a depth camera would see it."""
    depth = np.full((120, 160), table_m, dtype=np.float32)
    depth[45:75, 60:100] = top_m
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[45:75, 60:100] = 1
    return depth, mask


def table_camera(depth):
    camera = make_camera(depth)
    camera.args.camera_intrinsics = SimpleNamespace(
        fx=600.0, fy=600.0, ppx=80.0, ppy=60.0
    )
    return camera


def test_the_shared_geometry_now_resolves_for_a_depth_camera():
    """sim_world_robot_stats is what every placement helper reads."""
    depth = flat_depth()
    camera = make_camera(depth)
    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[8:16, 10:22] = 1

    stats = camera.sim_world_robot_stats([16.0, 12.0], mask=mask)

    assert stats is not None
    assert stats["count"] == int(mask.sum())
    assert np.isfinite(stats["q05_m"]).all()
    assert np.isfinite(stats["q95_m"]).all()


def test_a_depth_camera_now_produces_a_grasp_affordance():
    """Needs grasp_affordance_geometry in the robot JSON as well as the cloud."""
    depth, mask = box_on_a_table()
    camera = table_camera(depth)

    stats = camera.sim_world_robot_stats(
        [80.0, 60.0], mask=mask, affordance_mask=mask
    )

    affordance = stats["grasp_affordance"]
    assert "selected" in affordance or "affordance_reliable" in affordance
    surface_model = affordance["surface_model"]
    # These two unlock support-plane consensus and the class-median height.
    assert np.isfinite(surface_model["observation_z_q01_m"])
    assert np.isfinite(surface_model["observation_z_extent_m"])


def test_without_the_gripper_geometry_there_is_no_affordance():
    depth, mask = box_on_a_table()
    camera = table_camera(depth)
    camera.robot_info = dict(camera.robot_info)
    camera.robot_info.pop("grasp_affordance_geometry")

    stats = camera.sim_world_robot_stats(
        [80.0, 60.0], mask=mask, affordance_mask=mask
    )

    assert "grasp_affordance" not in stats


def test_the_gripper_geometry_is_the_same_hand_as_the_simulation():
    panda = read_robot_json("PANDA")["grasp_affordance_geometry"]
    simulation = read_robot_json("RMBENCH")["grasp_affordance_geometry"]

    for field in (
        "max_opening_m",
        "finger_closing_thickness_m",
        "finger_tangent_width_m",
        "finger_length_m",
    ):
        assert panda[field] == simulation[field]

    # The one genuine difference: RMBench measures from SAPIEN's panda_hand,
    # PANDA commands panda_hand_tcp, which the URDF places 0.1034 m further out.
    assert panda["tcp_to_fingertip_m"] == pytest.approx(
        simulation["tcp_to_fingertip_m"] - 0.1034, abs=1e-6
    )
    # GripperGeometry.from_mapping rejects a non-positive value outright.
    assert panda["tcp_to_fingertip_m"] > 0.0
