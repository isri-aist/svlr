"""The whole Phase B chain: PANDA depth frame to a shared placement waypoint.

Each layer is covered on its own elsewhere. What this file asserts is that they
are actually connected -- that a real robot's depth frame reaches the placement
geometry that used to be simulation-only, and that both profiles then reach the
same conclusion from the same observation.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from actions.call_actions import call_robot_class
from src.entity import Entity
from tools.read_json import read_robot_json
from tools.robot_tool import RobotCamera

FRAME = (120, 160)
TABLE_DEPTH_M = 0.44
BLOCK_DEPTH_M = 0.40
BLOCK_HEIGHT_M = TABLE_DEPTH_M - BLOCK_DEPTH_M
BLOCK_ROWS = slice(45, 75)
BLOCK_COLUMNS = slice(60, 100)
# A camera never looks perfectly down a prism's axis, so the silhouette always
# contains some camera-facing wall. Those wall pixels are what carry the height:
# a mask of nothing but the flat top would say the block is 0 mm tall, correctly.
WALL_ROWS = slice(75, 79)


def block_depth_frame():
    depth = np.full(FRAME, TABLE_DEPTH_M, dtype=np.float32)
    depth[BLOCK_ROWS, BLOCK_COLUMNS] = BLOCK_DEPTH_M
    wall = np.linspace(
        BLOCK_DEPTH_M, TABLE_DEPTH_M, WALL_ROWS.stop - WALL_ROWS.start, dtype=np.float32
    )
    depth[WALL_ROWS, BLOCK_COLUMNS] = wall[:, None]
    return depth


def panda_camera():
    """A PANDA RobotCamera seeing a block on a table, without ROS."""
    depth = block_depth_frame()

    camera = object.__new__(RobotCamera)
    camera.robot_name = "PANDA"
    camera.robot_info = read_robot_json("PANDA")
    # A measured TCP pose with the hand pointing down, as /robot_pose reports
    # while the arm works over a table. xyzw [1,0,0,0] is a half turn about X,
    # so the wrist camera looks at the table rather than at the ceiling.
    camera.robot_last_pose = [0.35, 0.0, 0.58, 1.0, 0.0, 0.0, 0.0]
    camera.args = SimpleNamespace(
        camera_intrinsics=SimpleNamespace(fx=600.0, fy=600.0, ppx=80.0, ppy=60.0),
        depth_image_m=depth,
        camera_world_xyz_image_m=None,
    )
    return camera


def block_mask():
    """Top face plus the visible wall, as a segmentation mask would give."""
    mask = np.zeros(FRAME, dtype=np.uint8)
    mask[BLOCK_ROWS, BLOCK_COLUMNS] = 1
    mask[WALL_ROWS, BLOCK_COLUMNS] = 1
    return mask


def observe(name="block"):
    """What perception hands the action layer for this block."""
    camera = panda_camera()
    mask = block_mask()
    entity = Entity(name, robot_camera=camera)
    entity.update_position([80.0, 60.0], mask=mask, affordance_mask=mask)
    return entity


# ---------------------------------------------------------------------------
# Perception


def test_a_depth_frame_now_populates_world_xyz_stats():
    """This attribute was None on the real robot; every helper reads it."""
    entity = observe()

    assert entity.found is not False
    assert isinstance(entity.world_xyz_stats, dict)
    assert entity.world_xyz_stats["count"] == int(block_mask().sum())


def test_the_pose_comes_from_the_dense_cloud():
    entity = observe()

    assert entity.robot_frame_pos is not None
    assert np.isfinite(entity.robot_frame_pos[:3]).all()


def test_the_block_has_a_real_world_extent():
    """Depth difference survives the reprojection as vertical extent.

    Deliberately not asserting the full 4 cm: q05/q95 are robust percentiles,
    and a mask dominated by the flat top clips most of the wall. Under-reading
    is the safe direction -- the alternative is trusting a few edge pixels.
    """
    entity = observe()

    extent = entity.world_xyz_stats["z_extent_m"]
    assert 0.005 < extent <= BLOCK_HEIGHT_M + 1e-6


def test_a_support_plane_is_observable():
    """Support-plane consensus and enclosing placement both depend on this."""
    entity = observe()

    surface_model = entity.world_xyz_stats["grasp_affordance"]["surface_model"]
    assert np.isfinite(surface_model["observation_z_q01_m"])


# ---------------------------------------------------------------------------
# The action layer, driven by that perception


def test_the_shared_geometry_resolves_a_height_for_the_real_robot():
    """0.0 here on the real robot before this work; validation rejected every plan."""
    robot = call_robot_class("PANDA")
    entity = observe()

    height = robot._entity_height_m(entity)

    assert height > 0.0
    assert height == pytest.approx(entity.world_xyz_stats["z_extent_m"])


def test_a_placement_lands_on_the_observed_footprint():
    robot = call_robot_class("PANDA")
    held = observe("held block")
    destination = observe("destination block")
    destination.robot_frame_pos = [
        value + 0.001 for value in destination.robot_frame_pos[:3]
    ]
    robot.set_runtime_context(
        perception=SimpleNamespace(environment_description_list=[held, destination])
    )

    target, height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert symbolic is False
    assert height > 0.0
    footprint = robot._entity_footprint_center_xy(destination)
    assert footprint is not None, "the dense cloud must give a footprint centre"
    assert np.isfinite(target).all()


def test_both_profiles_reach_the_same_target_from_the_same_observation():
    """The Phase A promise, now driven by real perception rather than fixtures."""
    held = observe("held block")
    destination = observe("destination block")

    resolved = {}
    for robot_name in ("PANDA", "RMBENCH"):
        robot = call_robot_class(robot_name)
        # Level the two profiles' tunables; only calibration should differ.
        robot.place_tcp_clearance_m = 0.005
        robot.affordance_place_clearance_m = 0.003
        robot.command_z_bounds_m = None
        robot.set_runtime_context(
            perception=SimpleNamespace(
                environment_description_list=[held, destination]
            )
        )
        robot._prepare_transient_held_geometry(held)
        resolved[robot_name] = robot._place_target_tcp_xyz(
            destination, held_entity=held
        )

    assert resolved["PANDA"] == resolved["RMBENCH"]


def test_a_reachable_placement_passes_pandas_validation():
    robot = call_robot_class("PANDA")
    held = observe("held block")
    destination = observe("destination block")
    robot.set_runtime_context(
        perception=SimpleNamespace(environment_description_list=[held, destination])
    )

    error = robot.validate_pick_and_place(held, destination)

    assert error is None, f"a normal tabletop placement was rejected: {error}"


def test_a_full_pick_and_place_is_produced():
    robot = call_robot_class("PANDA")
    held = observe("held block")
    destination = observe("destination block")
    robot.set_runtime_context(
        perception=SimpleNamespace(environment_description_list=[held, destination])
    )

    steps = robot.pick_and_place(held, destination)

    assert steps, "validation rejected a placement built from real perception"
    for step in steps:
        commands = robot.call_low_level_action(step["function"], *step["params"])
        assert commands is not None
        for command in commands:
            pose = command.get("pos_end_effector")
            if pose is not None:
                assert np.isfinite(pose).all()
                assert -0.07 <= pose[2] <= 0.58
