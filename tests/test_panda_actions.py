"""PANDA's half of the shared action implementation.

PANDA now runs the same geometry, waypoints and sequences as the simulation
profile; what remains PANDA-specific is configuration. These tests cover the
config-driven behaviour -- the reachable-Z clamp, the release clearance and the
plan-time reachability guard -- rather than a separate implementation.

The shared logic itself is covered by test_rmbench_place_geometry.py, and the
two profiles are proven equivalent by test_shared_action_logic.py.
"""

from __future__ import annotations

import math

import pytest

from actions.call_actions import call_robot_class
from src.entity import Entity

Z_MIN = -0.07
Z_MAX = 0.58
RELEASE_CLEARANCE_M = 0.005


@pytest.fixture
def robot():
    return call_robot_class("PANDA")


def make_entity(name, position, *, height_m=None, surface_z=None):
    entity = Entity(name)
    entity.robot_frame_pos = list(position)
    entity.camera_frame_pos = list(position)
    entity.found = True
    if height_m is not None:
        entity.world_xyz_stats = {"z_extent_m": height_m}
        entity.debug_metadata["world_xyz_stats"] = entity.world_xyz_stats
    if surface_z is not None:
        entity.debug_metadata["symbolic_position"] = {
            "symbol": "initial",
            "placement_surface_z_m": surface_z,
        }
    return entity


# ---------------------------------------------------------------------------
# Configuration


def test_the_reachable_range_comes_from_the_robot_json(robot):
    assert robot.command_z_bounds_m == (Z_MIN, Z_MAX)
    assert robot.high_z_m == pytest.approx(Z_MAX)
    assert robot.place_tcp_clearance_m == pytest.approx(RELEASE_CLEARANCE_M)


def test_panda_policy_flags(robot):
    assert robot.open_gripper_before_pick is True
    assert robot.return_to_init_end_of_batch is True
    assert robot.validate_place_release_z is True
    # A real hand presses with the fingertips, not with splayed fingers.
    assert robot.press_open_gripper_at_contact is False
    assert robot.return_to_init_after_pick_and_place is False


# ---------------------------------------------------------------------------
# Placement


def test_release_sits_a_clearance_above_the_destination_top(robot):
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    destination = make_entity("destination", (0.40, -0.10, 0.02))

    target, height, enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert target[:2] == pytest.approx([0.40, -0.10])
    assert target[2] == pytest.approx(0.02 + 0.04 + RELEASE_CLEARANCE_M)
    assert height == pytest.approx(0.04)
    assert enclosing is False
    assert symbolic is False


def test_a_remembered_pose_releases_above_its_own_support_surface(robot):
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    remembered = make_entity(
        "held initial position", (0.40, -0.10, 0.09), surface_z=0.015
    )

    target, _height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held
    )

    assert symbolic is True
    assert target[2] == pytest.approx(0.015 + 0.04 + RELEASE_CLEARANCE_M)


def test_without_a_metric_height_the_z_difference_is_used(robot):
    """Shared fallback: estimate the height rather than release at the top.

    Previously PANDA released at the destination's own Z, which drives the held
    object into the surface. Only reachable by calling the geometry directly --
    validate_pick_and_place rejects such a plan before any motion is built.
    """
    held = make_entity("held", (0.30, 0.10, 0.05))
    destination = make_entity("destination", (0.40, -0.10, 0.02))

    target, height, _enclosing, _symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert height == pytest.approx(0.05 - 0.02)
    assert target[2] == pytest.approx(0.02 + 0.03 + RELEASE_CLEARANCE_M)


# ---------------------------------------------------------------------------
# validate_pick_and_place


def test_a_pick_without_metric_height_is_rejected(robot):
    error = robot.validate_pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05)),
        make_entity("tray", (0.40, -0.10, 0.02)),
    )

    assert error == "no reliable metric height for picked object 'mug'"


def test_a_non_finite_release_is_rejected(robot):
    error = robot.validate_pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05), height_m=0.04),
        make_entity("tray", (0.40, -0.10, math.nan)),
    )

    assert error == "invalid place release Z for 'tray'"


def test_a_release_above_the_reachable_range_is_rejected(robot):
    error = robot.validate_pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05), height_m=0.04),
        make_entity("shelf", (0.40, -0.10, 0.90)),
    )

    assert error is not None
    assert error.startswith(
        "place release Z 0.9450m for 'shelf' is outside PANDA range"
    )


def test_a_release_below_the_reachable_range_is_rejected(robot):
    error = robot.validate_pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05), height_m=0.04),
        make_entity("pit", (0.40, -0.10, -0.50)),
    )

    assert error is not None
    assert error.startswith("place release Z -0.4550m for 'pit' is outside PANDA range")


def test_a_reachable_placement_is_accepted(robot):
    error = robot.validate_pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05), height_m=0.04),
        make_entity("tray", (0.40, -0.10, 0.02)),
    )

    assert error is None


def test_a_rejected_plan_produces_no_motion(robot):
    steps = robot.pick_and_place(
        make_entity("mug", (0.30, 0.10, 0.05)),
        make_entity("tray", (0.40, -0.10, 0.02)),
    )

    assert steps == []


def test_the_simulation_profile_validates_nothing(robot):
    """The guard is config, not code: RMBench accepts what PANDA rejects."""
    simulation = call_robot_class("RMBENCH")

    assert (
        simulation.validate_pick_and_place(
            make_entity("mug", (0.30, 0.10, 0.05)),
            make_entity("shelf", (0.40, -0.10, 0.90)),
        )
        is None
    )


# ---------------------------------------------------------------------------
# Z clamping -- uneven before the shared implementation, uniform now


@pytest.mark.parametrize(
    ("method", "entity_z", "expected"),
    [
        ("low_level_go_low", -0.50, Z_MIN),
        ("low_level_go_low", 5.00, Z_MAX),
        ("low_level_go_mid", -10.0, Z_MIN),
        ("low_level_go_press_contact", -10.0, Z_MIN),
        ("low_level_go_press_down", 10.0, Z_MAX),
    ],
)
def test_every_waypoint_is_clamped(robot, method, entity_z, expected):
    entity = make_entity("target", (0.30, 0.10, entity_z))

    command = getattr(robot, method)(entity)

    assert command[0]["pos_end_effector"][2] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("method", "destination_z", "expected"),
    [
        ("low_level_go_place_low", -10.0, Z_MIN),
        ("low_level_go_place_low", 10.0, Z_MAX),
        ("low_level_go_place_approach", -10.0, Z_MIN),
        ("low_level_go_place_approach", 10.0, Z_MAX),
    ],
)
def test_every_place_waypoint_is_clamped(robot, method, destination_z, expected):
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    destination = make_entity("destination", (0.40, -0.10, destination_z))

    command = getattr(robot, method)(destination, held)

    assert command[0]["pos_end_effector"][2] == pytest.approx(expected)


def test_the_simulation_profile_is_not_clamped(robot):
    """Clamping is opt-in: no command_z_bounds_m key means no clamp at all."""
    simulation = call_robot_class("RMBENCH")

    assert simulation.command_z_bounds_m is None
    assert simulation._clamp_command_z(-99.0) == pytest.approx(-99.0)


def test_the_init_waypoint_bypasses_the_clamp(robot):
    """The perception pose is reachable by definition."""
    command = robot.low_level_go_init()

    assert command[0]["pos_end_effector"] == robot.init_pose
    assert command[0]["gripper"] == robot.init_gripper


# ---------------------------------------------------------------------------
# Batch policy


def test_the_batch_ends_by_returning_to_the_perception_pose(robot):
    assert robot.end_of_sequence_low_level_actions() == [
        {"function": "go_init", "params": [], "entity": None, "tracking": False}
    ]


def test_the_simulation_profile_returns_to_init_per_action_instead(robot):
    simulation = call_robot_class("RMBENCH")

    assert simulation.end_of_sequence_low_level_actions() == []
    assert simulation.return_to_init_after_pick_and_place is True
