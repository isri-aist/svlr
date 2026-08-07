"""Pins RMBench's placement geometry -- the algorithm the refactor preserves.

``_place_target_tcp_xyz`` picks between five quite different strategies
depending on what the dense world-XYZ observation supports: a reliable grasp
affordance, a remembered symbolic pose, a rotated placement, a larger hollow
body being lowered onto a support, or nothing at all. Each branch is asserted
against a value derived from the fixture rather than copied from a run, so a
failure says which branch broke rather than only that a number moved.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from actions.call_actions import call_robot_class
from src.entity import Entity
from src.placement_geometry import entity_height_m

PLACE_CLEARANCE_M = 0.003  # affordance_place_clearance_m in RMBENCH_action.json


@pytest.fixture
def robot():
    return call_robot_class("RMBENCH")


def make_entity(
    name,
    position,
    *,
    height_m=0.04,
    half_extent_xy=0.02,
    support_plane_z=None,
    affordance_tcp=None,
    top_surface_z=None,
    symbol=None,
    subregion=None,
    yaw_rad=None,
    period_rad=None,
):
    """A perceived entity with as much dense-observation geometry as requested."""
    entity = Entity(name)
    entity.robot_frame_pos = list(position)
    entity.camera_frame_pos = list(position)
    entity.found = True

    top_z = position[2] if top_surface_z is None else top_surface_z
    stats = {
        "q05_m": [
            position[0] - half_extent_xy,
            position[1] - half_extent_xy,
            top_z - height_m,
        ],
        "q95_m": [
            position[0] + half_extent_xy,
            position[1] + half_extent_xy,
            top_z,
        ],
        "z_extent_m": height_m,
        "z_visible_extent_m": height_m,
        "z_visible_q99_m": top_z,
    }
    if affordance_tcp is not None:
        surface_model = {"observation_z_extent_m": height_m}
        if support_plane_z is not None:
            surface_model["observation_z_q01_m"] = support_plane_z
        stats["grasp_affordance"] = {
            "affordance_reliable": True,
            "surface_model": surface_model,
            "selected": {
                "reliable": True,
                "top_surface_z_m": top_z,
                "proposed_grasp_pose": {
                    "tcp_position_world_m": list(affordance_tcp)
                },
            },
        }
    elif support_plane_z is not None:
        stats["grasp_affordance"] = {
            "surface_model": {"observation_z_q01_m": support_plane_z}
        }

    entity.world_xyz_stats = stats
    entity.debug_metadata["world_xyz_stats"] = stats
    if symbol is not None:
        entity.debug_metadata["symbolic_position"] = {"symbol": symbol}
    if subregion is not None:
        entity.debug_metadata["destination_subregion"] = subregion
    if yaw_rad is not None:
        entity.orientation_yaw_rad = yaw_rad
        entity.orientation_period_rad = period_rad or 2.0 * math.pi
        entity.orientation_confidence = 0.9
    return entity


def with_scene(robot, entities):
    robot.set_runtime_context(
        perception=SimpleNamespace(environment_description_list=list(entities))
    )


# ---------------------------------------------------------------------------
# _place_target_tcp_xyz -- the five branches


def test_plain_placement_centres_on_the_destination_footprint(robot):
    """No transient geometry: land on the destination footprint, held height up."""
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    destination = make_entity("destination", (0.11, -0.19, 0.02), height_m=0.02)
    with_scene(robot, [held, destination])

    target, height, enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert target[0] == pytest.approx(0.11)  # footprint centre, not robot_frame_pos
    assert target[1] == pytest.approx(-0.19)
    assert target[2] == pytest.approx(0.02 + 0.04)
    assert height == pytest.approx(0.04)
    assert enclosing is False
    assert symbolic is False


def test_transient_geometry_preserves_the_grasp_offset_and_object_bottom(robot):
    """Holding an object off-centre must place its body, not the gripper, on target."""
    held = make_entity(
        "held",
        (0.30, 0.10, 0.05),
        height_m=0.04,
        affordance_tcp=(0.31, 0.105, 0.05),
        top_surface_z=0.05,
    )
    destination = make_entity("destination", (0.11, -0.19, 0.02), height_m=0.02)
    with_scene(robot, [held, destination])
    transient = robot._prepare_transient_held_geometry(held)

    target, _height, enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    offset = transient["tcp_from_object_center_world_xy_m"]
    assert offset[0] == pytest.approx(0.01)  # grasp was 1 cm +x of the body centre
    assert target[0] == pytest.approx(0.11 + offset[0])
    assert target[1] == pytest.approx(-0.19 + offset[1])
    assert target[2] == pytest.approx(
        0.02 + transient["tcp_from_object_bottom_z_m"] + PLACE_CLEARANCE_M
    )
    assert enclosing is False
    assert symbolic is False


def test_symbolic_pose_reuses_the_remembered_grasp_tcp(robot):
    """Putting an object back uses the remembered pose's own affordance TCP."""
    held = make_entity(
        "held",
        (0.30, 0.10, 0.05),
        affordance_tcp=(0.31, 0.105, 0.05),
        top_surface_z=0.05,
    )
    remembered = make_entity(
        "held initial position",
        (0.05, -0.15, 0.03),
        affordance_tcp=(0.055, -0.148, 0.031),
        top_surface_z=0.03,
        symbol="initial",
    )
    with_scene(robot, [held, remembered])
    robot._prepare_transient_held_geometry(held)

    target, height, enclosing, symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held
    )

    assert target == pytest.approx([0.055, -0.148, 0.031])
    assert height == pytest.approx(0.04)
    assert enclosing is False
    assert symbolic is True


def test_symbolic_pose_without_an_affordance_uses_its_recorded_support_surface(robot):
    """Rung 3: put it back at the height it was, not at the marker's own Z.

    Added with the shared placement chain. Previously a remembered pose whose
    dense grasp affordance did not survive released the object at the marker
    position, ignoring how tall the held body is.
    """
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    remembered = make_entity("held initial position", (0.05, -0.15, 0.07))
    remembered.debug_metadata["symbolic_position"] = {
        "symbol": "initial",
        "placement_surface_z_m": 0.012,
    }
    with_scene(robot, [held, remembered])

    target, height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held
    )

    assert symbolic is True
    assert height == pytest.approx(0.04)
    assert target[2] == pytest.approx(0.012 + 0.04 + robot.place_tcp_clearance_m)


def test_a_symbolic_pose_without_a_recorded_surface_keeps_the_marker_position(robot):
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    remembered = make_entity(
        "held initial position", (0.05, -0.15, 0.07), symbol="initial"
    )
    with_scene(robot, [held, remembered])

    target, _height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held
    )

    assert symbolic is True
    assert target[2] == pytest.approx(0.07)


def test_the_recorded_support_surface_can_be_switched_off(robot):
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    remembered = make_entity("held initial position", (0.05, -0.15, 0.07))
    remembered.debug_metadata["symbolic_position"] = {
        "symbol": "initial",
        "placement_surface_z_m": 0.012,
    }
    with_scene(robot, [held, remembered])
    robot.use_symbolic_placement_surface_z = False

    target, _height, _enclosing, _symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held
    )

    assert target[2] == pytest.approx(0.07)


def test_rotated_symbolic_pose_rotates_the_grasp_offset_about_the_footprint(robot):
    """A yaw delta must swing the grasp offset so the body lands square."""
    held = make_entity(
        "held",
        (0.30, 0.10, 0.05),
        affordance_tcp=(0.31, 0.10, 0.05),
        top_surface_z=0.05,
    )
    remembered = make_entity(
        "held initial position",
        (0.05, -0.15, 0.03),
        affordance_tcp=(0.05, -0.15, 0.03),
        top_surface_z=0.03,
        symbol="initial",
    )
    with_scene(robot, [held, remembered])
    transient = robot._prepare_transient_held_geometry(held)

    target, _height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        remembered, held_entity=held, yaw_delta_rad=math.pi / 2.0
    )

    offset = transient["tcp_from_object_center_world_xy_m"]
    assert offset[0] == pytest.approx(0.01)
    # +x offset rotated by +90 deg becomes +y.
    assert target[0] == pytest.approx(0.05, abs=1e-9)
    assert target[1] == pytest.approx(-0.15 + 0.01)
    assert symbolic is True


def test_enclosing_placement_transfers_the_support_plane_difference(robot):
    """A wide hollow body lowered onto a smaller target keeps its support offset."""
    held = make_entity(
        "held",
        (0.30, 0.10, 0.08),
        height_m=0.06,
        half_extent_xy=0.06,
        support_plane_z=0.000,
        affordance_tcp=(0.30, 0.10, 0.08),
        top_surface_z=0.08,
    )
    destination = make_entity(
        "destination",
        (0.11, -0.19, 0.02),
        height_m=0.02,
        half_extent_xy=0.02,
        support_plane_z=0.010,
    )
    # A third observation is required before support-plane consensus engages.
    bystander = make_entity(
        "bystander", (0.00, 0.00, 0.02), height_m=0.02, support_plane_z=0.005
    )
    with_scene(robot, [held, destination, bystander])
    transient = robot._prepare_transient_held_geometry(held)

    target, _height, enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert enclosing is True
    assert symbolic is False
    # Grasp TCP shifted by the change in support height, not by the object height.
    assert target[2] == pytest.approx(transient["grasp_tcp_world_m"][2] + (0.010 - 0.0))


def test_destination_subregion_keeps_the_requested_point(robot):
    """A subregion is an explicit spot: do not recentre it on the footprint."""
    held = make_entity("held", (0.30, 0.10, 0.05), height_m=0.04)
    destination = make_entity(
        "destination",
        (0.11, -0.19, 0.02),
        height_m=0.02,
        subregion={"region": "left half"},
    )
    destination.robot_frame_pos = [0.07, -0.19, 0.02]  # off-centre on purpose
    with_scene(robot, [held, destination])

    target, _height, _enclosing, symbolic = robot._place_target_tcp_xyz(
        destination, held_entity=held
    )

    assert target[0] == pytest.approx(0.07)  # not pulled back to the footprint centre
    assert symbolic is False


# ---------------------------------------------------------------------------
# Transport height


def test_transport_height_falls_back_to_high_z_without_transient_geometry(robot):
    held = make_entity("held", (0.30, 0.10, 0.05))
    with_scene(robot, [held])

    assert robot._transport_command_z(held) == pytest.approx(robot.high_z_m)


def test_transport_height_clears_the_tallest_other_object(robot):
    """The lift must clear obstacles by the held object's own bottom offset."""
    held = make_entity(
        "held",
        (0.30, 0.10, 0.05),
        affordance_tcp=(0.30, 0.10, 0.05),
        top_surface_z=0.05,
    )
    tall = make_entity("tall obstacle", (0.0, 0.0, 0.9), height_m=0.10, top_surface_z=0.9)
    with_scene(robot, [held, tall])
    transient = robot._prepare_transient_held_geometry(held)

    command_z = robot._transport_command_z(held)

    expected = (
        0.9
        + transient["tcp_from_object_bottom_z_m"]
        + robot.affordance_transport_clearance_m
    )
    assert command_z == pytest.approx(max(robot.high_z_m, expected))


# ---------------------------------------------------------------------------
# Scene-wide helpers


def test_class_median_height_recovers_a_partly_hidden_instance(robot):
    """A top-down mask may only show one instance's lid; siblings supply the rest."""
    partial = make_entity("cube_1", (0.10, 0.10, 0.05), height_m=0.003)
    partial.base_name = "cube"
    siblings = [
        make_entity(f"cube_{index + 2}", position, height_m=0.04)
        for index, position in enumerate(((0.20, 0.10, 0.05), (0.30, 0.10, 0.05)))
    ]
    for sibling in siblings:
        sibling.base_name = "cube"
    with_scene(robot, [partial, *siblings])

    assert robot._affordance_object_height_m(partial) == pytest.approx(0.04)


def test_support_plane_consensus_needs_three_observations(robot):
    two = [
        make_entity("a", (0.1, 0.1, 0.02), support_plane_z=0.0),
        make_entity("b", (0.2, 0.1, 0.02), support_plane_z=0.0),
    ]
    with_scene(robot, two)

    assert robot._support_plane_consensus() is None


def test_support_plane_consensus_reports_the_agreed_table_height(robot):
    entities = [
        make_entity("a", (0.1, 0.1, 0.02), support_plane_z=0.000),
        make_entity("b", (0.2, 0.1, 0.02), support_plane_z=0.001),
        make_entity("c", (0.3, 0.1, 0.02), support_plane_z=0.002),
    ]
    with_scene(robot, entities)

    consensus = robot._support_plane_consensus()

    assert consensus["center_world_z_m"] == pytest.approx(0.001, abs=1e-6)
    assert consensus["sample_count"] == 3
    assert consensus["inlier_count"] >= 2


def test_an_occluding_observation_is_rejected_by_consensus(robot):
    entities = [
        make_entity("a", (0.1, 0.1, 0.02), support_plane_z=0.000),
        make_entity("b", (0.2, 0.1, 0.02), support_plane_z=0.001),
        make_entity("c", (0.3, 0.1, 0.02), support_plane_z=0.002),
    ]
    with_scene(robot, entities)
    consensus = robot._support_plane_consensus()

    assert robot._support_plane_is_consistent(0.0015, consensus) is True
    assert robot._support_plane_is_consistent(0.400, consensus) is False


def test_consistency_fails_open_without_a_consensus(robot):
    assert robot._support_plane_is_consistent(0.4, None) is True


# ---------------------------------------------------------------------------
# Height contract
#
# _entity_height_m used to read world_xyz_stats directly and return 0.0 for
# anything it did not recognise. It now shares placement_geometry.entity_height_m
# with the world memory and plan validation, which adds two lower-priority
# sources and an upper bound.


def test_a_visible_extent_now_yields_a_height(robot):
    entity = make_entity("partial", (0.1, 0.1, 0.05), height_m=0.04)
    entity.world_xyz_stats.pop("z_extent_m")

    assert robot._entity_height_m(entity) == pytest.approx(0.04)


def test_a_surface_model_extent_now_yields_a_height(robot):
    entity = make_entity("lidded", (0.1, 0.1, 0.05), height_m=0.04)
    entity.world_xyz_stats = {
        "grasp_affordance": {"surface_model": {"observation_z_extent_m": 0.033}}
    }

    assert robot._entity_height_m(entity) == pytest.approx(0.033)


def test_an_implausibly_tall_extent_is_rejected(robot):
    entity = make_entity("runaway", (0.1, 0.1, 0.05), height_m=0.04)
    entity.world_xyz_stats["z_extent_m"] = 3.0
    entity.world_xyz_stats["z_visible_extent_m"] = 3.0

    assert robot._entity_height_m(entity) == pytest.approx(0.0)


def test_the_height_contract_matches_the_shared_helper(robot):
    """The whole point of the unification: one answer, not two."""
    entity = make_entity("cube", (0.1, 0.1, 0.05), height_m=0.04)

    assert robot._entity_height_m(entity) == pytest.approx(
        entity_height_m(entity) or 0.0
    )
