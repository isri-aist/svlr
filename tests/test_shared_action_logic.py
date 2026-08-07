"""Proves the two profiles run one implementation, not two similar ones.

The sequence goldens can stay green while the classes still contain divergent
code. These tests cannot: they give both robots identical numeric configuration
and identical observations, then require identical output. Whatever differs
after that is configuration, which is the whole point of the refactor.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from actions.call_actions import call_robot_class
from actions.shared_geometry_actions import SharedGeometryActions
from src.entity import Entity

SHARED_PROFILES = ("RMBENCH", "PANDA")

# Identical numeric config for both robots: same clearances, same lift height,
# same command frame, no clamping. Only the JSON differs in real life.
LEVELLED_CONFIG = {
    "high_z_m": 0.90,
    "place_approach_height_m": 0.08,
    "pick_tcp_clearance_m": 0.0,
    "place_tcp_clearance_m": 0.004,
    "affordance_place_clearance_m": 0.003,
    "affordance_transport_clearance_m": 0.03,
    "press_contact_offset_m": 0.02,
    "press_depth_m": 0.04,
    "press_position_offset_m": [0.0, 0.0, 0.0],
    "command_z_bounds_m": None,
    "return_to_init_after_press": True,
    "return_to_init_after_pick_and_place": True,
    "return_to_init_end_of_batch": False,
    "open_gripper_before_pick": True,
    "press_open_gripper_at_contact": True,
    "validate_place_release_z": False,
    "use_symbolic_placement_surface_z": True,
}


def levelled(robot_name):
    """A profile with its own calibration but everyone else's tunables."""
    robot = call_robot_class(robot_name)
    for attribute, value in LEVELLED_CONFIG.items():
        setattr(robot, attribute, value)
    # The command frame is the remaining genuine difference; neutralise it so
    # the geometry can be compared directly.
    robot.robot_info = dict(robot.robot_info, command_to_tcp_local_m=[0.0, 0.0, 0.0])
    robot.init_pose = [0.0, 0.0, 0.90, 1.0, 0.0, 0.0, 0.0]
    robot.init_quaternion = [1.0, 0.0, 0.0, 0.0]
    return robot


def make_entity(name, position, *, height_m=0.04, affordance_tcp=None):
    entity = Entity(name)
    entity.robot_frame_pos = list(position)
    entity.camera_frame_pos = list(position)
    entity.found = True
    stats = {
        "q05_m": [position[0] - 0.02, position[1] - 0.02, position[2] - height_m],
        "q95_m": [position[0] + 0.02, position[1] + 0.02, position[2]],
        "z_extent_m": height_m,
        "z_visible_extent_m": height_m,
        "z_visible_q99_m": position[2],
    }
    if affordance_tcp is not None:
        stats["grasp_affordance"] = {
            "affordance_reliable": True,
            "surface_model": {
                "observation_z_extent_m": height_m,
                "observation_z_q01_m": position[2] - height_m,
            },
            "selected": {
                "reliable": True,
                "top_surface_z_m": position[2],
                "proposed_grasp_pose": {"tcp_position_world_m": list(affordance_tcp)},
            },
        }
    entity.world_xyz_stats = stats
    entity.debug_metadata["world_xyz_stats"] = stats
    return entity


def scenario(robot, *, with_affordance):
    """The same observation handed to whichever robot is being driven."""
    pick = make_entity(
        "pick object",
        (0.30, 0.10, 0.05),
        affordance_tcp=(0.31, 0.105, 0.05) if with_affordance else None,
    )
    place = make_entity("place object", (0.10, -0.20, 0.02), height_m=0.02)
    robot.set_runtime_context(
        perception=SimpleNamespace(environment_description_list=[pick, place])
    )
    return pick, place


def positions(robot, steps):
    """Just the commanded XYZ of every waypoint, gripper steps dropped."""
    resolved = []
    for step in steps:
        for command in robot.call_low_level_action(step["function"], *step["params"]):
            pose = command.get("pos_end_effector")
            if pose is not None:
                resolved.append([round(float(value), 9) for value in pose[:3]])
    return resolved


def function_names(steps):
    return [step["function"] for step in steps]


# ---------------------------------------------------------------------------
# Structure


@pytest.mark.parametrize("robot_name", SHARED_PROFILES)
@pytest.mark.parametrize(
    "hook", ["_place_target_tcp_xyz", "_planned_object_center_xyz"]
)
def test_the_placement_hooks_accept_a_yaw_delta(robot_name, hook):
    """src/action.py passes yaw_delta_rad unconditionally.

    It used to pass the keyword only for a non-zero delta, because one profile's
    signature lacked the parameter -- and the resulting TypeError was swallowed,
    silently downgrading the plan to a cruder position.
    """
    robot = levelled(robot_name)
    pick, place = scenario(robot, with_affordance=True)
    robot._prepare_transient_held_geometry(pick)

    result = getattr(robot, hook)(place, held_entity=pick, yaw_delta_rad=0.0)

    assert result is not None


@pytest.mark.parametrize("robot_name", SHARED_PROFILES)
def test_the_profile_uses_the_shared_implementation(robot_name):
    robot = call_robot_class(robot_name)

    assert isinstance(robot, SharedGeometryActions)
    # Nothing left to override: the profile is a name plus a JSON path.
    own = {
        name
        for name, value in vars(type(robot)).items()
        if callable(value) and not name.startswith("__")
    }
    assert own == set(), f"{robot_name} still overrides {sorted(own)}"


# ---------------------------------------------------------------------------
# Equivalence


@pytest.mark.parametrize("with_affordance", [False, True])
@pytest.mark.parametrize("action", ["pick_and_place", "press", "pick_up", "place"])
def test_both_profiles_emit_identical_xyz_under_identical_config(
    action, with_affordance
):
    emitted = {}
    for robot_name in SHARED_PROFILES:
        robot = levelled(robot_name)
        pick, place = scenario(robot, with_affordance=with_affordance)
        params = {
            "pick_and_place": (pick, place),
            "press": (pick,),
            "pick_up": (pick,),
            "place": (place,),
        }[action]
        steps = getattr(robot, action)(*params)
        emitted[robot_name] = (function_names(steps), positions(robot, steps))

    assert emitted["PANDA"] == emitted["RMBENCH"]


@pytest.mark.parametrize("with_affordance", [False, True])
def test_both_profiles_agree_on_the_place_target(with_affordance):
    resolved = {}
    for robot_name in SHARED_PROFILES:
        robot = levelled(robot_name)
        pick, place = scenario(robot, with_affordance=with_affordance)
        robot._prepare_transient_held_geometry(pick)
        resolved[robot_name] = robot._place_target_tcp_xyz(place, held_entity=pick)

    assert resolved["PANDA"] == resolved["RMBENCH"]


def test_both_profiles_agree_on_a_rotated_placement():
    resolved = {}
    for robot_name in SHARED_PROFILES:
        robot = levelled(robot_name)
        pick, place = scenario(robot, with_affordance=True)
        robot._prepare_transient_held_geometry(pick)
        resolved[robot_name] = robot._planned_object_center_xyz(
            place, held_entity=pick, yaw_delta_rad=math.pi / 2.0
        )

    assert resolved["PANDA"] == resolved["RMBENCH"]


@pytest.mark.parametrize("with_affordance", [False, True])
def test_both_profiles_agree_on_the_transport_height(with_affordance):
    resolved = {}
    for robot_name in SHARED_PROFILES:
        robot = levelled(robot_name)
        pick, _place = scenario(robot, with_affordance=with_affordance)
        robot._prepare_transient_held_geometry(pick)
        resolved[robot_name] = robot._transport_command_z(pick)

    assert resolved["PANDA"] == pytest.approx(resolved["RMBENCH"])


def test_both_profiles_agree_on_object_height():
    resolved = {}
    for robot_name in SHARED_PROFILES:
        robot = levelled(robot_name)
        pick, _place = scenario(robot, with_affordance=False)
        resolved[robot_name] = robot._entity_height_m(pick)

    assert resolved["PANDA"] == pytest.approx(resolved["RMBENCH"])


# ---------------------------------------------------------------------------
# What legitimately still differs


def test_the_profiles_differ_only_in_configuration():
    rmbench = call_robot_class("RMBENCH")
    panda = call_robot_class("PANDA")

    differing = {
        attribute
        for attribute in LEVELLED_CONFIG
        if getattr(rmbench, attribute) != getattr(panda, attribute)
    }

    assert differing == {
        "high_z_m",
        "place_approach_height_m",
        "place_tcp_clearance_m",
        "press_contact_offset_m",
        "press_depth_m",
        "command_z_bounds_m",
        "return_to_init_after_press",
        "return_to_init_after_pick_and_place",
        "return_to_init_end_of_batch",
        "open_gripper_before_pick",
        "press_open_gripper_at_contact",
        "validate_place_release_z",
    }
