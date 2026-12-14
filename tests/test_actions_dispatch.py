"""Golden coverage for the dynamic action-dispatch surface.

``RobotActions`` resolves high-level actions from the robot JSON and low-level
ones by string prefix, so nothing here is reachable by grep. These tests run the
real dynamic path for every robot profile and pin the exact commands each one
emits, which is what lets the actions refactor prove it changed only what it
declared.

Shape and payload are asserted separately on purpose: a shape failure means the
sequence was reordered, a payload failure means a number moved. Reading which
one went red tells you which kind of change happened.
"""

from __future__ import annotations

import pytest

from actions.call_actions import call_robot_class
from actions.robot_actions import RobotActions
from tests.golden_actions import (
    HIGH_LEVEL_ACTIONS,
    ROBOTS,
    collect_robot,
    load_goldens,
)

GOLDENS = load_goldens()

ROBOT_ACTIONS = [
    (robot_name, action_name)
    for robot_name in ROBOTS
    for action_name in sorted(GOLDENS[robot_name]["actions"])
]


@pytest.fixture(scope="module")
def observed():
    """Today's sequences, collected once through the real dispatch path."""
    return {robot_name: collect_robot(robot_name) for robot_name in ROBOTS}


# ---------------------------------------------------------------------------
# Dispatch surface


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_call_robot_class_builds_the_profile(robot_name):
    robot = call_robot_class(robot_name)

    assert isinstance(robot, RobotActions)
    assert type(robot).__name__ == f"{robot_name}Actions"
    assert robot.robot_info["robot_name"] == robot_name


def test_call_robot_class_swallows_an_unknown_robot():
    """Pins today's contract: an unknown robot yields None instead of raising."""
    assert call_robot_class("DOES_NOT_EXIST") is None


# src/action.py resolves these off the robot instance with getattr, so which
# profile exposes which one is behaviour, not an implementation detail. UR10 and
# SO100 must expose none of them: they have no dense geometry, and handing them
# a placement hook would silently change how their plans are validated.
REFLECTIVE_HOOKS = {
    "RMBENCH": {
        "_entity_height_m",
        "_prepare_transient_held_geometry",
        "_planned_object_center_xyz",
        "_place_target_tcp_xyz",
        "set_runtime_context",
        # Present but inert: RMBENCH's JSON leaves validate_place_release_z
        # off, so the validator returns None for every plan.
        "validate_pick_and_place",
    },
    "PANDA": {
        "_entity_height_m",
        "_prepare_transient_held_geometry",
        "_planned_object_center_xyz",
        "_place_target_tcp_xyz",
        "set_runtime_context",
        "validate_pick_and_place",
    },
    "UR7e": {
        "_entity_height_m",
        "_prepare_transient_held_geometry",
        "_planned_object_center_xyz",
        "_place_target_tcp_xyz",
        "set_runtime_context",
        "validate_pick_and_place",
    },
    "UR10": set(),
    "SO100": set(),
}
ALL_HOOKS = set().union(*REFLECTIVE_HOOKS.values())


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_reflective_hook_surface(robot_name):
    robot = call_robot_class(robot_name)

    exposed = {name for name in ALL_HOOKS if callable(getattr(robot, name, None))}

    assert exposed == REFLECTIVE_HOOKS[robot_name]


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_declared_actions_exist_as_methods(robot_name):
    robot = call_robot_class(robot_name)

    for action in robot.robot_info["actions"]:
        assert callable(getattr(robot, action["name"], None)), (
            f"{robot_name} JSON declares {action['name']!r} with no matching method"
        )


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_declared_actions_match_the_golden(robot_name, observed):
    assert (
        observed[robot_name]["declared_actions"]
        == GOLDENS[robot_name]["declared_actions"]
    )


@pytest.mark.parametrize(("robot_name", "action_name"), ROBOT_ACTIONS)
def test_emitted_functions_resolve_to_low_level_methods(
    robot_name, action_name, observed
):
    robot = call_robot_class(robot_name)

    for function_name, _param_count in observed[robot_name]["actions"][action_name][
        "shape"
    ]:
        assert callable(getattr(robot, f"low_level_{function_name}", None)), (
            f"{robot_name}.{action_name} emits {function_name!r} "
            f"with no low_level_{function_name} method"
        )


@pytest.mark.parametrize(("robot_name", "action_name"), ROBOT_ACTIONS)
def test_every_step_materializes(robot_name, action_name, observed):
    """A None command means call_low_level_action swallowed an exception."""
    payload = observed[robot_name]["actions"][action_name]["payload"]

    assert all(command is not None for command in payload)


# ---------------------------------------------------------------------------
# Golden sequences


@pytest.mark.parametrize(("robot_name", "action_name"), ROBOT_ACTIONS)
def test_sequence_shape(robot_name, action_name, observed):
    """The ordered (low-level function, parameter count) list. Fails on reordering."""
    assert (
        observed[robot_name]["actions"][action_name]["shape"]
        == GOLDENS[robot_name]["actions"][action_name]["shape"]
    )


@pytest.mark.parametrize(("robot_name", "action_name"), ROBOT_ACTIONS)
def test_sequence_payload(robot_name, action_name, observed):
    """The exact commands sent to the controller. Fails when a number moves."""
    assert (
        observed[robot_name]["actions"][action_name]["payload"]
        == GOLDENS[robot_name]["actions"][action_name]["payload"]
    )


@pytest.mark.parametrize("robot_name", ROBOTS)
def test_golden_covers_every_action_the_profile_implements(robot_name, observed):
    """Guards against an action quietly dropping out of the golden file."""
    assert set(observed[robot_name]["actions"]) == set(GOLDENS[robot_name]["actions"])
    assert set(observed[robot_name]["actions"]) <= set(HIGH_LEVEL_ACTIONS)
