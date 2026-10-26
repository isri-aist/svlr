"""pick_up keeps the object; a later place releases it; the gripper confirms both.

Covers the UR7e flow "Pick up <A>" then, in a later prompt, "Place the object
you are holding on to <B>", including the gripper-state checks that notice an
empty grasp.
"""

from __future__ import annotations

import pytest

from actions.call_actions import call_robot_class
from src.action import ActionManager
from src.grasp_check import EMPTY, HOLDING, MOVING, UNKNOWN, evaluate_grasp, read_grasp
from src.world_memory import WorldMemory
from tests.golden_actions import make_scenario

HOLDING_STATE = {"position": 190, "closed_position": 255, "object_status": 2}
EMPTY_STATE = {"position": 255, "closed_position": 255, "object_status": 3}
MOVING_STATE = {"position": 120, "closed_position": 255, "object_status": 0}


# ---------------------------------------------------------------------------
# Gripper verdict


@pytest.mark.parametrize(
    ("state", "verdict"),
    [
        (HOLDING_STATE, HOLDING),
        ({**HOLDING_STATE, "object_status": 1}, HOLDING),
        # Nearly closed on a thin object is still a grasp: OBJ decides, not width.
        ({"position": 254, "closed_position": 255, "object_status": 1}, HOLDING),
        (EMPTY_STATE, EMPTY),
        (MOVING_STATE, MOVING),
        (None, UNKNOWN),
        ({}, UNKNOWN),
        ({"position": 10}, UNKNOWN),
    ],
)
def test_evaluate_grasp(state, verdict):
    assert evaluate_grasp(state) == verdict


def test_read_grasp_waits_for_the_gripper_to_stop():
    states = iter([MOVING_STATE, MOVING_STATE, EMPTY_STATE])

    verdict, state = read_grasp(lambda: next(states), sleep=lambda _s: None)

    assert (verdict, state) == (EMPTY, EMPTY_STATE)


def test_read_grasp_gives_up_while_still_moving():
    verdict, _state = read_grasp(
        lambda: MOVING_STATE, attempts=3, sleep=lambda _s: None
    )

    assert verdict == MOVING


def test_read_grasp_without_a_provider_is_unknown():
    assert read_grasp(None) == (UNKNOWN, None)


# ---------------------------------------------------------------------------
# UR7e sequences


def functions(steps):
    return [step["function"] for step in steps]


def test_pick_up_grasps_lifts_and_never_goes_home():
    robot = call_robot_class("UR7e")
    pick, _place = make_scenario()

    steps = functions(robot.pick_up(pick))

    assert steps[-1] == "go_high"
    assert steps.count("close_gripper") == 1
    assert "open_gripper" in steps[:1]  # only before the grasp
    assert "go_init" not in steps  # go_init sends the open gripper value


def test_place_releases_the_held_object_over_the_destination():
    robot = call_robot_class("UR7e")
    pick, place = make_scenario()
    robot.pick_up(pick)  # prepares the grasp geometry

    steps = functions(robot.place(place, pick))

    assert steps == [
        "go_place_high",
        "go_place_approach",
        "go_place_low",
        "open_gripper",
        "go_place_approach",
        "go_place_high",
    ]


def test_place_without_a_held_object_is_refused():
    robot = call_robot_class("UR7e")
    _pick, place = make_scenario()

    assert robot.place(place) == []


def test_pick_and_place_is_still_the_pick_then_the_place():
    robot = call_robot_class("UR7e")
    pick, place = make_scenario()

    combined = functions(robot.pick_and_place(pick, place))

    pick_steps = functions(robot._pick_segment(pick, [pick]))
    place_steps = functions(robot._place_segment(place, [place, pick]))
    assert combined == pick_steps + place_steps


# ---------------------------------------------------------------------------
# Action manager


def make_manager(gripper_states=None):
    robot = call_robot_class("UR7e")
    manager = ActionManager.__new__(ActionManager)
    manager.robot_action_class = robot
    manager.robot_actions_name = [a["name"] for a in robot.robot_info["actions"]]
    manager.world_memory = WorldMemory()
    manager.pending_memory_updates = []
    manager.notifications = []
    states = iter(gripper_states or [])
    manager.gripper_state_provider = (
        (lambda: next(states, None)) if gripper_states is not None else None
    )
    return manager


def commit_pick_up(manager, pick):
    manager._remember_pending_action("pick_up", [pick])
    # The sequence builder prepares the grasp geometry on the same entity.
    manager.robot_action_class.pick_up(pick)
    manager.commit_completed_actions()


def test_successful_pick_up_marks_the_object_as_held():
    manager = make_manager([HOLDING_STATE])
    pick, _place = make_scenario()

    commit_pick_up(manager, pick)

    assert manager.world_memory.held_object == pick.name
    assert manager.world_memory.held_entity is not None
    assert manager.notifications == []
    assert manager.world_memory.to_prompt_json()["currently_holding"] == pick.name


def test_pick_up_on_a_closed_empty_gripper_is_reported_and_not_held():
    manager = make_manager([EMPTY_STATE])
    pick, _place = make_scenario()

    commit_pick_up(manager, pick)

    assert manager.world_memory.held_object is None
    assert "currently_holding" not in manager.world_memory.to_prompt_json()
    assert manager.world_memory.last_successful_action is None
    assert len(manager.notifications) == 1
    assert pick.name in manager.notifications[0]
    assert "255/255" in manager.notifications[0]


def test_pick_up_without_a_readable_gripper_is_trusted():
    manager = make_manager()  # no provider
    pick, _place = make_scenario()

    commit_pick_up(manager, pick)

    assert manager.world_memory.held_object == pick.name


def test_the_grasp_is_not_checked_when_the_same_batch_places_the_object():
    manager = make_manager([EMPTY_STATE])  # the gripper is open after the place
    pick, place = make_scenario()
    manager._remember_pending_action("pick_up", [pick])
    manager.robot_action_class.pick_up(pick)
    manager._remember_pending_action("place", [place, pick])

    manager.commit_completed_actions()

    assert manager.notifications == []
    assert manager.world_memory.held_object is None
    assert manager.world_memory.last_successful_action["action"] == "place"


def test_place_commit_releases_the_held_object():
    manager = make_manager([HOLDING_STATE])
    pick, place = make_scenario()
    commit_pick_up(manager, pick)
    held = manager.world_memory.held_entity

    manager._remember_pending_action("place", [place, held])
    manager.commit_completed_actions()

    assert manager.world_memory.held_object is None
    assert manager.world_memory.held_entity is None
    assert manager.world_memory.last_successful_action == {
        "action": "place",
        "object": pick.name,
        "destination": place.name,
    }


def validation_errors(manager, *actions):
    return manager._validate_executable_plan(
        [{"action": name, "param": params} for name, params in actions]
    )


def test_place_is_rejected_when_nothing_is_held():
    manager = make_manager([])
    _pick, place = make_scenario()

    errors = validation_errors(manager, ("place", [place, None]))

    assert len(errors) == 1
    assert "not holding anything" in errors[0]


def test_place_is_accepted_while_holding():
    manager = make_manager([HOLDING_STATE, HOLDING_STATE])
    pick, place = make_scenario()
    commit_pick_up(manager, pick)
    held = manager.world_memory.held_entity

    assert validation_errors(manager, ("place", [place, held])) == []


def test_place_is_rejected_when_the_object_slipped_out():
    manager = make_manager([HOLDING_STATE, EMPTY_STATE])
    pick, place = make_scenario()
    commit_pick_up(manager, pick)
    held = manager.world_memory.held_entity

    errors = validation_errors(manager, ("place", [place, held]))

    assert manager.world_memory.held_object is None
    assert any("not holding anything" in error for error in errors)
    assert any("Lost" in message for message in manager.notifications)


def test_a_second_pick_up_is_rejected_while_holding():
    manager = make_manager([HOLDING_STATE])
    pick, place = make_scenario()
    commit_pick_up(manager, pick)

    errors = validation_errors(manager, ("pick_up", [place]))

    assert len(errors) == 1
    assert "holding" in errors[0]


def test_pick_up_then_place_in_one_plan_is_valid():
    manager = make_manager([])
    pick, place = make_scenario()

    errors = validation_errors(
        manager,
        ("pick_up", [pick]),
        ("place", [place, pick]),
    )

    assert errors == []


def test_place_cannot_target_the_held_object():
    manager = make_manager([HOLDING_STATE, HOLDING_STATE])
    pick, _place = make_scenario()
    commit_pick_up(manager, pick)
    held = manager.world_memory.held_entity

    errors = validation_errors(manager, ("place", [held, held]))

    assert any("onto itself" in error for error in errors)


# ---------------------------------------------------------------------------
# Two prompts through ActionManager.run


def run_prompt(manager, text, entities):
    manager.similarity_model = None
    manager.robot_actions_embedding = None
    manager.robot_info = manager.robot_action_class.robot_info
    manager.robot_action_class.reset_actions()
    manager.run(text, entities)


def test_pick_up_then_place_in_two_prompts():
    manager = make_manager([HOLDING_STATE, HOLDING_STATE])
    pick, place = make_scenario()
    robot = manager.robot_action_class

    run_prompt(
        manager, '[{"action": "pick_up", "parameters": ["pick object"]}]', [pick, place]
    )
    assert robot.action_names == ["pick_up"]
    assert "go_init" not in functions(robot.low_level_actions)
    manager.commit_completed_actions()
    assert manager.world_memory.held_object == "pick object"

    run_prompt(
        manager, '[{"action": "place", "parameters": ["place object"]}]', [pick, place]
    )
    assert robot.action_names == ["place"]
    assert functions(robot.low_level_actions)[-3:] == [
        "open_gripper",
        "go_place_approach",
        "go_place_high",
    ]
    manager.commit_completed_actions()
    assert manager.world_memory.held_object is None


def test_place_prompt_with_nothing_held_queues_nothing():
    manager = make_manager([])
    pick, place = make_scenario()

    run_prompt(
        manager, '[{"action": "place", "parameters": ["place object"]}]', [pick, place]
    )

    assert manager.robot_action_class.action_names == []
    assert manager.world_memory.rejected_plans
