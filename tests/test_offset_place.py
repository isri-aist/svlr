"""Placing the held object at an offset from its pre-pick position.

"Put it down 5 cm to the left" while an object is held from an earlier command:
the LLM answers ``place`` with ``parameters: []`` and a top-level ``offset``
list of ``{direction, distance_cm}``. Directions are read in the home view
(the camera image at the home posture); ``forward`` is toward the top of the
image. Everything is observed through ``ActionManager.run``: the LLM text goes
in, the queued robot commands come out.
"""

from __future__ import annotations

import json

import pytest

from actions.call_actions import call_robot_class
from src.action import ActionManager
from src.action_retry import run_llm_with_retry
from src.world_memory import WorldMemory
from tests.golden_actions import (
    PICK_HEIGHT_M,
    PICK_POSITION,
    PLACE_HEIGHT_M,
    PLACE_POSITION,
    make_entity,
    make_scenario,
)
from tools.read_json import read_robot_json

# The UR7e home-view directions in the robot base frame, worked out by hand
# from UR7e_action.json: the init_pose quaternion is a half turn about base y
# and the eye_in_hand rotation a half turn about the tool z, so the camera
# optical frame is diag(1, -1, -1) in the base frame. Image right (optical +x)
# is base +x; image up (optical -y) is base +y. To be confirmed on a real
# home-view image (ticket 07).
UR7E_HOME_VIEW_SHIFT_PER_CM = {
    "left": (-0.01, 0.0),
    "right": (0.01, 0.0),
    "forward": (0.0, 0.01),
    "back": (0.0, -0.01),
}


def make_manager(robot: str) -> ActionManager:
    robot_class = call_robot_class(robot)
    manager = ActionManager.__new__(ActionManager)
    manager.robot_action_class = robot_class
    manager.robot_info = robot_class.robot_info
    manager.robot_actions_name = [a["name"] for a in robot_class.robot_info["actions"]]
    manager.world_memory = WorldMemory()
    manager.pending_memory_updates = []
    manager.notifications = []
    manager.gripper_state_provider = None  # grasps are trusted
    manager.similarity_model = None
    manager.robot_actions_embedding = None
    return manager


def run_prompt(manager, answer, entities):
    manager.robot_action_class.reset_actions()
    manager.run(json.dumps(answer), entities)


def holding_the_pick_object(robot: str):
    """A manager whose earlier command picked up the scenario's pick object."""
    manager = make_manager(robot)
    pick, place = make_scenario()
    run_prompt(
        manager, [{"action": "pick_up", "parameters": [pick.name]}], [pick, place]
    )
    manager.commit_completed_actions()
    # The held object is in the gripper, no longer on the table.
    return manager, [place]


def put_it_down(manager, scene, direction, distance_cm):
    answer = [
        {
            "action": "place",
            "parameters": [],
            "offset": [{"direction": direction, "distance_cm": distance_cm}],
        }
    ]
    run_prompt(manager, answer, scene)


def release_waypoint(robot) -> list[float]:
    """The commanded pose where the gripper last opens to let go of the object."""
    commands = [command[0] for command in robot.robot_actions]
    opening = max(
        index
        for index, command in enumerate(commands)
        if "pos_end_effector" not in command
    )
    return commands[opening - 1]["pos_end_effector"]


@pytest.mark.parametrize("direction", sorted(UR7E_HOME_VIEW_SHIFT_PER_CM))
def test_put_it_down_moves_the_held_object_from_its_pre_pick_position(direction):
    manager, scene = holding_the_pick_object("UR7e")

    put_it_down(manager, scene, direction, 5)

    x, y = release_waypoint(manager.robot_action_class)[:2]
    per_cm_x, per_cm_y = UR7E_HOME_VIEW_SHIFT_PER_CM[direction]
    assert manager.notifications == []
    assert x - PICK_POSITION[0] == pytest.approx(5 * per_cm_x, abs=1e-9)
    assert y - PICK_POSITION[1] == pytest.approx(5 * per_cm_y, abs=1e-9)


def test_put_it_down_releases_the_object_at_its_original_support_height():
    manager, scene = holding_the_pick_object("UR7e")

    put_it_down(manager, scene, "left", 5)

    # The 4 cm tall pick object stood with its top at z = 0.05, so it rested on
    # z = 0.01. Released at the same support, the gripper is again at the top,
    # 0.05, plus UR7e's 1 cm release clearance (place_tcp_clearance_m).
    z = release_waypoint(manager.robot_action_class)[2]
    assert z == pytest.approx(0.06, abs=1e-9)


def test_an_offset_place_logs_its_commanded_xyz_before_any_motion(capsys):
    manager, scene = holding_the_pick_object("UR7e")
    capsys.readouterr()

    put_it_down(manager, scene, "left", 5)

    # 5 cm left of the pre-pick position (0.30, 0.10), released at z = 0.06.
    logged = [
        line for line in capsys.readouterr().out.splitlines() if "offset place" in line
    ]
    assert any("[0.2500, 0.1000, 0.0600]" in line for line in logged)


# ---------------------------------------------------------------------------
# Malformed offsets

LEFT_5_CM = [{"direction": "left", "distance_cm": 5}]

# A malformed offset and a word its problem description must contain.
MALFORMED_OFFSETS = {
    "unknown direction": ([{"direction": "north", "distance_cm": 5}], "north"),
    "missing distance": ([{"direction": "left"}], "distance_cm"),
    "zero distance": ([{"direction": "left", "distance_cm": 0}], "distance_cm"),
    "negative distance": ([{"direction": "left", "distance_cm": -5}], "distance_cm"),
    "not a list": ({"direction": "left", "distance_cm": 5}, "list"),
    "component not an object": (["left 5 cm"], "object"),
}


def offset_place_answer(offset) -> list[dict]:
    return [{"action": "place", "parameters": [], "offset": offset}]


@pytest.mark.parametrize(
    ("offset", "reason"), MALFORMED_OFFSETS.values(), ids=MALFORMED_OFFSETS.keys()
)
def test_a_malformed_offset_is_refused_with_its_specific_problem(offset, reason):
    manager, scene = holding_the_pick_object("UR7e")

    run_prompt(manager, offset_place_answer(offset), scene)

    assert manager.robot_action_class.robot_actions == []
    assert len(manager.notifications) == 1
    assert "offset" in manager.notifications[0]
    assert reason in manager.notifications[0]
    assert "unresolved destination" not in manager.notifications[0]


class ScriptedLLM:
    """Answers each prompt with the next scripted answer."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0)


# The retry happens before ActionManager.run sees the answer, so
# run_llm_with_retry is the only place where it can be observed.
@pytest.mark.parametrize(
    ("offset", "reason"), MALFORMED_OFFSETS.values(), ids=MALFORMED_OFFSETS.keys()
)
def test_with_retry_off_a_malformed_offset_is_reported_and_not_executed(offset, reason):
    manager = make_manager("UR7e")
    ask = ScriptedLLM(json.dumps(offset_place_answer(offset)))

    result = run_llm_with_retry(ask, "PROMPT", manager, retry=False)

    assert len(ask.prompts) == 1
    assert not result.executable
    assert len(manager.notifications) == 1
    assert "offset" in manager.notifications[0]
    assert reason in manager.notifications[0]


@pytest.mark.parametrize(
    ("offset", "reason"), MALFORMED_OFFSETS.values(), ids=MALFORMED_OFFSETS.keys()
)
def test_with_retry_on_a_malformed_offset_is_asked_again_once(offset, reason):
    manager = make_manager("UR7e")
    fixed = json.dumps(offset_place_answer(LEFT_5_CM))
    ask = ScriptedLLM(json.dumps(offset_place_answer(offset)), fixed)

    result = run_llm_with_retry(ask, "PROMPT", manager, retry=True)

    assert len(ask.prompts) == 2
    assert "PROMPT" in ask.prompts[1]
    assert reason in ask.prompts[1]
    assert result.executable
    assert result.output == fixed
    assert len(manager.notifications) == 1
    assert reason in manager.notifications[0]


def test_a_second_malformed_offset_is_neither_executed_nor_asked_again():
    manager = make_manager("UR7e")
    malformed, _reason = MALFORMED_OFFSETS["unknown direction"]
    answer = json.dumps(offset_place_answer(malformed))
    ask = ScriptedLLM(answer, answer)

    result = run_llm_with_retry(ask, "PROMPT", manager, retry=True)

    assert len(ask.prompts) == 2
    assert not result.executable


# ---------------------------------------------------------------------------
# Offsets on other actions


def actions_other_than_place(robot: str) -> list[str]:
    actions = [action["name"] for action in read_robot_json(robot)["actions"]]
    return [name for name in actions if name != "place"]


@pytest.mark.parametrize("action", actions_other_than_place("UR7e"))
def test_an_offset_on_an_action_other_than_place_is_refused(action):
    manager = make_manager("UR7e")
    pick, place = make_scenario()
    answer = [{"action": action, "parameters": [pick.name], "offset": LEFT_5_CM}]

    run_prompt(manager, answer, [pick, place])

    assert manager.robot_action_class.robot_actions == []
    assert len(manager.notifications) == 1
    assert "offset is only supported for place" in manager.notifications[0]


# ---------------------------------------------------------------------------
# Anchors


def test_moving_an_object_that_is_not_held_anchors_at_its_observed_position():
    # The pick object was moved 10 cm right by an earlier offset place, so world
    # memory still holds its older pre-pick position. "Move it 5 cm left" must
    # start from where it is observed now.
    manager, scene = holding_the_pick_object("UR7e")
    put_it_down(manager, scene, "right", 10)
    manager.commit_completed_actions()
    x, y, z = PICK_POSITION
    picked_name = make_scenario()[0].name
    observed = make_entity(picked_name, (x + 0.10, y, z), PICK_HEIGHT_M)

    answer = [
        {"action": "pick_up", "parameters": [observed.name]},
        {"action": "place", "parameters": [], "offset": LEFT_5_CM},
    ]
    run_prompt(manager, answer, [observed, *scene])

    release = release_waypoint(manager.robot_action_class)
    assert manager.notifications == []
    # 10 cm right then 5 cm left of the first pre-pick position, released at
    # the same support height as before (see the support height test above).
    assert release == pytest.approx([x + 0.05, y, 0.06], abs=1e-9)


def test_an_offset_from_a_named_destination_anchors_at_its_centre_on_the_surface_below():
    manager, _scene = holding_the_pick_object("UR7e")
    x, y, z = PLACE_POSITION
    destination = make_entity(make_scenario()[1].name, (x, y, z), PLACE_HEIGHT_M)
    # Perception may report a point off the centre, e.g. a narrow grasp section;
    # the footprint box (x +- 2 cm) still says where the centre is.
    destination.robot_frame_pos[0] = x + 0.015
    answer = [
        {
            "action": "place",
            "parameters": [destination.name],
            "offset": [{"direction": "left", "distance_cm": 10}],
        }
    ]

    run_prompt(manager, answer, [destination])

    release = release_waypoint(manager.robot_action_class)
    assert manager.notifications == []
    # The 2 cm tall destination has its top at z = 0.02, so it stands on z = 0.
    # The 4 cm tall held object is released there: its top at 0.04, plus UR7e's
    # 1 cm release clearance.
    assert release == pytest.approx([x - 0.10, y, 0.05], abs=1e-9)


@pytest.mark.parametrize(
    ("offset", "shift_xy"),
    [
        (
            [
                {"direction": "left", "distance_cm": 3},
                {"direction": "forward", "distance_cm": 2},
            ],
            (-0.03, 0.02),
        ),
        (
            [
                {"direction": "left", "distance_cm": 5},
                {"direction": "right", "distance_cm": 2},
            ],
            (-0.03, 0.0),
        ),
    ],
    ids=["left and forward", "opposite directions"],
)
def test_offset_components_add_up(offset, shift_xy):
    manager, scene = holding_the_pick_object("UR7e")

    run_prompt(manager, offset_place_answer(offset), scene)

    x, y = release_waypoint(manager.robot_action_class)[:2]
    assert manager.notifications == []
    assert x - PICK_POSITION[0] == pytest.approx(shift_xy[0], abs=1e-9)
    assert y - PICK_POSITION[1] == pytest.approx(shift_xy[1], abs=1e-9)


# ---------------------------------------------------------------------------
# The next prompt


def test_a_completed_offset_place_adds_no_phantom_object_to_the_next_prompt():
    manager, scene = holding_the_pick_object("UR7e")
    put_it_down(manager, scene, "left", 5)
    manager.commit_completed_actions()

    memory = manager.world_memory.to_prompt_json(scene)

    real_objects = sorted(entity.name for entity in make_scenario())
    assert sorted(record["name"] for record in memory["objects"]) == real_objects
    for record in memory["objects"]:
        for relation in record.get("relations", []):
            assert relation["target"] in real_objects
