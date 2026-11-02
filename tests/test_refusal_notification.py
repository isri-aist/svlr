"""A refusal is shown to the operator, not only printed on the console.

A refusal is a plan rejected before any motion. Its reasons go to the
Notification box through ``ActionManager.notifications``, and the plan is still
recorded in world memory for the next LLM prompt.

Nothing here names a robot or an action: robots come from
``actions/*_action.json`` and actions from their ``actions`` lists.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from actions.call_actions import call_robot_class
from src.action import ActionManager
from src.world_memory import WorldMemory
from tools.read_json import read_robot_json

ACTIONS_DIR = Path(__file__).resolve().parent.parent / "actions"
ROBOTS = sorted(
    path.name[: -len("_action.json")] for path in ACTIONS_DIR.glob("*_action.json")
)


def declared_actions(robot: str) -> list[str]:
    return [action["name"] for action in read_robot_json(robot)["actions"]]


def make_manager(robot: str) -> ActionManager:
    robot_class = call_robot_class(robot)
    manager = ActionManager.__new__(ActionManager)
    manager.robot_action_class = robot_class
    manager.robot_info = robot_class.robot_info
    manager.robot_actions_name = declared_actions(robot)
    manager.world_memory = WorldMemory()
    manager.pending_memory_updates = []
    manager.notifications = []
    manager.gripper_state_provider = None
    manager.similarity_model = None
    manager.robot_actions_embedding = None
    return manager


def refused_answer(robot: str) -> str:
    """A declared action aimed at an object the empty scene does not contain."""
    action = declared_actions(robot)[0]
    return json.dumps([{"action": action, "parameters": ["object not in the scene"]}])


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_refusal_shows_its_reasons_in_one_notification(robot):
    manager = make_manager(robot)

    manager.run(refused_answer(robot), [])

    errors = manager.world_memory.rejected_plans[-1]["errors"]
    assert errors
    assert len(manager.notifications) == 1
    for error in errors:
        assert error in manager.notifications[0]


@pytest.mark.parametrize("robot", ROBOTS)
def test_a_refusal_queues_no_motion_and_is_remembered_for_the_next_prompt(robot):
    manager = make_manager(robot)

    manager.run(refused_answer(robot), [])

    assert manager.robot_action_class.action_names == []
    assert manager.pending_memory_updates == []
    assert len(manager.world_memory.rejected_plans) == 1
    assert manager.world_memory.rejected_plans[0]["actions"] == [
        {"action": declared_actions(robot)[0], "parameters": ["None"]}
    ]
