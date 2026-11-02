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
from src.world_memory import WorldMemory
from tests.golden_actions import PICK_POSITION, make_scenario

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
    """The commanded pose where the gripper opens to let go of the object."""
    commands = [command[0] for command in robot.robot_actions]
    opening = next(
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
