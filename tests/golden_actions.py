"""Shared fixtures for the action-sequence goldens.

The goldens pin what every robot profile actually sends to its controller, so
the actions refactor can prove it changed nothing it did not declare. Both the
test and the regeneration script build their scenario from here, so a golden can
never drift from the scenario that produced it.

Regenerate with ``python scripts/regenerate_action_goldens.py`` -- never by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from actions.call_actions import call_robot_class
from src.entity import Entity

GOLDEN_PATH = Path(__file__).resolve().parent / "goldens" / "action_sequences.json"

ROBOTS = ("RMBENCH", "PANDA", "UR7e", "UR10", "SO100")

# A picked object 4 cm tall on a destination 2 cm tall. The height matters:
# PANDA's validate_pick_and_place returns an empty sequence without one, which
# would pin a golden that proves nothing.
PICK_POSITION = (0.30, 0.10, 0.05)
PLACE_POSITION = (0.10, -0.20, 0.02)
PICK_HEIGHT_M = 0.04
PLACE_HEIGHT_M = 0.02

# Every high-level action, including the ones no robot JSON declares. They are
# unreachable through RobotActions.execute today but are deliberately kept, so
# the refactor has to preserve them too.
HIGH_LEVEL_ACTIONS = {
    "pick_and_place": lambda pick, place: (pick, place),
    "pick": lambda pick, place: (pick,),
    "pick_up": lambda pick, place: (pick,),
    "place": lambda pick, place: (place,),
    "press": lambda pick, place: (pick,),
    "move_to": lambda pick, place: (pick,),
    "open_gripper": lambda pick, place: (),
    "close_gripper": lambda pick, place: (),
}


def make_entity(name: str, position, height_m: float) -> Entity:
    """A perceived entity carrying just enough geometry for every profile."""
    entity = Entity(name)
    entity.robot_frame_pos = list(position)
    entity.camera_frame_pos = list(position)
    entity.found = True
    entity.world_xyz_stats = {
        "z_extent_m": height_m,
        "q05_m": [position[0] - 0.02, position[1] - 0.02, position[2] - height_m],
        "q95_m": [position[0] + 0.02, position[1] + 0.02, position[2]],
    }
    entity.debug_metadata["world_xyz_stats"] = entity.world_xyz_stats
    return entity


def make_scenario() -> tuple[Entity, Entity]:
    return (
        make_entity("pick object", PICK_POSITION, PICK_HEIGHT_M),
        make_entity("place object", PLACE_POSITION, PLACE_HEIGHT_M),
    )


def materialize(robot, steps: list[dict]) -> list:
    """Resolve a high-level step list into the low-level commands actually sent."""
    return [
        robot.call_low_level_action(step["function"], *step["params"]) for step in steps
    ]


def collect_robot(robot_name: str) -> dict:
    robot = call_robot_class(robot_name)
    collected = {
        "declared_actions": [action["name"] for action in robot.robot_info["actions"]],
        "actions": {},
    }
    for action_name, build_params in HIGH_LEVEL_ACTIONS.items():
        method = getattr(robot, action_name, None)
        if method is None:
            continue
        pick_entity, place_entity = make_scenario()
        params = build_params(pick_entity, place_entity)
        if action_name == "place" and getattr(robot, "hold_after_pick_up", False):
            # src/action.py passes the object grasped by an earlier pick_up.
            robot._prepare_transient_held_geometry(pick_entity)
            params = (*params, pick_entity)
        steps = method(*params)
        collected["actions"][action_name] = {
            "shape": [[step["function"], len(step["params"])] for step in steps],
            "payload": materialize(robot, steps),
        }
    return collected


def collect_all() -> dict:
    return {name: collect_robot(name) for name in ROBOTS}


def load_goldens() -> dict:
    return json.loads(GOLDEN_PATH.read_text())
