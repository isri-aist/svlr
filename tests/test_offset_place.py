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
from types import SimpleNamespace

import numpy as np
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
from tests.synthetic_scene import (
    PinholeCamera,
    box,
    depth_image,
    project_to_pixel,
    render,
)
from tools.read_json import read_robot_json
from tools.robot_tool import RobotCamera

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


# The workspace the tests stand in, in the robot base frame: wide enough for
# every offset here. UR7e_action.json has no workspace_bounds_m yet (ticket 07).
TEST_WORKSPACE_BOUNDS_M = {"x": [-1.0, 1.0], "y": [-1.0, 1.0]}


def make_manager(robot: str) -> ActionManager:
    robot_class = call_robot_class(robot)
    manager = ActionManager.__new__(ActionManager)
    manager.robot_action_class = robot_class
    manager.robot_info = robot_class.robot_info
    manager.robot_info["workspace_bounds_m"] = TEST_WORKSPACE_BOUNDS_M
    manager.robot_actions_name = [a["name"] for a in robot_class.robot_info["actions"]]
    manager.world_memory = WorldMemory()
    manager.pending_memory_updates = []
    manager.notifications = []
    manager.gripper_state_provider = None  # grasps are trusted
    manager.similarity_model = None
    manager.robot_actions_embedding = None
    return manager


# UR7e's camera at the home posture, worked out by hand from UR7e_action.json:
# the TCP at (0.1337, 0.4925, 0.7) is turned a half turn about base y and the
# camera sits at (-0.027, 0.063, -0.14) in the TCP frame, so at
# (0.1607, 0.5555, 0.84) in the base frame, looking straight down with its
# optical frame diag(1, -1, -1). The intrinsics are the tests' choice: wide
# enough to see every target here.
HOME_INTRINSICS = SimpleNamespace(fx=200.0, fy=200.0, ppx=320.0, ppy=240.0)
UR7E_HOME_CAMERA = PinholeCamera(
    position=(0.1607, 0.5555, 0.84),
    rotation=np.diag([1.0, -1.0, -1.0]),
    fx=200.0,
    fy=200.0,
    cx=320.0,
    cy=240.0,
)

# The pick object stood with its 4 cm tall body under its top at z = 0.05.
PICK_SUPPORT_Z = PICK_POSITION[2] - PICK_HEIGHT_M


def entity_box(entity):
    """The box an entity's footprint and height describe, for rendering."""
    stats = entity.world_xyz_stats
    return stats["q05_m"], stats["q95_m"]


def home_view_camera(robot: str) -> RobotCamera:
    """The robot's camera model; it starts at the home posture."""
    return RobotCamera(
        SimpleNamespace(
            robot_name=robot,
            use_camera_without_ros=True,
            use_depth_camera=True,
            camera_intrinsics=HOME_INTRINSICS,
        )
    )


def look_from_home(manager, boxes=(), table_z=PICK_SUPPORT_Z, hole=None, **table):
    """Hand the robot a home-view depth image of ``boxes`` on a table at ``table_z``.

    Perception is faked down to what the robot class gets from it through
    ``set_runtime_context``: the depth image and the camera model. ``hole`` is a
    world point whose surrounding pixels lose their depth; ``table`` takes
    ``table_xy`` and ``floor_z`` for a table with an edge.
    """
    world, _mask = render(boxes, camera=UR7E_HOME_CAMERA, table_z=table_z, **table)
    depth = depth_image(world, camera=UR7E_HOME_CAMERA)
    if hole is not None:
        u, v = (int(round(value)) for value in project_to_pixel(hole, UR7E_HOME_CAMERA))
        depth[v - 20 : v + 20, u - 20 : u + 20] = np.nan
    perception = SimpleNamespace(
        depth_image_m=depth,
        robot_camera=home_view_camera(manager.robot_info["robot_name"]),
    )
    manager.robot_action_class.set_runtime_context(perception=perception)
    return perception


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
    look_from_home(manager, [entity_box(place)])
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

    look_from_home(manager, [entity_box(entity) for entity in (observed, *scene)])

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
    # The destination stands on z = 0 (see below), and so does the table.
    look_from_home(manager, [entity_box(destination)], table_z=0.0)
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


# ---------------------------------------------------------------------------
# Refusals: unsafe offset targets


def assert_refused(manager, reason):
    """Nothing is queued and one notification gives the specific reason."""
    assert manager.robot_action_class.robot_actions == []
    assert len(manager.notifications) == 1
    assert reason in manager.notifications[0]


def test_an_offset_target_outside_the_configured_workspace_is_refused():
    manager, scene = holding_the_pick_object("UR7e")
    manager.robot_info["workspace_bounds_m"] = {"x": [-0.3, 0.32], "y": [-0.3, 0.3]}

    # 5 cm right of the pre-pick position (0.30, 0.10) is x = 0.35.
    put_it_down(manager, scene, "right", 5)

    assert_refused(manager, "outside the workspace")


def test_without_configured_bounds_the_default_workspace_applies():
    # The real UR7e config has no workspace_bounds_m until ticket 07, so its
    # offsets fall back to these RMBench bounds and are mostly refused.
    manager, scene = holding_the_pick_object("UR7e")
    del manager.robot_info["workspace_bounds_m"]

    put_it_down(manager, scene, "right", 5)

    assert_refused(manager, "x [-0.32, 0.32], y [-0.28, 0.1]")


def test_a_refused_offset_also_skips_the_pick_up_before_it():
    manager = make_manager("UR7e")
    manager.robot_info["workspace_bounds_m"] = {"x": [-0.3, 0.32], "y": [-0.3, 0.3]}
    pick, place = make_scenario()
    answer = [
        {"action": "pick_up", "parameters": [pick.name]},
        {
            "action": "place",
            "parameters": [],
            "offset": [{"direction": "right", "distance_cm": 5}],
        },
    ]

    run_prompt(manager, answer, [pick, place])

    assert_refused(manager, "outside the workspace")
    assert manager.pending_memory_updates == []


def test_an_offset_target_off_the_table_edge_is_refused():
    manager, scene = holding_the_pick_object("UR7e")
    # The table ends at x = 0.34 and the floor is 70 cm below it.
    look_from_home(
        manager,
        [entity_box(entity) for entity in scene],
        table_xy=((-1.0, 0.34), (-1.0, 1.0)),
        floor_z=PICK_SUPPORT_Z - 0.70,
    )

    # The held 4 cm footprint, 5 cm right of x = 0.30, spans x 0.33 to 0.37.
    put_it_down(manager, scene, "right", 5)

    assert_refused(manager, "not on the table")


def test_an_offset_target_over_a_depth_hole_is_refused():
    manager, scene = holding_the_pick_object("UR7e")
    x, y, _z = PICK_POSITION
    look_from_home(
        manager,
        [entity_box(entity) for entity in scene],
        hole=(x - 0.05, y, PICK_SUPPORT_Z),
    )

    put_it_down(manager, scene, "left", 5)

    assert_refused(manager, "no depth")


def test_an_offset_target_outside_the_home_view_image_is_refused():
    manager, scene = holding_the_pick_object("UR7e")

    # y = -0.50 is about 494 px down a 480 px tall home-view image.
    put_it_down(manager, scene, "back", 60)

    assert_refused(manager, "outside the home-view image")


def test_an_object_perception_did_not_report_refuses_the_target():
    manager, scene = holding_the_pick_object("UR7e")
    x, y, _z = PICK_POSITION
    unreported = box((x - 0.05, y), 0.03, 0.03, 0.02, base_z=PICK_SUPPORT_Z)
    look_from_home(manager, [unreported, *(entity_box(entity) for entity in scene)])

    put_it_down(manager, scene, "left", 5)

    assert_refused(manager, "not on the table")


def test_a_depth_image_taken_away_from_the_home_view_is_refused():
    manager, scene = holding_the_pick_object("UR7e")
    perception = look_from_home(manager, [entity_box(entity) for entity in scene])
    camera = perception.robot_camera
    x, *rest = camera.robot_last_pose
    camera.robot_last_pose = [x + 0.10, *rest]

    put_it_down(manager, scene, "left", 5)

    assert_refused(manager, "home view")


def test_without_a_home_view_depth_image_an_offset_is_refused():
    manager, scene = holding_the_pick_object("UR7e")
    manager.robot_action_class.set_runtime_context(perception=None)

    put_it_down(manager, scene, "left", 5)

    assert_refused(manager, "no home-view depth image")


@pytest.mark.parametrize(("tolerance_m", "refused"), [(0.01, False), (0.005, True)])
def test_the_table_depth_tolerance_comes_from_the_robot_config(tolerance_m, refused):
    manager, scene = holding_the_pick_object("UR7e")
    # The table is seen 8 mm below the surface the object rested on.
    look_from_home(
        manager,
        [entity_box(entity) for entity in scene],
        table_z=PICK_SUPPORT_Z - 0.008,
    )
    manager.robot_info["table_depth_tolerance_m"] = tolerance_m

    put_it_down(manager, scene, "left", 5)

    if refused:
        assert_refused(manager, "not on the table")
    else:
        assert manager.notifications == []
        assert manager.robot_action_class.robot_actions


def test_moving_an_object_a_short_way_is_not_refused_because_of_its_own_depth():
    # The object is still on the table in the home view, under part of its own
    # target: those pixels see the object, which will have been picked up.
    manager = make_manager("UR7e")
    pick, place = make_scenario()
    look_from_home(manager, [entity_box(pick), entity_box(place)])
    answer = [
        {"action": "pick_up", "parameters": [pick.name]},
        {
            "action": "place",
            "parameters": [],
            "offset": [{"direction": "left", "distance_cm": 2}],
        },
    ]

    run_prompt(manager, answer, [pick, place])

    assert manager.notifications == []
    x, y, _z = PICK_POSITION
    assert release_waypoint(manager.robot_action_class)[:2] == pytest.approx(
        [x - 0.02, y], abs=1e-9
    )


# Neighbours of the target 5 cm left of the pre-pick position, (0.25, 0.10):
# 4 cm footprints with a 2 cm gap to the held 4 cm footprint. They stand on the
# side away from the camera, so they hide none of the target's table.
NEIGHBOUR_TO_THE_RIGHT = (0.31, 0.10)
NEIGHBOUR_BEHIND = (0.25, 0.04)


@pytest.mark.parametrize(
    ("neighbour_xy", "clearance", "refused"),
    [
        (NEIGHBOUR_TO_THE_RIGHT, {"left_right": 0.025, "forward_back": 0.01}, True),
        (NEIGHBOUR_TO_THE_RIGHT, {"left_right": 0.01, "forward_back": 0.025}, False),
        (NEIGHBOUR_BEHIND, {"left_right": 0.01, "forward_back": 0.025}, True),
        (NEIGHBOUR_BEHIND, {"left_right": 0.025, "forward_back": 0.01}, False),
    ],
    ids=[
        "beside, within left/right clearance",
        "beside, clear of left/right clearance",
        "behind, within forward/back clearance",
        "behind, clear of forward/back clearance",
    ],
)
def test_obstacle_clearance_is_checked_separately_per_axis(
    neighbour_xy, clearance, refused
):
    manager, scene = holding_the_pick_object("UR7e")
    neighbour = make_entity(
        "neighbour", (*neighbour_xy, PICK_POSITION[2]), PICK_HEIGHT_M
    )
    scene = [*scene, neighbour]
    look_from_home(manager, [entity_box(entity) for entity in scene])
    manager.robot_info["obstacle_clearance_m"] = clearance

    put_it_down(manager, scene, "left", 5)

    if refused:
        assert_refused(manager, "too close to 'neighbour'")
    else:
        assert manager.notifications == []
        assert manager.robot_action_class.robot_actions


def test_an_offset_too_close_to_its_own_destination_is_refused():
    # Offsets are measured from the destination's centre: 3 cm is not enough
    # to clear a 4 cm destination with a 4 cm held object.
    manager, _scene = holding_the_pick_object("UR7e")
    destination = make_scenario()[1]
    look_from_home(manager, [entity_box(destination)], table_z=0.0)
    answer = [
        {
            "action": "place",
            "parameters": [destination.name],
            "offset": [{"direction": "left", "distance_cm": 3}],
        }
    ]

    run_prompt(manager, answer, [destination])

    assert_refused(manager, f"too close to '{destination.name}'")


# ---------------------------------------------------------------------------
# "A bit" and "a bit more"

# The LLM writes a vague amount as "default"; Python reads default_offset_cm.
A_BIT_LEFT = [{"direction": "left", "distance_cm": "default"}]


@pytest.mark.parametrize(
    ("configured_cm", "expected_shift_m"),
    [(None, 0.05), (3, 0.03)],
    ids=["UR7e config", "edited config"],
)
def test_a_bit_moves_the_default_distance_from_the_robot_config(
    configured_cm, expected_shift_m
):
    manager, scene = holding_the_pick_object("UR7e")
    if configured_cm is not None:
        manager.robot_info["default_offset_cm"] = configured_cm

    run_prompt(manager, offset_place_answer(A_BIT_LEFT), scene)

    assert manager.notifications == []
    x = release_waypoint(manager.robot_action_class)[0]
    assert PICK_POSITION[0] - x == pytest.approx(expected_shift_m, abs=1e-9)


def test_a_completed_offset_place_shows_its_directions_and_object_in_the_next_prompt():
    manager, scene = holding_the_pick_object("UR7e")
    left_and_forward = [
        {"direction": "left", "distance_cm": 3},
        {"direction": "forward", "distance_cm": 2},
    ]
    run_prompt(manager, offset_place_answer(left_and_forward), scene)
    manager.commit_completed_actions()

    memory = manager.world_memory.to_prompt_json(scene)

    # Direction words and the object only: no distance, no coordinates.
    assert memory["last_offset"] == {
        "object": make_scenario()[0].name,
        "directions": ["left", "forward"],
    }


def a_bit_more(distance_cm="default") -> list[dict]:
    """The offset of "a bit more": the direction of the last offset again."""
    return [{"direction": "same", "distance_cm": distance_cm}]


@pytest.mark.parametrize(
    ("distance_cm", "expected_shift_m"),
    [("default", 0.10), (2, 0.07)],
    ids=["a bit more", "2 cm more"],
)
def test_a_bit_more_moves_the_last_moved_object_again_in_the_same_direction(
    distance_cm, expected_shift_m
):
    manager, scene = holding_the_pick_object("UR7e")
    put_it_down(manager, scene, "left", 5)
    manager.commit_completed_actions()
    # Observed again where it was put down, with its top at z = 0.05.
    x, y, z = PICK_POSITION
    moved = make_entity(make_scenario()[0].name, (x - 0.05, y, z), PICK_HEIGHT_M)
    look_from_home(manager, [entity_box(entity) for entity in (moved, *scene)])
    answer = [
        {"action": "pick_up", "parameters": [moved.name]},
        {"action": "place", "parameters": [], "offset": a_bit_more(distance_cm)},
    ]

    run_prompt(manager, answer, [moved, *scene])

    assert manager.notifications == []
    # Released on the same support, z = 0.01, as the first time: the object's
    # top at 0.05 plus the 1 cm release clearance. World memory remembered the
    # first target at z = 0.01, the support and not the top; anchoring on that
    # would release 4 cm too low.
    release = release_waypoint(manager.robot_action_class)
    assert release == pytest.approx([x - expected_shift_m, y, 0.06], abs=1e-9)


def test_a_bit_more_without_a_previous_offset_is_refused():
    manager = make_manager("UR7e")
    pick, place = make_scenario()
    look_from_home(manager, [entity_box(pick), entity_box(place)])
    answer = [
        {"action": "pick_up", "parameters": [pick.name]},
        {"action": "place", "parameters": [], "offset": a_bit_more()},
    ]

    run_prompt(manager, answer, [pick, place])

    assert_refused(manager, "no previous offset direction; say which direction")
