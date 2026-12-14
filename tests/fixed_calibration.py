"""A fixed hand-eye and tool calibration for the tests.

The real calibration in ``actions/<ROBOT>_action.json`` changes whenever the
camera or the tool is re-mounted on a demo robot. Tests that project through the
camera or command the TCP would then fail for no code change, so the test suite
and ``scripts/regenerate_action_goldens.py`` replace those keys with the fixed
values below. Every other key still comes from the robot JSON.

The UR7e values are the calibration the tests were written against: the camera
at (-0.027, 0.063, -0.14) in the TCP frame, turned a half turn about the tool z,
and no command-to-TCP offset (the command frame is the TCP).
"""

from __future__ import annotations

import copy
import sys

import tools.read_json

TEST_CALIBRATION: dict[str, dict] = {
    "UR7e": {
        "eye_in_hand": {
            "camera_frame": "camera_color_optical_frame",
            "translation": {"x": -0.027, "y": 0.063, "z": -0.14},
            "rotation": {"x": 0.0, "y": 0.0, "z": 1.0, "w": 0.0},
            "offset": {"x": 0.0, "y": 0.0, "z": 0.0},
        },
        "command_to_tcp_local_m": [0.0, 0.0, 0.0],
    },
}

_read_robot_json = tools.read_json.read_robot_json


def read_robot_json_with_test_calibration(robot_name: str) -> dict:
    robot_info = _read_robot_json(robot_name)
    robot_info.update(copy.deepcopy(TEST_CALIBRATION.get(robot_name, {})))
    return robot_info


def use_test_calibration() -> None:
    """Make every ``read_robot_json`` return the fixed calibration.

    Patches ``tools.read_json`` for modules imported later, and the modules that
    already did ``from tools.read_json import read_robot_json``.
    """
    tools.read_json.read_robot_json = read_robot_json_with_test_calibration
    for module in list(sys.modules.values()):
        if getattr(module, "read_robot_json", None) is _read_robot_json:
            module.read_robot_json = read_robot_json_with_test_calibration
