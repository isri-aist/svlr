from tools.read_json import read_robot_json
from actions.shared_geometry_actions import SharedGeometryActions


class UR7eActions(SharedGeometryActions):
    """UR7e profile.

    Geometry, waypoints and sequences are shared with the other profiles;
    everything that differs -- the init pose, the reachable Z range, the
    release clearance and which optional steps each sequence includes -- lives
    in UR7e_action.json.
    """

    def __init__(self):
        super().__init__()

        self.robot_name = "UR7e"
        self._load_common_config(read_robot_json("UR7e"))
