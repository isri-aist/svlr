from tools.read_json import read_robot_json
from actions.shared_geometry_actions import SharedGeometryActions


class PANDAActions(SharedGeometryActions):
    """Franka Panda profile.

    Geometry, waypoints and sequences are shared with the simulation profile;
    everything that differs -- the reachable Z range, the release clearance and
    which optional steps each sequence includes -- lives in PANDA_action.json.
    """

    def __init__(self):
        super().__init__()

        self.robot_name = "PANDA"
        self._load_common_config(read_robot_json("PANDA"))
