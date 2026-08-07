from tools.read_json import read_robot_json
from actions.shared_geometry_actions import SharedGeometryActions


class RMBENCHActions(SharedGeometryActions):
    """RMBench/SAPIEN simulation profile.

    Geometry, waypoints and sequences are all shared. RMBench receives a dense
    per-pixel world XYZ map from the bridge, so every target coordinate is
    already expressed in the world action frame; everything that differs from
    another profile lives in RMBENCH_action.json.
    """

    def __init__(self):
        super().__init__()

        self.robot_name = "RMBENCH"
        self._load_common_config(read_robot_json("RMBENCH"))
