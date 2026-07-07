from tools.read_json import read_robot_json
from src.entity import Entity
from actions.robot_actions import RobotActions
import numpy as np


class RMBENCHActions(RobotActions):
    """RMBench-only action profile.

    This file is intentionally separate from PANDA_actions.py so the real robot
    profile keeps its calibration and motion behavior untouched. RMBench uses a
    dense per-pixel world XYZ map from the bridge, so all target coordinates are
    already expressed in the simulation/world action frame.
    """

    def __init__(self):
        super().__init__()

        self.robot_name = "RMBENCH"
        self.robot_info = read_robot_json("RMBENCH")
        self.perception = None

        self.init_pose = list(self.robot_info["init_pose"]["pos_end_effector"])
        self.init_gripper = self.robot_info["init_pose"].get(
            "gripper",
            self.robot_info["gripper"]["open"],
        )

        self.gripper_open = self.robot_info["gripper"]["open"]
        self.gripper_close = self.robot_info["gripper"]["close"]

        self.init_quaternion = list(self.init_pose[3:])
        self.work_quaternion = self._load_work_quaternion()
        self.high_z_m = float(
            self.robot_info.get(
                "high_z_m",
                self.robot_info.get("z_max", self.init_pose[2]),
            )
        )
        self.place_approach_height_m = float(
            self.robot_info.get("place_approach_height_m", 0.08)
        )
        self.pick_tcp_clearance_m = float(self.robot_info.get("pick_tcp_clearance_m", 0.0))
        self.place_tcp_clearance_m = float(self.robot_info.get("place_tcp_clearance_m", 0.0))
        self.press_contact_offset_m = float(
            self.robot_info.get("press_contact_offset_m", 0.020)
        )
        self.press_depth_m = float(
            self.robot_info.get("press_depth_m", 0.035)
        )
        self.return_to_init_after_press = bool(
            self.robot_info.get("return_to_init_after_press", False)
        )
        self.return_to_init_after_pick_and_place = bool(
            self.robot_info.get("return_to_init_after_pick_and_place", False)
        )

        # Optional fine-tuning in RMBench world coordinates. These offsets are
        # intentionally zero by default. They are useful only when the visual mask
        # center is systematically a little off from the actual contact point.
        self.press_position_offset_m = self.robot_info.get(
            "press_position_offset_m", [0.0, 0.0, 0.0]
        )
        self.press_position_offset_m = [float(v) for v in self.press_position_offset_m]

    def _load_work_quaternion(self):
        mode = str(self.robot_info.get("work_quaternion_mode", "")).strip().lower()
        if mode in {"init", "init_pose", "home", "home_pose"}:
            return list(self.init_quaternion)

        configured = self.robot_info.get("work_quaternion")
        if configured is None:
            return list(self.init_quaternion)
        return [float(value) for value in configured]

    def set_runtime_context(self, perception=None, **_):
        self.perception = perception

    @staticmethod
    def _quat_wxyz_to_matrix(quaternion):
        q = np.asarray(quaternion, dtype=np.float64).reshape(4)
        norm = float(np.linalg.norm(q))
        if not np.isfinite(norm) or norm <= 0.0:
            return np.eye(3, dtype=np.float64)
        w, x, y, z = q / norm
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def _runtime_control_metadata(self):
        perception = getattr(self, "perception", None)
        robot_camera = getattr(perception, "robot_camera", None)
        args = getattr(robot_camera, "args", None)
        metadata = getattr(args, "camera_control_metadata", None)
        return metadata if isinstance(metadata, dict) else {}

    def _command_to_tcp_local_m(self):
        metadata = self._runtime_control_metadata()
        local = metadata.get("command_to_tcp_local_m")
        if local is None:
            local = self.robot_info.get("command_to_tcp_local_m", [0.0, 0.0, 0.0])
        try:
            arr = np.asarray(local, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return np.zeros(3, dtype=np.float64)
        if not np.isfinite(arr).all():
            return np.zeros(3, dtype=np.float64)
        return arr

    def _command_xyz_for_tcp_target(self, tcp_target_pos, quaternion=None):
        """Convert a desired TCP world point into RMBench's commanded ee pose xyz."""
        target = np.asarray(tcp_target_pos, dtype=np.float64).reshape(3)
        rotation = self._quat_wxyz_to_matrix(
            self.work_quaternion if quaternion is None else quaternion
        )
        command_to_tcp = rotation @ self._command_to_tcp_local_m()
        command_xyz = target - command_to_tcp
        return [float(value) for value in command_xyz]

    def _tcp_xyz_from_entity(self, entity: Entity, offset=None):
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        if offset is not None:
            target_pos[0] += float(offset[0])
            target_pos[1] += float(offset[1])
            target_pos[2] += float(offset[2])
        return target_pos

    def _command_xyz_from_entity(self, entity: Entity, offset=None, tcp_z_offset_m=0.0):
        target_pos = self._tcp_xyz_from_entity(entity, offset=offset)
        target_pos[2] += float(tcp_z_offset_m)
        return self._command_xyz_for_tcp_target(target_pos)

    @staticmethod
    def _entity_height_m(entity: Entity | None):
        if entity is None:
            return 0.0
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        try:
            height = float(stats.get("z_extent_m", 0.0))
        except (TypeError, ValueError, AttributeError):
            height = 0.0
        if np.isfinite(height) and height > 0.002:
            return height
        return 0.0

    def _place_command_xyz(self, place_entity: Entity, held_entity: Entity | None = None):
        target_pos = self._tcp_xyz_from_entity(place_entity)
        held_height = self._entity_height_m(held_entity)
        if held_height <= 0.0 and held_entity is not None:
            try:
                held_height = max(
                    0.0,
                    float(held_entity.robot_frame_pos[2]) - float(place_entity.robot_frame_pos[2]),
                )
            except (TypeError, ValueError, IndexError):
                held_height = 0.0
        target_pos[2] += held_height + self.place_tcp_clearance_m
        return self._command_xyz_for_tcp_target(target_pos)

    def _work_pose_action(self, target_pos):
        # Work waypoints use the RMBench/SAPIEN quaternion order expected by the
        # bridge. Keep this convention in RMBENCH_action.json, not in PANDA config.
        return [
            {
                "pos_end_effector": [
                    float(target_pos[0]),
                    float(target_pos[1]),
                    float(target_pos[2]),
                    *self.work_quaternion,
                ],
            }
        ]

    # ----------------------------------------------------------------------------------------
    # Low-level motion actions.
    # Motion actions do not send gripper commands. This avoids re-sending a grasp
    # command while the object is already held.

    def low_level_go_high(self, entity: Entity):
        target_pos = self._command_xyz_from_entity(entity)
        target_pos[2] = self.high_z_m
        return self._work_pose_action(target_pos)

    def low_level_go_press_high(self, entity: Entity):
        target_pos = self._command_xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self.high_z_m
        return self._work_pose_action(target_pos)

    def low_level_go_low(self, entity: Entity):
        target_pos = self._command_xyz_from_entity(
            entity,
            tcp_z_offset_m=self.pick_tcp_clearance_m,
        )
        return self._work_pose_action(target_pos)

    def low_level_go_mid(self, entity: Entity):
        """Move halfway between the high waypoint and the depth-derived target Z."""
        target_pos = self._command_xyz_from_entity(entity)
        target_pos[2] = (target_pos[2] + self.high_z_m) / 2.0
        return self._work_pose_action(target_pos)

    def low_level_go_place_approach(self, entity: Entity, held_entity: Entity | None = None):
        """Move to a safe waypoint above the place target."""
        target_pos = self._place_command_xyz(entity, held_entity=held_entity)
        target_pos[2] = target_pos[2] + self.place_approach_height_m
        return self._work_pose_action(target_pos)

    def low_level_go_place_low(self, entity: Entity, held_entity: Entity | None = None):
        """Move close to the place target before opening the gripper.

        The previous RMBench profile opened the gripper at place_approach_height_m,
        which drops the object from too high and makes pad/cube placement flaky.
        This release waypoint is intentionally RMBench-only.
        """
        target_pos = self._place_command_xyz(entity, held_entity=held_entity)
        return self._work_pose_action(target_pos)

    def low_level_go_press_contact(self, entity: Entity):
        """Move close to the estimated button height before pressing."""
        target_pos = self._command_xyz_from_entity(
            entity,
            self.press_position_offset_m,
            tcp_z_offset_m=self.press_contact_offset_m,
        )
        return self._work_pose_action(target_pos)

    def low_level_go_press_down(self, entity: Entity):
        """Press the button by moving down from the configured contact height."""
        target_pos = self._command_xyz_from_entity(
            entity,
            self.press_position_offset_m,
            tcp_z_offset_m=self.press_contact_offset_m - self.press_depth_m,
        )
        return self._work_pose_action(target_pos)

    def low_level_go_init(self):
        return [
            {
                "pos_end_effector": self.init_pose,
                "gripper": self.init_gripper,
            }
        ]

    # ----------------------------------------------------------------------------------------
    # Low-level gripper-only actions.
    # These intentionally do not include pos_end_effector, so the robot keeps its current pose.

    def low_level_open_gripper(self):
        return [
            {
                "gripper": self.gripper_open,
            }
        ]

    def low_level_close_gripper(self):
        return [
            {
                "gripper": self.gripper_close,
            }
        ]

    # ----------------------------------------------------------------------------------------
    # High-level actions.

    def press(self, button_entity: Entity):
        """Press a button using a simple vertical RMBench motion primitive."""
        sequence = [
            {
                "function": "go_press_high",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "close_gripper",
                "params": [],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "go_press_contact",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "go_press_down",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "go_press_contact",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "go_press_high",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
            {
                "function": "open_gripper",
                "params": [],
                "entity": button_entity,
                "tracking": False,
            },
        ]
        if self.return_to_init_after_press:
            sequence.append(
                {
                    "function": "go_init",
                    "params": [],
                    "entity": button_entity,
                    "tracking": False,
                }
            )
        return sequence

    def pick_and_place(self, pick_entity: Entity, place_entity: Entity):
        sequence = [
            {
                "function": "go_high",
                "params": [pick_entity],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "go_mid",
                "params": [pick_entity],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "go_low",
                "params": [pick_entity],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "close_gripper",
                "params": [],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "go_mid",
                "params": [pick_entity],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "go_high",
                "params": [pick_entity],
                "entity": pick_entity,
                "tracking": False,
            },
            {
                "function": "go_high",
                "params": [place_entity],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "go_place_approach",
                "params": [place_entity, pick_entity],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "go_place_low",
                "params": [place_entity, pick_entity],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "open_gripper",
                "params": [],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "go_place_approach",
                "params": [place_entity, pick_entity],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "go_high",
                "params": [place_entity],
                "entity": place_entity,
                "tracking": False,
            },
        ]
        if self.return_to_init_after_pick_and_place:
            sequence.append(
                {
                    "function": "go_init",
                    "params": [],
                    "entity": place_entity,
                    "tracking": False,
                }
            )
        return sequence

    def pick(self, entity: Entity):
        return [
            {
                "function": "go_high",
                "params": [entity],
                "entity": entity,
                "tracking": True,
            },
            {
                "function": "go_mid",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_low",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "close_gripper",
                "params": [],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_mid",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_high",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
        ]

    def place(self, entity: Entity):
        return [
            {
                "function": "go_high",
                "params": [entity],
                "entity": entity,
                "tracking": True,
            },
            {
                "function": "go_place_approach",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_place_low",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "open_gripper",
                "params": [],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_place_approach",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
            {
                "function": "go_high",
                "params": [entity],
                "entity": entity,
                "tracking": False,
            },
        ]

    def move_to(self, entity: Entity):
        return [
            {
                "function": "go_high",
                "params": [entity],
                "entity": entity,
                "tracking": True,
            }
        ]

    def open_gripper(self):
        return [
            {
                "function": "open_gripper",
                "params": [],
                "entity": None,
                "tracking": False,
            }
        ]

    def close_gripper(self):
        return [
            {
                "function": "close_gripper",
                "params": [],
                "entity": None,
                "tracking": False,
            }
        ]
