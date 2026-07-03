from tools.read_json import read_robot_json
from src.entity import Entity
from actions.robot_actions import RobotActions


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

        self.init_pose = list(self.robot_info["init_pose"]["pos_end_effector"])
        self.init_gripper = self.robot_info["init_pose"].get(
            "gripper",
            self.robot_info["gripper"]["open"],
        )

        self.gripper_open = self.robot_info["gripper"]["open"]
        self.gripper_close = self.robot_info["gripper"]["close"]

        self.init_quaternion = list(self.init_pose[3:])
        self.work_quaternion = list(self.robot_info.get("work_quaternion", self.init_quaternion))
        self.z_max = float(self.robot_info.get("z_max", self.init_pose[2]))
        self.z_min = float(self.robot_info.get("z_min", -0.07))
        self.place_approach_height_m = float(
            self.robot_info.get("place_approach_height_m", 0.08)
        )
        self.place_release_height_m = float(
            self.robot_info.get("place_release_height_m", 0.015)
        )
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

    def _clamp_z(self, z: float) -> float:
        return min(max(float(z), self.z_min), self.z_max)

    def _xyz_from_entity(self, entity: Entity, offset=None):
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        if offset is not None:
            target_pos[0] += float(offset[0])
            target_pos[1] += float(offset[1])
            target_pos[2] += float(offset[2])
        target_pos[2] = self._clamp_z(target_pos[2])
        return target_pos

    def _work_pose_action(self, target_pos):
        # Work waypoints use the RMBench/SAPIEN quaternion order expected by the
        # bridge. Keep this convention in RMBENCH_action.json, not in PANDA config.
        return [
            {
                "pos_end_effector": [
                    float(target_pos[0]),
                    float(target_pos[1]),
                    self._clamp_z(target_pos[2]),
                    *self.work_quaternion,
                ],
            }
        ]

    # ----------------------------------------------------------------------------------------
    # Low-level motion actions.
    # Motion actions do not send gripper commands. This avoids re-sending a grasp
    # command while the object is already held.

    def low_level_go_high(self, entity: Entity):
        target_pos = self._xyz_from_entity(entity)
        target_pos[2] = self.z_max
        return self._work_pose_action(target_pos)

    def low_level_go_press_high(self, entity: Entity):
        target_pos = self._xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self.z_max
        return self._work_pose_action(target_pos)

    def low_level_go_low(self, entity: Entity):
        target_pos = self._xyz_from_entity(entity)
        target_pos[2] = self._clamp_z(target_pos[2])
        return self._work_pose_action(target_pos)

    def low_level_go_mid(self, entity: Entity):
        """Move halfway between z_max and the depth-derived target Z."""
        target_pos = self._xyz_from_entity(entity)
        target_pos[2] = self._clamp_z((target_pos[2] + self.z_max) / 2.0)
        return self._work_pose_action(target_pos)

    def low_level_go_place_approach(self, entity: Entity):
        """Move to a safe waypoint above the place target."""
        target_pos = self._xyz_from_entity(entity)
        target_pos[2] = self._clamp_z(target_pos[2] + self.place_approach_height_m)
        return self._work_pose_action(target_pos)

    def low_level_go_place_low(self, entity: Entity):
        """Move close to the place target before opening the gripper.

        The previous RMBench profile opened the gripper at place_approach_height_m,
        which drops the object from too high and makes pad/cube placement flaky.
        This release waypoint is intentionally RMBench-only.
        """
        target_pos = self._xyz_from_entity(entity)
        target_pos[2] = self._clamp_z(target_pos[2] + self.place_release_height_m)
        return self._work_pose_action(target_pos)

    def low_level_go_press_contact(self, entity: Entity):
        """Move close to the estimated button height before pressing."""
        target_pos = self._xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self._clamp_z(target_pos[2] + self.press_contact_offset_m)
        return self._work_pose_action(target_pos)

    def low_level_go_press_down(self, entity: Entity):
        """Press the button by moving down from the configured contact height."""
        target_pos = self._xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self._clamp_z(
            target_pos[2] + self.press_contact_offset_m - self.press_depth_m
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
                "params": [place_entity],
                "entity": place_entity,
                "tracking": False,
            },
            {
                "function": "go_place_low",
                "params": [place_entity],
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
                "params": [place_entity],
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
