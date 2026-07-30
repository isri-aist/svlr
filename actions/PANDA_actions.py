import math

from actions.robot_actions import RobotActions
from tools.read_json import read_robot_json
from src.entity import Entity
from src.placement_geometry import entity_height_m


class PANDAActions(RobotActions):
    def __init__(self):
        super().__init__()

        self.robot_name = "PANDA"
        self.robot_info = read_robot_json("PANDA")

        self.init_pose = list(self.robot_info["init_pose"]["pos_end_effector"])
        self.init_gripper = self.robot_info["init_pose"].get(
            "gripper",
            self.robot_info["gripper"]["open"],
        )

        self.gripper_open = self.robot_info["gripper"]["open"]
        self.gripper_close = self.robot_info["gripper"]["close"]

        self.quaternion = list(self.init_pose[3:])
        self.z_max = float(self.init_pose[2])
        self.z_min = float(self.robot_info.get("z_min", -0.07))
        self.place_approach_height_m = float(
            self.robot_info.get("place_approach_height_m", 0.08)
        )
        self.place_release_clearance_m = float(
            self.robot_info.get("place_release_clearance_m", 0.005)
        )
        self.press_contact_offset_m = float(
            self.robot_info.get("press_contact_offset_m", 0.025)
        )
        self.press_depth_m = float(
            self.robot_info.get("press_depth_m", 0.01)
        )

    # ----------------------------------------------------------------------------------------
    # Low-level motion actions.
    # Motion actions do not send gripper commands. This avoids calling Franka grasp()
    # again while the object is already held.

    def low_level_go_high(self, entity: Entity):
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        target_pos[2] = self.z_max

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_low(self, entity: Entity):
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]

        if target_pos[2] < self.z_min:
            target_pos[2] = self.z_min

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_mid(self, entity: Entity):
        """Move halfway between z_max and the depth-derived target Z."""
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        target_pos[2] = (target_pos[2] + self.z_max) / 2.0

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    @staticmethod
    def _entity_height_m(entity: Entity | None):
        return entity_height_m(entity) or 0.0

    @staticmethod
    def _placement_surface_z(entity: Entity):
        symbolic = getattr(entity, "debug_metadata", {}).get(
            "symbolic_position",
            {},
        )
        if isinstance(symbolic, dict):
            try:
                surface_z = float(symbolic["placement_surface_z_m"])
            except (KeyError, TypeError, ValueError):
                pass
            else:
                if math.isfinite(surface_z):
                    return surface_z, "symbolic_support_surface"
        return float(entity.robot_frame_pos[2]), "visible_destination_top"

    def _place_target_tcp_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
    ):
        target_pos = [float(value) for value in place_entity.robot_frame_pos[:3]]
        held_height = self._entity_height_m(held_entity)
        symbolic = bool(getattr(place_entity, "is_symbolic_position", False))
        if held_entity is not None and held_height > 0.0:
            surface_z, _source = self._placement_surface_z(place_entity)
            target_pos[2] = (
                surface_z + held_height + self.place_release_clearance_m
            )
        return target_pos, held_height, False, symbolic

    def validate_pick_and_place(
        self,
        pick_entity: Entity,
        place_entity: Entity,
    ):
        held_height = entity_height_m(pick_entity)
        if held_height is None:
            return (
                f"no reliable metric height for picked object "
                f"'{pick_entity.name}'"
            )
        target_pos, _height, _enclosing, _symbolic = self._place_target_tcp_xyz(
            place_entity,
            held_entity=pick_entity,
        )
        release_z = float(target_pos[2])
        if not math.isfinite(release_z):
            return f"invalid place release Z for '{place_entity.name}'"
        if release_z < self.z_min or release_z > self.z_max:
            return (
                f"place release Z {release_z:.4f}m for '{place_entity.name}' "
                f"is outside Panda range [{self.z_min:.4f}, {self.z_max:.4f}]m"
            )
        return None

    def low_level_go_place_approach(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
    ):
        """Move to a configurable waypoint just above the place target.

        This is lower and more local than go_high(), so the held object arrives
        above the final release TCP before the robot performs its last descent.
        """
        target_pos, _height, _enclosing, _symbolic = self._place_target_tcp_xyz(
            entity,
            held_entity=held_entity,
        )
        target_pos[2] = target_pos[2] + self.place_approach_height_m
        target_pos[2] = min(max(target_pos[2], self.z_min), self.z_max)

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_place_low(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
    ):
        """Move to the height-aware release TCP before opening the gripper."""
        target_pos, _height, _enclosing, _symbolic = self._place_target_tcp_xyz(
            entity,
            held_entity=held_entity,
        )
        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_press_contact(self, entity: Entity):
        """Move close to the estimated button height before pressing.

        The contact offset is relative to the detected button Z and is kept in
        the robot JSON because it depends on the tool geometry and scene setup.
        """
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        target_pos[2] = target_pos[2] + self.press_contact_offset_m
        target_pos[2] = min(max(target_pos[2], self.z_min), self.z_max)

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_press_down(self, entity: Entity):
        """Press the button by moving down from the configured contact height."""
        target_pos = [float(value) for value in entity.robot_frame_pos[:3]]
        target_pos[2] = target_pos[2] + self.press_contact_offset_m - self.press_depth_m
        target_pos[2] = min(max(target_pos[2], self.z_min), self.z_max)

        return [
            {
                "pos_end_effector": [*target_pos, *self.quaternion],
            }
        ]

    def low_level_go_init(self):
        return [
            {
                "pos_end_effector": self.init_pose,
                "gripper": self.init_gripper,
            }
        ]

    def end_of_sequence_low_level_actions(self):
        """Return to the Panda perception pose once after the complete batch."""
        return [
            {
                "function": "go_init",
                "params": [],
                "entity": None,
                "tracking": False,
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
        """Press a button using a short vertical motion.

        The LLM chooses the button entity. This method only executes a Panda
        motion primitive: move safely above the button, close the gripper, move
        to a configured contact height, press down by a small configured depth,
        and retract. The gripper is reopened and the robot returns to init once
        at the end of the complete action batch.
        """
        return [
            {
                "function": "go_high",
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
                "function": "go_high",
                "params": [button_entity],
                "entity": button_entity,
                "tracking": False,
            },
        ]

    def pick_and_place(self, pick_entity: Entity, place_entity: Entity):
        validation_error = self.validate_pick_and_place(
            pick_entity,
            place_entity,
        )
        if validation_error:
            print(f"[PANDA place rejected] {validation_error}")
            return []

        release_pos, held_height, _enclosing, _symbolic = (
            self._place_target_tcp_xyz(
                place_entity,
                held_entity=pick_entity,
            )
        )
        surface_z, surface_source = self._placement_surface_z(place_entity)
        print(
            "[PANDA place geometry] "
            f"held={pick_entity.name!r} destination={place_entity.name!r} "
            f"held_height_m={held_height:.4f} "
            f"surface_z_m={surface_z:.4f} surface_source={surface_source} "
            f"clearance_m={self.place_release_clearance_m:.4f} "
            f"release_z_m={release_pos[2]:.4f}"
        )
        return [
            {
                "function": "open_gripper",
                "params": [],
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
                "function": "open_gripper",
                "params": [],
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
