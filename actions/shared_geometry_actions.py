"""Shared action implementation for robots driven by dense world-XYZ geometry.

Deliberately a layer between ``RobotActions`` and a robot profile rather than
part of the base class. ``src/action.py`` resolves ``_entity_height_m``,
``_prepare_transient_held_geometry``, ``_planned_object_center_xyz`` and
``_place_target_tcp_xyz`` reflectively off the robot instance, so putting them
on ``RobotActions`` would silently change how UR10 and SO100 placements are
planned. Those two profiles keep inheriting the plain base.

Everything robot-specific arrives through the robot JSON via
``_load_common_config``. What stays subclass business is the motion itself:
which waypoints an action visits, and in what order.
"""

from __future__ import annotations

import numpy as np

from actions.robot_actions import RobotActions
from src import action_geometry
from src.entity import Entity

DEBUG = False


class SharedGeometryActions(RobotActions):
    """Placement geometry, command-frame conversion and waypoint construction."""

    # ------------------------------------------------------------------
    # Configuration

    def _load_common_config(self, robot_info: dict):
        """Read every shared tunable from the robot JSON.

        Called explicitly by the subclass after it has set ``robot_info``,
        because ``RobotActions.__init__`` runs before the profile knows which
        JSON it wants.
        """
        self.robot_info = robot_info
        self.perception = None

        self.init_pose = list(robot_info["init_pose"]["pos_end_effector"])
        self.init_gripper = robot_info["init_pose"].get(
            "gripper",
            robot_info["gripper"]["open"],
        )
        self.gripper_open = robot_info["gripper"]["open"]
        self.gripper_close = robot_info["gripper"]["close"]

        # Commands are wxyz; see src/action_geometry.py for the convention.
        self.init_quaternion = list(self.init_pose[3:])
        if action_geometry.normalize_quat_wxyz(self.init_quaternion) is None:
            raise ValueError(
                f"{robot_info.get('robot_name')}: init_pose quaternion must be "
                f"four finite wxyz values, got {self.init_quaternion!r}"
            )

        # The robot JSON is authoritative. The literals here are only
        # backward-compatible fallbacks for incomplete external profiles.
        self.high_z_m = float(
            robot_info.get("high_z_m", robot_info.get("z_max", self.init_pose[2]))
        )
        self.place_approach_height_m = float(
            robot_info.get("place_approach_height_m", 0.08)
        )
        self.pick_tcp_clearance_m = float(robot_info.get("pick_tcp_clearance_m", 0.0))
        self.place_tcp_clearance_m = float(robot_info.get("place_tcp_clearance_m", 0.0))
        self.affordance_place_clearance_m = float(
            robot_info.get("affordance_place_clearance_m", 0.003)
        )
        self.affordance_transport_clearance_m = float(
            robot_info.get("affordance_transport_clearance_m", 0.03)
        )
        self.press_contact_offset_m = float(
            robot_info.get("press_contact_offset_m", 0.020)
        )
        self.press_depth_m = float(robot_info.get("press_depth_m", 0.035))

        # Optional fine-tuning in world coordinates. Intentionally zero by
        # default; useful only when the visual mask centre is systematically a
        # little off from the actual contact point.
        self.press_position_offset_m = [
            float(value)
            for value in robot_info.get("press_position_offset_m", [0.0, 0.0, 0.0])
        ]

        self.command_z_bounds_m = self._parse_command_z_bounds(robot_info)

        # Motion policy. Sequences are shared; which optional steps they include
        # is a property of the robot, not of the geometry.
        self.return_to_init_after_press = bool(
            robot_info.get("return_to_init_after_press", False)
        )
        self.return_to_init_after_pick_and_place = bool(
            robot_info.get("return_to_init_after_pick_and_place", False)
        )
        self.return_to_init_end_of_batch = bool(
            robot_info.get("return_to_init_end_of_batch", False)
        )
        self.open_gripper_before_pick = bool(
            robot_info.get("open_gripper_before_pick", False)
        )
        self.press_open_gripper_at_contact = bool(
            robot_info.get("press_open_gripper_at_contact", False)
        )
        self.validate_place_release_z = bool(
            robot_info.get("validate_place_release_z", False)
        )
        self.use_symbolic_placement_surface_z = bool(
            robot_info.get("use_symbolic_placement_surface_z", True)
        )
        # When set, pick_up grasps and keeps holding the object, and place
        # releases the held object (passed in by src/action.py) on a destination
        # in a later prompt. Otherwise pick_up/place keep their legacy sequences.
        self.hold_after_pick_up = bool(robot_info.get("hold_after_pick_up", False))

        # Base-frame xy of the directions in user commands ("left", "forward",
        # ...), read in the home view. Computed once from the home pose and the
        # camera calibration; ``None`` without an eye-in-hand camera.
        self.home_view_directions_xy = None
        camera_rotation = (robot_info.get("eye_in_hand") or {}).get("rotation")
        if isinstance(camera_rotation, dict):
            self.home_view_directions_xy = action_geometry.home_view_directions_xy(
                self.init_quaternion,
                [camera_rotation.get(axis, 0.0) for axis in ("w", "x", "y", "z")],
            )

    def _parse_command_z_bounds(self, robot_info: dict):
        """``None`` means no clamping at all, not an unbounded range."""
        bounds = robot_info.get("command_z_bounds_m")
        if not isinstance(bounds, dict):
            return None
        minimum = bounds.get("min")
        maximum = bounds.get("max", self.init_pose[2])
        try:
            minimum = float(minimum)
            maximum = float(maximum)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum > maximum:
            return None
        return (minimum, maximum)

    def set_runtime_context(self, perception=None, **_):
        self.perception = perception

    def _scene_entities(self):
        """Everything perception currently sees, for the scene-wide helpers."""
        perception = getattr(self, "perception", None)
        return list(getattr(perception, "environment_description_list", []) or [])

    # ------------------------------------------------------------------
    # Pure observation readers, shared verbatim

    _quat_wxyz_to_matrix = staticmethod(action_geometry.quat_wxyz_to_matrix)
    _normalize_quat_wxyz = staticmethod(action_geometry.normalize_quat_wxyz)
    _quat_multiply_wxyz = staticmethod(action_geometry.quat_multiply_wxyz)
    _world_yaw_rotated_quaternion = staticmethod(
        action_geometry.world_yaw_rotated_quaternion
    )
    _entity_yaw_rad = staticmethod(action_geometry.entity_yaw_rad)
    _entity_yaw_period_rad = staticmethod(action_geometry.entity_yaw_period_rad)
    _tcp_xyz_from_entity = staticmethod(action_geometry.tcp_xyz_from_entity)
    _reliable_grasp_affordance = staticmethod(action_geometry.reliable_grasp_affordance)
    _pick_tcp_xyz_from_entity = staticmethod(action_geometry.pick_tcp_xyz_from_entity)
    _transient_held_geometry = staticmethod(action_geometry.transient_held_geometry)
    _xy_footprint_extent = staticmethod(action_geometry.xy_footprint_extent)
    _observed_support_plane_z = staticmethod(action_geometry.observed_support_plane_z)
    _support_plane_is_consistent = staticmethod(
        action_geometry.support_plane_is_consistent
    )
    _is_symbolic_object_pose = staticmethod(action_geometry.is_symbolic_object_pose)
    _destination_subregion_metadata = staticmethod(
        action_geometry.destination_subregion_metadata
    )
    _entity_height_m = staticmethod(action_geometry.entity_height_m_or_zero)
    _entity_footprint_center_xy = staticmethod(
        action_geometry.entity_footprint_center_xy
    )

    # ------------------------------------------------------------------
    # Scene-wide helpers

    def _support_plane_consensus(self):
        return action_geometry.support_plane_consensus(self._scene_entities())

    def _affordance_object_height_m(self, entity: Entity | None):
        return action_geometry.class_median_object_height_m(
            entity, self._scene_entities()
        )

    def _maximum_observed_obstacle_top_z(self, held_entity: Entity | None):
        return action_geometry.maximum_observed_obstacle_top_z(
            self._scene_entities(), exclude_name=getattr(held_entity, "name", None)
        )

    def _prepare_transient_held_geometry(self, entity: Entity | None):
        geometry = action_geometry.prepare_transient_held_geometry(
            entity, self._scene_entities()
        )
        if geometry is not None and DEBUG:
            print(
                "[grasp affordance] "
                f"entity={entity.name!r} pick_tcp_world={geometry['grasp_tcp_world_m']} "
                f"tcp_from_bottom_m={geometry['tcp_from_object_bottom_z_m']:.4f}"
            )
        return geometry

    def _enclosing_support_plane_z(
        self,
        destination: Entity | None,
        held_entity: Entity | None,
    ):
        planes = action_geometry.enclosing_support_plane_z(
            destination, held_entity, self._scene_entities()
        )
        if DEBUG and planes is not None:
            observed = action_geometry.observed_support_plane_z(destination)
            if observed is not None and planes[1] != observed:
                print(
                    f"[{self.robot_name} support plane] rejecting inconsistent "
                    f"observation; source={planes[0]:.6f} target={observed:.6f} "
                    f"consensus={self._support_plane_consensus()}; "
                    "preserving observed grasp TCP Z"
                )
        return planes

    # ------------------------------------------------------------------
    # Orientation

    def _resolve_pick_orientation(self, pick_entity: Entity):
        """Align the gripper only when this batch needs a reliable object yaw."""
        pick_quaternion, alignment_delta = action_geometry.resolve_pick_orientation(
            pick_entity,
            init_quaternion_wxyz=self.init_quaternion,
            axis_local=self.robot_info.get(
                "orientation_alignment_axis_local", [0.0, 0.0, 1.0]
            ),
            symmetry_period_rad=self.robot_info.get(
                "orientation_alignment_period_rad", np.pi
            ),
        )
        if pick_quaternion is not None and DEBUG:
            print(
                f"[{self.robot_name} pick orientation] "
                f"held={getattr(pick_entity, 'name', None)!r} "
                f"axis_yaw_rad={action_geometry.entity_yaw_rad(pick_entity):.6f} "
                f"grasp_alignment_delta_rad={alignment_delta:.6f}"
            )
        return pick_quaternion, alignment_delta

    def _resolve_place_orientation(
        self,
        pick_entity: Entity,
        place_entity: Entity,
        pick_quaternion_wxyz=None,
    ):
        """Resolve a reliable target yaw, or keep the unrotated pose."""
        target_quaternion, delta_yaw = action_geometry.resolve_place_orientation(
            pick_entity,
            place_entity,
            init_quaternion_wxyz=self.init_quaternion,
            pick_quaternion_wxyz=pick_quaternion_wxyz,
        )
        if DEBUG and delta_yaw:
            print(
                f"[{self.robot_name} orientation] "
                f"held={getattr(pick_entity, 'name', None)!r} "
                f"destination={getattr(place_entity, 'name', None)!r} "
                f"source_yaw_rad={action_geometry.entity_yaw_rad(pick_entity):.6f} "
                f"target_yaw_rad="
                f"{float(place_entity.target_orientation_yaw_rad):.6f} "
                f"delta_yaw_rad={delta_yaw:.6f}"
            )
        return target_quaternion, delta_yaw

    # ------------------------------------------------------------------
    # Command frame
    #
    # The one place a robot's environment genuinely differs: the pose the
    # controller accepts is not necessarily the TCP pose the geometry reasons
    # about. Data-driven, so a profile whose command frame *is* the TCP gets an
    # identity transform without any special case.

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

    def _command_xyz_for_tcp_target(self, tcp_target_pos, quaternion_wxyz=None):
        """Convert a desired TCP world point into the commanded ee pose xyz."""
        target = np.asarray(tcp_target_pos, dtype=np.float64).reshape(3)
        quaternion = (
            self.init_quaternion if quaternion_wxyz is None else quaternion_wxyz
        )
        rotation = self._quat_wxyz_to_matrix(quaternion)
        command_to_tcp = rotation @ self._command_to_tcp_local_m()
        return [float(value) for value in target - command_to_tcp]

    def _command_xyz_from_entity(
        self,
        entity: Entity,
        offset=None,
        tcp_z_offset_m=0.0,
        quaternion_wxyz=None,
    ):
        target_pos = self._tcp_xyz_from_entity(entity, offset=offset)
        target_pos[2] += float(tcp_z_offset_m)
        return self._command_xyz_for_tcp_target(
            target_pos, quaternion_wxyz=quaternion_wxyz
        )

    def _command_xyz_from_pick_entity(
        self,
        entity: Entity,
        *,
        tcp_z_offset_m=0.0,
        quaternion_wxyz=None,
    ):
        target_pos = self._pick_tcp_xyz_from_entity(entity)
        target_pos[2] += float(tcp_z_offset_m)
        return self._command_xyz_for_tcp_target(
            target_pos, quaternion_wxyz=quaternion_wxyz
        )

    def _clamp_command_z(self, command_z):
        """Hold a commanded Z inside the profile's reachable range."""
        bounds = getattr(self, "command_z_bounds_m", None)
        if bounds is None:
            return float(command_z)
        minimum, maximum = bounds
        return float(min(max(float(command_z), minimum), maximum))

    def _work_pose_action(self, target_pos, quaternion_wxyz=None):
        """Build a waypoint, defaulting exactly to the calibrated fixed pose.

        Every motion waypoint funnels through here, so this is the single place
        the reachable-range clamp is applied.
        """
        quaternion = (
            self.init_quaternion if quaternion_wxyz is None else quaternion_wxyz
        )
        return [
            {
                "pos_end_effector": [
                    float(target_pos[0]),
                    float(target_pos[1]),
                    self._clamp_command_z(target_pos[2]),
                    *quaternion,
                ],
            }
        ]

    # ------------------------------------------------------------------
    # Placement geometry

    def _place_geometry_kwargs(self):
        """Robot-specific clearances handed to the shared placement geometry."""
        return {
            "place_tcp_clearance_m": self.place_tcp_clearance_m,
            "affordance_place_clearance_m": self.affordance_place_clearance_m,
            "use_symbolic_surface_z": self.use_symbolic_placement_surface_z,
            "height_fn": self._entity_height_m,
        }

    def _place_target_tcp_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
        yaw_delta_rad: float = 0.0,
    ):
        return action_geometry.place_target_tcp_xyz(
            place_entity,
            held_entity,
            self._scene_entities(),
            yaw_delta_rad=yaw_delta_rad,
            **self._place_geometry_kwargs(),
        )

    def _planned_object_center_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
        yaw_delta_rad: float = 0.0,
    ):
        """Where the object itself will land, not where the gripper will be."""
        return action_geometry.planned_object_center_xyz(
            place_entity,
            held_entity,
            self._scene_entities(),
            yaw_delta_rad=yaw_delta_rad,
            **self._place_geometry_kwargs(),
        )

    def _place_command_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
        target_quaternion_wxyz=None,
        yaw_delta_rad: float = 0.0,
    ):
        target_pos, held_height, enclosing, symbolic_object_pose = (
            self._place_target_tcp_xyz(
                place_entity,
                held_entity=held_entity,
                yaw_delta_rad=yaw_delta_rad,
            )
        )
        if DEBUG:
            print(
                f"[{self.robot_name} place geometry] "
                f"held={getattr(held_entity, 'name', None)!r} "
                f"destination={getattr(place_entity, 'name', None)!r} "
                f"symbolic={symbolic_object_pose} enclosing={enclosing} "
                f"held_height_m={held_height:.4f} "
                f"tcp_target_world={target_pos[:3]} "
                f"held_stats={getattr(held_entity, 'world_xyz_stats', None)} "
                f"destination_stats={getattr(place_entity, 'world_xyz_stats', None)}"
            )
        return self._command_xyz_for_tcp_target(
            target_pos, quaternion_wxyz=target_quaternion_wxyz
        )

    def _transport_command_z(self, entity: Entity):
        """Lift height that clears every observed obstacle."""
        desired_tcp_z = action_geometry.transport_tcp_z(
            entity,
            self._scene_entities(),
            transport_clearance_m=self.affordance_transport_clearance_m,
        )
        if desired_tcp_z is None:
            return self.high_z_m
        command = self._command_xyz_for_tcp_target([0.0, 0.0, desired_tcp_z])
        return max(self.high_z_m, float(command[2]))

    # ------------------------------------------------------------------
    # Low-level motion actions.
    # Motion actions do not send gripper commands. This avoids re-sending a
    # grasp command while the object is already held.

    def low_level_go_high(self, entity: Entity, pick_quaternion_wxyz=None):
        target_pos = self._command_xyz_from_pick_entity(
            entity,
            quaternion_wxyz=pick_quaternion_wxyz,
        )
        target_pos[2] = self._transport_command_z(entity)
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=pick_quaternion_wxyz,
        )

    def low_level_go_press_high(self, entity: Entity):
        target_pos = self._command_xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self.high_z_m
        return self._work_pose_action(target_pos)

    def low_level_go_low(self, entity: Entity, pick_quaternion_wxyz=None):
        target_pos = self._command_xyz_from_pick_entity(
            entity,
            tcp_z_offset_m=self.pick_tcp_clearance_m,
            quaternion_wxyz=pick_quaternion_wxyz,
        )
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=pick_quaternion_wxyz,
        )

    def low_level_go_mid(self, entity: Entity, pick_quaternion_wxyz=None):
        """Move halfway between the high waypoint and the depth-derived target Z."""
        target_pos = self._command_xyz_from_pick_entity(
            entity,
            quaternion_wxyz=pick_quaternion_wxyz,
        )
        target_pos[2] = (target_pos[2] + self._transport_command_z(entity)) / 2.0
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=pick_quaternion_wxyz,
        )

    def low_level_go_place_high(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
        target_quaternion_wxyz=None,
        yaw_delta_rad: float = 0.0,
    ):
        """Move a held object to a collision-safe high waypoint."""
        target_pos = self._command_xyz_from_entity(
            entity,
            quaternion_wxyz=target_quaternion_wxyz,
        )
        target_pos[2] = self._transport_command_z(held_entity)
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=target_quaternion_wxyz,
        )

    def low_level_go_place_approach(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
        target_quaternion_wxyz=None,
        yaw_delta_rad: float = 0.0,
    ):
        """Move to a safe waypoint above the place target."""
        target_pos = self._place_command_xyz(
            entity,
            held_entity=held_entity,
            target_quaternion_wxyz=target_quaternion_wxyz,
            yaw_delta_rad=yaw_delta_rad,
        )
        target_pos[2] = target_pos[2] + self.place_approach_height_m
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=target_quaternion_wxyz,
        )

    def low_level_go_place_low(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
        target_quaternion_wxyz=None,
        yaw_delta_rad: float = 0.0,
    ):
        """Move close to the place target before opening the gripper.

        Releasing at ``place_approach_height_m`` drops the object from too high
        and makes flat-pad and cube placement flaky, so the descent is a
        separate waypoint.
        """
        target_pos = self._place_command_xyz(
            entity,
            held_entity=held_entity,
            target_quaternion_wxyz=target_quaternion_wxyz,
            yaw_delta_rad=yaw_delta_rad,
        )
        return self._work_pose_action(
            target_pos,
            quaternion_wxyz=target_quaternion_wxyz,
        )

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

    def low_level_go_world_point(self, world_xyz, tcp_z_offset_m=0.0):
        """Move the TCP to an arbitrary observed world point.

        Not part of any planned sequence: the Gradio UI uses it to send the arm
        to a point the operator picked in the camera image. It goes through the
        same command-frame conversion and reachable-range clamp as every planned
        waypoint, so a manual move cannot command a pose the planner would have
        refused.
        """
        target_pos = [
            float(world_xyz[0]),
            float(world_xyz[1]),
            float(world_xyz[2]) + float(tcp_z_offset_m),
        ]
        return self._work_pose_action(self._command_xyz_for_tcp_target(target_pos))

    # ------------------------------------------------------------------
    # Low-level gripper-only actions.
    # These intentionally omit pos_end_effector, so the robot keeps its pose.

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

    # ------------------------------------------------------------------
    # High-level actions.

    @staticmethod
    def _step(function_name, params=None, entity=None, tracking=False):
        return {
            "function": function_name,
            "params": list(params or []),
            "entity": entity,
            "tracking": tracking,
        }

    def end_of_sequence_low_level_actions(self):
        """Robot-specific commands appended once after a whole LLM batch."""
        if not self.return_to_init_end_of_batch:
            return []
        return [self._step("go_init")]

    def validate_pick_and_place(self, pick_entity: Entity, place_entity: Entity):
        """Reject a placement the arm cannot reach, before any motion is built.

        Resolved reflectively from ``src/action.py`` so a rejection becomes plan
        feedback for the LLM rather than a failed action. Robots whose JSON does
        not set ``validate_place_release_z`` accept everything, exactly as they
        did before this check existed.
        """
        if not self.validate_place_release_z:
            return None

        if self._entity_height_m(pick_entity) <= 0.0:
            return f"no reliable metric height for picked object '{pick_entity.name}'"
        target_pos, _height, _enclosing, _symbolic = self._place_target_tcp_xyz(
            place_entity,
            held_entity=pick_entity,
        )
        release_z = float(self._command_xyz_for_tcp_target(target_pos)[2])
        if not np.isfinite(release_z):
            return f"invalid place release Z for '{place_entity.name}'"
        bounds = getattr(self, "command_z_bounds_m", None)
        if bounds is not None and not bounds[0] <= release_z <= bounds[1]:
            return (
                f"place release Z {release_z:.4f}m for '{place_entity.name}' "
                f"is outside {self.robot_name} range "
                f"[{bounds[0]:.4f}, {bounds[1]:.4f}]m"
            )
        return None

    def press(self, button_entity: Entity):
        """Press a button with an approach, contact, press and retract motion."""
        sequence = [
            self._step("go_press_high", [button_entity], button_entity),
            self._step("close_gripper", entity=button_entity),
            self._step("go_press_contact", [button_entity], button_entity),
        ]
        if self.press_open_gripper_at_contact:
            # Simulation presses with splayed fingers; a real hand keeps the
            # gripper closed and pushes with the fingertips.
            sequence.append(self._step("open_gripper", entity=button_entity))
        sequence += [
            self._step("go_press_down", [button_entity], button_entity),
            self._step("go_press_high", [button_entity], button_entity),
        ]
        if self.return_to_init_after_press:
            sequence.append(self._step("go_init", entity=button_entity))
        return sequence

    def _pick_segment(self, pick_entity: Entity, pick_params: list):
        """Open (optionally), descend, grasp and lift ``pick_entity``."""
        sequence = []
        if self.open_gripper_before_pick:
            sequence.append(self._step("open_gripper", entity=pick_entity))
        sequence += [
            self._step("go_high", pick_params, pick_entity),
            # self._step("go_mid", pick_params, pick_entity),
            self._step("go_low", pick_params, pick_entity),
            self._step("close_gripper", entity=pick_entity),
            # self._step("go_mid", pick_params, pick_entity),
            self._step("go_high", pick_params, pick_entity),
        ]
        return sequence

    def _place_segment(self, place_entity: Entity, place_params: list):
        """Carry the held object over ``place_entity``, release it and retreat."""
        return [
            self._step("go_place_high", place_params, place_entity),
            # self._step("go_place_approach", place_params, place_entity),
            self._step("go_place_low", place_params, place_entity),
            self._step("open_gripper", entity=place_entity),
            # self._step("go_place_approach", place_params, place_entity),
            self._step("go_place_high", place_params, place_entity),
        ]

    def _pick_params(self, pick_entity: Entity):
        """Prepare the held geometry and return the parameters of the pick steps."""
        self._prepare_transient_held_geometry(pick_entity)
        pick_quaternion, _alignment_delta_rad = self._resolve_pick_orientation(
            pick_entity
        )
        pick_params = [pick_entity]
        if pick_quaternion is not None:
            pick_params.append(pick_quaternion)
        return pick_params, pick_quaternion

    def _place_params(
        self,
        pick_entity: Entity,
        place_entity: Entity,
        pick_quaternion,
    ):
        target_quaternion, yaw_delta_rad = self._resolve_place_orientation(
            pick_entity,
            place_entity,
            pick_quaternion_wxyz=pick_quaternion,
        )
        place_params = [place_entity, pick_entity]
        if target_quaternion is not None:
            place_params.extend([target_quaternion, yaw_delta_rad])
        return place_params

    def pick_and_place(self, pick_entity: Entity, place_entity: Entity):
        validation_error = self.validate_pick_and_place(pick_entity, place_entity)
        if validation_error:
            print(f"[{self.robot_name} place rejected] {validation_error}")
            return []

        pick_params, pick_quaternion = self._pick_params(pick_entity)
        place_params = self._place_params(pick_entity, place_entity, pick_quaternion)

        sequence = self._pick_segment(pick_entity, pick_params)
        sequence += self._place_segment(place_entity, place_params)
        if self.return_to_init_after_pick_and_place:
            sequence.append(self._step("go_init", entity=place_entity))
        return sequence

    def pick(self, entity: Entity):
        self._prepare_transient_held_geometry(entity)
        return [
            self._step("go_high", [entity], entity, tracking=True),
            # self._step("go_mid", [entity], entity),
            self._step("go_low", [entity], entity),
            self._step("close_gripper", entity=entity),
            # self._step("go_mid", [entity], entity),
            self._step("go_high", [entity], entity),
        ]

    def pick_up(self, entity: Entity):
        """Grasp, lift, and keep holding an object.

        Without ``hold_after_pick_up`` this is the legacy ``pick``. With it, the
        pick follows the same preparation as ``pick_and_place`` (held geometry,
        grasp orientation, optional gripper opening) and stops after the lift.
        It never ends with ``go_init``, which would open the gripper and drop
        the object: the arm returns home through the controller, which leaves
        the gripper alone.
        """
        if not self.hold_after_pick_up:
            return self.pick(entity)

        if self.validate_place_release_z and self._entity_height_m(entity) <= 0.0:
            print(
                f"[{self.robot_name} pick_up rejected] "
                f"no reliable metric height for picked object '{entity.name}'"
            )
            return []

        pick_params, _pick_quaternion = self._pick_params(entity)
        return self._pick_segment(entity, pick_params)

    def place(self, entity: Entity, held_entity: Entity | None = None):
        """Release ``held_entity`` (grasped by an earlier ``pick_up``) on ``entity``."""
        if not self.hold_after_pick_up:
            return [
                self._step("go_high", [entity], entity, tracking=True),
                self._step("go_place_approach", [entity], entity),
                self._step("go_place_low", [entity], entity),
                self._step("open_gripper", entity=entity),
                self._step("go_place_approach", [entity], entity),
                self._step("go_high", [entity], entity),
            ]

        if held_entity is None:
            print(f"[{self.robot_name} place rejected] no object is being held")
            return []
        validation_error = self.validate_pick_and_place(held_entity, entity)
        if validation_error:
            print(f"[{self.robot_name} place rejected] {validation_error}")
            return []

        place_params = self._place_params(held_entity, entity, None)
        return self._place_segment(entity, place_params)

    def move_to(self, entity: Entity):
        return [self._step("go_high", [entity], entity, tracking=True)]

    def open_gripper(self):
        return [self._step("open_gripper")]

    def close_gripper(self):
        return [self._step("close_gripper")]
