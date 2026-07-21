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
        reference_heading = np.asarray(
            self.robot_info.get(
                "asymmetric_grasp_reference_heading_xy",
                [0.0, 1.0],
            ),
            dtype=np.float64,
        ).reshape(2)
        reference_norm = float(np.linalg.norm(reference_heading))
        self.asymmetric_grasp_reference_heading_xy = (
            reference_heading / reference_norm
            if np.isfinite(reference_heading).all() and reference_norm > 0.0
            else np.array([0.0, 1.0], dtype=np.float64)
        )
        self.oriented_grasp_min_anisotropy = float(
            self.robot_info.get("oriented_grasp_min_anisotropy", 1.15)
        )
        self.high_z_m = float(
            self.robot_info.get(
                "high_z_m",
                self.robot_info.get("z_max", self.init_pose[2]),
            )
        )
        self.place_approach_height_m = float(
            self.robot_info.get("place_approach_height_m", 0.08)
        )
        self.pick_tcp_clearance_m = float(
            self.robot_info.get("pick_tcp_clearance_m", 0.0)
        )
        self.place_tcp_clearance_m = float(
            self.robot_info.get("place_tcp_clearance_m", 0.0)
        )
        self.affordance_place_clearance_m = float(
            self.robot_info.get("affordance_place_clearance_m", 0.003)
        )
        self.affordance_transport_clearance_m = float(
            self.robot_info.get("affordance_transport_clearance_m", 0.03)
        )
        self.press_contact_offset_m = float(
            self.robot_info.get("press_contact_offset_m", 0.020)
        )
        self.press_depth_m = float(self.robot_info.get("press_depth_m", 0.035))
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

    @staticmethod
    def _reliable_grasp_affordance(entity: Entity | None):
        if entity is None:
            return None
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        affordance = stats.get("grasp_affordance") if isinstance(stats, dict) else None
        if not isinstance(affordance, dict) or not affordance.get(
            "affordance_reliable", False
        ):
            return None
        selected = affordance.get("selected")
        if not isinstance(selected, dict) or not selected.get("reliable", False):
            return None
        try:
            tcp = np.asarray(
                selected["proposed_grasp_pose"]["tcp_position_world_m"],
                dtype=np.float64,
            ).reshape(3)
            axis = np.asarray(
                selected["selected_orientation"]["closing_axis_world_xy"],
                dtype=np.float64,
            ).reshape(2)
        except (KeyError, TypeError, ValueError):
            return None
        if not np.isfinite(tcp).all() or not np.isfinite(axis).all():
            return None
        if float(np.linalg.norm(axis)) <= 0.0:
            return None
        return selected

    def _pick_tcp_xyz_from_entity(self, entity: Entity, offset=None):
        selected = self._reliable_grasp_affordance(entity)
        if selected is None:
            return self._tcp_xyz_from_entity(entity, offset=offset)
        target_pos = [
            float(value)
            for value in selected["proposed_grasp_pose"]["tcp_position_world_m"]
        ]
        if offset is not None:
            target_pos = [
                target_pos[index] + float(offset[index]) for index in range(3)
            ]
        return target_pos

    def _command_xyz_from_pick_entity(
        self,
        entity: Entity,
        *,
        tcp_z_offset_m=0.0,
        quaternion=None,
    ):
        target_pos = self._pick_tcp_xyz_from_entity(entity)
        target_pos[2] += float(tcp_z_offset_m)
        return self._command_xyz_for_tcp_target(target_pos, quaternion=quaternion)

    @staticmethod
    def _transient_held_geometry(entity: Entity | None):
        if entity is None:
            return None
        value = getattr(entity, "debug_metadata", {}).get("transient_held_geometry")
        return value if isinstance(value, dict) and value.get("reliable") else None

    def _prepare_transient_held_geometry(self, entity: Entity | None):
        selected = self._reliable_grasp_affordance(entity)
        if selected is None or entity is None:
            return None
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            return None
        try:
            grasp_tcp = np.asarray(
                selected["proposed_grasp_pose"]["tcp_position_world_m"],
                dtype=np.float64,
            ).reshape(3)
            q05 = np.asarray(stats["q05_m"], dtype=np.float64).reshape(3)
            q95 = np.asarray(stats["q95_m"], dtype=np.float64).reshape(3)
        except (KeyError, TypeError, ValueError):
            return None
        object_height = self._affordance_object_height_m(entity)
        if (
            not np.isfinite(grasp_tcp).all()
            or not np.isfinite(q05).all()
            or not np.isfinite(q95).all()
            or object_height <= 0.0
        ):
            return None
        object_center_xy = (q05[:2] + q95[:2]) * 0.5
        try:
            object_top_z = float(selected["top_surface_z_m"])
        except (KeyError, TypeError, ValueError):
            try:
                object_top_z = float(stats.get("z_visible_q99_m", q95[2]))
            except (TypeError, ValueError):
                object_top_z = float(q95[2])
        object_bottom_z = float(object_top_z - object_height)
        source_support_plane_z = None
        try:
            source_support_plane_z = float(
                stats["grasp_affordance"]["surface_model"]["observation_z_q01_m"]
            )
        except (KeyError, TypeError, ValueError):
            pass
        if source_support_plane_z is not None and not np.isfinite(
            source_support_plane_z
        ):
            source_support_plane_z = None
        pick_quaternion = self._pick_quaternion(entity)
        geometry = {
            "reliable": True,
            "grasp_tcp_world_m": grasp_tcp.astype(float).tolist(),
            "object_center_world_xy_m": object_center_xy.astype(float).tolist(),
            "object_bottom_world_z_m": object_bottom_z,
            "tcp_from_object_center_world_xy_m": (grasp_tcp[:2] - object_center_xy)
            .astype(float)
            .tolist(),
            "tcp_from_object_bottom_z_m": float(grasp_tcp[2] - object_bottom_z),
            "source_support_plane_world_z_m": source_support_plane_z,
            "pick_quaternion_wxyz": [float(value) for value in pick_quaternion],
        }
        entity.debug_metadata["transient_held_geometry"] = geometry
        print(
            "[grasp affordance] "
            f"entity={entity.name!r} pick_tcp_world={geometry['grasp_tcp_world_m']} "
            f"tcp_from_bottom_m={geometry['tcp_from_object_bottom_z_m']:.4f}"
        )
        return geometry

    @staticmethod
    def _xy_footprint_extent(entity: Entity | None):
        if entity is None:
            return None
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            return None
        try:
            q05 = np.asarray(stats["q05_m"], dtype=np.float64).reshape(3)
            q95 = np.asarray(stats["q95_m"], dtype=np.float64).reshape(3)
        except (KeyError, TypeError, ValueError):
            return None
        extent = q95[:2] - q05[:2]
        if not np.isfinite(extent).all() or np.any(extent <= 0.0):
            return None
        return extent

    @staticmethod
    def _observed_support_plane_z(entity: Entity | None):
        if entity is None:
            return None
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            return None
        try:
            value = float(
                stats["grasp_affordance"]["surface_model"]["observation_z_q01_m"]
            )
        except (KeyError, TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def _support_plane_consensus(self):
        """Return a robust scene consensus and a data-derived inlier radius.

        A lower depth quantile is not necessarily a support plane: an occluding
        body can fill the entire mask, in which case the quantile belongs to the
        object itself.  Use the agreement between independently segmented scene
        entities to identify that failure without assuming an absolute table Z.
        """
        perception = getattr(self, "perception", None)
        entities = getattr(perception, "environment_description_list", []) or []
        values = []
        for entity in entities:
            value = self._observed_support_plane_z(entity)
            if value is not None:
                values.append(float(value))
        if len(values) < 3:
            return None

        samples = np.asarray(values, dtype=np.float64)
        center = float(np.median(samples))
        deviations = np.abs(samples - center)
        mad = float(np.median(deviations))
        if not np.isfinite(center) or not np.isfinite(mad):
            return None

        # Convert MAD to a robust standard-deviation estimate.  The radius is
        # learned from this observation, not from an RMBench/table coordinate.
        robust_sigma = 1.4826 * mad
        if robust_sigma > np.finfo(np.float64).eps:
            radius = 3.0 * robust_sigma
        else:
            nonzero = deviations[deviations > np.finfo(np.float64).eps]
            if nonzero.size == 0:
                radius = np.finfo(np.float64).eps
            else:
                radius = float(np.min(nonzero)) * 0.5

        inliers = samples[deviations <= radius]
        if inliers.size < 2:
            return None
        refined_center = float(np.median(inliers))
        refined_deviations = np.abs(inliers - refined_center)
        refined_radius = max(
            radius,
            float(np.max(refined_deviations, initial=0.0)),
        )
        return {
            "center_world_z_m": refined_center,
            "inlier_radius_m": refined_radius,
            "sample_count": int(samples.size),
            "inlier_count": int(inliers.size),
        }

    @staticmethod
    def _support_plane_is_consistent(value, consensus):
        if consensus is None:
            return True
        try:
            value = float(value)
            center = float(consensus["center_world_z_m"])
            radius = float(consensus["inlier_radius_m"])
        except (KeyError, TypeError, ValueError):
            return False
        return bool(
            np.isfinite(value)
            and np.isfinite(center)
            and np.isfinite(radius)
            and abs(value - center) <= radius
        )

    def _enclosing_support_plane_z(
        self,
        destination: Entity | None,
        held_entity: Entity | None,
    ):
        """Infer a support-relative placement for a larger hollow/handled body.

        This is deliberately category-agnostic. A placement is considered
        enclosing only when a reliably graspable body's observed footprint is
        larger than the destination in both horizontal dimensions and both
        observations expose a finite lower support plane.
        """
        transient = self._transient_held_geometry(held_entity)
        if transient is None:
            return None
        held_extent = self._xy_footprint_extent(held_entity)
        destination_extent = self._xy_footprint_extent(destination)
        if held_extent is None or destination_extent is None:
            return None
        scale = held_extent / destination_extent
        if np.any(scale <= 1.25):
            return None
        source_plane = transient.get("source_support_plane_world_z_m")
        target_plane = self._observed_support_plane_z(destination)
        try:
            source_plane = float(source_plane)
            target_plane = float(target_plane)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(source_plane) or not np.isfinite(target_plane):
            return None
        consensus = self._support_plane_consensus()
        source_consistent = self._support_plane_is_consistent(
            source_plane,
            consensus,
        )
        target_consistent = self._support_plane_is_consistent(
            target_plane,
            consensus,
        )
        if not source_consistent or not target_consistent:
            print(
                "[RMBENCH support plane] rejecting inconsistent observation; "
                f"source={source_plane:.6f} target={target_plane:.6f} "
                f"consensus={consensus}; preserving observed grasp TCP Z"
            )
            return source_plane, source_plane
        return source_plane, target_plane

    def _affordance_object_height_m(self, entity: Entity | None):
        """Estimate full held height from equivalent visible instances.

        A top-down mask may expose only the top of one instance while a sibling
        reveals its side wall.  The median visible 1--99 % extent recovers that
        shared physical dimension without changing generic placement geometry
        for entities that have no reliable grasp affordance.
        """
        if entity is None:
            return 0.0
        base_name = str(getattr(entity, "base_name", None) or entity.name)
        candidates = []
        seen_names = set()
        perception = getattr(self, "perception", None)
        visible_entities = getattr(perception, "environment_description_list", []) or []
        for sibling in [entity, *visible_entities]:
            sibling_name = str(getattr(sibling, "name", ""))
            if sibling_name in seen_names:
                continue
            seen_names.add(sibling_name)
            sibling_base = str(getattr(sibling, "base_name", None) or sibling_name)
            if sibling_base != base_name:
                continue
            stats = getattr(sibling, "world_xyz_stats", None)
            try:
                affordance = stats.get("grasp_affordance", {})
                surface_model = affordance.get("surface_model", {})
                height = float(
                    surface_model.get(
                        "observation_z_extent_m",
                        stats.get("z_visible_extent_m", 0.0),
                    )
                )
            except (AttributeError, TypeError, ValueError):
                continue
            if np.isfinite(height) and 0.002 < height < 0.5:
                candidates.append(height)
        if candidates:
            return float(np.median(candidates))
        return self._entity_height_m(entity)

    def _maximum_observed_obstacle_top_z(self, held_entity: Entity | None):
        perception = getattr(self, "perception", None)
        entities = getattr(perception, "environment_description_list", []) or []
        held_name = getattr(held_entity, "name", None)
        heights = []
        for entity in entities:
            if getattr(entity, "name", None) == held_name:
                continue
            stats = getattr(entity, "world_xyz_stats", None)
            try:
                value = float(stats.get("z_visible_q99_m", stats["q95_m"][2]))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if np.isfinite(value):
                heights.append(value)
        return max(heights) if heights else None

    def _transport_command_z(self, entity: Entity, quaternion=None):
        geometry = self._transient_held_geometry(entity)
        obstacle_top_z = self._maximum_observed_obstacle_top_z(entity)
        if geometry is None or obstacle_top_z is None:
            return self.high_z_m
        desired_tcp_z = (
            float(obstacle_top_z)
            + float(geometry["tcp_from_object_bottom_z_m"])
            + self.affordance_transport_clearance_m
        )
        command = self._command_xyz_for_tcp_target(
            [0.0, 0.0, desired_tcp_z], quaternion=quaternion
        )
        return max(self.high_z_m, float(command[2]))

    def _command_xyz_from_entity(
        self,
        entity: Entity,
        offset=None,
        tcp_z_offset_m=0.0,
        quaternion=None,
    ):
        target_pos = self._tcp_xyz_from_entity(entity, offset=offset)
        target_pos[2] += float(tcp_z_offset_m)
        return self._command_xyz_for_tcp_target(target_pos, quaternion=quaternion)

    @staticmethod
    def _is_symbolic_object_pose(entity: Entity | None):
        if entity is None:
            return False
        symbolic = getattr(entity, "debug_metadata", {}).get("symbolic_position", {})
        return isinstance(symbolic, dict) and symbolic.get("symbol") in {
            "initial",
            "previous",
            "current",
            "final",
        }

    def _pick_quaternion(self, entity: Entity | None):
        stored = getattr(entity, "debug_metadata", {}).get("work_quaternion")
        try:
            stored = [float(value) for value in stored]
            if len(stored) == 4 and np.isfinite(stored).all():
                return stored
        except (TypeError, ValueError):
            pass
        selected = self._reliable_grasp_affordance(entity)
        if selected is not None:
            # The raised region determines the grasp point, not a required wrist
            # rotation.  Keep the stable RMBench work orientation; the observed
            # axis remains available in diagnostics but is not imposed on motion.
            return self.work_quaternion
        stats = getattr(entity, "world_xyz_stats", None)
        if (
            isinstance(stats, dict)
            and stats.get("asymmetric_grasp_point_m") is not None
        ):
            heading = self._entity_heading_xy(entity)
            if heading is not None:
                reference = self.asymmetric_grasp_reference_heading_xy
                cross = float(reference[0] * heading[1] - reference[1] * heading[0])
                dot = float(np.clip(reference @ heading, -1.0, 1.0))
                delta = float(np.arctan2(cross, dot))
                yaw = [
                    float(np.cos(delta / 2.0)),
                    0.0,
                    0.0,
                    float(np.sin(delta / 2.0)),
                ]
                return self._quat_multiply(yaw, self.work_quaternion)
        if isinstance(stats, dict):
            try:
                anisotropy = float(stats.get("principal_axis_anisotropy", 0.0))
            except (TypeError, ValueError):
                anisotropy = 0.0
            axis = self._entity_principal_axis_xy(entity)
            if axis is not None and anisotropy >= self.oriented_grasp_min_anisotropy:
                reference = self.asymmetric_grasp_reference_heading_xy
                cross = float(reference[0] * axis[1] - reference[1] * axis[0])
                dot = float(np.clip(reference @ axis, -1.0, 1.0))
                delta = float(np.arctan2(cross, dot))
                # PCA axes are unsigned, so select the nearest equivalent jaw
                # alignment instead of rotating an unnecessary half turn.
                if delta > np.pi / 2.0:
                    delta -= np.pi
                elif delta <= -np.pi / 2.0:
                    delta += np.pi
                yaw = [
                    float(np.cos(delta / 2.0)),
                    0.0,
                    0.0,
                    float(np.sin(delta / 2.0)),
                ]
                return self._quat_multiply(yaw, self.work_quaternion)
        return self.work_quaternion

    @staticmethod
    def _quat_multiply(left, right):
        lw, lx, ly, lz = [float(value) for value in left]
        rw, rx, ry, rz = [float(value) for value in right]
        result = np.array(
            [
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(result))
        return (result / norm).astype(float).tolist() if norm > 0.0 else list(right)

    @staticmethod
    def _entity_heading_xy(entity: Entity | None):
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        try:
            heading = np.asarray(
                stats.get("oriented_heading_xy"),
                dtype=np.float64,
            ).reshape(2)
        except (TypeError, ValueError, AttributeError):
            return None
        norm = float(np.linalg.norm(heading))
        return heading / norm if np.isfinite(heading).all() and norm > 0.0 else None

    @staticmethod
    def _entity_principal_axis_xy(entity: Entity | None):
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        for key in ("principal_axis_xy", "oriented_heading_xy"):
            try:
                axis = np.asarray(stats.get(key), dtype=np.float64).reshape(2)
            except (TypeError, ValueError, AttributeError):
                continue
            norm = float(np.linalg.norm(axis))
            if np.isfinite(axis).all() and norm > 0.0:
                return axis / norm
        return None

    @staticmethod
    def _destination_subregion_metadata(entity: Entity | None):
        if entity is None:
            return None
        metadata = getattr(entity, "debug_metadata", {}).get("destination_subregion")
        return metadata if isinstance(metadata, dict) else None

    def _place_quaternion(
        self,
        place_entity: Entity | None,
        held_entity: Entity | None,
    ):
        subregion = self._destination_subregion_metadata(place_entity)
        if subregion is not None:
            source_axis = self._entity_principal_axis_xy(held_entity)
            target_axis = self._entity_principal_axis_xy(place_entity)
            delta = 0.0
            if source_axis is not None and target_axis is not None:
                cross = float(
                    source_axis[0] * target_axis[1] - source_axis[1] * target_axis[0]
                )
                dot = float(np.clip(source_axis @ target_axis, -1.0, 1.0))
                delta = float(np.arctan2(cross, dot))
                # Principal axes are unsigned: select the nearest equivalent
                # alignment before applying an explicit polarity reversal.
                if delta > np.pi / 2.0:
                    delta -= np.pi
                elif delta <= -np.pi / 2.0:
                    delta += np.pi
            try:
                delta += np.deg2rad(
                    float(subregion.get("orientation_delta_degrees", 0.0))
                )
            except (TypeError, ValueError):
                pass
            yaw = [
                float(np.cos(delta / 2.0)),
                0.0,
                0.0,
                float(np.sin(delta / 2.0)),
            ]
            return self._quat_multiply(yaw, self._pick_quaternion(held_entity))
        if self._is_symbolic_object_pose(place_entity):
            source_heading = self._entity_heading_xy(held_entity)
            target_heading = self._entity_heading_xy(place_entity)
            if source_heading is not None and target_heading is not None:
                cross = float(
                    source_heading[0] * target_heading[1]
                    - source_heading[1] * target_heading[0]
                )
                dot = float(np.clip(source_heading @ target_heading, -1.0, 1.0))
                delta = float(np.arctan2(cross, dot))
                yaw = [
                    float(np.cos(delta / 2.0)),
                    0.0,
                    0.0,
                    float(np.sin(delta / 2.0)),
                ]
                return self._quat_multiply(yaw, self._pick_quaternion(held_entity))
            return self.work_quaternion
        return self._pick_quaternion(held_entity)

    @staticmethod
    def _entity_height_m(entity: Entity | None):
        if entity is None:
            return 0.0
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        try:
            height = float(
                stats.get("robust_instance_z_extent_m", stats.get("z_extent_m", 0.0))
            )
        except (TypeError, ValueError, AttributeError):
            height = 0.0
        if np.isfinite(height) and height > 0.002:
            return height
        return 0.0

    @staticmethod
    def _entity_footprint_center_xy(entity: Entity | None):
        if entity is None:
            return None
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        try:
            q05 = np.asarray(stats.get("q05_m"), dtype=np.float64).reshape(3)
            q95 = np.asarray(stats.get("q95_m"), dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return None
        extent = q95[:2] - q05[:2]
        if (
            not np.isfinite(q05).all()
            or not np.isfinite(q95).all()
            or np.any(extent <= 0.001)
            or np.any(extent >= 1.0)
        ):
            return None
        center = (q05[:2] + q95[:2]) / 2.0
        return center.astype(float).tolist()

    def _planned_object_center_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
    ):
        """Return the planned rigid-body center for a generic placement."""
        target_tcp, _height, _enclosing, _symbolic = self._place_target_tcp_xyz(
            place_entity,
            held_entity=held_entity,
        )
        transient = self._transient_held_geometry(held_entity)
        if transient is not None and held_entity is not None:
            try:
                current_reference = np.asarray(
                    held_entity.robot_frame_pos[:3], dtype=np.float64
                )
                current_tcp = np.asarray(
                    transient["grasp_tcp_world_m"], dtype=np.float64
                )
                target_tcp_array = np.asarray(target_tcp[:3], dtype=np.float64)
            except (KeyError, TypeError, ValueError, IndexError):
                pass
            else:
                if (
                    np.isfinite(current_reference).all()
                    and np.isfinite(current_tcp).all()
                    and np.isfinite(target_tcp_array).all()
                ):
                    return (
                        current_reference + target_tcp_array - current_tcp
                    ).astype(float).tolist()
        return [float(value) for value in target_tcp[:3]]

    def _place_target_tcp_xyz(
        self,
        place_entity: Entity,
        held_entity: Entity | None = None,
    ):
        target_pos = self._tcp_xyz_from_entity(place_entity)
        symbolic_object_pose = self._is_symbolic_object_pose(place_entity)
        held_height = 0.0

        transient = self._transient_held_geometry(held_entity)
        if symbolic_object_pose and transient is not None:
            symbolic_affordance = self._reliable_grasp_affordance(place_entity)
            if symbolic_affordance is not None:
                target_pos = [
                    float(value)
                    for value in symbolic_affordance["proposed_grasp_pose"][
                        "tcp_position_world_m"
                    ]
                ]
                held_height = self._entity_height_m(held_entity)
                return target_pos, held_height, False, symbolic_object_pose

        destination_subregion = self._destination_subregion_metadata(place_entity)
        if not symbolic_object_pose and destination_subregion is None:
            footprint_center = self._entity_footprint_center_xy(place_entity)
            if footprint_center is not None:
                target_pos[0], target_pos[1] = footprint_center

        if not symbolic_object_pose:
            if transient is not None:
                place_quaternion = self._place_quaternion(place_entity, held_entity)
                pick_rotation = self._quat_wxyz_to_matrix(
                    transient["pick_quaternion_wxyz"]
                )
                place_rotation = self._quat_wxyz_to_matrix(place_quaternion)
                pick_offset_world = np.array(
                    [*transient["tcp_from_object_center_world_xy_m"], 0.0],
                    dtype=np.float64,
                )
                local_offset = pick_rotation.T @ pick_offset_world
                place_offset = place_rotation @ local_offset
                target_pos[0] += float(place_offset[0])
                target_pos[1] += float(place_offset[1])
                enclosing_planes = self._enclosing_support_plane_z(
                    place_entity,
                    held_entity,
                )
                if enclosing_planes is not None:
                    source_plane, target_plane = enclosing_planes
                    target_pos[2] = float(transient["grasp_tcp_world_m"][2]) + (
                        target_plane - source_plane
                    )
                else:
                    target_pos[2] += (
                        float(transient["tcp_from_object_bottom_z_m"])
                        + self.affordance_place_clearance_m
                    )
                held_height = self._entity_height_m(held_entity)
                return (
                    target_pos,
                    held_height,
                    enclosing_planes is not None,
                    symbolic_object_pose,
                )
            held_height = self._entity_height_m(held_entity)
            if held_height <= 0.0 and held_entity is not None:
                try:
                    held_height = max(
                        0.0,
                        float(held_entity.robot_frame_pos[2])
                        - float(place_entity.robot_frame_pos[2]),
                    )
                except (TypeError, ValueError, IndexError):
                    held_height = 0.0
            target_pos[2] += held_height + self.place_tcp_clearance_m
        return target_pos, held_height, False, symbolic_object_pose

    def _place_command_xyz(
        self, place_entity: Entity, held_entity: Entity | None = None
    ):
        target_pos, held_height, enclosing, symbolic_object_pose = (
            self._place_target_tcp_xyz(place_entity, held_entity=held_entity)
        )
        quaternion = self._place_quaternion(place_entity, held_entity)
        held_name = getattr(held_entity, "name", None)
        held_stats = getattr(held_entity, "world_xyz_stats", None)
        destination_stats = getattr(place_entity, "world_xyz_stats", None)
        print(
            "[RMBENCH place geometry] "
            f"held={held_name!r} destination={getattr(place_entity, 'name', None)!r} "
            f"symbolic={symbolic_object_pose} enclosing={enclosing} "
            f"held_height_m={held_height:.4f} quaternion={quaternion} "
            f"tcp_target_world={target_pos[:3]} held_stats={held_stats} "
            f"destination_stats={destination_stats}"
        )
        return self._command_xyz_for_tcp_target(target_pos, quaternion=quaternion)

    def _work_pose_action(self, target_pos, quaternion=None):
        # Work waypoints use the RMBench/SAPIEN quaternion order expected by the
        # bridge. Keep this convention in RMBENCH_action.json, not in PANDA config.
        return [
            {
                "pos_end_effector": [
                    float(target_pos[0]),
                    float(target_pos[1]),
                    float(target_pos[2]),
                    *(self.work_quaternion if quaternion is None else quaternion),
                ],
            }
        ]

    # ----------------------------------------------------------------------------------------
    # Low-level motion actions.
    # Motion actions do not send gripper commands. This avoids re-sending a grasp
    # command while the object is already held.

    def low_level_go_high(self, entity: Entity):
        quaternion = self._pick_quaternion(entity)
        target_pos = self._command_xyz_from_pick_entity(entity, quaternion=quaternion)
        target_pos[2] = self._transport_command_z(entity, quaternion=quaternion)
        return self._work_pose_action(target_pos, quaternion=quaternion)

    def low_level_go_press_high(self, entity: Entity):
        target_pos = self._command_xyz_from_entity(entity, self.press_position_offset_m)
        target_pos[2] = self.high_z_m
        return self._work_pose_action(target_pos)

    def low_level_go_low(self, entity: Entity):
        quaternion = self._pick_quaternion(entity)
        target_pos = self._command_xyz_from_pick_entity(
            entity,
            tcp_z_offset_m=self.pick_tcp_clearance_m,
            quaternion=quaternion,
        )
        return self._work_pose_action(target_pos, quaternion=quaternion)

    def low_level_go_mid(self, entity: Entity):
        """Move halfway between the high waypoint and the depth-derived target Z."""
        quaternion = self._pick_quaternion(entity)
        target_pos = self._command_xyz_from_pick_entity(entity, quaternion=quaternion)
        target_pos[2] = (
            target_pos[2] + self._transport_command_z(entity, quaternion=quaternion)
        ) / 2.0
        return self._work_pose_action(target_pos, quaternion=quaternion)

    def low_level_go_place_high(
        self,
        entity: Entity,
        held_entity: Entity | None = None,
    ):
        """Rotate a held functional object only at the collision-safe high waypoint."""
        quaternion = self._place_quaternion(entity, held_entity)
        target_pos = self._command_xyz_from_entity(entity, quaternion=quaternion)
        target_pos[2] = self._transport_command_z(held_entity, quaternion=quaternion)
        return self._work_pose_action(target_pos, quaternion=quaternion)

    def low_level_go_place_approach(
        self, entity: Entity, held_entity: Entity | None = None
    ):
        """Move to a safe waypoint above the place target."""
        target_pos = self._place_command_xyz(entity, held_entity=held_entity)
        target_pos[2] = target_pos[2] + self.place_approach_height_m
        return self._work_pose_action(
            target_pos,
            quaternion=self._place_quaternion(entity, held_entity),
        )

    def low_level_go_place_low(self, entity: Entity, held_entity: Entity | None = None):
        """Move close to the place target before opening the gripper.

        The previous RMBench profile opened the gripper at place_approach_height_m,
        which drops the object from too high and makes pad/cube placement flaky.
        This release waypoint is intentionally RMBench-only.
        """
        target_pos = self._place_command_xyz(entity, held_entity=held_entity)
        return self._work_pose_action(
            target_pos,
            quaternion=self._place_quaternion(entity, held_entity),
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
                "function": "open_gripper",
                "params": [],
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
                "function": "go_press_high",
                "params": [button_entity],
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
        self._prepare_transient_held_geometry(pick_entity)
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
                "function": "go_place_high",
                "params": [place_entity, pick_entity],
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
                "function": "go_place_high",
                "params": [place_entity, pick_entity],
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
        self._prepare_transient_held_geometry(entity)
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

    def pick_up(self, entity: Entity):
        """Grasp, lift, and keep holding an object.

        ``pick`` already implements this generic low-level primitive.  Exposing
        it under the explicit public action name avoids misusing
        ``pick_and_place`` for commands that require no release destination.
        """
        return self.pick(entity)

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
