import math
import re

from tools.robot_tool import RobotCamera


ObservedAttributeValue = int | float | str | bool


class Entity:
    def __init__(
        self,
        name: str,
        robot_camera: RobotCamera = None,
        base_name: str | None = None,
        source_name: str | None = None,
        segmentation_prompt: str | None = None,
        instance_index: int | None = None,
        instance_count: int | None = None,
        image_position_hint: str | None = None,
        observed_attributes: dict[str, ObservedAttributeValue] | None = None,
    ):
        # ``name`` is the executable object identifier used by the LLM/action layer.
        # It must be unique when several identical instances are visible, e.g. cube_1.
        self.name = str(name).strip()
        # ``base_name`` is the visual/object class used for grouping duplicate instances.
        self.base_name = str(base_name or name).strip()
        # ``source_name`` is the original VLM text before deterministic instance naming.
        self.source_name = str(source_name or name).strip()
        # Prompt used for segmentation/tracking models. Usually the class/base name.
        self.segmentation_prompt = str(segmentation_prompt or self.base_name).strip()
        self.instance_index = instance_index
        self.instance_count = instance_count
        self.image_position_hint = image_position_hint
        self._observed_attributes = dict(observed_attributes or {})

        self.pixel_pos = None  # (x, y) in image coordinates
        self.action_pixel_pos = None  # final robot/world XYZ projected into the image
        self.pick_robot_frame_pos = None  # final XYZ consumed by the pick primitive
        self.camera_frame_pos = None  # (x, y, z) in camera coordinates
        self.robot_frame_pos = None  # (x, y, z) in robot coordinates
        self.found = (
            False  # Whether the entity has been detected by the VLM/segmentation
        )
        self.tracked = False  # Whether the entity is currently being tracked
        self.need_to_be_tracked = False  # Whether the entity needs to be tracked, working only if the entity has been found at least once
        self.robot_camera = robot_camera
        self.bbox = None  # (x_min, y_min, x_max, y_max)
        self.tracker = None
        # ``mask`` is the depth-cleaned mask used for production depth and
        # rejection. ``geometry_mask`` preserves the complete segmentation for
        # silhouette geometry such as perspective XY correction.
        self.mask = None
        self.geometry_mask = None
        self.geometry_mask_source = None
        self.distance_m = None  # robust object distance from camera in meters
        self.distance_valid = False
        self.distance_sample_count = 0
        self.distance_valid_ratio = 0.0
        self.distance_source = "invalid"
        self.distance_candidate_count = 0
        self.distance_raw_valid_count = 0
        self.distance_raw_median_m = None
        self.distance_mask_pixel_count = 0
        self.detection_score = None
        self.detection_label = None
        self.perception_backend = None
        self.debug_metadata = {}
        self.world_xyz_stats = None
        self.scene_relations = []
        # Private planar-pose metadata. It is populated only when mask/3D
        # geometry produced a reliable estimate and is never exposed to the LLM.
        self.orientation_yaw_rad = None
        self.orientation_period_rad = None
        self.orientation_confidence = None
        self.orientation_source = None
        self.target_orientation_yaw_rad = None
        self.orientation_manipulation_relevant = False

    @property
    def observed_attributes(self) -> dict[str, ObservedAttributeValue]:
        """Return structured attributes derived from the final observed identity.

        Perception may refine ``base_name`` and ``source_name`` after constructing
        an Entity. Deriving lazily keeps that existing flow unchanged while
        ensuring instance suffixes such as ``numbercard_5_2`` are never mistaken
        for the card's printed value.
        """
        if "numeric_value" not in self._observed_attributes:
            numeric_value = self._numbercard_numeric_value()
            if numeric_value is not None:
                self._observed_attributes["numeric_value"] = numeric_value
        return self._observed_attributes

    @observed_attributes.setter
    def observed_attributes(
        self,
        value: dict[str, ObservedAttributeValue] | None,
    ):
        self._observed_attributes = dict(value or {})

    def _numbercard_numeric_value(self) -> int | None:
        normalized_base_name = re.sub(
            r"[_-]+", " ", str(self.base_name or "").strip().lower()
        )
        normalized_base_name = " ".join(normalized_base_name.split())
        if normalized_base_name != "numbercard":
            return None

        normalized_source_name = re.sub(
            r"[_-]+", " ", str(self.source_name or "").strip().lower()
        )
        match = re.search(r"\bnumbercard\s+(\d+)\b", normalized_source_name)
        if match is not None:
            return int(match.group(1))
        return None

    @property
    def identity_key(self) -> str:
        """Stable unique key for trackers/memory/action matching."""
        return self.name

    @property
    def prompt_description(self) -> str:
        details = []
        if self.base_name and self.base_name != self.name:
            details.append(f"type: {self.base_name}")
        if self.image_position_hint:
            details.append(f"image_position: {self.image_position_hint}")
        if self.source_name and self.source_name not in {self.name, self.base_name}:
            details.append(f"vlm: {self.source_name}")
        if not details:
            return self.name
        return f"{self.name} ({'; '.join(details)})"

    def __str__(self):
        details = []
        if self.base_name and self.base_name != self.name:
            details.append(f"base={self.base_name}")
        if self.image_position_hint:
            details.append(f"pos={self.image_position_hint}")
        details_text = ", " + ", ".join(details) if details else ""
        if self.distance_valid and self.distance_m is not None:
            return (
                f"Entity(name={self.name}{details_text}, found={self.found}, "
                f"distance_m={self.distance_m:.3f})"
            )
        return f"Entity(name={self.name}{details_text}, found={self.found})"

    def __repr__(self):
        return self.__str__()

    @property
    def objects_str(self):
        return ", ".join(str(e) for e in self)

    def update_distance_estimate(self, estimate):
        self.distance_m = estimate.distance_m
        self.distance_valid = bool(estimate.distance_valid)
        self.distance_sample_count = int(estimate.distance_sample_count)
        self.distance_valid_ratio = float(estimate.distance_valid_ratio)
        self.distance_source = getattr(estimate, "distance_source", "invalid")
        self.distance_candidate_count = int(
            getattr(estimate, "candidate_sample_count", 0)
        )
        self.distance_raw_valid_count = int(
            getattr(estimate, "raw_valid_sample_count", 0)
        )
        self.distance_raw_median_m = getattr(estimate, "raw_median_m", None)
        self.distance_mask_pixel_count = int(getattr(estimate, "mask_pixel_count", 0))

    def reset_distance_estimate(self):
        self.distance_m = None
        self.distance_valid = False
        self.distance_sample_count = 0
        self.distance_valid_ratio = 0.0
        self.distance_source = "invalid"
        self.distance_candidate_count = 0
        self.distance_raw_valid_count = 0
        self.distance_raw_median_m = None
        self.distance_mask_pixel_count = 0

    def _clear_planar_orientation(self):
        self.orientation_yaw_rad = None
        self.orientation_period_rad = None
        self.orientation_confidence = None
        self.orientation_source = None
        self.target_orientation_yaw_rad = None
        self.orientation_manipulation_relevant = False

    def update_position(
        self,
        pixel_pos: tuple,
        bbox=None,
        mask=None,
        distance_estimate=None,
        affordance_mask=None,
    ):
        # Orientation is observation-local. A missing or rejected fresh estimate
        # must never leave a previously valid yaw active.
        self._clear_planar_orientation()
        self.pixel_pos = pixel_pos
        if bbox is not None:
            self.bbox = bbox
        if mask is not None:
            self.mask = mask
            if affordance_mask is None:
                self.geometry_mask = mask
                self.geometry_mask_source = "entity_mask"
        if affordance_mask is not None:
            self.geometry_mask = affordance_mask
            self.geometry_mask_source = "pre_depth_cleaning"
        if distance_estimate is not None:
            self.update_distance_estimate(distance_estimate)

        if pixel_pos is not None:
            self.found = True
            if self.robot_camera is not None:
                # RMBench/SAPIEN simulation can provide a dense per-pixel world XYZ
                # image. When present, use it directly as the robot-frame target;
                # this keeps real-robot calibration untouched while making wrist
                # cameras in simulation robust.
                sim_pose = None
                if hasattr(self.robot_camera, "pixel_to_sim_world_robot_pose"):
                    sim_pose = self.robot_camera.pixel_to_sim_world_robot_pose(
                        list(pixel_pos), mask=mask, bbox=bbox
                    )

                if sim_pose is not None:
                    self.camera_frame_pos = sim_pose[:3]
                    self.robot_frame_pos = sim_pose
                    if hasattr(self.robot_camera, "sim_world_robot_stats"):
                        stats = self.robot_camera.sim_world_robot_stats(
                            list(pixel_pos),
                            mask=mask,
                            bbox=bbox,
                            affordance_mask=affordance_mask,
                        )
                        if stats is not None:
                            self.world_xyz_stats = stats
                            self.debug_metadata["world_xyz_stats"] = stats
                            orientation = stats.get("planar_orientation", {})
                            try:
                                yaw_rad = float(orientation["yaw_world_rad"])
                                period_rad = float(orientation["period_rad"])
                                confidence = float(orientation["confidence"])
                            except (KeyError, TypeError, ValueError):
                                pass
                            else:
                                if (
                                    math.isfinite(yaw_rad)
                                    and math.isfinite(period_rad)
                                    and period_rad > 0.0
                                    and math.isfinite(confidence)
                                    and confidence >= 0.20
                                ):
                                    self.orientation_yaw_rad = yaw_rad
                                    self.orientation_period_rad = period_rad
                                    self.orientation_confidence = confidence
                                    self.orientation_source = str(
                                        orientation.get(
                                            "source", "aligned_mask_world_xyz"
                                        )
                                    )
                            grasp_point = stats.get("asymmetric_grasp_point_m")
                            try:
                                grasp_point = [
                                    float(value) for value in grasp_point[:3]
                                ]
                            except (TypeError, ValueError):
                                grasp_point = None
                            if grasp_point is not None and len(grasp_point) == 3:
                                self.camera_frame_pos = list(grasp_point)
                                self.robot_frame_pos[:3] = grasp_point
                                self.debug_metadata["action_point_source"] = (
                                    "asymmetric_narrow_section"
                                )
                else:
                    projection_depth_m = (
                        self.distance_m if self.distance_valid else None
                    )
                    self.camera_frame_pos = (
                        self.robot_camera.pixel_to_camera_coordinates(
                            list(pixel_pos),
                            projection_depth_m=projection_depth_m,
                        )
                    )
                    self.robot_frame_pos = self.robot_camera.camera_to_robot(
                        list(self.camera_frame_pos)
                    )
            else:
                print(
                    f"No camera initialized for entity {self.name}, only pixel position updated."
                )
        else:
            print(
                f"Pixel position for entity {self.name} is None, cannot update positions."
            )
            self.found = False
            self.reset_tracking()

    def reset_tracking(self):
        self.need_to_be_tracked = False
        self.tracked = False
        self.tracker = None
        self.mask = None
        self.geometry_mask = None
        self.geometry_mask_source = None
        self.action_pixel_pos = None
        self.pick_robot_frame_pos = None
        self.world_xyz_stats = None
        self._clear_planar_orientation()
        self.reset_distance_estimate()
