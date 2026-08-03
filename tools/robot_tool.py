import argparse
from tools.read_json import read_robot_json

import yaml
import numpy as np
import os

from src.grasp_affordance import (
    GripperGeometry,
    analyze_grasp_affordance_mask,
    horizontal_surface_mask,
)

import numpy as np
from scipy.spatial.transform import Rotation


def _pose_to_matrix(pose: list) -> np.ndarray:
    """
    Convertit une pose [x, y, z, qx, qy, qz, qw]
    en matrice homogène 4x4.

    La pose doit représenter :
        frame_parent -> frame_enfant

    Par exemple :
        panda_link0 -> panda_hand_tcp
    """
    if len(pose) < 7:
        raise ValueError(
            f"Une pose de 7 valeurs est attendue, reçu : {pose}"
        )

    translation = np.asarray(pose[:3], dtype=float)
    quaternion = np.asarray(pose[3:7], dtype=float)

    quaternion_norm = np.linalg.norm(quaternion)

    if quaternion_norm < 1e-8:
        raise ValueError("Quaternion nul ou invalide")

    quaternion = quaternion / quaternion_norm

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    transform[:3, 3] = translation

    return transform


class RobotCamera:
    def __init__(self, args: argparse.Namespace, node=None):
        self.args = args
        self.robot_name = args.robot_name
        self.use_camera_without_ros = args.use_camera_without_ros
        self.depth_camera_flag = args.use_depth_camera
        self.ros_depth = 0.0
        self.robot_info = read_robot_json(self.robot_name)
        self.robot_last_pose = self.robot_info["init_pose"]["pos_end_effector"]
        if not self.use_camera_without_ros:
            self.node = node  # ROS node will be set in main.py if using ROS
        else:
            self.node = None

        self.camera_matrix = None
        self.dist_coeffs = None
        self._load_optional_legacy_calibration()

    def _load_optional_legacy_calibration(self) -> None:
        """Load calibration.yaml when present, but do not require it.

        RGB-D setups can provide runtime intrinsics through args.camera_intrinsics.
        calibration.yaml is kept as a legacy fallback for existing workflows.
        """
        yaml_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "calibration.yaml",
        )
        if not os.path.exists(yaml_path):
            print(
                f"File {yaml_path} not found; using runtime camera intrinsics "
                "when available."
            )
            return

        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f) or {}

        try:
            self.camera_matrix = np.array(
                data["camera_matrix"]["data"], dtype=float
            ).reshape(3, 3)
            self.dist_coeffs = np.array(
                data["distortion_coefficients"]["data"], dtype=float
            ).reshape(5)
        except Exception as exc:
            print(f"Ignoring invalid calibration.yaml ({type(exc).__name__}: {exc})")
            self.camera_matrix = None
            self.dist_coeffs = None

    def _configured_depth(self) -> float:
        if self.depth_camera_flag and self.ros_depth > 0.0:
            return float(self.ros_depth)
        return float(self.robot_info["eye_to_hand"]["depth"])

    @staticmethod
    def _valid_depth(value) -> bool:
        try:
            depth = float(value)
        except (TypeError, ValueError):
            return False
        return bool(np.isfinite(depth) and depth > 0.0)

    def _projection_depth(self, projection_depth_m=None) -> float:
        if self._valid_depth(projection_depth_m):
            return float(projection_depth_m)
        return self._configured_depth()

    @staticmethod
    def _intrinsics_value(intrinsics, name):
        if intrinsics is None:
            return None
        if isinstance(intrinsics, dict):
            return intrinsics.get(name)
        return getattr(intrinsics, name, None)

    def _current_intrinsics(self):
        return getattr(self.args, "camera_intrinsics", None)

    def _current_world_xyz_image(self):
        return getattr(self.args, "camera_world_xyz_image_m", None)

    @staticmethod
    def _mask_to_bool(mask, shape):
        if mask is None:
            return None
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
        if arr.shape != shape:
            return None
        return arr > 0

    @staticmethod
    def _valid_world_points(points):
        if points is None or points.size == 0:
            return None
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        valid = np.isfinite(pts).all(axis=1)
        pts = pts[valid]
        if pts.size == 0:
            return None
        return pts

    def _world_xyz_candidates(self, world, pixel_pose, mask=None, bbox=None):
        h, w = world.shape[:2]
        u = int(round(float(pixel_pose[0])))
        v = int(round(float(pixel_pose[1])))

        candidates = []

        # Prefer the selected robust pixel neighborhood for the action point.
        r = 4
        x0, x1 = max(0, u - r), min(w, u + r + 1)
        y0, y1 = max(0, v - r), min(h, v + r + 1)
        if x1 > x0 and y1 > y0:
            candidates.append(("pixel_window", world[y0:y1, x0:x1, :].reshape(-1, 3)))

        mask_bool = self._mask_to_bool(mask, (h, w))
        if mask_bool is not None and np.any(mask_bool):
            ys, xs = np.where(mask_bool)
            candidates.append(("mask", world[ys, xs, :]))

        if bbox is not None:
            try:
                bx0, by0, bx1, by1 = [int(round(float(x))) for x in bbox]
                bx0, bx1 = max(0, min(bx0, w - 1)), max(0, min(bx1, w))
                by0, by1 = max(0, min(by0, h - 1)), max(0, min(by1, h))
                if bx1 > bx0 and by1 > by0:
                    candidates.append(
                        ("bbox", world[by0:by1, bx0:bx1, :].reshape(-1, 3))
                    )
            except Exception:
                pass

        return candidates

    def world_to_image_pixel(self, world_position, mask=None, bbox=None):
        """Project a world/robot XYZ point into the aligned RGB image.

        RMBench supplies a dense world-XYZ value for every rendered pixel.  Its
        inverse is therefore the valid pixel whose world point is nearest to the
        requested position.  Restricting the search to the entity mask avoids
        selecting a nearby support or background surface.

        PANDA supplies camera intrinsics and an eye-in-hand calibration instead.
        In that case invert the exact transform used by ``camera_to_robot`` and
        project the recovered camera point with the current RGB intrinsics.
        """
        world = self._current_world_xyz_image()
        if world is not None:
            world = np.asarray(world, dtype=np.float32)
            if world.ndim != 3 or world.shape[-1] != 3:
                return None

            try:
                target = np.asarray(world_position, dtype=np.float64).reshape(-1)[:3]
            except (TypeError, ValueError):
                return None
            if target.size != 3 or not np.isfinite(target).all():
                return None

            valid = np.isfinite(world).all(axis=2)
            mask_bool = self._mask_to_bool(mask, world.shape[:2])
            if mask_bool is not None and np.any(valid & mask_bool):
                valid &= mask_bool
            elif bbox is not None:
                try:
                    x0, y0, x1, y1 = [int(round(float(value))) for value in bbox]
                    h, w = world.shape[:2]
                    x0, x1 = max(0, min(x0, w - 1)), max(0, min(x1, w))
                    y0, y1 = max(0, min(y0, h - 1)), max(0, min(y1, h))
                    bbox_mask = np.zeros((h, w), dtype=bool)
                    if x1 > x0 and y1 > y0:
                        bbox_mask[y0:y1, x0:x1] = True
                        if np.any(valid & bbox_mask):
                            valid &= bbox_mask
                except (TypeError, ValueError):
                    pass

            ys, xs = np.nonzero(valid)
            if xs.size == 0:
                return None
            points = world[ys, xs].astype(np.float64)
            squared_distance = np.sum((points - target) ** 2, axis=1)
            nearest = int(np.argmin(squared_distance))
            return [float(xs[nearest]), float(ys[nearest])]

        camera_position = self._robot_to_camera_position(world_position)
        if camera_position is None:
            return None
        return self._camera_position_to_pixel(camera_position)

    def _robot_to_camera_position(self, robot_position):
        """Invert PANDA's calibrated camera-to-robot point transform."""
        calibration = self.robot_info.get("eye_in_hand")
        if not isinstance(calibration, dict):
            return None
        try:
            target = np.asarray(robot_position, dtype=np.float64).reshape(-1)[:3]
            if target.size != 3 or not np.isfinite(target).all():
                return None

            translation = calibration["translation"]
            rotation = calibration["rotation"]
            tcp_camera_pose = [
                float(translation["x"]),
                float(translation["y"]),
                float(translation["z"]),
                float(rotation["x"]),
                float(rotation["y"]),
                float(rotation["z"]),
                float(rotation["w"]),
            ]
            base_tcp = _pose_to_matrix(self.robot_last_pose)
            tcp_camera = _pose_to_matrix(tcp_camera_pose)

            # camera_to_robot applies this configurable correction after the
            # rigid transform, so remove it before applying the inverse.
            offset = calibration.get("offset") or {}
            point_base = np.array(
                [
                    target[0] - float(offset.get("x", 0.0)),
                    target[1] - float(offset.get("y", 0.0)),
                    target[2] - float(offset.get("z", 0.0)),
                    1.0,
                ],
                dtype=np.float64,
            )
            point_camera = np.linalg.solve(base_tcp @ tcp_camera, point_base)
        except (
            KeyError,
            TypeError,
            ValueError,
            np.linalg.LinAlgError,
        ):
            return None

        position = point_camera[:3]
        if not np.isfinite(position).all() or position[2] <= 0.0:
            return None
        return position

    def _camera_position_to_pixel(self, camera_position):
        """Project an optical-frame XYZ point with the active RGB intrinsics."""
        intrinsics = self._current_intrinsics()
        if intrinsics is None:
            return None
        try:
            fx = float(self._intrinsics_value(intrinsics, "fx"))
            fy = float(self._intrinsics_value(intrinsics, "fy"))
            cx = float(self._intrinsics_value(intrinsics, "ppx"))
            cy = float(self._intrinsics_value(intrinsics, "ppy"))
            point = np.asarray(camera_position, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return None
        if (
            not np.isfinite(point).all()
            or not np.isfinite([fx, fy, cx, cy]).all()
            or fx == 0.0
            or fy == 0.0
            or point[2] <= 0.0
        ):
            return None
        return [
            float(fx * point[0] / point[2] + cx),
            float(fy * point[1] / point[2] + cy),
        ]

    @staticmethod
    def _top_surface_center(
        points,
        band_ratio: float = 0.15,
        min_band_m: float = 0.005,
        min_points: int = 12,
    ):
        """Locate an object's top surface and its perspective-free XY center.

        A mask always contains the visible side wall next to the top face, and
        that wall is projected away from the principal point: an object on the
        right of the image leans left, an object on the left leans right.  Any
        average over the whole mask therefore drifts toward the camera-facing
        side by up to half the object width.  The top of the object does not
        suffer from that skew, so the lateral action point is taken there.

        The band is measured from the same robust height percentiles already
        used to report the object height.  Inside the band the center is the
        midpoint of the XY extent rather than the median: the extent still
        spans the whole footprint when part of the band is side wall, while a
        median would again be pulled toward the visible wall.

        Returns ``None`` for objects too small or too poorly observed to give a
        trustworthy correction, in which case callers keep their previous
        estimate.
        """
        if points is None:
            return None
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if pts.shape[0] < min_points:
            return None

        z_low, z_high = np.nanpercentile(pts[:, 2], [5.0, 99.0])
        if not (np.isfinite(z_low) and np.isfinite(z_high)):
            return None
        band = max(band_ratio * float(z_high - z_low), float(min_band_m))
        top = pts[pts[:, 2] >= float(z_high) - band]
        if top.shape[0] < min_points:
            return None

        low_xy = np.nanpercentile(top[:, :2], 5.0, axis=0)
        high_xy = np.nanpercentile(top[:, :2], 95.0, axis=0)
        center_xy = (low_xy + high_xy) * 0.5
        if not np.isfinite(center_xy).all():
            return None

        mask_center_xy = np.nanmedian(pts[:, :2], axis=0)
        return {
            "center_world_xy_m": [float(center_xy[0]), float(center_xy[1])],
            "top_surface_z_m": float(np.nanmedian(top[:, 2])),
            "band_m": float(band),
            "point_count": int(top.shape[0]),
            "correction_m": float(np.linalg.norm(center_xy - mask_center_xy)),
        }

    def _planar_orientation_from_mask(self, world, mask, *, source):
        """Estimate a reliable world-frame yaw from one aligned object mask.

        Symmetric elongated shapes expose an axial orientation modulo pi;
        asymmetric footprints expose a directed orientation modulo 2*pi.
        Ambiguous silhouettes fail open.
        """
        mask_bool = self._mask_to_bool(mask, world.shape[:2])
        if mask_bool is None or not np.any(mask_bool):
            return None

        horizontal = horizontal_surface_mask(mask_bool, world)
        if horizontal is None or not np.any(horizontal):
            return None
        shape_points = self._valid_world_points(world[horizontal])
        if shape_points is None or shape_points.shape[0] < 30:
            return None
        shape_source = f"{source}_horizontal_surfaces"

        try:
            xy = shape_points[:, :2].astype(np.float64)
            center_xy = np.nanmedian(xy, axis=0)
            centered = xy - center_xy
            covariance = np.cov(centered, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(covariance)
            order = np.argsort(eigenvalues)
            minor_value = float(eigenvalues[order[0]])
            major_value = float(eigenvalues[order[-1]])
            major_axis = eigenvectors[:, order[-1]].astype(np.float64)
            minor_axis = np.array([-major_axis[1], major_axis[0]])
            projection = centered @ major_axis
            transverse = centered @ minor_axis
            low = transverse[projection <= np.nanpercentile(projection, 25)]
            high = transverse[projection >= np.nanpercentile(projection, 75)]
            if low.size == 0 or high.size == 0:
                return None
            low_width = float(np.nanpercentile(low, 90) - np.nanpercentile(low, 10))
            high_width = float(np.nanpercentile(high, 90) - np.nanpercentile(high, 10))
            if low_width > high_width:
                major_axis = -major_axis
                low_width, high_width = high_width, low_width

            anisotropy = major_value / max(minor_value, 1e-9)
            end_ratio = high_width / max(low_width, 1e-6)
            if (
                not np.isfinite(major_axis).all()
                or not np.isfinite(anisotropy)
                or not np.isfinite(end_ratio)
                or anisotropy < 1.15
            ):
                return None

            directional = bool(end_ratio >= 1.15)
            if not directional and (
                major_axis[0] < 0.0
                or (abs(float(major_axis[0])) <= 1e-12 and major_axis[1] < 0.0)
            ):
                major_axis = -major_axis

            anisotropy_confidence = float(
                np.clip((anisotropy - 1.0) / anisotropy, 0.0, 1.0)
            )
            direction_confidence = float(
                np.clip((end_ratio - 1.0) / end_ratio, 0.0, 1.0)
            )
            confidence = (
                0.5 * anisotropy_confidence + 0.5 * direction_confidence
                if directional
                else anisotropy_confidence
            )
            if confidence < 0.20:
                return None

            return {
                "source": shape_source,
                "yaw_world_rad": float(np.arctan2(major_axis[1], major_axis[0])),
                "axis_world_xy": major_axis.astype(float).tolist(),
                "period_rad": float(2.0 * np.pi if directional else np.pi),
                "directional": directional,
                "confidence": confidence,
                "point_count": int(shape_points.shape[0]),
                "anisotropy": float(anisotropy),
                "end_width_ratio": float(end_ratio),
            }
        except (TypeError, ValueError, np.linalg.LinAlgError):
            return None

    def sim_world_robot_stats(
        self,
        pixel_pose,
        mask=None,
        bbox=None,
        affordance_mask=None,
    ):
        world = self._current_world_xyz_image()
        if world is None:
            return None
        world = np.asarray(world, dtype=np.float32)
        if world.ndim != 3 or world.shape[-1] != 3:
            return None
        mask_bool = self._mask_to_bool(mask, world.shape[:2])

        candidates = self._world_xyz_candidates(world, pixel_pose, mask=mask, bbox=bbox)
        # Full-mask geometry gives the best object height estimate. Fall back to
        # bbox/local only when the mask is unavailable or empty.
        candidates = sorted(
            candidates, key=lambda item: {"mask": 0, "bbox": 1}.get(item[0], 2)
        )
        for source, raw_points in candidates:
            pts = self._valid_world_points(raw_points)
            if pts is None:
                continue
            q05 = np.nanpercentile(pts, 5, axis=0)
            q50 = np.nanpercentile(pts, 50, axis=0)
            q95 = np.nanpercentile(pts, 95, axis=0)
            z_q01, z_q99 = np.nanpercentile(pts[:, 2], [1, 99])
            if not (
                np.isfinite(q05).all()
                and np.isfinite(q50).all()
                and np.isfinite(q95).all()
            ):
                continue
            stats = {
                "source": source,
                "count": int(pts.shape[0]),
                "q05_m": q05.astype(float).tolist(),
                "median_m": q50.astype(float).tolist(),
                "q95_m": q95.astype(float).tolist(),
                "z_extent_m": float(max(0.0, q95[2] - q05[2])),
                "z_visible_q01_m": float(z_q01),
                "z_visible_q99_m": float(z_q99),
                "z_visible_extent_m": float(max(0.0, z_q99 - z_q01)),
            }
            top_surface = self._top_surface_center(pts)
            if top_surface is not None:
                stats["top_surface"] = top_surface
            if source == "mask":
                orientation_mask = (
                    affordance_mask if affordance_mask is not None else mask
                )
                orientation = self._planar_orientation_from_mask(
                    world,
                    orientation_mask,
                    source=(
                        "pre_depth_cleaning" if affordance_mask is not None else "mask"
                    ),
                )
                if orientation is not None:
                    stats["planar_orientation"] = orientation
            # Use planar shape asymmetry only to move the grasp point away from a
            # broad cap and toward the object's narrow section.
            #
            # Measure that shape on near-horizontal surfaces only.  A mask also
            # contains the object's camera-facing walls, which collapse onto the
            # silhouette edges in world XY and make even a cube look elongated,
            # so the walls alone can fire this heuristic and push the grasp point
            # off the object.  A genuinely elongated object keeps its shape here
            # because its top surface is elongated too.
            shape_points = pts
            shape_source = source
            if source == "mask" and mask_bool is not None:
                horizontal = horizontal_surface_mask(mask_bool, world)
                if horizontal is not None and np.any(horizontal):
                    horizontal_points = self._valid_world_points(world[horizontal])
                    if (
                        horizontal_points is not None
                        and horizontal_points.shape[0] >= 30
                    ):
                        shape_points = horizontal_points
                        shape_source = "mask_horizontal_surfaces"
            if shape_points.shape[0] >= 30:
                xy = shape_points[:, :2].astype(np.float64)
                center_xy = np.nanmedian(xy, axis=0)
                centered = xy - center_xy
                covariance = np.cov(centered, rowvar=False)
                try:
                    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                    order = np.argsort(eigenvalues)
                    minor_value = float(eigenvalues[order[0]])
                    major_value = float(eigenvalues[order[-1]])
                    major_axis = eigenvectors[:, order[-1]].astype(np.float64)
                    minor_axis = np.array([-major_axis[1], major_axis[0]])
                    projection = centered @ major_axis
                    transverse = centered @ minor_axis
                    low = transverse[projection <= np.nanpercentile(projection, 25)]
                    high = transverse[projection >= np.nanpercentile(projection, 75)]
                    low_width = float(
                        np.nanpercentile(low, 90) - np.nanpercentile(low, 10)
                    )
                    high_width = float(
                        np.nanpercentile(high, 90) - np.nanpercentile(high, 10)
                    )
                    if low_width > high_width:
                        major_axis = -major_axis
                        projection = -projection
                        transverse = -transverse
                        low_width, high_width = high_width, low_width
                    anisotropy = major_value / max(minor_value, 1e-9)
                    end_ratio = high_width / max(low_width, 1e-6)
                    stats["planar_shape"] = {
                        "source": shape_source,
                        "point_count": int(shape_points.shape[0]),
                        "anisotropy": float(anisotropy),
                        "end_width_ratio": float(end_ratio),
                    }
                    if anisotropy >= 1.15 and end_ratio >= 1.15:
                        # A center-of-mask grasp can land on the broad cap of a
                        # strongly asymmetric object. Use the middle of its
                        # narrow section instead. Low longitudinal projections
                        # select the stem while staying away from its extreme tip.
                        if anisotropy >= 1.30 and end_ratio >= 1.50:
                            p05, p30 = np.nanpercentile(projection, [5, 30])
                            narrow_indices = (projection >= p05) & (projection <= p30)
                            narrow_points = shape_points[narrow_indices]
                            if narrow_points.shape[0] >= 10:
                                grasp_xy = np.nanmedian(narrow_points[:, :2], axis=0)
                                grasp_z = float(
                                    np.nanpercentile(narrow_points[:, 2], 95)
                                )
                                if np.isfinite(grasp_xy).all() and np.isfinite(grasp_z):
                                    stats["asymmetric_grasp_point_m"] = [
                                        float(grasp_xy[0]),
                                        float(grasp_xy[1]),
                                        grasp_z,
                                    ]
                except (TypeError, ValueError, np.linalg.LinAlgError):
                    pass
            gripper_geometry = GripperGeometry.from_mapping(
                getattr(self, "robot_info", {}).get("grasp_affordance_geometry")
            )
            affordance_mask_bool = self._mask_to_bool(
                affordance_mask if affordance_mask is not None else mask,
                world.shape[:2],
            )
            if gripper_geometry is not None and affordance_mask_bool is not None:
                stats["grasp_affordance"] = analyze_grasp_affordance_mask(
                    world,
                    affordance_mask_bool,
                    gripper_geometry,
                )
                stats["grasp_affordance"]["observation_mask_source"] = (
                    "pre_depth_cleaning"
                    if affordance_mask is not None
                    else "entity_mask"
                )
                stats["grasp_affordance"]["observation_mask_pixels"] = int(
                    np.count_nonzero(affordance_mask_bool)
                )
            return stats
        return None

    def pixel_to_sim_world_robot_pose(self, pixel_pose, mask=None, bbox=None):
        """Use RMBench/SAPIEN dense per-pixel world XYZ when available.

        This is the clean simulation calibration path. The RMBench bridge sends
        world_xyz_npy_b64, an HxWx3 float32 array where each valid pixel already
        contains the point in the simulation/world robot frame. For wrist cameras
        this is recomputed every frame, so no fixed dx/dy/dz hand calibration is
        needed.

        Returns a full SVLR robot pose [x,y,z,qx,qy,qz,qw-ish as configured] or
        None when the payload is unavailable/invalid.
        """
        world = self._current_world_xyz_image()
        if world is None:
            return None
        world = np.asarray(world, dtype=np.float32)
        if world.ndim != 3 or world.shape[-1] != 3:
            return None

        candidates = self._world_xyz_candidates(
            world, pixel_pose, mask=mask, bbox=bbox
        )
        # Only the segmentation mask is guaranteed to cover the object and
        # nothing else, so the perspective correction is derived from it and
        # applied to whichever region ends up providing the depth.
        top_surface = self._top_surface_center(
            self._valid_world_points(dict(candidates).get("mask"))
        )

        for _source, raw_points in candidates:
            pts = self._valid_world_points(raw_points)
            if pts is None:
                continue
            # Robust against boundary pixels and partial masks.
            xyz = np.nanmedian(pts, axis=0).astype(float)
            if not np.isfinite(xyz).all():
                continue
            if top_surface is not None:
                xyz[:2] = top_surface["center_world_xy_m"]
            robot_init_pose = self.robot_info["init_pose"]["pos_end_effector"]
            return [float(xyz[0]), float(xyz[1]), float(xyz[2]), *robot_init_pose[3:]]

        return None

    def _runtime_intrinsics_point(self, pixel_pose: list, projection_depth_m=None):
        intrinsics = self._current_intrinsics()
        if intrinsics is None:
            return None

        fx = self._intrinsics_value(intrinsics, "fx")
        fy = self._intrinsics_value(intrinsics, "fy")
        cx = self._intrinsics_value(intrinsics, "ppx")
        cy = self._intrinsics_value(intrinsics, "ppy")
        if fx is None or fy is None or cx is None or cy is None:
            return None

        fx = float(fx)
        fy = float(fy)
        cx = float(cx)
        cy = float(cy)
        if fx == 0.0 or fy == 0.0:
            return None

        depth = self._projection_depth(projection_depth_m)
        u = float(pixel_pose[0])
        v = float(pixel_pose[1])
        x = (u - cx) / fx
        y = (v - cy) / fy
        return np.array([x * depth, y * depth, depth], dtype=float)

    def _legacy_calibrated_point(self, pixel_pose: list, projection_depth_m=None):
        if self.camera_matrix is None or self.dist_coeffs is None:
            return None

        depth = self._projection_depth(projection_depth_m)

        k1, k2, p1, p2, k3 = self.dist_coeffs

        # Example pixel coordinates of the object in the image
        u = pixel_pose[0]  # example x pixel coordinates
        v = pixel_pose[1]  # example y pixel coordinates

        # Convert pixel coordinates to normalized image coordinates
        x_norm = (u - self.camera_matrix[0][2]) / self.camera_matrix[0][0]
        y_norm = (v - self.camera_matrix[1][2]) / self.camera_matrix[1][1]

        r2 = x_norm**2 + y_norm**2
        r4 = r2**2
        r6 = r2 * r4

        # Radial distortion
        distortion = 1 + k1 * r2 + k2 * r4 + k3 * r6

        # Tangential distortion
        delta_x = 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm**2)
        delta_y = p1 * (r2 + 2 * y_norm**2) + 2 * p2 * x_norm * y_norm

        # Apply distortion
        x_undistorted = (x_norm - delta_x) / distortion
        y_undistorted = (y_norm - delta_y) / distortion

        # Convert back to pixel coordinates
        u_undistorted = (
            self.camera_matrix[0][0] * x_undistorted + self.camera_matrix[0][2]
        )
        v_undistorted = (
            self.camera_matrix[1][1] * y_undistorted + self.camera_matrix[1][2]
        )

        x = (u_undistorted - self.camera_matrix[0][2]) / self.camera_matrix[0][0]
        y = (v_undistorted - self.camera_matrix[1][2]) / self.camera_matrix[1][1]

        x_3d = x * depth
        y_3d = y * depth
        z_3d = depth

        return np.array([x_3d, y_3d, z_3d])

    def pixel_to_camera_coordinates(
        self, pixel_pose: list, projection_depth_m=None
    ) -> list:
        if self.node:
            # print("Getting 3D point from ROS pointcloud...")
            pc_msg = self.node.get_pointcloud_message(timeout_sec=0.1)
            if pc_msg:
                # print("3D point from ROS pointcloud:")
                point = self.node.get_3d_point_from_pixel(
                    pc_msg, pixel_pose[0], pixel_pose[1]
                )
                if point:
                    camera_pose = point
                    self.ros_depth = point[2]
                    # print(f"3D point from ROS pointcloud: {camera_pose}")
                    self.depth_camera_flag = True
                    return camera_pose

        # Preferred RGB-D path: use runtime intrinsics from the current camera
        # frame. This avoids requiring calibration.yaml for D405/webserver setups.
        camera_pose = self._runtime_intrinsics_point(
            pixel_pose, projection_depth_m=projection_depth_m
        )
        if camera_pose is not None:
            return camera_pose

        # Legacy fallback: keep calibration.yaml support for older workflows.
        camera_pose = self._legacy_calibrated_point(
            pixel_pose, projection_depth_m=projection_depth_m
        )
        if camera_pose is not None:
            return camera_pose

        # Last resort: no intrinsics available. Keep the pipeline alive, but do
        # not invent calibrated X/Y coordinates.
        depth = self._projection_depth(projection_depth_m)
        return np.array([0.0, 0.0, depth], dtype=float)



    def camera_to_robot(self, camera_pose: list) -> list:
        """
        Transforme un point 3D exprimé dans
        camera_color_optical_frame vers panda_link0.

        camera_pose:
            [x, y, z] en mètres dans camera_color_optical_frame.

        self.robot_last_pose:
            [x, y, z, qx, qy, qz, qw]
            pose courante de panda_hand_tcp dans panda_link0.

        Retour:
            [x, y, z, qx, qy, qz, qw]
            cible dans panda_link0.
        """
        if len(camera_pose) < 3:
            raise ValueError(
                f"camera_pose doit contenir au moins [x, y, z], reçu : {camera_pose}"
            )

        if len(self.robot_last_pose) < 7:
            raise ValueError(
                "robot_last_pose doit contenir "
                "[x, y, z, qx, qy, qz, qw]"
            )

        calibration = self.robot_info["eye_in_hand"]

        # ---------------------------------------------------------
        # 1. Point détecté dans camera_color_optical_frame
        # ---------------------------------------------------------
        point_camera = np.array(
            [
                float(camera_pose[0]),
                float(camera_pose[1]),
                float(camera_pose[2]),
                1.0,
            ],
            dtype=float,
        )

        # ---------------------------------------------------------
        # 2. Transform panda_hand_tcp -> camera_color_optical_frame
        #
        # T_tcp_camera transforme un point caméra vers le TCP :
        #
        # p_tcp = T_tcp_camera @ p_camera
        # ---------------------------------------------------------
        translation = calibration["translation"]
        rotation = calibration["rotation"]

        tcp_camera_pose = [
            float(translation["x"]),
            float(translation["y"]),
            float(translation["z"]),
            float(rotation["x"]),
            float(rotation["y"]),
            float(rotation["z"]),
            float(rotation["w"]),
        ]

        T_tcp_camera = _pose_to_matrix(tcp_camera_pose)

        # ---------------------------------------------------------
        # 3. Transform panda_link0 -> panda_hand_tcp
        #
        # Il doit s'agir de la pose réelle actuelle du TCP.
        # ---------------------------------------------------------
        T_base_tcp = _pose_to_matrix(self.robot_last_pose)

        # ---------------------------------------------------------
        # 4. Chaîne complète :
        #
        # p_base = T_base_tcp @ T_tcp_camera @ p_camera
        # ---------------------------------------------------------
        point_robot = T_base_tcp @ T_tcp_camera @ point_camera

        robot_init_pose = self.robot_info["init_pose"]["pos_end_effector"]

        # Créer directement 7 éléments, pas 6.
        robot_pose = [0.0] * 7

        robot_pose[0] = float(point_robot[0])
        robot_pose[1] = float(point_robot[1])
        robot_pose[2] = float(point_robot[2])

        offset = calibration["offset"]

        robot_pose[0] += offset["x"]
        robot_pose[1] += offset["y"]
        robot_pose[2] += offset["z"]


        # Orientation fixe du gripper comme dans ton ancienne fonction.
        robot_pose[3:7] = [
            float(robot_init_pose[3]),
            float(robot_init_pose[4]),
            float(robot_init_pose[5]),
            float(robot_init_pose[6]),
        ]

        return robot_pose

    def pixel_to_robot(self, pixel_pose: list, projection_depth_m=None) -> list:
        self.depth_camera_flag = False
        if self.node:
            print("Getting 3D point from ROS pointcloud...")
            pc_msg = self.node.get_pointcloud_message(timeout_sec=0.1)
            if pc_msg:
                print("3D point from ROS pointcloud:")
                point = self.node.get_3d_point_from_pixel(
                    pc_msg, pixel_pose[0], pixel_pose[1]
                )
                if point:
                    camera_pose = point
                    self.ros_depth = point[2]
                    print(f"3D point from ROS pointcloud: {camera_pose}")
                    self.depth_camera_flag = True
                else:
                    camera_pose = self.pixel_to_camera_coordinates(
                        pixel_pose, projection_depth_m=projection_depth_m
                    )
            else:
                camera_pose = self.pixel_to_camera_coordinates(
                    pixel_pose, projection_depth_m=projection_depth_m
                )
        else:
            print("No ROS node available, using camera model for 3D point computation.")
            camera_pose = self.pixel_to_camera_coordinates(
                pixel_pose, projection_depth_m=projection_depth_m
            )

        robot_pose = self.camera_to_robot(camera_pose)
        return robot_pose
