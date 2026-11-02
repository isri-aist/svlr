import argparse
from tools.pose_capture import PoseCaptureRecorder
from tools.read_json import read_robot_json

import yaml
import numpy as np
import os

from src.grasp_affordance import (
    GripperGeometry,
    analyze_grasp_affordance_mask,
    horizontal_surface_components,
    horizontal_surface_mask,
)

from scipy.spatial.transform import Rotation


def _pose_to_matrix(pose_xyzw: list) -> np.ndarray:
    """
    Convertit une pose [x, y, z, qx, qy, qz, qw]
    en matrice homogène 4x4.

    La pose doit représenter :
        frame_parent -> frame_enfant

    Par exemple :
        panda_link0 -> panda_hand_tcp

    Le quaternion est **xyzw**, comme celui publié par ``/robot_pose``
    (cf. ``controller/controller.py``). Les quaternions des commandes
    ``pos_end_effector`` sont **wxyz** (cf. ``controller/ros_controller.py``)
    et doivent être réordonnés avant d'arriver ici.
    """
    if len(pose_xyzw) < 7:
        raise ValueError(f"Une pose de 7 valeurs est attendue, reçu : {pose_xyzw}")

    translation = np.asarray(pose_xyzw[:3], dtype=float)
    quaternion = np.asarray(pose_xyzw[3:7], dtype=float)

    quaternion_norm = np.linalg.norm(quaternion)

    if quaternion_norm < 1e-8:
        raise ValueError("Quaternion nul ou invalide")

    quaternion = quaternion / quaternion_norm

    transform = np.eye(4, dtype=float)
    transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    transform[:3, 3] = translation

    return transform


def _command_pose_to_xyzw_pose(command_pose: list) -> list:
    """Reorder a ``pos_end_effector`` command into a ``/robot_pose``-style pose.

    Robot JSON init poses are commands, so their quaternion is wxyz -- that is
    what ``controller/ros_controller.py`` writes onto ``orientation.w`` first.
    ``robot_last_pose`` holds the *measured* TCP pose, which arrives xyzw and is
    read as xyzw by ``_pose_to_matrix``. Seeding one from the other without this
    reorder silently rotates every deprojected point until a live ``/robot_pose``
    replaces the seed -- and nothing replaces it under ``--simulation``.
    """
    if len(command_pose) < 7:
        return list(command_pose)
    w, x, y, z = (float(value) for value in command_pose[3:7])
    return [*(float(value) for value in command_pose[:3]), x, y, z, w]


class RobotCamera:
    def __init__(self, args: argparse.Namespace, node=None):
        self.args = args
        self.robot_name = args.robot_name
        self.use_camera_without_ros = args.use_camera_without_ros
        self.depth_camera_flag = args.use_depth_camera
        self.ros_depth = 0.0
        self.robot_info = read_robot_json(self.robot_name)
        self.robot_last_pose = _command_pose_to_xyzw_pose(
            self.robot_info["init_pose"]["pos_end_effector"]
        )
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

    def _warn_once(self, key: str, message: str):
        """Report a silent degradation the first time it happens.

        Every way the perspective compensation can switch itself off used to be
        invisible: a mis-shaped mask, a missing cloud and an unobservable top
        face all just produce a slightly wrong number. On a real robot that
        surfaces as a grasp that misses to one side, with nothing in the log.
        """
        seen = getattr(self, "_warned_keys", None)
        if seen is None:
            seen = set()
            self._warned_keys = seen
        if key in seen:
            return
        seen.add(key)
        print(f"[{getattr(self, 'robot_name', 'robot')} pose] {message}", flush=True)

    def capture_pose_sample(self, **fields):
        """Save this observation's inputs and result when capturing is enabled.

        Off unless ``--save-pose-captures`` was passed, and a no-op for every
        robot that never reaches the dense-geometry path. See
        ``tools/pose_capture.py`` and ``scripts/replay_pose_capture.py``.
        """
        if not getattr(self.args, "save_pose_captures", False):
            return None
        recorder = getattr(self, "_pose_capture_recorder", None)
        if recorder is None:
            recorder = PoseCaptureRecorder.from_args(self.args)
            self._pose_capture_recorder = recorder
        if recorder is None:
            return None
        return recorder.record(self, **fields)

    def _current_world_xyz_image(self):
        """Per-pixel world XYZ for the current frame, or ``None``.

        The RMBench bridge sends this directly. A real robot with a depth
        camera has the same information implicitly, so it is reprojected here
        rather than being a simulation-only capability.
        """
        world = getattr(self.args, "camera_world_xyz_image_m", None)
        if world is not None:
            return world
        return self._depth_world_xyz_image()

    def _depth_world_xyz_range_m(self):
        config = self.robot_info.get("depth_world_xyz") or {}
        try:
            minimum = float(config.get("min_range_m", 0.05))
            maximum = float(config.get("max_range_m", 1.5))
        except (TypeError, ValueError):
            return 0.05, 1.5
        if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum >= maximum:
            return 0.05, 1.5
        return minimum, maximum

    def _depth_world_xyz_image(self):
        """Reproject the depth frame into robot-base world XYZ, one point per pixel.

        Deliberately the same percentile-friendly representation the bridge
        sends, so everything downstream -- top-surface centring, footprint
        extents, support planes, grasp affordance -- works identically on both.

        Invalid pixels are NaN, never zero: the consumers filter on ``isfinite``
        and a zero would drag every percentile toward the robot base. Depth
        outside the configured range is treated as invalid, which removes the
        usual holes and far-field flyers without altering the geometry itself.
        """
        if not (self.robot_info.get("depth_world_xyz") or {}).get("enabled", False):
            return None

        depth = getattr(self.args, "depth_image_m", None)
        base_camera = self._base_from_camera_matrix()
        intrinsics = self._current_intrinsics()
        if depth is None or base_camera is None or intrinsics is None:
            missing = [
                name
                for name, value in (
                    ("depth frame", depth),
                    ("eye_in_hand calibration", base_camera),
                    ("camera intrinsics", intrinsics),
                )
                if value is None
            ]
            self._warn_once(
                "no_dense_cloud",
                f"no dense world XYZ: missing {', '.join(missing)}. Falling back "
                "to single-pixel deprojection, which carries the full "
                "perspective bias -- targets will lean toward the camera-facing "
                "side of each object",
            )
            return None

        depth = np.asarray(depth, dtype=np.float32)
        if depth.ndim != 2 or depth.size == 0:
            return None

        cache_key = (
            depth.shape,
            float(depth[0, 0]) if depth.size else 0.0,
            tuple(round(float(value), 9) for value in self.robot_last_pose),
            id(getattr(self.args, "depth_image_m", None)),
        )
        if getattr(self, "_world_xyz_cache_key", None) == cache_key:
            return self._world_xyz_cache

        fx = self._intrinsics_value(intrinsics, "fx")
        fy = self._intrinsics_value(intrinsics, "fy")
        cx = self._intrinsics_value(intrinsics, "ppx")
        cy = self._intrinsics_value(intrinsics, "ppy")
        if fx is None or fy is None or cx is None or cy is None:
            return None
        fx, fy, cx, cy = float(fx), float(fy), float(cx), float(cy)
        if fx == 0.0 or fy == 0.0:
            return None

        minimum, maximum = self._depth_world_xyz_range_m()
        rows, columns = np.indices(depth.shape, dtype=np.float32)
        valid = np.isfinite(depth) & (depth > minimum) & (depth < maximum)

        camera_xyz = np.stack(
            [
                (columns - cx) / fx * depth,
                (rows - cy) / fy * depth,
                depth,
            ],
            axis=-1,
        )
        world = camera_xyz @ base_camera[:3, :3].T.astype(np.float32)
        world += base_camera[:3, 3].astype(np.float32)
        world += self._eye_in_hand_offset().astype(np.float32)
        world[~valid] = np.nan

        self._world_xyz_cache_key = cache_key
        self._world_xyz_cache = world
        return world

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

    def _base_from_camera_matrix(self):
        """4x4 transform: robot base frame <- camera optical frame.

        The single definition of the eye-in-hand chain
        ``T_base_tcp @ T_tcp_camera``, built from the live TCP pose. Every
        consumer -- the single-point transform, its inverse, and the vectorised
        depth reprojection -- goes through here so they cannot drift apart.

        Returns ``None`` when the profile has no eye-in-hand calibration or the
        current pose is unusable.
        """
        calibration = self.robot_info.get("eye_in_hand")
        if not isinstance(calibration, dict):
            return None
        try:
            translation = calibration["translation"]
            rotation = calibration["rotation"]
            tcp_camera = _pose_to_matrix(
                [
                    float(translation["x"]),
                    float(translation["y"]),
                    float(translation["z"]),
                    float(rotation["x"]),
                    float(rotation["y"]),
                    float(rotation["z"]),
                    float(rotation["w"]),
                ]
            )
            base_tcp = _pose_to_matrix(self.robot_last_pose)
        except (KeyError, TypeError, ValueError):
            return None
        return base_tcp @ tcp_camera

    def _eye_in_hand_offset(self):
        """Manual correction applied after the rigid transform, in base frame."""
        calibration = self.robot_info.get("eye_in_hand") or {}
        offset = calibration.get("offset") or {}
        try:
            return np.array(
                [
                    float(offset.get("x", 0.0)),
                    float(offset.get("y", 0.0)),
                    float(offset.get("z", 0.0)),
                ],
                dtype=np.float64,
            )
        except (TypeError, ValueError):
            return np.zeros(3, dtype=np.float64)

    def _robot_to_camera_position(self, robot_position):
        """Invert the calibrated camera-to-robot point transform."""
        base_camera = self._base_from_camera_matrix()
        if base_camera is None:
            return None
        try:
            target = np.asarray(robot_position, dtype=np.float64).reshape(-1)[:3]
            if target.size != 3 or not np.isfinite(target).all():
                return None

            # camera_to_robot applies the offset after the rigid transform, so
            # remove it before applying the inverse.
            point_base = np.array(
                [*(target - self._eye_in_hand_offset()), 1.0],
                dtype=np.float64,
            )
            point_camera = np.linalg.solve(base_camera, point_base)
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

    def robot_point_to_pixel(self, robot_position):
        """Pinhole projection of a robot-base point at the current TCP pose.

        Unlike ``world_to_image_pixel`` it never snaps to the nearest observed
        pixel, so a point outside the image stays outside. ``None`` behind the
        camera or without intrinsics and calibration.
        """
        camera_position = self._robot_to_camera_position(robot_position)
        if camera_position is None:
            return None
        return self._camera_position_to_pixel(camera_position)

    def robot_point_at_pixel(self, pixel, depth_m):
        """Robot-base xyz seen at ``pixel`` with optical-axis depth ``depth_m``.

        Uses the runtime intrinsics and the current TCP pose only, never a ROS
        point cloud. ``None`` without a valid depth, intrinsics or calibration.
        """
        if not self._valid_depth(depth_m):
            return None
        camera_point = self._runtime_intrinsics_point(pixel, projection_depth_m=depth_m)
        if camera_point is None:
            return None
        try:
            return self.camera_to_robot(camera_point)[:3]
        except ValueError:
            return None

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

    MIN_TOP_SURFACE_POINTS = 12

    @staticmethod
    def _top_face_points(world, mask):
        """Points on the object's highest genuinely horizontal surface.

        Selecting by surface normal rather than by height is what separates a
        top face from the upper part of a wall. A height band cannot: as the
        viewing angle grows the band fills with wall, and since walls lean away
        from the principal point the "correction" picks up the very bias it
        exists to remove.

        Returns ``(points, ratio_of_mask)``, or ``None`` when the object shows
        no horizontal surface at all.
        """
        mask_bool = np.asarray(mask, dtype=bool)
        components = horizontal_surface_components(mask_bool, world)
        if not components:
            return None

        valid = mask_bool & np.isfinite(world).all(axis=2)
        mask_points = int(np.count_nonzero(valid))
        if mask_points <= 0:
            return None

        best = max(
            components,
            key=lambda component: float(np.nanmedian(world[component][:, 2])),
        )
        points = np.asarray(world[best], dtype=np.float64).reshape(-1, 3)
        points = points[np.isfinite(points).all(axis=1)]
        if points.size == 0:
            return None
        return points, float(points.shape[0]) / float(mask_points)

    @staticmethod
    def _mask_touches_border(mask):
        """True when the silhouette runs off the image.

        A clipped object reports a truncated XY extent, so the midpoint of that
        extent is pulled toward the visible side. Nothing can recover the
        missing edge from this frame; the caller is told so it can prefer a
        different view rather than trust the number.
        """
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.ndim != 2 or not mask_bool.any():
            return False
        return bool(
            mask_bool[0, :].any()
            or mask_bool[-1, :].any()
            or mask_bool[:, 0].any()
            or mask_bool[:, -1].any()
        )

    @classmethod
    def _top_surface_center(cls, points, world=None, mask=None):
        """Locate an object's top surface and its perspective-free XY center.

        A mask always contains the visible side wall next to the top face, and
        that wall is projected away from the principal point: an object on the
        right of the image leans left, an object on the left leans right. Any
        average over the whole mask therefore drifts toward the camera-facing
        side by up to half the object width. The top of the object does not
        suffer from that skew, so the lateral action point is taken there.

        Inside the top face the center is the midpoint of the XY extent rather
        than the median, so a partially occluded face still reports the middle
        of what it spans instead of the middle of what happens to be visible.

        Returns ``None`` when no trustworthy top face is observable -- a close,
        oblique view of a tall object can show nothing but wall -- in which case
        callers keep their previous estimate rather than apply a biased one.
        """
        top_face = None
        if world is not None and mask is not None:
            top_face = cls._top_face_points(world, mask)

        if top_face is None:
            return None
        top, ratio = top_face
        # No separate size gate: horizontal_surface_components already discards
        # specks, and a genuinely small top face is still the right thing to
        # centre on -- a bottle's neck holds under 3 % of its silhouette. The
        # case this must reject, a view showing nothing but wall, yields no
        # component at all.
        if top.shape[0] < cls.MIN_TOP_SURFACE_POINTS:
            return None

        low_xy = np.nanpercentile(top[:, :2], 5.0, axis=0)
        high_xy = np.nanpercentile(top[:, :2], 95.0, axis=0)
        center_xy = (low_xy + high_xy) * 0.5
        if not np.isfinite(center_xy).all():
            return None

        result = {
            "center_world_xy_m": [float(center_xy[0]), float(center_xy[1])],
            "top_surface_z_m": float(np.nanmedian(top[:, 2])),
            "point_count": int(top.shape[0]),
            "top_face_ratio": float(ratio),
            "mask_clipped": cls._mask_touches_border(mask),
            "source": "horizontal_surface",
        }
        if points is not None:
            reference = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            reference = reference[np.isfinite(reference).all(axis=1)]
            if reference.size:
                mask_center_xy = np.nanmedian(reference[:, :2], axis=0)
                result["correction_m"] = float(
                    np.linalg.norm(center_xy - mask_center_xy)
                )
        return result

    # A depth band has to be wide enough to hold a whole face despite sensor
    # noise and a few degrees of tilt, and narrow enough that a top face and the
    # wall or table below it never share one bin.
    DEPTH_HISTOGRAM_BIN_M = 0.02
    MIN_DEPTH_BAND_POINTS = 12

    def _depth_histogram_enabled(self) -> bool:
        """Whether ``--depth-histogram-action-point`` selected this estimator.

        Off by default: the top-surface centre is what every existing capture
        and every RMBench run was measured against, so switching estimator is an
        explicit decision per run rather than a silent change of behaviour.
        """
        return bool(getattr(self.args, "depth_histogram_action_point", False))

    def _camera_depth_image(self, world):
        """Per-pixel distance along the optical axis, aligned with ``world``.

        The depth frame itself when the robot has one. RMBench sends world XYZ
        without a depth image, so the same quantity is recovered from the
        eye-in-hand chain rather than leaving the histogram unavailable there.
        """
        depth = getattr(self.args, "depth_image_m", None)
        if depth is not None:
            depth = np.asarray(depth, dtype=np.float32)
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            if depth.ndim == 2 and depth.shape == world.shape[:2]:
                return depth

        base_camera = self._base_from_camera_matrix()
        if base_camera is None:
            return None
        origin = (base_camera[:3, 3] + self._eye_in_hand_offset()).astype(np.float32)
        optical_axis = base_camera[:3, 2].astype(np.float32)
        return (np.asarray(world, dtype=np.float32) - origin) @ optical_axis

    @classmethod
    def _depth_band_center(cls, world, mask, depth, bbox=None, pixel=None):
        """Centroid of the depth band the box centre lies on.

        An alternative to ``_top_surface_center`` that asks a different
        question. Instead of finding the highest horizontal surface by its
        normals, it histograms the depth inside the mask: a box seen from above
        produces one populated bin per face -- the lid, then the walls smeared
        over a range, then the table. The bin nearest the depth measured at the
        centre of the detection box names the face the detector was actually
        looking at, and the centroid of that bin's points is the action point.

        The trade-off against the normal-based version is worth stating. This
        needs no derivatives, so it survives noisy or low-resolution depth where
        surface normals turn to confetti, and it follows the detector onto
        whichever face it saw. In exchange it centres on the *visible* part of
        that face -- a mean, not the midpoint of an extent -- so an occluded or
        clipped face pulls it toward what is in view.

        Returns ``None`` when there is no depth, no mask overlap, or too few
        points for a histogram to mean anything. ``pixel_mask`` is the selected
        band and is not serialisable into the stats payload -- callers that
        store the result drop it.
        """
        if world is None or mask is None or depth is None:
            return None
        world = np.asarray(world, dtype=np.float64)
        mask_bool = np.asarray(mask, dtype=bool)
        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if (
            world.ndim != 3
            or world.shape[-1] != 3
            or mask_bool.shape != world.shape[:2]
            or depth.shape != world.shape[:2]
        ):
            return None

        valid = (
            mask_bool
            & np.isfinite(depth)
            & (depth > 0.0)
            & np.isfinite(world).all(axis=2)
        )
        valid_count = int(np.count_nonzero(valid))
        if valid_count < cls.MIN_DEPTH_BAND_POINTS:
            return None
        values = depth[valid]

        reference, reference_source = cls._reference_depth(depth, valid, bbox, pixel)

        width = cls.DEPTH_HISTOGRAM_BIN_M
        low = float(values.min())
        span = float(values.max()) - low
        edges = low + width * np.arange(int(np.ceil(span / width)) + 2)
        counts, edges = np.histogram(values, bins=edges)

        # Only bins holding a real surface are candidates. Without this the
        # "nearest bin" is simply the bin the reference pixel falls in, which
        # says nothing, and a handful of stray pixels between two faces would
        # win over both of them.
        floor = max(cls.MIN_DEPTH_BAND_POINTS, int(0.10 * counts.max()))
        populated = np.nonzero(counts >= floor)[0]
        if populated.size == 0:
            populated = np.asarray([int(np.argmax(counts))])
        centers = edges[:-1] + width * 0.5
        chosen = int(populated[int(np.argmin(np.abs(centers[populated] - reference)))])

        band = valid & (depth >= edges[chosen]) & (depth < edges[chosen + 1])
        points = world[band]
        if points.shape[0] < cls.MIN_DEPTH_BAND_POINTS:
            return None
        center_xy = np.mean(points[:, :2], axis=0)
        if not np.isfinite(center_xy).all():
            return None
        rows, columns = np.nonzero(band)

        return {
            "center_world_xy_m": [float(center_xy[0]), float(center_xy[1])],
            "band_z_m": float(np.nanmedian(points[:, 2])),
            "band_depth_m": [float(edges[chosen]), float(edges[chosen + 1])],
            "bin_width_m": float(width),
            "reference_depth_m": float(reference),
            "reference_source": reference_source,
            "point_count": int(points.shape[0]),
            "band_ratio": float(points.shape[0]) / float(valid_count),
            "bin_count": int(counts.size),
            "populated_bin_count": int(populated.size),
            "center_pixel": [float(np.mean(columns)), float(np.mean(rows))],
            "mask_clipped": cls._mask_touches_border(mask_bool),
            "source": "depth_histogram_band",
            "pixel_mask": band,
        }

    @classmethod
    def _reference_depth(cls, depth, valid, bbox, pixel):
        """Depth of the face the detection box is centred on.

        The box centre is the anchor because it is what the detector claims to
        have found. It can still land on a hole or, for a C-shaped mask, on
        background, so it is read as a median over a small window of masked
        pixels and falls back through the queried pixel to the mask median --
        each fallback named in the result rather than silently substituted.
        """
        if bbox is not None:
            try:
                x0, y0, x1, y1 = [float(value) for value in bbox]
                sample = cls._sample_depth(
                    depth, valid, ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
                )
                if sample is not None:
                    return sample, "bbox_center"
            except (TypeError, ValueError):
                pass
        if pixel is not None:
            sample = cls._sample_depth(depth, valid, pixel)
            if sample is not None:
                return sample, "query_pixel"
        return float(np.median(depth[valid])), "mask_median"

    @staticmethod
    def _sample_depth(depth, valid, point, radius=4):
        """Median depth of the masked pixels around ``point``, or ``None``."""
        try:
            u = int(round(float(point[0])))
            v = int(round(float(point[1])))
        except (TypeError, ValueError, IndexError):
            return None
        height, width = depth.shape[:2]
        if not (0 <= u < width and 0 <= v < height):
            return None
        rows = slice(max(0, v - radius), v + radius + 1)
        columns = slice(max(0, u - radius), u + radius + 1)
        window = valid[rows, columns]
        if not np.any(window):
            return None
        return float(np.median(depth[rows, columns][window]))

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
            top_surface = self._top_surface_center(pts, world=world, mask=mask_bool)
            if top_surface is not None:
                stats["top_surface"] = top_surface
            # Published whichever estimator is selected: the value of the stats
            # payload is that a capture records both and can be judged offline.
            depth_band = self._depth_band_center(
                world,
                mask_bool,
                self._camera_depth_image(world),
                bbox=bbox,
                pixel=pixel_pose,
            )
            if depth_band is not None:
                # The band itself is an image, not a statistic; everything that
                # reads stats also serialises them.
                stats["depth_band"] = {
                    key: value
                    for key, value in depth_band.items()
                    if key != "pixel_mask"
                }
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
                    if anisotropy >= 6.0 and end_ratio >= 1.15:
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

        candidates = self._world_xyz_candidates(world, pixel_pose, mask=mask, bbox=bbox)
        # Only the segmentation mask is guaranteed to cover the object and
        # nothing else, so the perspective correction is derived from it and
        # applied to whichever region ends up providing the depth.
        mask_bool = self._mask_to_bool(mask, world.shape[:2])
        if mask is not None and mask_bool is None:
            self._warn_once(
                "mask_shape",
                f"segmentation mask {np.shape(mask)} does not match the world "
                f"image {world.shape[:2]}; perspective compensation is disabled "
                "and action points will drift sideways with lateral offset",
            )
        top_surface = self._top_surface_center(
            self._valid_world_points(dict(candidates).get("mask")),
            world=world,
            mask=mask_bool,
        )
        # With --depth-histogram-action-point the depth band takes over the
        # lateral centre, and the top-surface value stays available as its
        # fallback and in the stats, so the two can still be compared per
        # capture (scripts/replay_pose_capture.py --overlays draws both).
        depth_band = None
        if self._depth_histogram_enabled():
            depth = self._camera_depth_image(world)
            depth_band = self._depth_band_center(
                world, mask_bool, depth, bbox=bbox, pixel=pixel_pose
            )
            # A frame with no depth at all is not a degradation: RMBench sends
            # world XYZ without one and the top-surface centre is the intended
            # answer there. Depth present and still no band is worth saying.
            if mask_bool is not None and depth is not None and depth_band is None:
                self._warn_once(
                    "no_depth_band",
                    "no depth histogram band for this mask; falling back to the "
                    "top-surface centre",
                )
        if mask_bool is not None and depth_band is None and top_surface is None:
            self._warn_once(
                "no_top_surface",
                "no horizontal top surface observed; perspective compensation "
                "skipped. A closer or more oblique view can show nothing but "
                "the object's side wall",
            )

        for _source, raw_points in candidates:
            pts = self._valid_world_points(raw_points)
            if pts is None:
                continue
            # Robust against boundary pixels and partial masks.
            xyz = np.nanmedian(pts, axis=0).astype(float)
            if not np.isfinite(xyz).all():
                continue
            if depth_band is not None:
                xyz[:2] = depth_band["center_world_xy_m"]
            elif top_surface is not None:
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
                "robot_last_pose doit contenir " "[x, y, z, qx, qy, qz, qw]"
            )

        # ---------------------------------------------------------
        # Chaîne complète : p_base = T_base_tcp @ T_tcp_camera @ p_camera
        # ---------------------------------------------------------
        base_camera = self._base_from_camera_matrix()
        if base_camera is None:
            raise ValueError(
                f"{self.robot_name}: eye_in_hand calibration is missing or "
                "unusable, so a camera point cannot be placed in the robot frame"
            )

        point_camera = np.array(
            [
                float(camera_pose[0]),
                float(camera_pose[1]),
                float(camera_pose[2]),
                1.0,
            ],
            dtype=float,
        )
        point_robot = base_camera @ point_camera
        position = point_robot[:3] + self._eye_in_hand_offset()

        # Orientation fixe du gripper : seule la position vient de la caméra.
        robot_init_pose = self.robot_info["init_pose"]["pos_end_effector"]
        return [
            float(position[0]),
            float(position[1]),
            float(position[2]),
            float(robot_init_pose[3]),
            float(robot_init_pose[4]),
            float(robot_init_pose[5]),
            float(robot_init_pose[6]),
        ]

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
