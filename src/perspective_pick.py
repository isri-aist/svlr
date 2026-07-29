from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class PerspectivePickConfig:
    """Configuration for the mask-silhouette perspective correction."""

    enabled: bool = False
    centroid_shift_factor: float = 0.5
    support_mask_dilation_px: int = 31
    support_border_px: int = 24
    support_distance_threshold_m: float = 0.005
    support_ransac_iterations: int = 500
    support_max_candidate_points: int = 20000
    support_max_fit_points: int = 6000
    min_support_points: int = 100
    min_support_inlier_ratio: float = 0.30
    min_object_height_m: float = 0.005
    max_object_height_m: float = 0.20
    object_height_quantile: float = 0.65
    min_object_height_samples: int = 20
    min_depth_m: float = 0.05
    max_depth_m: float = 2.0
    max_correction_px: float = 80.0
    corrected_depth_radius_px: int = 5
    min_corrected_depth_samples: int = 9
    max_corrected_depth_mad_m: float = 0.010
    random_seed: int = 19

    @classmethod
    def from_mapping(cls, values: Mapping | None):
        source = dict(values or {})
        defaults = cls()
        kwargs = {
            field_name: source.get(field_name, getattr(defaults, field_name))
            for field_name in cls.__dataclass_fields__
        }
        return cls(**kwargs)


@dataclass(frozen=True)
class SupportPlaneEstimate:
    plane_camera: tuple[float, float, float, float] | None
    inlier_ratio: float
    sample_count: int
    reason: str

    @property
    def valid(self) -> bool:
        return self.plane_camera is not None


@dataclass(frozen=True)
class PerspectivePickResult:
    valid: bool
    corrected_pixel: tuple[float, float] | None
    mask_centroid_pixel: tuple[float, float] | None
    object_height_m: float | None
    full_height_shift_px: tuple[float, float] | None
    applied_shift_px: tuple[float, float] | None
    height_sample_count: int
    support_inlier_ratio: float
    reason: str

    def debug_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LocalDepthEstimate:
    valid: bool
    depth_m: float | None
    sample_count: int
    mad_m: float | None
    radius_px: int
    reason: str

    def debug_dict(self) -> dict:
        return asdict(self)


class PerspectivePickCorrector:
    """Port of the green ``perspective_corrected`` perception-lab method.

    The visible silhouette centroid of a prism lies approximately halfway
    between the projected bottom and top centers. A support plane supplies the
    3-D direction of that displacement, while depth inside the object mask
    supplies its robust height. Once XY is corrected, a local median constrained
    by the depth-cleaned mask estimates the depth at that corrected point.
    """

    def __init__(self, config: PerspectivePickConfig):
        self.config = config

    @staticmethod
    def _intrinsics_value(intrinsics, *names):
        for name in names:
            if isinstance(intrinsics, dict):
                value = intrinsics.get(name)
            else:
                value = getattr(intrinsics, name, None)
            if value is not None:
                return value
        return None

    def _intrinsics(self, intrinsics):
        try:
            fx = float(self._intrinsics_value(intrinsics, "fx"))
            fy = float(self._intrinsics_value(intrinsics, "fy"))
            cx = float(self._intrinsics_value(intrinsics, "ppx", "cx"))
            cy = float(self._intrinsics_value(intrinsics, "ppy", "cy"))
        except (TypeError, ValueError):
            return None
        values = np.asarray([fx, fy, cx, cy], dtype=np.float64)
        if not np.isfinite(values).all() or fx <= 0.0 or fy <= 0.0:
            return None
        return fx, fy, cx, cy

    def _valid_depth(self, values) -> np.ndarray:
        depth = np.asarray(values)
        return (
            np.isfinite(depth)
            & (depth >= float(self.config.min_depth_m))
            & (depth <= float(self.config.max_depth_m))
        )

    @staticmethod
    def _normalize_depth(depth_image_m) -> np.ndarray | None:
        if depth_image_m is None:
            return None
        depth = np.asarray(depth_image_m, dtype=np.float64)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            return None
        return depth

    @staticmethod
    def _normalize_mask(mask, shape) -> np.ndarray | None:
        if mask is None:
            return None
        value = np.asarray(mask)
        if value.ndim == 3:
            value = np.squeeze(value)
        if value.ndim != 2:
            return None
        if value.shape != shape:
            value = cv.resize(
                value.astype(np.uint8),
                (shape[1], shape[0]),
                interpolation=cv.INTER_NEAREST,
            )
        return value > 0

    def estimate_local_depth(
        self,
        pixel,
        depth_image_m,
        depth_mask,
    ) -> LocalDepthEstimate:
        """Estimate depth around a corrected pixel inside the cleaned mask."""
        radius = max(0, int(self.config.corrected_depth_radius_px))
        depth = self._normalize_depth(depth_image_m)
        if depth is None:
            return LocalDepthEstimate(
                False, None, 0, None, radius, "invalid_depth_image"
            )
        mask = self._normalize_mask(depth_mask, depth.shape)
        if mask is None:
            return LocalDepthEstimate(
                False, None, 0, None, radius, "invalid_depth_mask"
            )
        try:
            u, v = [float(value) for value in pixel[:2]]
        except (TypeError, ValueError, IndexError):
            return LocalDepthEstimate(
                False, None, 0, None, radius, "invalid_corrected_pixel"
            )
        if not np.isfinite([u, v]).all():
            return LocalDepthEstimate(
                False, None, 0, None, radius, "invalid_corrected_pixel"
            )

        center_x = int(round(u))
        center_y = int(round(v))
        if not (
            0 <= center_x < depth.shape[1]
            and 0 <= center_y < depth.shape[0]
        ):
            return LocalDepthEstimate(
                False, None, 0, None, radius, "corrected_pixel_out_of_bounds"
            )

        x0 = max(0, center_x - radius)
        x1 = min(depth.shape[1], center_x + radius + 1)
        y0 = max(0, center_y - radius)
        y1 = min(depth.shape[0], center_y + radius + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        neighborhood = (
            (xx - center_x) ** 2 + (yy - center_y) ** 2
            <= radius**2
        )
        local_depth = depth[y0:y1, x0:x1]
        local_mask = mask[y0:y1, x0:x1]
        valid = neighborhood & local_mask & self._valid_depth(local_depth)
        values = local_depth[valid]
        sample_count = int(values.size)
        if sample_count < int(self.config.min_corrected_depth_samples):
            return LocalDepthEstimate(
                False,
                None,
                sample_count,
                None,
                radius,
                "not_enough_local_depth_samples",
            )

        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        max_mad = float(self.config.max_corrected_depth_mad_m)
        if max_mad >= 0.0 and mad > max_mad:
            return LocalDepthEstimate(
                False,
                None,
                sample_count,
                mad,
                radius,
                "local_depth_mad_too_high",
            )
        return LocalDepthEstimate(
            True,
            median,
            sample_count,
            mad,
            radius,
            "ok",
        )

    @staticmethod
    def _deproject(xs, ys, depths, intrinsics_values) -> np.ndarray:
        fx, fy, cx, cy = intrinsics_values
        z = np.asarray(depths, dtype=np.float64)
        x = (np.asarray(xs, dtype=np.float64) - cx) * z / fx
        y = (np.asarray(ys, dtype=np.float64) - cy) * z / fy
        return np.stack((x, y, z), axis=-1)

    @staticmethod
    def _project(point, intrinsics_values) -> np.ndarray | None:
        fx, fy, cx, cy = intrinsics_values
        value = np.asarray(point, dtype=np.float64).reshape(3)
        if not np.isfinite(value).all() or value[2] <= 0.0:
            return None
        return np.asarray(
            [
                fx * value[0] / value[2] + cx,
                fy * value[1] / value[2] + cy,
            ],
            dtype=np.float64,
        )

    def _fit_plane_ransac(self, points: np.ndarray):
        cloud = np.asarray(points, dtype=np.float64)
        if cloud.ndim != 2 or cloud.shape[1:] != (3,) or cloud.shape[0] < 3:
            count = cloud.shape[0] if cloud.ndim == 2 else 0
            return None, np.zeros(count, dtype=bool)

        max_points = max(3, int(self.config.support_max_fit_points))
        if cloud.shape[0] > max_points:
            indices = np.linspace(
                0,
                cloud.shape[0] - 1,
                max_points,
                dtype=np.int64,
            )
            fit_cloud = cloud[indices]
        else:
            fit_cloud = cloud

        rng = np.random.default_rng(int(self.config.random_seed))
        threshold = float(self.config.support_distance_threshold_m)
        best_inliers = np.zeros(fit_cloud.shape[0], dtype=bool)
        best_count = 0
        for _ in range(max(1, int(self.config.support_ransac_iterations))):
            sample = fit_cloud[
                rng.choice(fit_cloud.shape[0], 3, replace=False)
            ]
            normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
            norm = float(np.linalg.norm(normal))
            if norm < 1e-9:
                continue
            normal /= norm
            d = -float(np.dot(normal, sample[0]))
            inliers = np.abs(fit_cloud @ normal + d) <= threshold
            count = int(np.count_nonzero(inliers))
            if count > best_count:
                best_count = count
                best_inliers = inliers

        if best_count < 3:
            return None, np.zeros(cloud.shape[0], dtype=bool)

        inlier_points = fit_cloud[best_inliers]
        center = np.mean(inlier_points, axis=0)
        try:
            _, _, vh = np.linalg.svd(
                inlier_points - center,
                full_matrices=False,
            )
        except np.linalg.LinAlgError:
            return None, np.zeros(cloud.shape[0], dtype=bool)
        normal = vh[-1]
        norm = float(np.linalg.norm(normal))
        if norm < 1e-9:
            return None, np.zeros(cloud.shape[0], dtype=bool)
        normal /= norm
        d = -float(np.dot(normal, center))

        # The positive side points toward the camera origin, so an object
        # standing above the table has a positive signed height.
        if d < 0.0:
            normal = -normal
            d = -d
        plane = np.asarray([*normal, d], dtype=np.float64)
        full_inliers = np.abs(cloud @ normal + d) <= threshold
        return plane, full_inliers

    def fit_support_plane(
        self,
        depth_image_m,
        masks: Iterable,
        intrinsics,
    ) -> SupportPlaneEstimate:
        depth = self._normalize_depth(depth_image_m)
        intrinsics_values = self._intrinsics(intrinsics)
        if depth is None:
            return SupportPlaneEstimate(None, 0.0, 0, "invalid_depth_image")
        if intrinsics_values is None:
            return SupportPlaneEstimate(None, 0.0, 0, "invalid_intrinsics")

        excluded = np.zeros(depth.shape, dtype=np.uint8)
        dilation = max(1, int(self.config.support_mask_dilation_px))
        kernel = np.ones((dilation, dilation), dtype=np.uint8)
        for mask in masks:
            normalized = self._normalize_mask(mask, depth.shape)
            if normalized is None:
                continue
            excluded |= cv.dilate(
                normalized.astype(np.uint8),
                kernel,
                iterations=1,
            )

        yy, xx = np.indices(depth.shape)
        border = max(0, int(self.config.support_border_px))
        keep = (excluded == 0) & self._valid_depth(depth)
        if border:
            keep &= (
                (xx >= border)
                & (xx < depth.shape[1] - border)
                & (yy >= border)
                & (yy < depth.shape[0] - border)
            )
        ys, xs = np.nonzero(keep)
        if xs.size < int(self.config.min_support_points):
            return SupportPlaneEstimate(
                None,
                0.0,
                int(xs.size),
                "not_enough_support_points",
            )

        max_candidates = max(
            int(self.config.min_support_points),
            int(self.config.support_max_candidate_points),
        )
        if xs.size > max_candidates:
            indices = np.linspace(
                0,
                xs.size - 1,
                max_candidates,
                dtype=np.int64,
            )
            xs = xs[indices]
            ys = ys[indices]

        points = self._deproject(
            xs,
            ys,
            depth[ys, xs],
            intrinsics_values,
        )
        plane, inliers = self._fit_plane_ransac(points)
        ratio = float(np.mean(inliers)) if inliers.size else 0.0
        if plane is None:
            return SupportPlaneEstimate(
                None,
                ratio,
                int(points.shape[0]),
                "support_plane_ransac_failed",
            )
        if ratio < float(self.config.min_support_inlier_ratio):
            return SupportPlaneEstimate(
                None,
                ratio,
                int(points.shape[0]),
                "support_plane_low_inlier_ratio",
            )
        return SupportPlaneEstimate(
            tuple(float(value) for value in plane),
            ratio,
            int(points.shape[0]),
            "ok",
        )

    def correct(
        self,
        mask,
        depth_image_m,
        intrinsics,
        support: SupportPlaneEstimate,
    ) -> PerspectivePickResult:
        depth = self._normalize_depth(depth_image_m)
        intrinsics_values = self._intrinsics(intrinsics)
        if depth is None:
            return self._invalid(support, "invalid_depth_image")
        if intrinsics_values is None:
            return self._invalid(support, "invalid_intrinsics")
        if not support.valid:
            return self._invalid(support, support.reason)

        mask_bool = self._normalize_mask(mask, depth.shape)
        if mask_bool is None:
            return self._invalid(support, "invalid_mask")
        ys, xs = np.nonzero(mask_bool)
        if xs.size < 5:
            return self._invalid(support, "empty_mask")

        center_uv = np.asarray(
            [float(np.mean(xs)), float(np.mean(ys))],
            dtype=np.float64,
        )
        fx, fy, cx, cy = intrinsics_values
        ray = np.asarray(
            [
                (center_uv[0] - cx) / fx,
                (center_uv[1] - cy) / fy,
                1.0,
            ],
            dtype=np.float64,
        )
        plane = np.asarray(support.plane_camera, dtype=np.float64)
        denominator = float(np.dot(plane[:3], ray))
        if abs(denominator) < 1e-9:
            return self._invalid(
                support,
                "ray_parallel_to_support",
                center_uv,
            )
        support_point = ray * (-plane[3] / denominator)

        values = depth[ys, xs]
        valid = self._valid_depth(values)
        points = self._deproject(
            xs[valid],
            ys[valid],
            values[valid],
            intrinsics_values,
        )
        heights = points @ plane[:3] + plane[3]
        plausible = heights[
            np.isfinite(heights)
            & (heights >= float(self.config.min_object_height_m))
            & (heights <= float(self.config.max_object_height_m))
        ]
        if plausible.size < int(self.config.min_object_height_samples):
            return self._invalid(
                support,
                "not_enough_height_samples",
                center_uv,
                height_sample_count=int(plausible.size),
            )

        threshold = float(
            np.quantile(plausible, float(self.config.object_height_quantile))
        )
        upper = plausible[plausible >= threshold]
        if upper.size == 0:
            return self._invalid(
                support,
                "empty_upper_height_band",
                center_uv,
                height_sample_count=int(plausible.size),
            )
        object_height = float(np.median(upper))
        top_point = support_point + object_height * plane[:3]
        projected_support = self._project(support_point, intrinsics_values)
        projected_top = self._project(top_point, intrinsics_values)
        if projected_support is None or projected_top is None:
            return self._invalid(
                support,
                "projection_failed",
                center_uv,
                object_height=object_height,
                height_sample_count=int(plausible.size),
            )

        full_shift = projected_top - projected_support
        applied_shift = float(self.config.centroid_shift_factor) * full_shift
        if (
            not np.isfinite(applied_shift).all()
            or np.linalg.norm(applied_shift)
            > float(self.config.max_correction_px)
        ):
            return self._invalid(
                support,
                "implausible_pixel_shift",
                center_uv,
                object_height=object_height,
                full_shift=full_shift,
                height_sample_count=int(plausible.size),
            )

        corrected = center_uv + applied_shift
        if not np.isfinite(corrected).all():
            return self._invalid(
                support,
                "invalid_corrected_pixel",
                center_uv,
                object_height=object_height,
                full_shift=full_shift,
                height_sample_count=int(plausible.size),
            )
        corrected[0] = np.clip(corrected[0], 0.0, depth.shape[1] - 1.0)
        corrected[1] = np.clip(corrected[1], 0.0, depth.shape[0] - 1.0)

        return PerspectivePickResult(
            valid=True,
            corrected_pixel=(float(corrected[0]), float(corrected[1])),
            mask_centroid_pixel=(float(center_uv[0]), float(center_uv[1])),
            object_height_m=object_height,
            full_height_shift_px=(
                float(full_shift[0]),
                float(full_shift[1]),
            ),
            applied_shift_px=(
                float(applied_shift[0]),
                float(applied_shift[1]),
            ),
            height_sample_count=int(plausible.size),
            support_inlier_ratio=float(support.inlier_ratio),
            reason="ok",
        )

    @staticmethod
    def _invalid(
        support: SupportPlaneEstimate,
        reason: str,
        center_uv=None,
        *,
        object_height=None,
        full_shift=None,
        height_sample_count: int = 0,
    ) -> PerspectivePickResult:
        center = (
            None
            if center_uv is None
            else (float(center_uv[0]), float(center_uv[1]))
        )
        shift = (
            None
            if full_shift is None
            else (float(full_shift[0]), float(full_shift[1]))
        )
        return PerspectivePickResult(
            valid=False,
            corrected_pixel=None,
            mask_centroid_pixel=center,
            object_height_m=(
                None if object_height is None else float(object_height)
            ),
            full_height_shift_px=shift,
            applied_shift_px=None,
            height_sample_count=int(height_sample_count),
            support_inlier_ratio=float(support.inlier_ratio),
            reason=str(reason),
        )
