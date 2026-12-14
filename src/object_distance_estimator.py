from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObjectDistanceEstimate:
    """Result of a robust RGB-D object position estimate.

    The historical fields keep the existing SVLR API working: callers still read
    distance_m / distance_valid / distance_source.  The extra debug fields make
    the estimate explainable in PR reviews and during robot tests.
    """

    distance_m: float | None
    distance_valid: bool
    distance_sample_count: int
    distance_valid_ratio: float
    distance_source: str = "invalid"
    pixel_pos: tuple[int, int] | None = None
    candidate_sample_count: int = 0
    raw_valid_sample_count: int = 0
    raw_median_m: float | None = None
    mask_pixel_count: int = 0


class ObjectDistanceEstimator:
    """Estimate a stable RGB-D point for an object mask or bbox.

    Preferred path:
    1. use pixels from a central circle inside the segmentation mask;
    2. fallback to the eroded/full mask if the central circle has too few valid pixels;
    3. reject invalid depth values;
    4. reject depth outliers around the median;
    5. return both a robust depth and a robust pixel chosen from the same valid
       filtered depth cluster.

    The bbox-center crop remains only as a fallback when no mask estimate is
    usable.  This class does not change robot actions, memory, planning, or LLM
    interfaces; it only improves the 3D point given to the existing projection
    pipeline.
    """

    def __init__(
        self,
        center_fraction: float = 0.5,
        min_valid_ratio: float = 0.05,
        min_sample_count: int = 10,
        min_depth_m: float = 0.05,
        max_depth_m: float = 2.0,
        outlier_threshold_m: float | None = 0.02,
        min_filtered_sample_count: int = 5,
        mask_erode_iterations: int = 1,
        center_circle_radius_ratio: float = 0.20,
        center_circle_min_radius_px: int = 3,
    ):
        if not 0.0 < center_fraction <= 1.0:
            raise ValueError("center_fraction must be in the range (0, 1]")
        if center_circle_radius_ratio < 0.0 or center_circle_radius_ratio > 1.0:
            raise ValueError("center_circle_radius_ratio must be in the range [0, 1]")
        self.center_fraction = float(center_fraction)
        self.min_valid_ratio = float(min_valid_ratio)
        self.min_sample_count = int(min_sample_count)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.outlier_threshold_m = (
            None if outlier_threshold_m is None else float(outlier_threshold_m)
        )
        self.min_filtered_sample_count = int(min_filtered_sample_count)
        self.mask_erode_iterations = int(mask_erode_iterations)
        self.center_circle_radius_ratio = float(center_circle_radius_ratio)
        self.center_circle_min_radius_px = int(center_circle_min_radius_px)

    def estimate(
        self,
        depth_image_m,
        bbox: Sequence[float] | None = None,
        mask=None,
    ) -> ObjectDistanceEstimate:
        if depth_image_m is None:
            return self._invalid()

        depth = self._normalize_depth(depth_image_m)
        if depth is None:
            return self._invalid()

        if mask is not None:
            estimate = self._estimate_from_mask(depth, mask)
            if estimate.distance_valid:
                return estimate

        if bbox is not None:
            estimate = self._estimate_from_bbox(depth, bbox)
            if estimate.distance_valid:
                return estimate

        return self._invalid()

    @staticmethod
    def _normalize_depth(depth_image_m) -> np.ndarray | None:
        depth = np.asarray(depth_image_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            return None
        return depth

    def _estimate_from_mask(self, depth: np.ndarray, mask) -> ObjectDistanceEstimate:
        mask_bool = self._normalize_mask(mask, depth.shape)
        if mask_bool is None or not np.any(mask_bool):
            return self._invalid(source="depth_image_mask_filtered")

        mask_pixel_count = int(np.count_nonzero(mask_bool))
        sample_mask = self._erode_mask(mask_bool, self.mask_erode_iterations)
        if not np.any(sample_mask):
            sample_mask = mask_bool

        center_circle_mask = self._center_circle_mask(sample_mask)
        if center_circle_mask is not None and np.any(center_circle_mask):
            ys, xs = np.nonzero(center_circle_mask)
            estimate = self._estimate_from_pixels(
                values=depth[ys, xs],
                xs=xs,
                ys=ys,
                candidate_count=int(xs.size),
                source="depth_image_mask_center_circle",
                mask_pixel_count=mask_pixel_count,
            )
            if estimate.distance_valid:
                return estimate

        ys, xs = np.nonzero(sample_mask)
        return self._estimate_from_pixels(
            values=depth[ys, xs],
            xs=xs,
            ys=ys,
            candidate_count=int(xs.size),
            source="depth_image_mask_filtered",
            mask_pixel_count=mask_pixel_count,
        )

    def _estimate_from_bbox(
        self,
        depth: np.ndarray,
        bbox: Sequence[float],
    ) -> ObjectDistanceEstimate:
        crop, x_offset, y_offset = self._center_bbox_crop(depth, bbox)
        if crop is None or crop.size == 0:
            return self._invalid(source="depth_image_bbox_filtered")

        local_ys, local_xs = np.indices(crop.shape)
        xs = (local_xs.reshape(-1) + x_offset).astype(np.int64)
        ys = (local_ys.reshape(-1) + y_offset).astype(np.int64)
        return self._estimate_from_pixels(
            values=crop.reshape(-1),
            xs=xs,
            ys=ys,
            candidate_count=int(crop.size),
            source="depth_image_bbox_filtered",
            mask_pixel_count=0,
        )

    def _estimate_from_pixels(
        self,
        values: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        candidate_count: int,
        source: str,
        mask_pixel_count: int = 0,
    ) -> ObjectDistanceEstimate:
        if candidate_count <= 0:
            return self._invalid(source=source, mask_pixel_count=mask_pixel_count)

        values = np.asarray(values, dtype=np.float32).reshape(-1)
        xs = np.asarray(xs, dtype=np.int64).reshape(-1)
        ys = np.asarray(ys, dtype=np.int64).reshape(-1)

        valid_mask = (
            np.isfinite(values)
            & (values >= self.min_depth_m)
            & (values <= self.max_depth_m)
        )
        valid_values = values[valid_mask]
        valid_xs = xs[valid_mask]
        valid_ys = ys[valid_mask]
        raw_valid_count = int(valid_values.size)
        valid_ratio = float(raw_valid_count / candidate_count)

        if (
            raw_valid_count < self.min_sample_count
            or valid_ratio < self.min_valid_ratio
        ):
            return ObjectDistanceEstimate(
                distance_m=None,
                distance_valid=False,
                distance_sample_count=0,
                distance_valid_ratio=valid_ratio,
                distance_source=source,
                candidate_sample_count=int(candidate_count),
                raw_valid_sample_count=raw_valid_count,
                mask_pixel_count=int(mask_pixel_count),
            )

        raw_median = float(np.median(valid_values))
        filtered_mask = np.ones(valid_values.shape, dtype=bool)
        if self.outlier_threshold_m is not None and self.outlier_threshold_m > 0.0:
            filtered_mask = (
                np.abs(valid_values - raw_median) <= self.outlier_threshold_m
            )
            if int(np.count_nonzero(filtered_mask)) < self.min_filtered_sample_count:
                filtered_mask = np.ones(valid_values.shape, dtype=bool)

        filtered_values = valid_values[filtered_mask]
        filtered_xs = valid_xs[filtered_mask]
        filtered_ys = valid_ys[filtered_mask]

        if int(filtered_values.size) == 0:
            return ObjectDistanceEstimate(
                distance_m=None,
                distance_valid=False,
                distance_sample_count=0,
                distance_valid_ratio=valid_ratio,
                distance_source=source,
                candidate_sample_count=int(candidate_count),
                raw_valid_sample_count=raw_valid_count,
                raw_median_m=raw_median,
                mask_pixel_count=int(mask_pixel_count),
            )

        # Use the median pixel of the same filtered depth cluster used for Z.
        # This is more stable than projecting the full mask centroid with an
        # unrelated depth value, especially when the mask contains table/background
        # pixels or invalid RealSense depth holes.
        pixel_u = int(round(float(np.median(filtered_xs))))
        pixel_v = int(round(float(np.median(filtered_ys))))

        return ObjectDistanceEstimate(
            distance_m=float(np.median(filtered_values)),
            distance_valid=True,
            distance_sample_count=int(filtered_values.size),
            distance_valid_ratio=valid_ratio,
            distance_source=source,
            pixel_pos=(pixel_u, pixel_v),
            candidate_sample_count=int(candidate_count),
            raw_valid_sample_count=raw_valid_count,
            raw_median_m=raw_median,
            mask_pixel_count=int(mask_pixel_count),
        )

    def _center_circle_mask(self, mask: np.ndarray) -> np.ndarray | None:
        """Return a central circular ROI constrained to the segmentation mask.

        SAM/Grounding-DINO masks often include noisy object borders or table
        pixels.  Sampling only the center of the mask first gives a more stable
        RGB-D depth estimate for compact tabletop objects, while the caller keeps
        the full-mask fallback for thin or irregular objects.
        """
        if self.center_circle_radius_ratio <= 0.0:
            return None

        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            return None

        x_min = int(xs.min())
        x_max = int(xs.max())
        y_min = int(ys.min())
        y_max = int(ys.max())
        bbox_w = max(1, x_max - x_min + 1)
        bbox_h = max(1, y_max - y_min + 1)

        center_x = int(round(float(np.median(xs))))
        center_y = int(round(float(np.median(ys))))
        radius = int(round(self.center_circle_radius_ratio * min(bbox_w, bbox_h)))
        radius = max(self.center_circle_min_radius_px, radius)

        yy, xx = np.indices(mask.shape)
        circle = (xx - center_x) ** 2 + (yy - center_y) ** 2 <= radius**2
        return mask.astype(bool) & circle

    def _normalize_mask(self, mask, target_shape: tuple[int, int]) -> np.ndarray | None:
        mask_array = np.asarray(mask)
        if mask_array.ndim == 3:
            mask_array = np.squeeze(mask_array)
        if mask_array.ndim != 2:
            return None

        if mask_array.shape != target_shape:
            mask_array = self._resize_mask_nearest(mask_array, target_shape)

        return mask_array.astype(bool)

    @staticmethod
    def _resize_mask_nearest(
        mask: np.ndarray, target_shape: tuple[int, int]
    ) -> np.ndarray:
        target_h, target_w = target_shape
        src_h, src_w = mask.shape[:2]
        if src_h <= 0 or src_w <= 0 or target_h <= 0 or target_w <= 0:
            return np.zeros(target_shape, dtype=bool)

        y_idx = np.floor(np.arange(target_h) * (src_h / target_h)).astype(int)
        x_idx = np.floor(np.arange(target_w) * (src_w / target_w)).astype(int)
        y_idx = np.clip(y_idx, 0, src_h - 1)
        x_idx = np.clip(x_idx, 0, src_w - 1)
        return mask[y_idx[:, None], x_idx[None, :]]

    @staticmethod
    def _erode_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
        eroded = mask.astype(bool)
        for _ in range(max(0, int(iterations))):
            padded = np.pad(eroded, 1, mode="constant", constant_values=False)
            eroded = (
                padded[1:-1, 1:-1]
                & padded[:-2, :-2]
                & padded[:-2, 1:-1]
                & padded[:-2, 2:]
                & padded[1:-1, :-2]
                & padded[1:-1, 2:]
                & padded[2:, :-2]
                & padded[2:, 1:-1]
                & padded[2:, 2:]
            )
        return eroded

    def _center_bbox_crop(
        self, depth: np.ndarray, bbox: Sequence[float]
    ) -> tuple[np.ndarray | None, int, int]:
        if len(bbox) != 4:
            return None, 0, 0

        height, width = depth.shape[:2]
        x0, y0, x1, y1 = [float(value) for value in bbox]
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0

        x0 = max(0.0, min(float(width), x0))
        x1 = max(0.0, min(float(width), x1))
        y0 = max(0.0, min(float(height), y0))
        y1 = max(0.0, min(float(height), y1))
        if x1 <= x0 or y1 <= y0:
            return None, 0, 0

        bbox_width = x1 - x0
        bbox_height = y1 - y0
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        half_w = 0.5 * bbox_width * self.center_fraction
        half_h = 0.5 * bbox_height * self.center_fraction

        crop_x0 = int(np.floor(max(0.0, cx - half_w)))
        crop_x1 = int(np.ceil(min(float(width), cx + half_w)))
        crop_y0 = int(np.floor(max(0.0, cy - half_h)))
        crop_y1 = int(np.ceil(min(float(height), cy + half_h)))

        if crop_x1 <= crop_x0 or crop_y1 <= crop_y0:
            return None, 0, 0
        return depth[crop_y0:crop_y1, crop_x0:crop_x1], crop_x0, crop_y0

    @staticmethod
    def _invalid(
        source: str = "invalid",
        mask_pixel_count: int = 0,
    ) -> ObjectDistanceEstimate:
        return ObjectDistanceEstimate(
            distance_m=None,
            distance_valid=False,
            distance_sample_count=0,
            distance_valid_ratio=0.0,
            distance_source=source,
            candidate_sample_count=0,
            raw_valid_sample_count=0,
            mask_pixel_count=int(mask_pixel_count),
        )
