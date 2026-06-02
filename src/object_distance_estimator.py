from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ObjectDistanceEstimate:
    """Result of a robust object distance estimate from a depth image."""

    distance_m: float | None
    distance_valid: bool
    distance_sample_count: int
    distance_valid_ratio: float
    distance_source: str = "invalid"


class ObjectDistanceEstimator:
    """Estimate object distance from RGB-D pixels belonging to an object.

    The preferred path uses the SAM/EdgeTAM object mask because it excludes table
    and background pixels better than a rectangular bounding box. The bounding
    box center crop remains a fallback for cases where a mask is not available or
    does not contain enough valid depth samples.

    This class intentionally estimates only the camera-to-object distance. It does
    not estimate object height, table plane, top surface, or grasp pose.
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
    ):
        if not 0.0 < center_fraction <= 1.0:
            raise ValueError("center_fraction must be in the range (0, 1]")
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

        mask_bool = self._erode_mask(mask_bool, self.mask_erode_iterations)
        if not np.any(mask_bool):
            return self._invalid(source="depth_image_mask_filtered")

        return self._estimate_from_values(
            depth[mask_bool],
            candidate_count=int(np.count_nonzero(mask_bool)),
            source="depth_image_mask_filtered",
        )

    def _estimate_from_bbox(
        self,
        depth: np.ndarray,
        bbox: Sequence[float],
    ) -> ObjectDistanceEstimate:
        crop = self._center_bbox_crop(depth, bbox)
        if crop is None or crop.size == 0:
            return self._invalid(source="depth_image_bbox_filtered")

        return self._estimate_from_values(
            crop.reshape(-1),
            candidate_count=int(crop.size),
            source="depth_image_bbox_filtered",
        )

    def _estimate_from_values(
        self,
        values: np.ndarray,
        candidate_count: int,
        source: str,
    ) -> ObjectDistanceEstimate:
        if candidate_count <= 0:
            return self._invalid(source=source)

        values = np.asarray(values, dtype=np.float32).reshape(-1)
        valid_mask = (
            np.isfinite(values)
            & (values >= self.min_depth_m)
            & (values <= self.max_depth_m)
        )
        valid_values = values[valid_mask]
        sample_count = int(valid_values.size)
        valid_ratio = float(sample_count / candidate_count)

        if sample_count < self.min_sample_count or valid_ratio < self.min_valid_ratio:
            return ObjectDistanceEstimate(
                distance_m=None,
                distance_valid=False,
                distance_sample_count=sample_count,
                distance_valid_ratio=valid_ratio,
                distance_source=source,
            )

        median = float(np.median(valid_values))
        filtered_values = valid_values
        if self.outlier_threshold_m is not None and self.outlier_threshold_m > 0.0:
            filtered_values = valid_values[
                np.abs(valid_values - median) <= self.outlier_threshold_m
            ]
            if int(filtered_values.size) < self.min_filtered_sample_count:
                filtered_values = valid_values

        return ObjectDistanceEstimate(
            distance_m=float(np.median(filtered_values)),
            distance_valid=True,
            distance_sample_count=int(filtered_values.size),
            distance_valid_ratio=valid_ratio,
            distance_source=source,
        )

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
    def _resize_mask_nearest(mask: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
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

    def _center_bbox_crop(self, depth: np.ndarray, bbox: Sequence[float]) -> np.ndarray | None:
        if len(bbox) != 4:
            return None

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
            return None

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
            return None
        return depth[crop_y0:crop_y1, crop_x0:crop_x1]

    @staticmethod
    def _invalid(source: str = "invalid") -> ObjectDistanceEstimate:
        return ObjectDistanceEstimate(
            distance_m=None,
            distance_valid=False,
            distance_sample_count=0,
            distance_valid_ratio=0.0,
            distance_source=source,
        )
