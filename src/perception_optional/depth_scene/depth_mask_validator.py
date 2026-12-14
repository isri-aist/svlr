from __future__ import annotations

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from src.perception_geometry import (
    bbox_area,
    centroid_and_bbox,
    masked_mean_rgb,
    resize_mask_to_shape,
)
from src.perception_types import DetectionCandidate


@dataclass
class DepthMaskValidationConfig:
    enabled: bool = False
    min_valid_ratio: float = 0.03
    min_valid_pixels: int = 12
    outlier_threshold_m: float = 0.035
    max_depth_span_m: float = 0.12
    min_clean_pixels: int = 20
    morph_kernel_px: int = 3


class DepthMaskValidator:
    """Clean and validate 2D masks using aligned depth.

    This is deliberately semantic-free. It does not know object names or tasks; it
    only keeps the depth-consistent part of a candidate mask and records metrics
    that make failures inspectable in Gradio/debug JSON.
    """

    def __init__(self, config: DepthMaskValidationConfig | None = None):
        self.config = config or DepthMaskValidationConfig()

    def clean_candidates(
        self,
        candidates: list[DetectionCandidate],
        *,
        depth_image_m,
        image_np,
    ) -> list[DetectionCandidate]:
        if not self.config.enabled or depth_image_m is None:
            return candidates

        cleaned = []
        for candidate in candidates:
            updated = self.clean_candidate(
                candidate, depth_image_m=depth_image_m, image_np=image_np
            )
            if updated is not None:
                cleaned.append(updated)
        return cleaned

    def clean_candidate(
        self,
        candidate: DetectionCandidate,
        *,
        depth_image_m,
        image_np,
    ) -> DetectionCandidate | None:
        depth = self._normalize_depth(depth_image_m)
        if depth is None or candidate.mask is None:
            return candidate

        mask = resize_mask_to_shape(candidate.mask, image_np.shape)
        if mask is None:
            return candidate
        # Preserve the first complete observation separately from the mask used
        # for robust position/depth estimation.  A candidate can pass through
        # this validator more than once without its proposal geometry changing;
        # replacing the observation on every pass would progressively collapse
        # it to the already depth-cleaned (usually planar) mask.  Any operation
        # that truly changes proposal geometry must explicitly invalidate this
        # field before the next validation pass.
        if candidate.geometry_mask is None:
            candidate.geometry_mask = mask.copy()
        if depth.shape != mask.shape[:2]:
            depth = cv.resize(
                depth, (mask.shape[1], mask.shape[0]), interpolation=cv.INTER_NEAREST
            )
        mask_bool = mask > 127
        mask_pixels = int(np.count_nonzero(mask_bool))
        if mask_pixels <= 0:
            return None

        valid_depth = np.isfinite(depth) & (depth > 0.0) & mask_bool
        valid_pixels = int(np.count_nonzero(valid_depth))
        valid_ratio = float(valid_pixels / max(1, mask_pixels))
        metrics = {
            "depth_mask_pixels": mask_pixels,
            "depth_valid_pixels": valid_pixels,
            "depth_valid_ratio": valid_ratio,
            "depth_cleaned": False,
        }

        if (
            valid_pixels < self.config.min_valid_pixels
            or valid_ratio < self.config.min_valid_ratio
        ):
            candidate.metadata["depth_validation"] = {
                **metrics,
                "accepted": False,
                "reason": "insufficient_valid_depth",
            }
            return None

        values = depth[valid_depth].astype(np.float32)
        raw_median = float(np.median(values))
        raw_span = float(np.percentile(values, 90) - np.percentile(values, 10))
        depth_cluster = valid_depth & (
            np.abs(depth - raw_median) <= self.config.outlier_threshold_m
        )
        cluster_pixels = int(np.count_nonzero(depth_cluster))

        if cluster_pixels >= self.config.min_clean_pixels:
            clean_mask = depth_cluster.astype(np.uint8) * 255
            clean_mask = self._morphological_cleanup(clean_mask)
            clean_pixels = int(np.count_nonzero(clean_mask > 127))
            if clean_pixels >= self.config.min_clean_pixels:
                center, bbox = centroid_and_bbox(clean_mask)
                if center is not None and bbox is not None:
                    candidate.mask = clean_mask
                    candidate.bbox = [float(value) for value in bbox]
                    candidate.center = (float(center[0]), float(center[1]))
                    candidate.area = bbox_area(candidate.bbox)
                    candidate.mean_rgb = masked_mean_rgb(image_np, clean_mask)
                    metrics["depth_cleaned"] = True
                    metrics["depth_clean_pixels"] = clean_pixels

        accepted = raw_span <= self.config.max_depth_span_m or metrics["depth_cleaned"]
        metrics.update(
            {
                "accepted": bool(accepted),
                "raw_depth_median_m": raw_median,
                "raw_depth_iqr90_10_m": raw_span,
            }
        )
        candidate.metadata["depth_validation"] = metrics
        if not accepted:
            return None
        return candidate

    @staticmethod
    def _normalize_depth(depth_image_m):
        depth = np.asarray(depth_image_m, dtype=np.float32)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if depth.ndim != 2:
            return None
        return depth

    def _morphological_cleanup(self, mask):
        kernel_size = max(1, int(self.config.morph_kernel_px))
        if kernel_size <= 1:
            return mask
        kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
        cleaned = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        cleaned = cv.morphologyEx(cleaned, cv.MORPH_CLOSE, kernel)
        return cleaned
