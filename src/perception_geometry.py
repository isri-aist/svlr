from __future__ import annotations

import re
from collections.abc import Sequence

import cv2 as cv
import numpy as np
import torch


def normalize_visual_text(value) -> str:
    text = str(value or "").lower().replace("_", "-")
    text = re.sub(r"[^a-z0-9\- ]+", " ", text)
    text = text.replace("-", " ")
    return re.sub(r"\s+", " ", text).strip()


def safe_instance_prefix(name) -> str:
    text = str(name or "object").strip().replace(" ", "_")
    text = "".join(ch for ch in text if ch.isalnum() or ch in "_-")
    return text or "object"


def to_numpy_array(values):
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    return np.asarray(values)


def mask_to_uint8(mask) -> np.ndarray | None:
    mask_np = to_numpy_array(mask)
    if mask_np is None:
        return None
    mask_np = np.squeeze(mask_np)
    if mask_np.ndim != 2:
        return None
    if mask_np.dtype == np.bool_:
        return mask_np.astype(np.uint8) * 255
    if not np.isfinite(mask_np).all():
        mask_np = np.nan_to_num(mask_np, nan=0.0, posinf=0.0, neginf=0.0)
    if mask_np.dtype != np.uint8:
        threshold = 0.5 if float(mask_np.max(initial=0.0)) <= 1.0 else 127.0
        return (mask_np > threshold).astype(np.uint8) * 255
    return (mask_np > 127).astype(np.uint8) * 255


def resize_mask_to_shape(mask, shape) -> np.ndarray | None:
    mask_np = mask_to_uint8(mask)
    if mask_np is None:
        return None
    height, width = shape[:2]
    if height <= 0 or width <= 0:
        return None
    if mask_np.shape[:2] != (height, width):
        mask_np = cv.resize(mask_np, (width, height), interpolation=cv.INTER_NEAREST)
    return mask_to_uint8(mask_np)


def bbox_area(bbox: Sequence[float] | None) -> float:
    if bbox is None:
        return 0.0
    x0, y0, x1, y1 = [float(value) for value in bbox]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_iou(bbox_a, bbox_b) -> float:
    if bbox_a is None or bbox_b is None:
        return 0.0
    ax0, ay0, ax1, ay1 = [float(value) for value in bbox_a]
    bx0, by0, bx1, by1 = [float(value) for value in bbox_b]
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter = inter_w * inter_h
    union = bbox_area(bbox_a) + bbox_area(bbox_b) - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def mask_iou(mask_a, mask_b) -> float:
    if mask_a is None or mask_b is None:
        return 0.0
    a = np.asarray(mask_a) > 127
    b = np.asarray(mask_b) > 127
    if a.shape != b.shape:
        return 0.0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def centroid_and_bbox(mask) -> tuple[tuple[float, float] | None, list[float] | None]:
    mask_uint8 = mask_to_uint8(mask)
    if mask_uint8 is None:
        return None, None
    binary = (mask_uint8 > 127).astype(np.uint8)
    if not np.any(binary):
        return None, None

    count, _labels, stats, centroids = cv.connectedComponentsWithStats(binary, 8)
    if count <= 1:
        return None, None

    best = max(range(1, count), key=lambda idx: int(stats[idx, cv.CC_STAT_AREA]))
    area = int(stats[best, cv.CC_STAT_AREA])
    if area <= 0:
        return None, None

    x = float(stats[best, cv.CC_STAT_LEFT])
    y = float(stats[best, cv.CC_STAT_TOP])
    w = float(stats[best, cv.CC_STAT_WIDTH])
    h = float(stats[best, cv.CC_STAT_HEIGHT])
    cx, cy = centroids[best]
    return (float(cx), float(cy)), [x, y, x + w, y + h]


def masked_mean_rgb(image_np, mask):
    if image_np is None or mask is None:
        return None
    mask_bool = np.asarray(mask) > 127
    if mask_bool.ndim != 2 or image_np.shape[:2] != mask_bool.shape:
        return None
    if not np.any(mask_bool):
        return None
    pixels = np.asarray(image_np)[mask_bool]
    if pixels.size == 0:
        return None
    return pixels[:, :3].astype(np.float32).mean(axis=0)


def color_match_score(candidate, color: str | None) -> float:
    if not color:
        return 0.5
    mean_rgb = getattr(candidate, "mean_rgb", None)
    if mean_rgb is None:
        return 0.5
    r, g, b = [float(value) for value in np.asarray(mean_rgb).reshape(-1)[:3]]
    max_channel = max(r, g, b, 1.0)
    if color == "red":
        return max(0.0, min(1.0, (r - max(g, b) + 64.0) / 128.0))
    if color == "green":
        return max(0.0, min(1.0, (g - max(r, b) + 64.0) / 128.0))
    if color == "blue":
        return max(0.0, min(1.0, (b - max(r, g) + 64.0) / 128.0))
    if color == "yellow":
        return max(0.0, min(1.0, ((r + g) / 2.0 - b + 64.0) / 128.0))
    if color == "purple":
        return max(0.0, min(1.0, ((r + b) / 2.0 - g + 64.0) / 128.0))
    if color == "orange":
        return max(0.0, min(1.0, (r + 0.5 * g - 1.5 * b + 64.0) / 192.0))
    if color == "white":
        return max(0.0, min(1.0, min(r, g, b) / 255.0))
    if color == "black":
        return max(0.0, min(1.0, 1.0 - max_channel / 255.0))
    return 0.5
