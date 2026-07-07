from __future__ import annotations

import textwrap

import cv2 as cv
import numpy as np

from src.perception_geometry import resize_mask_to_shape


class PerceptionOverlayRenderer:
    """Render masks, boxes, labels, scores, and robot positions on RGB frames."""

    COLORS_BGR = [
        (0, 255, 255),
        (255, 80, 80),
        (80, 220, 120),
        (220, 120, 255),
        (255, 180, 60),
        (80, 180, 255),
        (180, 255, 80),
        (255, 100, 180),
    ]

    def __init__(self, mask_opacity: float = 0.28):
        self.mask_opacity = float(mask_opacity)

    def render(self, original_rgb, entities) -> np.ndarray:
        frame_rgb = np.asarray(original_rgb).copy()
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
            raise ValueError("Perception overlay expects an RGB HxWx3 frame")
        if frame_rgb.dtype != np.uint8:
            frame_rgb = np.clip(frame_rgb, 0, 255).astype(np.uint8)

        frame = cv.cvtColor(frame_rgb, cv.COLOR_RGB2BGR)
        overlay = frame.copy()
        entity_list = [entity for entity in entities or [] if getattr(entity, "found", False)]

        for idx, entity in enumerate(entity_list):
            mask = getattr(entity, "mask", None)
            if mask is None:
                continue
            mask = resize_mask_to_shape(mask, frame.shape)
            if mask is None:
                continue
            color = self.COLORS_BGR[idx % len(self.COLORS_BGR)]
            color_img = np.zeros_like(frame, dtype=np.uint8)
            color_img[:, :] = color
            mask_bool = mask > 127
            overlay = np.where(mask_bool[..., None], color_img, overlay)

        blended = cv.addWeighted(frame, 1.0 - self.mask_opacity, overlay, self.mask_opacity, 0)

        for idx, entity in enumerate(entity_list):
            bbox = getattr(entity, "bbox", None)
            center = getattr(entity, "pixel_pos", None)
            if bbox is None or center is None:
                continue
            color = self.COLORS_BGR[idx % len(self.COLORS_BGR)]
            x0, y0, x1, y1 = [int(round(float(value))) for value in bbox]
            x, y = [int(round(float(value))) for value in center[:2]]
            cv.rectangle(blended, (x0, y0), (x1, y1), color, 2)
            cv.circle(blended, (x, y), 5, (0, 0, 255), -1)
            self._draw_label(blended, entity, x, y, color)

        return cv.cvtColor(blended, cv.COLOR_BGR2RGB)

    def _draw_label(self, image_bgr, entity, x: int, y: int, color):
        score = getattr(entity, "detection_score", None)
        label = str(getattr(entity, "name", "object"))
        if score is not None:
            label = f"{label} {float(score):.2f}"

        lines = [label]
        robot_coord = getattr(entity, "robot_frame_pos", None)
        if robot_coord is not None:
            lines.append(
                f"xyz=({robot_coord[0] * 1000:.0f}, {robot_coord[1] * 1000:.0f}, {robot_coord[2] * 1000:.0f})mm"
            )
        distance_m = getattr(entity, "distance_m", None)
        if getattr(entity, "distance_valid", False) and distance_m is not None:
            lines.append(f"d={float(distance_m):.2f}m")

        wrapped = []
        for line in lines:
            wrapped.extend(textwrap.wrap(line, width=34) or [line])

        font = cv.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1
        line_h = 16
        pad = 4
        sizes = [cv.getTextSize(line, font, font_scale, thickness)[0] for line in wrapped]
        width = max((size[0] for size in sizes), default=1) + 2 * pad
        height = line_h * len(wrapped) + 2 * pad

        x_text = min(max(0, x + 8), max(0, image_bgr.shape[1] - width - 1))
        y_text = min(max(height + 1, y - 8), max(height + 1, image_bgr.shape[0] - 1))
        top_left = (x_text, y_text - height)
        bottom_right = (x_text + width, y_text)
        cv.rectangle(image_bgr, top_left, bottom_right, (0, 0, 0), -1)
        cv.rectangle(image_bgr, top_left, bottom_right, color, 1)

        for idx, line in enumerate(wrapped):
            y_line = top_left[1] + pad + (idx + 1) * line_h - 4
            cv.putText(
                image_bgr,
                line,
                (x_text + pad, y_line),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv.LINE_AA,
            )
