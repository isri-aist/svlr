from __future__ import annotations

import cv2 as cv
import numpy as np

from src.perception_geometry import resize_mask_to_shape


class PerceptionOverlayRenderer:
    """Render masks, boxes, centers, and compact labels on RGB frames."""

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
        self.font = cv.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.36
        self.font_thickness = 1
        self.label_pad_x = 5
        self.label_pad_y = 3
        self.label_gap = 4
        self.max_label_chars = 24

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
            x0, y0 = self._clamp_point(x0, y0, blended.shape)
            x1, y1 = self._clamp_point(x1, y1, blended.shape)
            x, y = self._clamp_point(x, y, blended.shape)
            cv.rectangle(blended, (x0, y0), (x1, y1), color, 2)
            cv.circle(blended, (x, y), 4, (0, 0, 255), -1)

        used_label_rects = []
        for idx, entity in enumerate(entity_list):
            bbox = getattr(entity, "bbox", None)
            center = getattr(entity, "pixel_pos", None)
            if bbox is None or center is None:
                continue
            color = self.COLORS_BGR[idx % len(self.COLORS_BGR)]
            x0, y0, x1, y1 = [int(round(float(value))) for value in bbox]
            x, y = [int(round(float(value))) for value in center[:2]]
            x0, y0 = self._clamp_point(x0, y0, blended.shape)
            x1, y1 = self._clamp_point(x1, y1, blended.shape)
            x, y = self._clamp_point(x, y, blended.shape)
            label = self._label_text(entity, idx + 1)
            rect = self._choose_label_rect(
                image_shape=blended.shape,
                label_size=self._label_size(label),
                bbox=(x0, y0, x1, y1),
                center=(x, y),
                used_rects=used_label_rects,
            )
            self._draw_label_box(blended, label, rect, color)
            used_label_rects.append(rect)

        return cv.cvtColor(blended, cv.COLOR_BGR2RGB)

    @staticmethod
    def _clamp_point(x: int, y: int, image_shape):
        h, w = image_shape[:2]
        return min(max(int(x), 0), max(w - 1, 0)), min(max(int(y), 0), max(h - 1, 0))

    @staticmethod
    def _rect_overlap_area(a, b) -> int:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        overlap_w = max(0, min(ax1, bx1) - max(ax0, bx0))
        overlap_h = max(0, min(ay1, by1) - max(ay0, by0))
        return int(overlap_w * overlap_h)

    @staticmethod
    def _clamp_rect(x0: int, y0: int, width: int, height: int, image_shape):
        h, w = image_shape[:2]
        x0 = min(max(int(x0), 0), max(w - width - 1, 0))
        y0 = min(max(int(y0), 0), max(h - height - 1, 0))
        return (x0, y0, x0 + int(width), y0 + int(height))

    def _label_text(self, entity, index: int) -> str:
        score = getattr(entity, "detection_score", None)
        label = " ".join(str(getattr(entity, "name", "object")).split())
        if len(label) > self.max_label_chars:
            label = label[: self.max_label_chars - 3].rstrip() + "..."
        label = f"{index}. {label}"
        if score is not None:
            label = f"{label} {float(score):.2f}"
        return label

    def _label_size(self, label: str) -> tuple[int, int]:
        text_w, text_h = cv.getTextSize(
            label,
            self.font,
            self.font_scale,
            self.font_thickness,
        )[0]
        width = text_w + 2 * self.label_pad_x + 5
        height = text_h + 2 * self.label_pad_y + 3
        return int(width), int(height)

    def _choose_label_rect(
        self,
        *,
        image_shape,
        label_size: tuple[int, int],
        bbox: tuple[int, int, int, int],
        center: tuple[int, int],
        used_rects,
    ):
        width, height = label_size
        x0, y0, x1, y1 = bbox
        cx, cy = center
        gap = self.label_gap
        candidates = [
            (x0, y0 - height - gap),
            (x1 - width, y0 - height - gap),
            (x0, y1 + gap),
            (x1 - width, y1 + gap),
            (x1 + gap, y0),
            (x0 - width - gap, y0),
            (cx - width // 2, cy - height - 2 * gap),
            (cx - width // 2, cy + 2 * gap),
            (gap, gap),
        ]

        candidate_rects = [
            self._clamp_rect(x, y, width, height, image_shape)
            for x, y in candidates
        ]
        seen = set()
        unique_rects = []
        for rect in candidate_rects:
            if rect in seen:
                continue
            unique_rects.append(rect)
            seen.add(rect)
        candidate_rects = unique_rects

        for rect in candidate_rects:
            if all(self._rect_overlap_area(rect, used) == 0 for used in used_rects):
                return rect

        def rect_penalty(rect):
            overlap = sum(self._rect_overlap_area(rect, used) for used in used_rects)
            dx = rect[0] - x0
            dy = rect[1] - y0
            return overlap * 1000 + dx * dx + dy * dy

        return min(candidate_rects, key=rect_penalty)

    def _draw_label_box(self, image_bgr, label: str, rect, color):
        x0, y0, x1, y1 = rect
        if x1 <= x0 or y1 <= y0:
            return

        roi = image_bgr[y0:y1, x0:x1]
        if roi.size:
            bg = np.zeros_like(roi, dtype=np.uint8)
            bg[:, :] = (24, 24, 24)
            cv.addWeighted(roi, 0.18, bg, 0.82, 0, dst=roi)

        cv.rectangle(image_bgr, (x0, y0), (x1, y1), color, 1)
        cv.rectangle(image_bgr, (x0, y0), (min(x0 + 4, x1), y1), color, -1)

        text_y = y0 + self.label_pad_y + cv.getTextSize(
            label,
            self.font,
            self.font_scale,
            self.font_thickness,
        )[0][1]
        cv.putText(
            image_bgr,
            label,
            (x0 + self.label_pad_x + 4, text_y),
            self.font,
            self.font_scale,
            (255, 255, 255),
            self.font_thickness,
            cv.LINE_AA,
        )
