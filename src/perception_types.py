from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class VisualReference:
    """One object reference emitted by the VLM and consumed by perception."""

    entity: Any
    raw_name: str
    norm_name: str
    class_label: str
    canonical_prompt: str
    prompt_variants: list[str] = field(default_factory=list)
    spatial: str | None = None
    color: str | None = None

    @property
    def group_key(self) -> str:
        return self.canonical_prompt or self.class_label or self.norm_name


@dataclass
class DetectionCandidate:
    """A backend-produced 2D detection before it is bound to an Entity."""

    source_id: str
    backend: str
    prompt: str
    label: str
    score: float
    bbox: list[float]
    center: tuple[float, float]
    mask: np.ndarray | None = None
    # Optional pre-cleaning observation retained only for geometric analysis.
    # The actionable/entity mask remains ``mask``; this field prevents a
    # depth-consistency filter from erasing a real raised surface before an
    # affordance detector has inspected the complete detector observation.
    geometry_mask: np.ndarray | None = None
    area: float = 0.0
    mean_rgb: np.ndarray | None = None
    label_meta: VisualReference | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def debug_dict(self) -> dict[str, Any]:
        mean_rgb = None
        if self.mean_rgb is not None:
            mean_rgb = [
                float(value) for value in np.asarray(self.mean_rgb).reshape(-1)[:3]
            ]
        mask_pixels = None
        if self.mask is not None:
            mask_pixels = int(np.count_nonzero(np.asarray(self.mask) > 127))
        return {
            "backend": self.backend,
            "source_id": self.source_id,
            "prompt": self.prompt,
            "label": self.label,
            "score": float(self.score),
            "bbox": [float(value) for value in self.bbox],
            "center": [float(self.center[0]), float(self.center[1])],
            "area": float(self.area),
            "mask_pixels": mask_pixels,
            "mean_rgb": mean_rgb,
            "metadata": self.metadata,
        }


@dataclass
class AssignedDetection:
    """A unique binding between one VLM reference and one detection candidate."""

    reference: VisualReference
    candidate: DetectionCandidate
    score: float
