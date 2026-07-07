from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch


class SAM2BoxMasker:
    """Turn pixel-space boxes into SAM2 masks without importing SAM2 at module import."""

    def __init__(
        self,
        *,
        repo_path: str | None = None,
        sam2_checkpoint: str | None = None,
        sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str | None = None,
        multimask_output: bool = False,
    ):
        if repo_path:
            repo_path = os.path.abspath(os.path.expanduser(repo_path))
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
        self.repo_path = Path(repo_path).resolve() if repo_path else None
        self.sam2_checkpoint = self._resolve_path(sam2_checkpoint)
        self.sam2_config = sam2_config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.multimask_output = bool(multimask_output)
        self._predictor = None

    def _resolve_path(self, value):
        if not value:
            return None
        path = Path(os.path.expanduser(value))
        if not path.is_absolute() and self.repo_path is not None:
            path = self.repo_path / path
        return str(path)

    def _load(self):
        if self._predictor is not None:
            return self._predictor
        if not self.sam2_checkpoint or not os.path.exists(self.sam2_checkpoint):
            raise FileNotFoundError(
                "SAM2 box masking needs --grounded-sam2-sam2-checkpoint "
                "or a valid sam2_checkpoint in the optional backend config."
            )
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except Exception as exc:
            raise ImportError(
                "Could not import SAM2. Install Grounded-SAM-2/SAM2 in this "
                "environment or use a SAM3 HTTP mask backend."
            ) from exc

        if self.device.startswith("cuda") and torch.cuda.is_available():
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        model = build_sam2(self.sam2_config, self.sam2_checkpoint, device=self.device)
        self._predictor = SAM2ImagePredictor(model)
        return self._predictor

    def masks_from_boxes(self, image_pil, boxes: list[list[float]]) -> list[np.ndarray]:
        if not boxes:
            return []
        predictor = self._load()
        image_np = np.asarray(image_pil.convert("RGB")).copy()
        input_boxes = np.asarray(boxes, dtype=np.float32)
        predictor.set_image(image_np)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            masks, sam_scores, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_boxes,
                multimask_output=self.multimask_output,
            )
        if masks.ndim == 4:
            if self.multimask_output:
                best = np.argmax(sam_scores, axis=1)
                masks = masks[np.arange(masks.shape[0]), best]
            else:
                masks = masks.squeeze(1)
        return [(mask.astype(np.uint8) * 255) for mask in masks]
