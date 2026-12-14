"""Optional Grounded-SAM-2 segmentation backend for SVLR.

This module intentionally keeps Grounded-SAM-2 out of the import path until the
backend is selected. RMBench selects it by default through the ``auto`` backend,
while other robot profiles can still use LangSAM or any other configured
backend.

Expected external setup:
  - clone https://github.com/IDEA-Research/Grounded-SAM-2
  - install it with ``pip install -e .`` and
    ``pip install --no-build-isolation -e grounding_dino``
  - download SAM2 and GroundingDINO checkpoints
"""

from __future__ import annotations

import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.ops import box_convert


class GroundedSAM2Backend:
    """Text-prompted detection with GroundingDINO followed by SAM2 masks.

    The API is deliberately similar to the subset of LangSAM used in
    ``Perception.segmentation``: call ``predict(image_pil, prompt)`` and get a
    dict containing ``masks`` and ``scores``.
    """

    def __init__(
        self,
        repo_path: str | None = None,
        sam2_checkpoint: str | None = None,
        sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        grounding_dino_config: str | None = None,
        grounding_dino_checkpoint: str | None = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        device: str | None = None,
        multimask_output: bool = False,
    ):
        repo_path = self._choose_repo_path(repo_path)
        if repo_path:
            repo_path = os.path.abspath(os.path.expanduser(repo_path))
            # Grounded-SAM-2 has two import roots in practice:
            #   - repo root for sam2 and the optional grounding_dino package root
            #   - repo/grounding_dino for the installed groundingdino package
            # Keep both importable so local editable installs and plain PYTHONPATH
            # usage work the same way.
            for import_path in (repo_path, os.path.join(repo_path, "grounding_dino")):
                if import_path not in sys.path:
                    sys.path.insert(0, import_path)

        self.repo_path = Path(repo_path).resolve() if repo_path else None
        self.sam2_checkpoint = self._resolve_checkpoint_path(
            sam2_checkpoint,
            "SVLR_SAM2_CHECKPOINT",
            "checkpoints/sam2.1_hiera_large.pt",
        )
        self.sam2_config = os.environ.get("SVLR_SAM2_CONFIG", sam2_config)
        self.grounding_dino_config = self._resolve_checkpoint_path(
            grounding_dino_config,
            "SVLR_GROUNDING_DINO_CONFIG",
            "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py",
        )
        self.grounding_dino_checkpoint = self._resolve_checkpoint_path(
            grounding_dino_checkpoint,
            "SVLR_GROUNDING_DINO_CHECKPOINT",
            "gdino_checkpoints/groundingdino_swint_ogc.pth",
        )
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.multimask_output = bool(multimask_output)

        self._validate_paths()
        self._load_models()

    # Checkout bundled with this repository and installed editable by pixi
    # (see the sam-2/groundingdino pypi-dependencies). Used when no explicit
    # path is configured, so ``--simulation`` finds the same weights RMBench
    # runs against without any environment setup.
    BUNDLED_REPO_PATH = (
        Path(__file__).resolve().parents[1] / "third_party" / "Grounded-SAM-2"
    )

    @classmethod
    def _choose_repo_path(cls, repo_path: str | None) -> str | None:
        for value, require_exists in [
            (repo_path, False),
            (os.environ.get("SVLR_GROUNDED_SAM2_REPO"), False),
            (cls.BUNDLED_REPO_PATH, True),
            ("~/Documents/Grounded-SAM-2", True),
        ]:
            if not value:
                continue
            path = Path(os.path.expanduser(str(value)))
            if not require_exists or path.exists():
                return str(path)
        return None

    def _resolve_path(self, path_value: str | None) -> str | None:
        if not path_value:
            return None
        path = Path(os.path.expanduser(path_value))
        if not path.is_absolute() and self.repo_path is not None:
            path = self.repo_path / path
        return str(path)

    def _resolve_checkpoint_path(
        self,
        configured_path: str | None,
        env_name: str,
        default_relative_path: str,
    ) -> str | None:
        path = self._resolve_path(configured_path or os.environ.get(env_name))
        if path:
            return path
        if self.repo_path is None:
            return None
        default_path = self.repo_path / default_relative_path
        return str(default_path) if default_path.exists() else None

    def _validate_paths(self) -> None:
        missing = []
        for name, value in [
            ("sam2_checkpoint", self.sam2_checkpoint),
            ("grounding_dino_config", self.grounding_dino_config),
            ("grounding_dino_checkpoint", self.grounding_dino_checkpoint),
        ]:
            if not value:
                missing.append(name)
            elif not os.path.exists(value):
                missing.append(f"{name}={value}")
        if missing:
            raise FileNotFoundError(
                "Grounded-SAM-2 backend is missing required paths: "
                + ", ".join(missing)
            )

    def _load_models(self) -> None:
        try:
            from grounding_dino.groundingdino.util.inference import (
                load_image,
                load_model,
                predict,
            )
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except Exception as exc:  # pragma: no cover - depends on external repo
            raise ImportError(
                "Could not import Grounded-SAM-2/SAM2/GroundingDINO. "
                "Clone IDEA-Research/Grounded-SAM-2, install it editable, and "
                "pass --grounded-sam2-repo-path if it is not on PYTHONPATH."
            ) from exc

        self._load_image = load_image
        self._predict_grounding_dino = predict

        if self.device.startswith("cuda") and torch.cuda.is_available():
            # Same optimization recommended by the Grounded-SAM-2 demos for
            # Ampere+ GPUs. Safe no-op on older GPUs.
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        sam2_model = build_sam2(
            self.sam2_config,
            self.sam2_checkpoint,
            device=self.device,
        )
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)
        self.grounding_model = load_model(
            model_config_path=self.grounding_dino_config,
            model_checkpoint_path=self.grounding_dino_checkpoint,
            device=self.device,
        )

    @staticmethod
    def _normalize_prompt(prompt: str) -> str:
        text = " ".join(str(prompt or "").strip().lower().split())
        if text and not text.endswith("."):
            text += "."
        return text

    @staticmethod
    def _save_temp_image(image_pil: Image.Image) -> str:
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp.close()
        image_pil.convert("RGB").save(tmp.name)
        return tmp.name

    def predict(
        self, image_pil: Image.Image | list[Image.Image], prompt: str | list[str]
    ) -> dict[str, Any] | list[dict[str, Any]]:
        """Run Grounded-SAM-2.

        Supports both the native single-image call and the LangSAM-style
        ``predict([image], [prompt])`` call used by the existing SVLR code.
        """
        if isinstance(image_pil, (list, tuple)):
            prompts = (
                list(prompt)
                if isinstance(prompt, (list, tuple))
                else [prompt] * len(image_pil)
            )
            return [
                self.predict(img, pr)
                for img, pr in zip(image_pil, prompts, strict=False)
            ]

        text = self._normalize_prompt(str(prompt))
        if not text:
            return {
                "masks": [],
                "scores": np.asarray([], dtype=np.float32),
                "boxes": [],
            }

        image_path = self._save_temp_image(image_pil)
        try:
            image_source, image_tensor = self._load_image(image_path)
            image_source = np.asarray(image_source).copy()
        finally:
            try:
                os.remove(image_path)
            except OSError:
                pass

        with torch.inference_mode():
            boxes, confidences, labels = self._predict_grounding_dino(
                model=self.grounding_model,
                image=image_tensor,
                caption=text,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                device=self.device,
            )

            if boxes is None or len(boxes) == 0:
                return {
                    "masks": [],
                    "scores": np.asarray([], dtype=np.float32),
                    "boxes": np.empty((0, 4), dtype=np.float32),
                    "labels": [],
                }

            h, w, _ = image_source.shape
            boxes_xyxy = boxes * torch.tensor([w, h, w, h], device=boxes.device)
            boxes_xyxy = box_convert(boxes=boxes_xyxy, in_fmt="cxcywh", out_fmt="xyxy")
            input_boxes = boxes_xyxy.detach().cpu().numpy()

            self.sam2_predictor.set_image(image_source)

            autocast_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if self.device.startswith("cuda") and torch.cuda.is_available()
                else nullcontext()
            )
            with autocast_ctx:
                masks, sam_scores, _ = self.sam2_predictor.predict(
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

        masks = masks.astype(np.uint8) * 255
        grounding_scores = confidences.detach().cpu().numpy().astype(np.float32)

        return {
            "masks": masks,
            "scores": grounding_scores,
            "boxes": input_boxes.astype(np.float32),
            "labels": list(labels),
        }
