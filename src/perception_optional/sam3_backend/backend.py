from __future__ import annotations

import base64
import os
import sys
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image


class SAM3Backend:
    """Optional SAM3 backend.

    SAM3 currently has a dependency stack that is newer than this SVLR branch
    expects. This class supports two modes:
    - provider="http": call the isolated FastAPI worker in this folder;
    - provider="local": import sam3 lazily in the current interpreter.
    """

    def __init__(
        self,
        *,
        provider: str = "http",
        server_url: str = "http://127.0.0.1:7868",
        repo_path: str | None = None,
        score_threshold: float = 0.0,
        max_detections: int = 20,
        timeout: float = 120.0,
        device: str | None = None,
    ):
        self.provider = str(provider or "http").strip().lower()
        self.server_url = str(server_url or "http://127.0.0.1:7868").rstrip("/")
        self.score_threshold = float(score_threshold)
        self.max_detections = int(max_detections)
        self.timeout = float(timeout)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.repo_path = None
        if repo_path:
            repo_path = os.path.abspath(os.path.expanduser(repo_path))
            self.repo_path = Path(repo_path)
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
        self._processor = None
        if self.provider not in {"http", "local"}:
            raise ValueError("SAM3 provider must be 'http' or 'local'.")

    def predict(self, image_pil: Image.Image, prompt: str) -> dict[str, Any]:
        if self.provider == "http":
            return self._predict_http(image_pil, prompt)
        return self._predict_local(image_pil, prompt)

    def masks_from_boxes(
        self, image_pil: Image.Image, boxes: list[list[float]]
    ) -> list[np.ndarray]:
        if self.provider == "http":
            return self._segment_boxes_http(image_pil, boxes)
        return self._segment_boxes_local(image_pil, boxes)

    def _predict_http(self, image_pil: Image.Image, prompt: str) -> dict[str, Any]:
        payload = {
            "image_png_b64": self._image_to_b64(image_pil),
            "prompt": str(prompt),
            "score_threshold": self.score_threshold,
            "max_detections": self.max_detections,
        }
        response = requests.post(
            f"{self.server_url}/predict_text", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        return self._decode_response(response.json())

    def _segment_boxes_http(
        self, image_pil: Image.Image, boxes: list[list[float]]
    ) -> list[np.ndarray]:
        payload = {"image_png_b64": self._image_to_b64(image_pil), "boxes": boxes}
        response = requests.post(
            f"{self.server_url}/segment_boxes", json=payload, timeout=self.timeout
        )
        response.raise_for_status()
        data = response.json()
        masks = []
        for item in data.get("masks_npy_b64", []):
            masks.append(self._npy_from_b64(item).astype(np.uint8))
        return masks

    def _load_local_processor(self):
        if self._processor is not None:
            return self._processor
        try:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except Exception as exc:
            raise ImportError(
                "SAM3 is not importable in this environment. Use the HTTP worker "
                "in src/perception_optional/sam3_backend, or create a Python 3.12 "
                "SAM3 environment following Meta's SAM3 install instructions."
            ) from exc

        model = build_sam3_image_model()
        if hasattr(model, "to"):
            model = model.to(self.device)
        if hasattr(model, "eval"):
            model.eval()
        self._processor = Sam3Processor(model)
        return self._processor

    def _predict_local(self, image_pil: Image.Image, prompt: str) -> dict[str, Any]:
        processor = self._load_local_processor()
        with torch.inference_mode():
            state = processor.set_image(image_pil.convert("RGB"))
            output = processor.set_text_prompt(state=state, prompt=str(prompt))
        masks = self._to_numpy(output.get("masks"))
        boxes = self._to_numpy(output.get("boxes"))
        scores = self._to_numpy(output.get("scores"))
        return self._normalize_prediction(masks, boxes, scores, prompt)

    def _segment_boxes_local(
        self, image_pil: Image.Image, boxes: list[list[float]]
    ) -> list[np.ndarray]:
        processor = self._load_local_processor()
        state = processor.set_image(image_pil.convert("RGB"))
        box_methods = [
            "set_box_prompt",
            "set_boxes_prompt",
            "set_box_prompts",
            "set_visual_box_prompt",
        ]
        last_error = None
        for name in box_methods:
            method = getattr(processor, name, None)
            if method is None:
                continue
            try:
                with torch.inference_mode():
                    output = method(
                        state=state, boxes=np.asarray(boxes, dtype=np.float32)
                    )
                masks = self._to_numpy(output.get("masks"))
                if masks is None:
                    return []
                if masks.ndim == 4:
                    masks = masks.squeeze(1)
                return [(mask > 0).astype(np.uint8) * 255 for mask in masks]
            except Exception as exc:
                last_error = exc
        raise RuntimeError(
            "The installed SAM3 processor does not expose a supported box-prompt "
            f"method. Last error: {last_error}"
        )

    def _normalize_prediction(
        self, masks, boxes, scores, prompt: str
    ) -> dict[str, Any]:
        if masks is None or boxes is None:
            return {
                "masks": [],
                "boxes": np.empty((0, 4), dtype=np.float32),
                "scores": np.asarray([], dtype=np.float32),
                "labels": [],
            }
        masks = np.asarray(masks)
        if masks.ndim == 4:
            masks = masks.squeeze(1)
        masks = (masks > 0).astype(np.uint8) * 255
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(
            scores if scores is not None else np.ones(len(boxes)), dtype=np.float32
        ).reshape(-1)
        count = min(len(masks), len(boxes), len(scores), self.max_detections)
        keep = [
            idx for idx in range(count) if float(scores[idx]) >= self.score_threshold
        ]
        return {
            "masks": masks[keep],
            "boxes": boxes[keep],
            "scores": scores[keep],
            "labels": [prompt] * len(keep),
        }

    def _decode_response(self, data: dict[str, Any]) -> dict[str, Any]:
        masks = [
            self._npy_from_b64(item).astype(np.uint8)
            for item in data.get("masks_npy_b64", [])
        ]
        boxes = np.asarray(data.get("boxes", []), dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(data.get("scores", []), dtype=np.float32).reshape(-1)
        labels = list(data.get("labels", []))
        return {
            "masks": np.asarray(masks),
            "boxes": boxes,
            "scores": scores,
            "labels": labels,
        }

    @staticmethod
    def _to_numpy(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    @staticmethod
    def _image_to_b64(image_pil: Image.Image) -> str:
        buffer = BytesIO()
        image_pil.convert("RGB").save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _bytes_from_b64(value: str) -> BytesIO:
        return BytesIO(base64.b64decode(str(value).encode("ascii")))

    @staticmethod
    def _npy_to_b64(array) -> str:
        buffer = BytesIO()
        np.save(buffer, np.asarray(array), allow_pickle=False)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _npy_from_b64(value: str):
        raw = base64.b64decode(str(value).encode("ascii"))
        return np.load(BytesIO(raw), allow_pickle=False)
