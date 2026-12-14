from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable
from io import BytesIO
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image


class LocateAnythingBackend:
    """Optional LocateAnything bbox backend with pluggable mask generation.

    LocateAnything returns visual-grounding coordinates. This adapter keeps it
    out of SVLR's default import path and converts those boxes into the same
    detection shape used by Qwen3-VL bbox grounding.
    """

    def __init__(
        self,
        *,
        provider: str = "http",
        server_url: str = "http://127.0.0.1:7869",
        model: str = "nvidia/LocateAnything-3B",
        generation_mode: str = "hybrid",
        temperature: float = 0.0,
        max_new_tokens: int = 256,
        timeout: float = 120.0,
        mask_backend: str = "sam2",
        sam2_repo_path: str | None = None,
        sam2_checkpoint: str | None = None,
        sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        sam3_provider: str = "http",
        sam3_server_url: str = "http://127.0.0.1:7868",
        sam3_repo_path: str | None = None,
        sam3_timeout: float = 120.0,
        sam3_score_threshold: float = 0.0,
        sam3_max_detections: int = 20,
        device: str | None = None,
        max_boxes_per_reference: int = 3,
    ):
        self.provider = str(provider or "http").strip().lower()
        self.server_url = str(server_url or "http://127.0.0.1:7869").rstrip("/")
        self.model = str(model or "nvidia/LocateAnything-3B").strip()
        self.generation_mode = str(generation_mode or "hybrid").strip().lower()
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.timeout = float(timeout)
        self.mask_backend = (
            str(mask_backend or "sam2").strip().lower().replace("-", "_")
        )
        self.sam2_repo_path = sam2_repo_path
        self.sam2_checkpoint = sam2_checkpoint
        self.sam2_config = sam2_config
        self.sam3_provider = sam3_provider
        self.sam3_server_url = sam3_server_url
        self.sam3_repo_path = sam3_repo_path
        self.sam3_timeout = float(sam3_timeout)
        self.sam3_score_threshold = float(sam3_score_threshold)
        self.sam3_max_detections = int(sam3_max_detections)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_boxes_per_reference = max(1, int(max_boxes_per_reference))
        self._model = None
        self._tokenizer = None
        self._processor = None
        self._masker = None

        if self.provider not in {"http", "local"}:
            raise ValueError("LocateAnything provider must be 'http' or 'local'.")
        if self.mask_backend not in {"none", "sam2", "sam3"}:
            raise ValueError(
                "LocateAnything mask_backend must be 'none', 'sam2', or 'sam3'."
            )

    def predict_references(
        self,
        image_pil: Image.Image,
        references: list[str],
        candidate_objects: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        refs = [str(item).strip() for item in references if str(item).strip()]
        if not refs:
            return {"detections": [], "raw_response": ""}
        if self.provider == "http":
            return self._predict_http(image_pil, refs, list(candidate_objects or []))
        return self._predict_local(image_pil, refs, list(candidate_objects or []))

    def _predict_http(
        self,
        image_pil: Image.Image,
        references: list[str],
        candidate_objects: list[str],
    ) -> dict[str, Any]:
        payload = {
            "image_png_b64": self._image_to_b64(image_pil),
            "references": references,
            "candidate_objects": candidate_objects,
            "mask_backend": self.mask_backend,
            "max_boxes_per_reference": self.max_boxes_per_reference,
        }
        response = requests.post(
            f"{self.server_url}/ground_references",
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        return self._decode_response(response.json())

    def _predict_local(
        self,
        image_pil: Image.Image,
        references: list[str],
        candidate_objects: list[str],
    ) -> dict[str, Any]:
        detections: list[dict[str, Any]] = []
        raw_parts = []
        image = image_pil.convert("RGB")
        for ref in references:
            prompt = self._build_prompt(ref, candidate_objects)
            text = self._generate_local(image, prompt)
            raw_parts.append(f"{ref}: {text}")
            boxes = self._parse_boxes(text, image.size)[: self.max_boxes_per_reference]
            for idx, bbox in enumerate(boxes):
                detections.append(
                    {
                        "name": ref,
                        "bbox": bbox,
                        "score": 1.0,
                        "mask": None,
                        "raw": {"reference": ref, "box_index": idx, "response": text},
                    }
                )
        self._attach_masks(image, detections)
        return {"detections": detections, "raw_response": "\n".join(raw_parts)}

    def _load_local(self):
        if self._model is not None:
            return self._model, self._tokenizer, self._processor
        try:
            from transformers import AutoModel, AutoProcessor, AutoTokenizer
        except Exception as exc:
            raise ImportError(
                "LocateAnything is not importable in this environment. Use the "
                "HTTP worker in src/perception_optional/locate_anything_backend "
                "or create a separate LocateAnything environment."
            ) from exc

        kwargs = {"trust_remote_code": True}
        self._tokenizer = AutoTokenizer.from_pretrained(self.model, **kwargs)
        self._processor = AutoProcessor.from_pretrained(self.model, **kwargs)
        dtype = (
            torch.float16
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else None
        )
        model_kwargs = dict(kwargs)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype
        self._model = AutoModel.from_pretrained(self.model, **model_kwargs)
        if hasattr(self._model, "to"):
            self._model = self._model.to(self.device)
        if hasattr(self._model, "eval"):
            self._model.eval()
        return self._model, self._tokenizer, self._processor

    def _generate_local(self, image: Image.Image, prompt: str) -> str:
        model, tokenizer, processor = self._load_local()
        inputs = self._build_inputs(processor, image, prompt)
        inputs = self._move_inputs_to_device(inputs)
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0.0,
            "use_cache": True,
            "tokenizer": tokenizer,
        }
        if self.temperature > 0.0:
            generation_kwargs["temperature"] = self.temperature
        if self.generation_mode:
            generation_kwargs["generation_mode"] = self.generation_mode

        with torch.inference_mode():
            try:
                output_ids = model.generate(**inputs, **generation_kwargs)
            except TypeError:
                generation_kwargs.pop("generation_mode", None)
                output_ids = model.generate(**inputs, **generation_kwargs)

        return self._decode_generation_output(output_ids, tokenizer)

    def _build_inputs(self, processor, image: Image.Image, prompt: str):
        # NVIDIA's LocateAnything processor does not take PIL images embedded in
        # chat-template content. It expects an <image-N> placeholder in the text
        # and the corresponding images as a separate list.
        text = self._ensure_image_placeholder(prompt)
        return processor(text=[text], images=[image], return_tensors="pt")

    @staticmethod
    def _decode_generation_output(output_ids, tokenizer) -> str:
        if isinstance(output_ids, str):
            return output_ids
        if isinstance(output_ids, (list, tuple)):
            if output_ids and isinstance(output_ids[0], str):
                return output_ids[0]
            output_ids = output_ids[0]
        if hasattr(output_ids, "detach"):
            output_ids = output_ids.detach().cpu()
        if hasattr(tokenizer, "batch_decode") and getattr(output_ids, "ndim", 1) > 1:
            return str(tokenizer.batch_decode(output_ids, skip_special_tokens=False)[0])
        return str(tokenizer.decode(output_ids, skip_special_tokens=False))

    @staticmethod
    def _ensure_image_placeholder(prompt: str) -> str:
        text = str(prompt or "").strip()
        if re.search(r"<\s*image\s*-\s*\d+\s*>", text, flags=re.I):
            return text
        return f"<image-1>\n{text}" if text else "<image-1>"

    def _move_inputs_to_device(self, inputs):
        if hasattr(inputs, "to"):
            return inputs.to(self.device)
        moved = {}
        for key, value in dict(inputs).items():
            if hasattr(value, "to"):
                moved[key] = value.to(self.device)
            else:
                moved[key] = value
        return moved

    def _build_prompt(self, reference: str, candidate_objects: list[str]) -> str:
        candidate_text = ""
        if candidate_objects:
            candidate_text = "\nAllowed broad object labels: " + ", ".join(
                str(item).strip() for item in candidate_objects if str(item).strip()
            )
        return (
            "Locate exactly one visible object matching this reference. "
            "Return only the LocateAnything coordinate tokens for the tight 2D "
            "bounding box in <x1><y1><x2><y2> format, using normalized "
            f"coordinates from 0 to 1000.\nReference: {reference}{candidate_text}"
        )

    def _attach_masks(
        self, image_pil: Image.Image, detections: list[dict[str, Any]]
    ) -> None:
        if self.mask_backend == "none" or not detections:
            return
        boxes = [det["bbox"] for det in detections]
        masks = self._masks_from_boxes(image_pil, boxes)
        for det, mask in zip(detections, masks, strict=False):
            det["mask"] = mask

    def _masks_from_boxes(
        self, image_pil: Image.Image, boxes: list[list[float]]
    ) -> list[np.ndarray]:
        if self.mask_backend == "sam2":
            if self._masker is None:
                from src.perception_optional.box_masking.sam2_box_masker import (
                    SAM2BoxMasker,
                )

                self._masker = SAM2BoxMasker(
                    repo_path=self.sam2_repo_path,
                    sam2_checkpoint=self.sam2_checkpoint,
                    sam2_config=self.sam2_config,
                    device=self.device,
                )
            return self._masker.masks_from_boxes(image_pil, boxes)
        if self.mask_backend == "sam3":
            if self._masker is None:
                from src.perception_optional.sam3_backend.backend import SAM3Backend

                self._masker = SAM3Backend(
                    provider=self.sam3_provider,
                    server_url=self.sam3_server_url,
                    repo_path=self.sam3_repo_path,
                    score_threshold=self.sam3_score_threshold,
                    max_detections=self.sam3_max_detections,
                    timeout=self.sam3_timeout,
                    device=self.device,
                )
            return self._masker.masks_from_boxes(image_pil, boxes)
        return []

    @staticmethod
    def _parse_boxes(text: str, image_size: tuple[int, int]) -> list[list[float]]:
        width, height = image_size
        boxes = []
        boxes.extend(LocateAnythingBackend._parse_token_boxes(text, width, height))
        if not boxes:
            boxes.extend(LocateAnythingBackend._parse_json_boxes(text, width, height))
        deduped = []
        seen = set()
        for box in boxes:
            x0, y0, x1, y1 = LocateAnythingBackend._sanitize_box(box, width, height)
            key = tuple(round(value, 2) for value in (x0, y0, x1, y1))
            if x1 <= x0 or y1 <= y0 or key in seen:
                continue
            seen.add(key)
            deduped.append([x0, y0, x1, y1])
        return deduped

    @staticmethod
    def _parse_token_boxes(text: str, width: int, height: int) -> list[list[float]]:
        pattern = re.compile(
            r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
            r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
            r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>\s*"
            r"<\s*([0-9]+(?:\.[0-9]+)?)\s*>"
        )
        boxes = []
        for match in pattern.finditer(str(text or "")):
            boxes.append(
                LocateAnythingBackend._scale_box(
                    [float(v) for v in match.groups()], width, height
                )
            )
        return boxes

    @staticmethod
    def _parse_json_boxes(text: str, width: int, height: int) -> list[list[float]]:
        raw = str(text or "").strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, flags=re.I | re.S)
        if fenced:
            raw = fenced.group(1).strip()
        start_candidates = [idx for idx in (raw.find("["), raw.find("{")) if idx >= 0]
        if not start_candidates:
            return []
        start = min(start_candidates)
        end = max(raw.rfind("]"), raw.rfind("}"))
        if end <= start:
            return []
        try:
            payload = json.loads(raw[start : end + 1])
        except Exception:
            return []
        items = payload if isinstance(payload, list) else [payload]
        boxes = []
        for item in items:
            if not isinstance(item, dict):
                continue
            bbox = item.get("bbox") or item.get("bbox_2d") or item.get("box")
            if isinstance(bbox, dict):
                bbox = [bbox.get(key) for key in ("x1", "y1", "x2", "y2")]
            if bbox is None:
                continue
            try:
                values = [float(value) for value in list(bbox)[:4]]
            except Exception:
                continue
            boxes.append(LocateAnythingBackend._scale_box(values, width, height))
        return boxes

    @staticmethod
    def _scale_box(box: list[float], width: int, height: int) -> list[float]:
        values = [float(value) for value in box[:4]]
        if max(values) <= 1000.0 and (width != 1000 or height != 1000):
            values = [
                values[0] * float(width) / 1000.0,
                values[1] * float(height) / 1000.0,
                values[2] * float(width) / 1000.0,
                values[3] * float(height) / 1000.0,
            ]
        return values

    @staticmethod
    def _sanitize_box(
        box: list[float], width: int, height: int
    ) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = [float(value) for value in box[:4]]
        x0, x1 = sorted((x0, x1))
        y0, y1 = sorted((y0, y1))
        x0 = float(np.clip(x0, 0, max(0, width - 1)))
        x1 = float(np.clip(x1, 0, width))
        y0 = float(np.clip(y0, 0, max(0, height - 1)))
        y1 = float(np.clip(y1, 0, height))
        return x0, y0, x1, y1

    def _decode_response(self, data: dict[str, Any]) -> dict[str, Any]:
        detections = []
        for item in data.get("detections", []):
            det = dict(item)
            mask_b64 = det.pop("mask_npy_b64", None)
            det["mask"] = (
                self._npy_from_b64(mask_b64).astype(np.uint8) if mask_b64 else None
            )
            detections.append(det)
        return {"detections": detections, "raw_response": data.get("raw_response", "")}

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
