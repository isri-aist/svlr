"""Qwen3-VL bbox -> SAM mask backend for SVLR.

This backend asks a VLM with grounding ability (tested target: Qwen3-VL via
Ollama) to return 2D boxes for the currently visible SVLR entity names. SAM2/SAM3
then converts those boxes into masks, after which the normal SVLR RGB-D/world
XYZ position estimation path builds Entity objects.

It deliberately does not import HuggingFace Qwen3-VL locally. Running Qwen3-VL
inside the same SVLR environment can conflict with the older transformers
version required by local GroundingDINO. The first supported provider is the
Ollama HTTP API, so Qwen3-VL can live outside the SVLR Python environment.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from collections.abc import Iterable
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests
import torch
from PIL import Image


class Qwen3VLBBoxSAM2Backend:
    """Use Qwen3-VL for bbox grounding and SAM2/SAM3 for masks.

    Public API used by Perception:
        predict(image_pil, references, candidate_objects=None) -> dict

    Returned dict:
        {
          "detections": [
             {"name": str, "bbox": [x0,y0,x1,y1], "score": float,
              "mask": HxW uint8, "raw": dict}, ...
          ],
          "raw_response": str,
        }
    """

    def __init__(
        self,
        repo_path: str | None = None,
        sam2_checkpoint: str | None = None,
        sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        provider: str = "ollama",
        model: str = "qwen3-vl",
        ollama_url: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        temperature: float = 0.0,
        coordinate_mode: str = "qwen_relative_1000",
        mask_backend: str = "sam2",
        sam3_provider: str = "http",
        sam3_server_url: str = "http://127.0.0.1:7868",
        sam3_repo_path: str | None = None,
        sam3_timeout: float = 120.0,
        sam3_score_threshold: float = 0.0,
        sam3_max_detections: int = 20,
        device: str | None = None,
        multimask_output: bool = False,
    ):
        self.provider = str(provider or "ollama").strip().lower()
        self.model = str(model or "qwen3-vl").strip()
        self.ollama_url = str(ollama_url or "http://127.0.0.1:11434").rstrip("/")
        self.timeout = float(timeout)
        self.temperature = float(temperature)
        self.coordinate_mode = (
            str(coordinate_mode or "qwen_relative_1000").strip().lower()
        )
        self.mask_backend = (
            str(mask_backend or "sam2").strip().lower().replace("-", "_")
        )
        self.sam3_provider = sam3_provider
        self.sam3_server_url = sam3_server_url
        self.sam3_repo_path = sam3_repo_path
        self.sam3_timeout = float(sam3_timeout)
        self.sam3_score_threshold = float(sam3_score_threshold)
        self.sam3_max_detections = int(sam3_max_detections)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.multimask_output = bool(multimask_output)
        self._sam3_masker = None

        if self.provider != "ollama":
            raise ValueError(
                f"Unsupported Qwen3-VL bbox provider '{self.provider}'. "
                "This backend currently supports provider='ollama'."
            )
        if self.mask_backend not in {"sam2", "sam3"}:
            raise ValueError("Qwen3-VL bbox mask_backend must be 'sam2' or 'sam3'.")

        if repo_path:
            repo_path = os.path.abspath(os.path.expanduser(repo_path))
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
        self.repo_path = Path(repo_path).resolve() if repo_path else None
        self.sam2_checkpoint = self._resolve_path(sam2_checkpoint)
        self.sam2_config = sam2_config
        self._validate_paths()
        if self.mask_backend == "sam2":
            self._load_sam2()

    def _resolve_path(self, path_value: str | None) -> str | None:
        if not path_value:
            return None
        path = Path(os.path.expanduser(path_value))
        if not path.is_absolute() and self.repo_path is not None:
            path = self.repo_path / path
        return str(path)

    def _validate_paths(self) -> None:
        if self.mask_backend != "sam2":
            return
        missing = []
        if not self.sam2_checkpoint:
            missing.append("sam2_checkpoint")
        elif not os.path.exists(self.sam2_checkpoint):
            missing.append(f"sam2_checkpoint={self.sam2_checkpoint}")
        if missing:
            raise FileNotFoundError(
                "Qwen3-VL bbox SAM2 backend is missing required paths: "
                + ", ".join(missing)
            )

    def _load_sam2(self) -> None:
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except Exception as exc:  # pragma: no cover - external repo dependency
            raise ImportError(
                "Could not import SAM2. Clone IDEA-Research/Grounded-SAM-2, "
                "install it, and pass --grounded-sam2-repo-path."
            ) from exc

        if self.device.startswith("cuda") and torch.cuda.is_available():
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True

        sam2_model = build_sam2(
            self.sam2_config,
            self.sam2_checkpoint,
            device=self.device,
        )
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)

    @staticmethod
    def _image_to_base64(image_pil: Image.Image) -> str:
        buffered = BytesIO()
        image_pil.convert("RGB").save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    @staticmethod
    def _json_from_text(text: str) -> Any:
        text = str(text or "").strip()
        if not text:
            raise ValueError("empty Qwen3-VL response")

        fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
        if fenced:
            text = fenced.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Last-resort extraction for models that add a few words around JSON.
            start_candidates = [
                idx for idx in [text.find("["), text.find("{")] if idx >= 0
            ]
            if not start_candidates:
                raise
            start = min(start_candidates)
            end = max(text.rfind("]"), text.rfind("}"))
            if end <= start:
                raise
            return json.loads(text[start : end + 1])

    @staticmethod
    def _normalize_detection_list(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict):
            for key in ("objects", "detections", "entities", "results", "items"):
                value = payload.get(key)
                if isinstance(value, list):
                    payload = value
                    break
            else:
                payload = [payload]
        if not isinstance(payload, list):
            return []
        normalized = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            found = item.get("found", item.get("visible", True))
            if isinstance(found, str):
                found = found.strip().lower() not in {
                    "false",
                    "no",
                    "not_found",
                    "missing",
                }
            if found is False:
                continue
            label = (
                item.get("name")
                or item.get("label")
                or item.get("object")
                or item.get("entity")
            )
            bbox = (
                item.get("bbox_2d")
                or item.get("bbox")
                or item.get("box")
                or item.get("bounding_box")
            )
            if isinstance(bbox, dict):
                bbox = [bbox.get(k) for k in ("x1", "y1", "x2", "y2")]
            if not label or bbox is None:
                continue
            try:
                bbox = [float(v) for v in list(bbox)[:4]]
            except Exception:
                continue
            if len(bbox) != 4:
                continue
            score = item.get(
                "confidence", item.get("score", item.get("probability", 1.0))
            )
            try:
                score = float(score)
            except Exception:
                score = 1.0
            normalized.append(
                {"name": str(label).strip(), "bbox": bbox, "score": score, "raw": item}
            )
        return normalized

    def _build_prompt(
        self,
        references: Iterable[str],
        candidate_objects: Iterable[str],
        image_size: tuple[int, int],
    ) -> str:
        width, height = image_size
        refs = [str(item).strip() for item in references if str(item).strip()]
        candidates = [
            str(item).strip() for item in candidate_objects if str(item).strip()
        ]
        candidate_text = ""
        if candidates:
            candidate_text = "\nAllowed broad object vocabulary:\n" + "\n".join(
                f"- {item}" for item in candidates
            )

        refs_text = "\n".join(f"- {item}" for item in refs)
        return f"""You are doing precise 2D object grounding for a robot.
The input image size is width={width}, height={height}.
{candidate_text}

Find bounding boxes for exactly these visible object references:
{refs_text}

Important rules:
- Return one JSON array only. Do not include markdown or explanations.
- Use the exact reference names from the list above in the "name" field.
- Do not merge multiple objects into one box.
- Do not duplicate a box for two different names.
- If a listed reference is not visible or you are unsure, omit it instead of guessing.
- Use Qwen3-VL style relative coordinates in the range 0 to 1000 for bbox_2d.
- Each bbox_2d must be [x1, y1, x2, y2] with x1 < x2 and y1 < y2.
- Prefer tight boxes around the physical object, not its support or container.

Output schema:
[
  {{"name": "left red cube", "bbox_2d": [0, 0, 1000, 1000], "confidence": 0.0}}
]
"""

    def _compact_ollama_response_for_debug(
        self, data: dict[str, Any]
    ) -> dict[str, Any]:
        """Return a small, safe summary of an Ollama response for debug logs."""
        if not isinstance(data, dict):
            return {"type": type(data).__name__}
        summary: dict[str, Any] = {}
        for key in (
            "model",
            "created_at",
            "done",
            "done_reason",
            "total_duration",
            "load_duration",
            "prompt_eval_count",
            "eval_count",
            "eval_duration",
        ):
            if key in data:
                summary[key] = data.get(key)
        if isinstance(data.get("message"), dict):
            msg = data["message"]
            summary["message_role"] = msg.get("role")
            content = str(msg.get("content", ""))
            summary["message_content_len"] = len(content)
            summary["message_content_preview"] = content[:240]
            if "thinking" in msg:
                thinking = str(msg.get("thinking", ""))
                summary["message_thinking_len"] = len(thinking)
                summary["message_thinking_preview"] = thinking[:240]
        if "response" in data:
            response = str(data.get("response", ""))
            summary["response_len"] = len(response)
            summary["response_preview"] = response[:240]
        if "thinking" in data:
            thinking = str(data.get("thinking", ""))
            summary["thinking_len"] = len(thinking)
            summary["thinking_preview"] = thinking[:240]
        if "error" in data:
            summary["error"] = data.get("error")
        return summary

    def _ollama_text_from_response(self, data: dict[str, Any]) -> str:
        """Handle both /api/generate and /api/chat response shapes."""
        if not isinstance(data, dict):
            return ""
        texts: list[str] = []
        # /api/chat
        message = data.get("message")
        if isinstance(message, dict):
            for key in ("content", "response"):
                value = message.get(key)
                if value:
                    texts.append(str(value))
            # Some thinking models can place useful text here if content is empty.
            value = message.get("thinking")
            if value:
                texts.append(str(value))
        # /api/generate
        for key in ("response", "content"):
            value = data.get(key)
            if value:
                texts.append(str(value))
        value = data.get("thinking")
        if value:
            texts.append(str(value))
        return "\n".join(part.strip() for part in texts if str(part).strip()).strip()

    def _post_ollama(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.ollama_url}{endpoint}"
        response = requests.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def _call_ollama_once(
        self,
        *,
        endpoint: str,
        prompt: str,
        image_b64: str,
        use_format: bool,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        # Qwen3-VL's Ollama page documents /api/chat usage. Keep /api/generate
        # as a fallback because older SVLR VLM code often uses generate.
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "bbox_2d": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "confidence": {"type": "number"},
                },
                "required": ["name", "bbox_2d"],
            },
        }

        common = {
            "model": self.model,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": 1024,
            },
            "keep_alive": "10m",
        }
        # Disable separate reasoning output when supported. Some Qwen/Ollama
        # combinations otherwise return an empty content field.
        common["think"] = False

        if endpoint == "/api/chat":
            payload: dict[str, Any] = {
                **common,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_b64],
                    }
                ],
            }
        elif endpoint == "/api/generate":
            payload = {
                **common,
                "prompt": prompt,
                "images": [image_b64],
            }
        else:
            raise ValueError(f"unsupported Ollama endpoint: {endpoint}")

        if use_format:
            # Start with JSON mode, but fall back without it below. Some local
            # vision models are more reliable when JSON is requested only in the prompt.
            payload["format"] = schema

        data = self._post_ollama(endpoint, payload)
        raw_text = self._ollama_text_from_response(data)
        parsed = self._json_from_text(raw_text)
        return raw_text, self._normalize_detection_list(parsed), data

    def _call_ollama(
        self,
        image_pil: Image.Image,
        references: list[str],
        candidate_objects: list[str],
    ) -> tuple[str, list[dict[str, Any]]]:
        prompt = self._build_prompt(references, candidate_objects, image_pil.size)
        image_b64 = self._image_to_base64(image_pil)

        attempts = [
            ("/api/chat", True),
            ("/api/chat", False),
            ("/api/generate", True),
            ("/api/generate", False),
        ]
        errors: list[str] = []
        last_debug: dict[str, Any] | None = None

        for endpoint, use_format in attempts:
            try:
                raw_text, detections, data = self._call_ollama_once(
                    endpoint=endpoint,
                    prompt=prompt,
                    image_b64=image_b64,
                    use_format=use_format,
                )
                debug = self._compact_ollama_response_for_debug(data)
                print(
                    f"[qwen3-vl bbox ollama] endpoint={endpoint} "
                    f"format={use_format} raw_len={len(raw_text)} detections={len(detections)} "
                    f"done={debug.get('done')} reason={debug.get('done_reason')} "
                    f"eval_count={debug.get('eval_count')}"
                )
                if detections:
                    return raw_text, detections
                errors.append(
                    f"endpoint={endpoint} format={use_format}: parsed but no detections; "
                    f"debug={json.dumps(debug, ensure_ascii=False)}"
                )
                last_debug = debug
            except Exception as exc:
                errors.append(
                    f"endpoint={endpoint} format={use_format}: {type(exc).__name__}: {exc}"
                )
                # Try the next API/format combination before failing.
                continue

        print("[qwen3-vl bbox ollama error] all attempts failed:")
        for line in errors:
            print("  - " + line[:1000])
        if last_debug is not None:
            print(
                "[qwen3-vl bbox ollama last_debug] "
                + json.dumps(last_debug, ensure_ascii=False)
            )
        raise ValueError(
            "Qwen3-VL bbox call failed or returned no usable detections. "
            "Check that Ollama is >=0.12.7, that the model name is correct "
            f"(current: {self.model!r}), and inspect the debug lines above."
        )

    def _bbox_to_pixels(
        self, bbox: list[float], image_size: tuple[int, int]
    ) -> list[float] | None:
        width, height = image_size
        x0, y0, x1, y1 = [float(v) for v in bbox]

        mode = self.coordinate_mode
        if mode in {"relative", "relative_1000", "qwen", "qwen_relative_1000"}:
            x0, x1 = x0 / 1000.0 * width, x1 / 1000.0 * width
            y0, y1 = y0 / 1000.0 * height, y1 / 1000.0 * height
        elif mode == "pixel":
            pass
        elif mode == "auto":
            # Prefer relative-1000 when coordinates exceed image dimensions.
            # Otherwise treat as pixel. Use explicit qwen_relative_1000 for the
            # official Qwen3-VL coordinate convention.
            if max(x0, x1) > width or max(y0, y1) > height:
                x0, x1 = x0 / 1000.0 * width, x1 / 1000.0 * width
                y0, y1 = y0 / 1000.0 * height, y1 / 1000.0 * height
        else:
            raise ValueError(
                f"Unknown qwen3_vl_bbox_coordinate_mode '{self.coordinate_mode}'. "
                "Use qwen_relative_1000, pixel, or auto."
            )

        x0, x1 = sorted([x0, x1])
        y0, y1 = sorted([y0, y1])
        x0 = max(0.0, min(float(width - 1), x0))
        x1 = max(0.0, min(float(width - 1), x1))
        y0 = max(0.0, min(float(height - 1), y0))
        y1 = max(0.0, min(float(height - 1), y1))
        if x1 - x0 < 2.0 or y1 - y0 < 2.0:
            return None
        return [x0, y0, x1, y1]

    def _segment_boxes(
        self, image_pil: Image.Image, detections: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        image_source = np.asarray(image_pil.convert("RGB")).copy()
        h, w = image_source.shape[:2]
        converted = []
        for det in detections:
            bbox = self._bbox_to_pixels(det["bbox"], (w, h))
            if bbox is None:
                continue
            converted.append({**det, "bbox_px": bbox})

        if not converted:
            return []

        input_boxes = np.asarray(
            [det["bbox_px"] for det in converted], dtype=np.float32
        )
        if self.mask_backend == "sam3":
            return self._segment_converted_boxes_with_sam3(
                image_pil, converted, input_boxes
            )

        self.sam2_predictor.set_image(image_source)
        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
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
                sam_scores = sam_scores[np.arange(sam_scores.shape[0]), best]
            else:
                masks = masks.squeeze(1)
                if np.asarray(sam_scores).ndim > 1:
                    sam_scores = np.asarray(sam_scores).squeeze(1)

        masks = masks.astype(np.uint8) * 255
        sam_scores = (
            np.asarray(sam_scores, dtype=np.float32).reshape(-1)
            if sam_scores is not None
            else np.ones(len(masks), dtype=np.float32)
        )

        output = []
        for idx, det in enumerate(converted):
            qwen_score = float(det.get("score", 1.0))
            sam_score = float(sam_scores[idx]) if idx < len(sam_scores) else 1.0
            output.append(
                {
                    "name": det["name"],
                    "bbox": det["bbox_px"],
                    "score": max(0.0, min(1.0, qwen_score))
                    * max(0.0, min(1.0, sam_score)),
                    "mask": masks[idx],
                    "raw": det.get("raw", det),
                }
            )
        return output

    def _segment_converted_boxes_with_sam3(
        self,
        image_pil: Image.Image,
        converted: list[dict[str, Any]],
        input_boxes: np.ndarray,
    ) -> list[dict[str, Any]]:
        if self._sam3_masker is None:
            from src.perception_optional.sam3_backend.backend import SAM3Backend

            self._sam3_masker = SAM3Backend(
                provider=self.sam3_provider,
                server_url=self.sam3_server_url,
                repo_path=self.sam3_repo_path,
                score_threshold=self.sam3_score_threshold,
                max_detections=self.sam3_max_detections,
                timeout=self.sam3_timeout,
                device=self.device,
            )

        masks = self._sam3_masker.masks_from_boxes(image_pil, input_boxes.tolist())
        output = []
        for idx, det in enumerate(converted):
            if idx >= len(masks):
                continue
            qwen_score = float(det.get("score", 1.0))
            output.append(
                {
                    "name": det["name"],
                    "bbox": det["bbox_px"],
                    "score": max(0.0, min(1.0, qwen_score)),
                    "mask": masks[idx],
                    "raw": det.get("raw", det),
                }
            )
        return output

    def predict(
        self,
        image_pil: Image.Image,
        references: list[str],
        candidate_objects: list[str] | None = None,
    ) -> dict[str, Any]:
        refs = [str(item).strip() for item in references if str(item).strip()]
        if not refs:
            return {"detections": [], "raw_response": ""}

        if self.provider == "ollama":
            raw_text, detections = self._call_ollama(
                image_pil=image_pil,
                references=refs,
                candidate_objects=list(candidate_objects or []),
            )
        else:  # guarded in __init__, keep defensive branch for future extension
            raise RuntimeError(f"Unsupported provider: {self.provider}")

        segmented = self._segment_boxes(image_pil, detections)
        return {"detections": segmented, "raw_response": raw_text}
