from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _canonical_backend_name(value: str | None, default: str = "auto") -> str:
    return str(value or default).strip().lower().replace("-", "_")


def resolve_segmentation_backend(
    requested_backend: str | None,
    robot_name: str | None = None,
    simulation: bool = False,
) -> str:
    """Resolve the user-facing backend value into the actual perception backend.

    ``auto`` keeps the real robot on the historical LangSAM path while making
    the RMBench bridge use the RGB -> Grounded-SAM-2 -> RGB-D/world_xyz path by
    default.  ``--simulation`` follows RMBench rather than the real robot: it is
    the offline rehearsal of the same pipeline, so perception must not silently
    differ from what the benchmark runs.
    """
    backend = _canonical_backend_name(requested_backend)
    if backend in {"auto", "default"}:
        if simulation or str(robot_name or "").upper() == "RMBENCH":
            return "grounded_sam2"
        return "langsam"
    return SegmentationBackendConfig(backend=backend).normalized_backend()


@dataclass
class SegmentationBackendConfig:
    backend: str = "auto"
    grounded_sam2_repo_path: str | None = None
    grounded_sam2_sam2_checkpoint: str | None = None
    grounded_sam2_sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml"
    grounded_sam2_grounding_dino_config: str | None = None
    grounded_sam2_grounding_dino_checkpoint: str | None = None
    grounded_sam2_box_threshold: float = 0.35
    grounded_sam2_text_threshold: float = 0.25
    qwen3_vl_bbox_provider: str = "ollama"
    qwen3_vl_bbox_model: str = "qwen3-vl"
    qwen3_vl_bbox_ollama_url: str = "http://127.0.0.1:11434"
    qwen3_vl_bbox_timeout: float = 120.0
    qwen3_vl_bbox_temperature: float = 0.0
    qwen3_vl_bbox_coordinate_mode: str = "qwen_relative_1000"
    sam3_provider: str = "http"
    sam3_server_url: str = "http://127.0.0.1:7868"
    sam3_repo_path: str | None = None
    sam3_score_threshold: float = 0.0
    sam3_max_detections: int = 20
    sam3_timeout: float = 120.0
    locateanything_provider: str = "http"
    locateanything_server_url: str = "http://127.0.0.1:7869"
    locateanything_model: str = "nvidia/LocateAnything-3B"
    locateanything_generation_mode: str = "hybrid"
    locateanything_temperature: float = 0.0
    locateanything_max_new_tokens: int = 256
    locateanything_timeout: float = 120.0
    locateanything_mask_backend: str = "sam2"
    locateanything_max_boxes_per_reference: int = 3

    def normalized_backend(self) -> str:
        backend = _canonical_backend_name(self.backend)
        if backend in {"auto", "default"}:
            return "langsam"
        if backend in {"qwen3_vl_bbox", "qwen3_vl_bbox_sam2"}:
            return "qwen3_vl_sam2"
        if backend in {"qwen3_vl_sam3", "qwen3_vl_bbox_sam3"}:
            return "qwen3_vl_sam3"
        if backend in {"sam3", "sam3_scene"}:
            return "sam3"
        if backend in {
            "locateanything",
            "locate_anything",
            "locateanything_sam2",
            "locate_anything_sam2",
        }:
            return "locateanything_sam2"
        if backend in {"locateanything_sam3", "locate_anything_sam3"}:
            return "locateanything_sam3"
        return backend


class SegmentationBackendAdapter:
    name = "unknown"
    supports_text_prompts = False
    supports_reference_grounding = False

    def predict_text(self, image_pil, prompt: str) -> dict[str, Any]:
        raise NotImplementedError

    def predict_references(
        self, image_pil, references: list[str], candidate_objects=None
    ) -> dict[str, Any]:
        raise NotImplementedError


class LangSAMBackendAdapter(SegmentationBackendAdapter):
    name = "language-segment-anything"
    supports_text_prompts = True

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is None:
            from lang_sam import LangSAM

            self._model = LangSAM()
        return self._model

    def predict_text(self, image_pil, prompt: str) -> dict[str, Any]:
        return self._load().predict([image_pil], [prompt])[0]


class GroundedSAM2BackendAdapter(SegmentationBackendAdapter):
    name = "grounded-sam-2"
    supports_text_prompts = True

    def __init__(self, config: SegmentationBackendConfig, device: str):
        self.config = config
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from src.grounded_sam2_backend import GroundedSAM2Backend

            self._model = GroundedSAM2Backend(
                repo_path=self.config.grounded_sam2_repo_path,
                sam2_checkpoint=self.config.grounded_sam2_sam2_checkpoint,
                sam2_config=self.config.grounded_sam2_sam2_config,
                grounding_dino_config=self.config.grounded_sam2_grounding_dino_config,
                grounding_dino_checkpoint=self.config.grounded_sam2_grounding_dino_checkpoint,
                box_threshold=self.config.grounded_sam2_box_threshold,
                text_threshold=self.config.grounded_sam2_text_threshold,
                device=self.device,
            )
        return self._model

    def predict_text(self, image_pil, prompt: str) -> dict[str, Any]:
        return self._load().predict(image_pil, prompt)


class Qwen3VLBBoxSAM2BackendAdapter(SegmentationBackendAdapter):
    supports_reference_grounding = True

    def __init__(
        self, config: SegmentationBackendConfig, device: str, mask_backend: str = "sam2"
    ):
        self.config = config
        self.device = device
        self.mask_backend = mask_backend
        self.name = f"qwen3-vl-bbox-{mask_backend}"
        self._model = None

    def _load(self):
        if self._model is None:
            from src.qwen3_vl_bbox_backend import Qwen3VLBBoxSAM2Backend

            self._model = Qwen3VLBBoxSAM2Backend(
                repo_path=self.config.grounded_sam2_repo_path,
                sam2_checkpoint=self.config.grounded_sam2_sam2_checkpoint,
                sam2_config=self.config.grounded_sam2_sam2_config,
                provider=self.config.qwen3_vl_bbox_provider,
                model=self.config.qwen3_vl_bbox_model,
                ollama_url=self.config.qwen3_vl_bbox_ollama_url,
                timeout=self.config.qwen3_vl_bbox_timeout,
                temperature=self.config.qwen3_vl_bbox_temperature,
                coordinate_mode=self.config.qwen3_vl_bbox_coordinate_mode,
                mask_backend=self.mask_backend,
                sam3_provider=self.config.sam3_provider,
                sam3_server_url=self.config.sam3_server_url,
                sam3_repo_path=self.config.sam3_repo_path,
                sam3_timeout=self.config.sam3_timeout,
                sam3_score_threshold=self.config.sam3_score_threshold,
                sam3_max_detections=self.config.sam3_max_detections,
                device=self.device,
            )
        return self._model

    def predict_references(
        self, image_pil, references: list[str], candidate_objects=None
    ) -> dict[str, Any]:
        return self._load().predict(
            image_pil=image_pil,
            references=references,
            candidate_objects=list(candidate_objects or []),
        )


class SAM3BackendAdapter(SegmentationBackendAdapter):
    name = "sam3"
    supports_text_prompts = True

    def __init__(self, config: SegmentationBackendConfig, device: str):
        self.config = config
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from src.perception_optional.sam3_backend.backend import SAM3Backend

            self._model = SAM3Backend(
                provider=self.config.sam3_provider,
                server_url=self.config.sam3_server_url,
                repo_path=self.config.sam3_repo_path,
                score_threshold=self.config.sam3_score_threshold,
                max_detections=self.config.sam3_max_detections,
                timeout=self.config.sam3_timeout,
                device=self.device,
            )
        return self._model

    def predict_text(self, image_pil, prompt: str) -> dict[str, Any]:
        return self._load().predict(image_pil, prompt)


class LocateAnythingBackendAdapter(SegmentationBackendAdapter):
    supports_reference_grounding = True

    def __init__(
        self, config: SegmentationBackendConfig, device: str, mask_backend: str
    ):
        self.config = config
        self.device = device
        self.mask_backend = mask_backend
        self.name = f"locate-anything-{mask_backend}"
        self._model = None

    def _load(self):
        if self._model is None:
            from src.perception_optional.locate_anything_backend.backend import (
                LocateAnythingBackend,
            )

            self._model = LocateAnythingBackend(
                provider=self.config.locateanything_provider,
                server_url=self.config.locateanything_server_url,
                model=self.config.locateanything_model,
                generation_mode=self.config.locateanything_generation_mode,
                temperature=self.config.locateanything_temperature,
                max_new_tokens=self.config.locateanything_max_new_tokens,
                timeout=self.config.locateanything_timeout,
                mask_backend=self.mask_backend,
                sam2_repo_path=self.config.grounded_sam2_repo_path,
                sam2_checkpoint=self.config.grounded_sam2_sam2_checkpoint,
                sam2_config=self.config.grounded_sam2_sam2_config,
                sam3_provider=self.config.sam3_provider,
                sam3_server_url=self.config.sam3_server_url,
                sam3_repo_path=self.config.sam3_repo_path,
                sam3_timeout=self.config.sam3_timeout,
                sam3_score_threshold=self.config.sam3_score_threshold,
                sam3_max_detections=self.config.sam3_max_detections,
                device=self.device,
                max_boxes_per_reference=self.config.locateanything_max_boxes_per_reference,
            )
        return self._model

    def predict_references(
        self, image_pil, references: list[str], candidate_objects=None
    ) -> dict[str, Any]:
        return self._load().predict_references(
            image_pil=image_pil,
            references=references,
            candidate_objects=list(candidate_objects or []),
        )


def create_segmentation_backend(
    config: SegmentationBackendConfig, device: str
) -> SegmentationBackendAdapter:
    backend = config.normalized_backend()
    if backend == "langsam":
        return LangSAMBackendAdapter()
    if backend == "grounded_sam2":
        return GroundedSAM2BackendAdapter(config, device)
    if backend == "qwen3_vl_sam2":
        return Qwen3VLBBoxSAM2BackendAdapter(config, device, "sam2")
    if backend == "qwen3_vl_sam3":
        return Qwen3VLBBoxSAM2BackendAdapter(config, device, "sam3")
    if backend == "sam3":
        return SAM3BackendAdapter(config, device)
    if backend == "locateanything_sam2":
        return LocateAnythingBackendAdapter(config, device, "sam2")
    if backend == "locateanything_sam3":
        return LocateAnythingBackendAdapter(config, device, "sam3")
    raise ValueError(
        f"Unknown segmentation backend '{config.backend}'. "
        "Use 'langsam', 'grounded_sam2', 'qwen3_vl_sam2', 'qwen3_vl_sam3', 'sam3', "
        "'locateanything_sam2', or 'locateanything_sam3'."
    )
