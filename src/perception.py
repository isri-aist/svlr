from __future__ import annotations

import base64
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from typing import Iterable

import cv2 as cv
import numpy as np
import torch
from PIL import Image

from src.entity import Entity
from src.object_distance_estimator import ObjectDistanceEstimator
from src.perception_assignment import (
    CandidateAssigner,
    VisualReferenceParser,
    candidate_overlaps_used,
    dedupe_candidates,
)
from src.perception_backends import (
    SegmentationBackendConfig,
    create_segmentation_backend,
)
from src.perception_debug import PerceptionOverlayRenderer
from src.perception_geometry import (
    bbox_area,
    centroid_and_bbox,
    mask_iou,
    mask_to_uint8,
    resize_mask_to_shape,
    safe_instance_prefix,
    to_numpy_array,
)
from src.perception_types import AssignedDetection, DetectionCandidate, VisualReference
from src.perception_optional.depth_scene import (
    DepthMaskValidationConfig,
    DepthMaskValidator,
    SceneGraphBuilder,
    SceneGraphConfig,
)
from src.vlm import VLM
from tools.robot_tool import RobotCamera

try:
    from transformers import EdgeTamVideoModel, Sam2VideoProcessor
except Exception:
    EdgeTamVideoModel = None
    Sam2VideoProcessor = None


TARGET_W = 640
TARGET_H = 360


def resize_frame_for_inference(frame):
    orig_h, orig_w = frame.shape[:2]
    small = cv.resize(frame, (TARGET_W, TARGET_H), interpolation=cv.INTER_AREA)
    return small, frame, (orig_w / TARGET_W, orig_h / TARGET_H)


class Perception:
    """SVLR perception orchestrator.

    The class owns the historical SVLR public API, but the model-specific and
    assignment logic is delegated to focused modules:
    - perception_backends: model loading and raw detections;
    - perception_assignment: VLM reference parsing and unique candidate matching;
    - object_distance_estimator / RobotCamera: RGB-D and world_xyz projection;
    - perception_debug: overlay/debug rendering.
    """

    def __init__(
        self,
        robot_camera: RobotCamera,
        vlm_name: str,
        vlm_provider: str,
        debug_rgbd: bool = False,
        vlm_candidate_objects=None,
        vlm_candidate_guidance: str = "",
        segmentation_backend: str = "auto",
        grounded_sam2_repo_path: str | None = None,
        grounded_sam2_sam2_checkpoint: str | None = None,
        grounded_sam2_sam2_config: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        grounded_sam2_grounding_dino_config: str | None = None,
        grounded_sam2_grounding_dino_checkpoint: str | None = None,
        grounded_sam2_box_threshold: float = 0.35,
        grounded_sam2_text_threshold: float = 0.25,
        qwen3_vl_bbox_provider: str = "ollama",
        qwen3_vl_bbox_model: str = "qwen3-vl",
        qwen3_vl_bbox_ollama_url: str = "http://127.0.0.1:11434",
        qwen3_vl_bbox_timeout: float = 120.0,
        qwen3_vl_bbox_temperature: float = 0.0,
        qwen3_vl_bbox_coordinate_mode: str = "qwen_relative_1000",
        sam3_provider: str = "http",
        sam3_server_url: str = "http://127.0.0.1:7868",
        sam3_repo_path: str | None = None,
        sam3_score_threshold: float = 0.0,
        sam3_max_detections: int = 20,
        sam3_timeout: float = 120.0,
        locateanything_provider: str = "http",
        locateanything_server_url: str = "http://127.0.0.1:7869",
        locateanything_model: str = "nvidia/LocateAnything-3B",
        locateanything_generation_mode: str = "hybrid",
        locateanything_temperature: float = 0.0,
        locateanything_max_new_tokens: int = 256,
        locateanything_timeout: float = 120.0,
        locateanything_mask_backend: str = "sam2",
        locateanything_max_boxes_per_reference: int = 3,
        enable_depth_mask_validation: bool = False,
        depth_mask_min_valid_ratio: float = 0.03,
        depth_mask_min_valid_pixels: int = 12,
        depth_mask_outlier_threshold_m: float = 0.035,
        depth_mask_max_depth_span_m: float = 0.12,
        depth_mask_min_clean_pixels: int = 20,
        enable_scene_graph: bool = False,
        scene_graph_near_distance_m: float = 0.12,
        scene_graph_vertical_threshold_m: float = 0.04,
        scene_graph_lateral_threshold_m: float = 0.03,
        scene_graph_max_relations_per_entity: int = 6,
        enable_edgetam_tracking: bool = False,
        segmentation_use_vlm_image: bool = False,
        debug_input_image_dir: str | None = "/tmp/svlr_perception_inputs",
    ):
        self.robot_camera = robot_camera
        self.debug_rgbd = bool(debug_rgbd)
        self.vlm_name = vlm_name
        self.vlm_provider = vlm_provider
        self.vlm_candidate_objects = list(vlm_candidate_objects or [])
        self.vlm_candidate_guidance = str(vlm_candidate_guidance or "")
        if vlm_provider != "Ollama":
            raise NotImplementedError(
                f"VLM provider {vlm_provider} not implemented yet, only Ollama is supported."
            )

        self.backend_config = SegmentationBackendConfig(
            backend=segmentation_backend,
            grounded_sam2_repo_path=grounded_sam2_repo_path,
            grounded_sam2_sam2_checkpoint=grounded_sam2_sam2_checkpoint,
            grounded_sam2_sam2_config=grounded_sam2_sam2_config,
            grounded_sam2_grounding_dino_config=grounded_sam2_grounding_dino_config,
            grounded_sam2_grounding_dino_checkpoint=grounded_sam2_grounding_dino_checkpoint,
            grounded_sam2_box_threshold=float(grounded_sam2_box_threshold),
            grounded_sam2_text_threshold=float(grounded_sam2_text_threshold),
            qwen3_vl_bbox_provider=qwen3_vl_bbox_provider,
            qwen3_vl_bbox_model=qwen3_vl_bbox_model,
            qwen3_vl_bbox_ollama_url=qwen3_vl_bbox_ollama_url,
            qwen3_vl_bbox_timeout=float(qwen3_vl_bbox_timeout),
            qwen3_vl_bbox_temperature=float(qwen3_vl_bbox_temperature),
            qwen3_vl_bbox_coordinate_mode=qwen3_vl_bbox_coordinate_mode,
            sam3_provider=sam3_provider,
            sam3_server_url=sam3_server_url,
            sam3_repo_path=sam3_repo_path,
            sam3_score_threshold=float(sam3_score_threshold),
            sam3_max_detections=int(sam3_max_detections),
            sam3_timeout=float(sam3_timeout),
            locateanything_provider=locateanything_provider,
            locateanything_server_url=locateanything_server_url,
            locateanything_model=locateanything_model,
            locateanything_generation_mode=locateanything_generation_mode,
            locateanything_temperature=float(locateanything_temperature),
            locateanything_max_new_tokens=int(locateanything_max_new_tokens),
            locateanything_timeout=float(locateanything_timeout),
            locateanything_mask_backend=locateanything_mask_backend,
            locateanything_max_boxes_per_reference=int(locateanything_max_boxes_per_reference),
        )
        self.segmentation_backend = self.backend_config.normalized_backend()
        self._segmentation_backend_adapter = None

        self.environment_description_list = []
        self.mask_opacity = 0.28
        self.distance_estimator = ObjectDistanceEstimator()
        self.reference_parser = VisualReferenceParser(self.vlm_candidate_objects)
        self.assigner = CandidateAssigner()
        self.overlay_renderer = PerceptionOverlayRenderer(self.mask_opacity)
        self.depth_mask_validator = DepthMaskValidator(
            DepthMaskValidationConfig(
                enabled=bool(enable_depth_mask_validation),
                min_valid_ratio=float(depth_mask_min_valid_ratio),
                min_valid_pixels=int(depth_mask_min_valid_pixels),
                outlier_threshold_m=float(depth_mask_outlier_threshold_m),
                max_depth_span_m=float(depth_mask_max_depth_span_m),
                min_clean_pixels=int(depth_mask_min_clean_pixels),
            )
        )
        self.scene_graph_builder = SceneGraphBuilder(
            SceneGraphConfig(
                enabled=bool(enable_scene_graph),
                near_distance_m=float(scene_graph_near_distance_m),
                vertical_threshold_m=float(scene_graph_vertical_threshold_m),
                lateral_threshold_m=float(scene_graph_lateral_threshold_m),
                max_relations_per_entity=int(scene_graph_max_relations_per_entity),
            )
        )
        self.debug_records: list[dict] = []
        self.segmentation_use_vlm_image = bool(segmentation_use_vlm_image)
        self.debug_input_image_dir = str(debug_input_image_dir or "").strip()
        self._debug_input_image_counter = 0

        self.image = None
        self.segmentation_image = None
        self.depth_image_m = None
        self.frame_with_masks_and_centers = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.enable_edgetam_tracking = bool(enable_edgetam_tracking)
        self.edgetam_model = None
        self.edgetam_processor = None
        if self.enable_edgetam_tracking:
            if EdgeTamVideoModel is None or Sam2VideoProcessor is None:
                raise RuntimeError(
                    "EdgeTAM tracking requires transformers EdgeTamVideoModel and "
                    "Sam2VideoProcessor. Disable --enable-edgetam-tracking for "
                    "backend-only perception tests."
                )
            self.edgetam_model = EdgeTamVideoModel.from_pretrained(
                "yonigozlan/EdgeTAM-hf"
            ).to(self.device, dtype=torch.float16)
            self.edgetam_processor = Sam2VideoProcessor.from_pretrained(
                "yonigozlan/EdgeTAM-hf"
            )
        self.inference_sessions = {}
        self.session_reset_interval = 100
        self.local_frame_idx = {}
        self.edgetam_session = None

        # Kept for historical logs/UI.
        self.seg_model_name = self._get_segmentation_backend().name

    def _save_input_debug_images(
        self,
        vlm_image_pil: Image.Image,
        segmentation_image_pil: Image.Image,
    ):
        if not self.debug_input_image_dir:
            return

        try:
            output_dir = Path(self.debug_input_image_dir).expanduser()
            output_dir.mkdir(parents=True, exist_ok=True)

            self._debug_input_image_counter += 1
            prefix = f"{self._debug_input_image_counter:04d}"
            backend_name = str(self.segmentation_backend or "segmentation").replace("/", "_")

            outputs = {
                "latest_vlm_input.png": vlm_image_pil,
                "latest_grounded_sam2_input.png": segmentation_image_pil,
                "latest_segmentation_input.png": segmentation_image_pil,
                f"{prefix}_vlm_input.png": vlm_image_pil,
                f"{prefix}_{backend_name}_input.png": segmentation_image_pil,
            }
            for filename, image in outputs.items():
                image.convert("RGB").save(output_dir / filename)

            print(
                "[perception debug] saved VLM input and Grounded-SAM2 input to "
                f"{output_dir}"
            )
        except Exception as exc:
            print(f"[perception debug] failed to save input images: {exc}")

    def _select_segmentation_image(self, vlm_image_pil: Image.Image) -> Image.Image:
        if not self.segmentation_use_vlm_image:
            return self.image

        segmentation_image = vlm_image_pil.convert("RGB").copy()
        if self.image is not None and segmentation_image.size != self.image.size:
            resample = getattr(Image, "Resampling", Image).BILINEAR
            print(
                "[perception] VLM image size differs from RGB-D image; "
                f"resizing segmentation input {segmentation_image.size} -> {self.image.size}"
            )
            segmentation_image = segmentation_image.resize(self.image.size, resample)
        print("[perception] using VLM image as segmentation input")
        return segmentation_image

    # ------------------------------------------------------------------
    # Tracking compatibility
    # ------------------------------------------------------------------
    def initialize_trackers(self):
        if not self.enable_edgetam_tracking:
            return
        frame_np = np.array(self.image.convert("RGB")).copy()
        small_frame, _original_frame, (sx, sy) = resize_frame_for_inference(frame_np)

        for entity in self.environment_description_list:
            if not entity.found or entity.bbox is None:
                continue
            session = self.edgetam_processor.init_video_session(
                inference_device=self.device, dtype=torch.float16
            )
            x0, y0, x1, y1 = map(int, entity.bbox)
            input_boxes = [[[int(x0 / sx), int(y0 / sy), int(x1 / sx), int(y1 / sy)]]]
            rgb_small_pil = Image.fromarray(small_frame)
            inputs = self.edgetam_processor(
                rgb_small_pil, device=self.device, return_tensors="pt"
            )
            self.edgetam_processor.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=input_boxes,
                original_size=inputs.original_sizes[0],
            )
            self.inference_sessions[entity.name] = session
            self.local_frame_idx[entity.name] = 1
            entity.tracked = True

    def reset_all_session(self):
        if not self.enable_edgetam_tracking:
            return
        for entity in self.environment_description_list:
            old_session = self.inference_sessions.get(entity.name)
            if old_session:
                del old_session
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def _reset_session(self, entity, current_frame_np):
        print(f"[EdgeTAM] Resetting session for '{entity.name}' to prevent memory leak...")
        old_session = self.inference_sessions.get(entity.name)
        if old_session:
            del old_session
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        small_frame, _original_frame, (sx, sy) = resize_frame_for_inference(current_frame_np)
        session = self.edgetam_processor.init_video_session(
            inference_device=self.device,
            dtype=torch.float16,
        )
        x0, y0, x1, y1 = map(int, entity.bbox)
        input_boxes = [[[int(x0 / sx), int(y0 / sy), int(x1 / sx), int(y1 / sy)]]]
        rgb_small_pil = Image.fromarray(small_frame)
        inputs = self.edgetam_processor(
            rgb_small_pil, device=self.device, return_tensors="pt"
        )
        self.edgetam_processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=1,
            input_boxes=input_boxes,
            original_size=inputs.original_sizes[0],
        )
        self.inference_sessions[entity.name] = session
        self.local_frame_idx[entity.name] = 1

    def update_trackers(self, frame, depth_image_m=None):
        if not self.enable_edgetam_tracking:
            self.depth_image_m = depth_image_m
            self.update_object_distances(depth_image_m)
            self._update_scene_graph()
            rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
            self.build_frame_with_masks_and_centers(rgb)
            self._refresh_debug_records()
            return self.environment_description_list, self.frame_with_masks_and_centers

        if depth_image_m is not None:
            self.depth_image_m = depth_image_m

        frame_np = np.array(Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))).copy()
        small_frame, original_frame, (_sx, _sy) = resize_frame_for_inference(frame_np)

        for entity in self.environment_description_list:
            if not entity.found or not entity.tracked:
                continue
            session = self.inference_sessions.get(entity.name)
            if session is None:
                continue
            if self.local_frame_idx[entity.name] % self.session_reset_interval == 0:
                self._reset_session(entity, frame_np)
                session = self.inference_sessions[entity.name]

            rgb_small_pil = Image.fromarray(small_frame)
            with torch.inference_mode():
                inputs = self.edgetam_processor(
                    images=rgb_small_pil, device=self.device, return_tensors="pt"
                )
                pixel_values = inputs.pixel_values[0].half().contiguous()
                with self._autocast():
                    outputs = self.edgetam_model(
                        inference_session=session, frame=pixel_values
                    )
                mask_tensor = self.edgetam_processor.post_process_masks(
                    [outputs.pred_masks],
                    original_sizes=inputs.original_sizes,
                    binarize=True,
                )[0]

            mask_np = mask_to_uint8(mask_tensor.squeeze().cpu().numpy())
            if mask_np is None:
                mask_np = np.zeros(small_frame.shape[:2], dtype=np.uint8)
            mask_np = cv.resize(
                mask_np,
                (original_frame.shape[1], original_frame.shape[0]),
                interpolation=cv.INTER_NEAREST,
            )

            centroid, bbox = centroid_and_bbox(mask_np)
            if centroid is not None:
                estimate = self.distance_estimator.estimate(
                    self.depth_image_m, bbox=bbox, mask=mask_np
                )
                pixel_pos = self._pixel_from_estimate_or_centroid(estimate, centroid)
                entity.update_position(
                    pixel_pos,
                    bbox=bbox,
                    mask=mask_np,
                    distance_estimate=estimate,
                )
            else:
                entity.reset_tracking()
                self.inference_sessions.pop(entity.name, None)
            self.local_frame_idx[entity.name] += 1

        self.update_object_distances(depth_image_m)
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(original_frame)
        self._refresh_debug_records()
        return self.environment_description_list, self.frame_with_masks_and_centers

    # ------------------------------------------------------------------
    # RGB-D / projection / debug helpers
    # ------------------------------------------------------------------
    def _autocast(self):
        if self.device.startswith("cuda") and torch.cuda.is_available():
            return torch.cuda.amp.autocast(dtype=torch.float16)
        return nullcontext()

    @staticmethod
    def _pixel_from_estimate_or_centroid(estimate, centroid):
        if (
            estimate is not None
            and getattr(estimate, "distance_valid", False)
            and getattr(estimate, "pixel_pos", None) is not None
        ):
            return tuple(int(value) for value in estimate.pixel_pos)
        return (int(round(float(centroid[0]))), int(round(float(centroid[1]))))

    @staticmethod
    def _format_xyz(values):
        if values is None:
            return "None"
        return "[" + ", ".join(f"{float(value):.4f}" for value in values[:3]) + "]"

    @staticmethod
    def _format_depth(value):
        if value is None:
            return "None"
        return f"{float(value):.4f}m"

    def _log_rgbd_position_estimate(self, entity, estimate, bbox):
        if not self.debug_rgbd or estimate is None:
            return
        bbox_text = "None"
        if bbox is not None:
            bbox_text = "[" + ", ".join(f"{float(value):.1f}" for value in bbox) + "]"
        print(
            "[RGBD estimate] "
            f"object='{entity.name}' "
            f"source={getattr(estimate, 'distance_source', 'invalid')} "
            f"bbox={bbox_text} "
            f"mask_pixels={getattr(estimate, 'mask_pixel_count', 0)} "
            f"depth_candidates={getattr(estimate, 'candidate_sample_count', 0)} "
            f"depth_valid={getattr(estimate, 'raw_valid_sample_count', 0)} "
            f"depth_used={getattr(estimate, 'distance_sample_count', 0)} "
            f"valid_ratio={float(getattr(estimate, 'distance_valid_ratio', 0.0)):.3f} "
            f"depth_median={self._format_depth(getattr(estimate, 'raw_median_m', None))} "
            f"depth_used_m={self._format_depth(getattr(estimate, 'distance_m', None))} "
            f"pixel={entity.pixel_pos} "
            f"camera={self._format_xyz(entity.camera_frame_pos)} "
            f"robot={self._format_xyz(entity.robot_frame_pos)}"
        )

    def update_object_distances(self, depth_image_m=None, entities=None):
        if depth_image_m is not None:
            self.depth_image_m = depth_image_m
        entity_list = entities if entities is not None else self.environment_description_list
        for entity in entity_list:
            if not entity.found or (entity.bbox is None and entity.mask is None):
                entity.reset_distance_estimate()
                continue
            estimate = self.distance_estimator.estimate(
                self.depth_image_m, bbox=entity.bbox, mask=entity.mask
            )
            entity.update_distance_estimate(estimate)

    def _update_scene_graph(self):
        self.scene_graph_builder.update_entities(self.environment_description_list)

    def build_frame_with_masks_and_centers(self, original_rgb):
        self.frame_with_masks_and_centers = self.overlay_renderer.render(
            original_rgb,
            self.environment_description_list,
        )

    def centroid_segmentation(self, map):
        return centroid_and_bbox(map)

    def _refresh_debug_records(self):
        records = []
        for entity in self.environment_description_list:
            if not getattr(entity, "found", False):
                continue
            record = {
                "name": entity.name,
                "base_name": getattr(entity, "base_name", None),
                "source_name": getattr(entity, "source_name", None),
                "backend": getattr(entity, "perception_backend", self.segmentation_backend),
                "prompt": getattr(entity, "segmentation_prompt", None),
                "label": getattr(entity, "detection_label", None),
                "score": getattr(entity, "detection_score", None),
                "bbox": [float(value) for value in entity.bbox] if entity.bbox is not None else None,
                "pixel": [int(value) for value in entity.pixel_pos] if entity.pixel_pos is not None else None,
                "distance_m": float(entity.distance_m) if entity.distance_m is not None else None,
                "distance_valid": bool(entity.distance_valid),
                "robot_xyz": (
                    [float(value) for value in entity.robot_frame_pos[:3]]
                    if entity.robot_frame_pos is not None
                    else None
                ),
                "mask_pixels": int(np.count_nonzero(entity.mask > 127)) if entity.mask is not None else None,
                "scene_relations": list(getattr(entity, "scene_relations", []) or []),
                "debug_metadata": getattr(entity, "debug_metadata", {}),
            }
            records.append(record)
        self.debug_records = records

    def _validate_candidates_with_depth(self, candidates, image_np):
        candidates = list(candidates or [])
        before = len(candidates)
        candidates = self.depth_mask_validator.clean_candidates(
            candidates,
            depth_image_m=self.depth_image_m,
            image_np=image_np,
        )
        candidates = dedupe_candidates(candidates)
        if self.debug_rgbd and before != len(candidates):
            print(
                "[depth validation] "
                f"kept={len(candidates)} rejected={before - len(candidates)}"
            )
        return candidates

    # ------------------------------------------------------------------
    # Candidate collection
    # ------------------------------------------------------------------
    def _get_segmentation_backend(self):
        if self._segmentation_backend_adapter is None:
            self._segmentation_backend_adapter = create_segmentation_backend(
                self.backend_config,
                self.device,
            )
        return self._segmentation_backend_adapter

    def _candidate_from_mask(
        self,
        *,
        raw_mask,
        score: float,
        prompt: str,
        label: str,
        image_np,
        orig_w: int,
        orig_h: int,
        backend: str,
        source_id: str,
        metadata: dict | None = None,
    ) -> DetectionCandidate | None:
        mask_uint8 = mask_to_uint8(raw_mask)
        if mask_uint8 is None:
            return None
        center, bbox = centroid_and_bbox(mask_uint8)
        if center is None or bbox is None:
            return None

        mask_h, mask_w = mask_uint8.shape[:2]
        if mask_h <= 0 or mask_w <= 0:
            return None
        scale_x = float(orig_w) / float(mask_w)
        scale_y = float(orig_h) / float(mask_h)
        full_mask = resize_mask_to_shape(mask_uint8, image_np.shape)
        if full_mask is None:
            return None
        scaled_center = (float(center[0]) * scale_x, float(center[1]) * scale_y)
        scaled_bbox = [
            float(bbox[0]) * scale_x,
            float(bbox[1]) * scale_y,
            float(bbox[2]) * scale_x,
            float(bbox[3]) * scale_y,
        ]
        from src.perception_geometry import masked_mean_rgb

        return DetectionCandidate(
            source_id=source_id,
            backend=backend,
            prompt=str(prompt or ""),
            label=str(label or ""),
            score=float(score),
            bbox=scaled_bbox,
            center=scaled_center,
            mask=full_mask,
            area=bbox_area(scaled_bbox),
            mean_rgb=masked_mean_rgb(image_np, full_mask),
            metadata=dict(metadata or {}),
        )

    def _candidate_from_bbox(
        self,
        *,
        bbox,
        score: float,
        prompt: str,
        label: str,
        backend: str,
        source_id: str,
        mask=None,
        metadata: dict | None = None,
    ) -> DetectionCandidate | None:
        if bbox is None:
            return None
        try:
            x0, y0, x1, y1 = [float(value) for value in bbox]
        except Exception:
            return None
        if x1 <= x0 or y1 <= y0:
            return None
        return DetectionCandidate(
            source_id=source_id,
            backend=backend,
            prompt=str(prompt or ""),
            label=str(label or ""),
            score=float(score),
            bbox=[x0, y0, x1, y1],
            center=((x0 + x1) / 2.0, (y0 + y1) / 2.0),
            mask=mask,
            area=bbox_area([x0, y0, x1, y1]),
            metadata=dict(metadata or {}),
        )

    def _collect_text_candidates(
        self,
        backend,
        image_pil,
        prompt_variants: Iterable[str],
        image_np,
        orig_w: int,
        orig_h: int,
    ) -> list[DetectionCandidate]:
        all_candidates: list[DetectionCandidate] = []
        for prompt in list(dict.fromkeys([str(p).strip() for p in prompt_variants if str(p).strip()])):
            with self._autocast():
                result = backend.predict_text(image_pil, prompt)
            if not isinstance(result, dict):
                continue

            masks = result.get("masks")
            scores = to_numpy_array(result.get("scores"))
            labels = result.get("labels") or []
            if masks is None or scores is None or len(masks) == 0 or np.size(scores) == 0:
                if self.debug_rgbd:
                    print(f"[{backend.name} candidates] prompt='{prompt}' -> 0 candidate(s)")
                continue

            scores = np.asarray(scores, dtype=np.float32).reshape(-1)
            count = min(len(masks), len(scores))
            prompt_candidates = []
            for idx in range(count):
                label = labels[idx] if idx < len(labels) else ""
                candidate = self._candidate_from_mask(
                    raw_mask=masks[idx],
                    score=float(scores[idx]),
                    prompt=prompt,
                    label=label,
                    image_np=image_np,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    backend=backend.name,
                    source_id=f"{backend.name}:{prompt}:{idx}",
                    metadata={"raw_index": idx},
                )
                if candidate is not None:
                    prompt_candidates.append(candidate)
            if self.debug_rgbd:
                print(
                    f"[{backend.name} candidates] prompt='{prompt}' raw={count} "
                    f"usable={len(prompt_candidates)}"
                )
                self._log_candidates(prompt_candidates)
            all_candidates.extend(prompt_candidates)
        return self._validate_candidates_with_depth(
            dedupe_candidates(all_candidates),
            image_np=image_np,
        )

    def _collect_reference_candidates(
        self,
        backend,
        image_pil,
        refs: list[VisualReference],
        image_np,
        orig_w: int,
        orig_h: int,
    ) -> list[DetectionCandidate]:
        reference_names = [ref.raw_name for ref in refs]
        result = backend.predict_references(
            image_pil,
            references=reference_names,
            candidate_objects=self.vlm_candidate_objects,
        )
        raw_response = result.get("raw_response", "") if isinstance(result, dict) else ""
        detections = result.get("detections", []) if isinstance(result, dict) else []
        if self.debug_rgbd:
            print(f"[{backend.name} raw] {raw_response}")
            print(f"[{backend.name} detections] raw={len(detections)}")

        candidates = []
        for idx, detection in enumerate(detections):
            label = detection.get("name", "")
            raw_mask = detection.get("mask")
            candidate = self._candidate_from_mask(
                raw_mask=raw_mask,
                score=float(detection.get("score", 1.0)),
                prompt=backend.name,
                label=label,
                image_np=image_np,
                orig_w=orig_w,
                orig_h=orig_h,
                backend=backend.name,
                source_id=f"{backend.name}:{idx}",
                metadata={"raw_detection": detection.get("raw", detection)},
            )
            if candidate is None:
                fallback_mask = resize_mask_to_shape(raw_mask, image_np.shape) if raw_mask is not None else None
                candidate = self._candidate_from_bbox(
                    bbox=detection.get("bbox"),
                    score=float(detection.get("score", 1.0)),
                    prompt=backend.name,
                    label=label,
                    backend=backend.name,
                    source_id=f"{backend.name}:{idx}:bbox",
                    mask=fallback_mask,
                    metadata={"raw_detection": detection.get("raw", detection)},
                )
            if candidate is None:
                continue
            candidate.metadata["source_bbox"] = detection.get("bbox")
            candidate.label_meta = self.reference_parser.parse_label(label)
            candidates.append(candidate)

        candidates = self._validate_candidates_with_depth(
            dedupe_candidates(candidates),
            image_np=image_np,
        )
        if self.debug_rgbd:
            print(f"[{backend.name} candidates] usable={len(candidates)}")
            self._log_candidates(candidates)
        return candidates

    def _log_candidates(self, candidates: Iterable[DetectionCandidate]):
        for idx, candidate in enumerate(candidates):
            bbox_text = ", ".join(f"{value:.1f}" for value in candidate.bbox)
            print(
                f"  cand idx={idx} label='{candidate.label}' prompt='{candidate.prompt}' "
                f"score={candidate.score:.3f} bbox=[{bbox_text}] "
                f"center=({candidate.center[0]:.1f}, {candidate.center[1]:.1f})"
            )

    # ------------------------------------------------------------------
    # Assignment -> Entity
    # ------------------------------------------------------------------
    def _annotate_entity(
        self,
        entity: Entity,
        ref: VisualReference,
        candidate: DetectionCandidate,
    ) -> Entity:
        entity.base_name = ref.class_label or entity.base_name
        entity.source_name = ref.raw_name or entity.source_name
        entity.segmentation_prompt = ref.canonical_prompt or candidate.prompt or entity.segmentation_prompt
        entity.image_position_hint = ref.spatial
        entity.detection_score = float(candidate.score)
        entity.detection_label = candidate.label
        entity.perception_backend = candidate.backend
        entity.debug_metadata = candidate.debug_dict()
        return entity

    def _make_entity_from_assignment(
        self,
        assignment: AssignedDetection,
        name_override: str | None = None,
    ) -> Entity:
        ref = assignment.reference
        candidate = assignment.candidate
        entity = ref.entity
        if name_override is not None:
            entity.name = name_override
        self._annotate_entity(entity, ref, candidate)
        estimate = self.distance_estimator.estimate(
            self.depth_image_m, bbox=candidate.bbox, mask=candidate.mask
        )
        pixel_pos = self._pixel_from_estimate_or_centroid(estimate, candidate.center)
        entity.update_position(
            pixel_pos,
            bbox=candidate.bbox,
            mask=candidate.mask,
            distance_estimate=estimate,
        )
        entity.tracked = True
        self._log_rgbd_position_estimate(entity, estimate, candidate.bbox)
        return entity

    def _emit_assignments(
        self,
        assignments: list[AssignedDetection],
        *,
        used_candidates: list[DetectionCandidate],
        emitted_names: set[str],
        duplicate_name_counts: dict[str, int] | None = None,
        duplicate_seen: dict[str, int] | None = None,
    ) -> list[Entity]:
        emitted = []
        duplicate_name_counts = duplicate_name_counts or {}
        duplicate_seen = duplicate_seen or {}
        for assignment in assignments:
            ref = assignment.reference
            candidate = assignment.candidate
            if candidate_overlaps_used(candidate, used_candidates):
                print(
                    f"[{candidate.backend} reject] '{ref.raw_name}' candidate overlaps "
                    "an already assigned bbox/mask."
                )
                continue

            output_name = ref.raw_name
            if duplicate_name_counts.get(output_name, 0) > 1:
                duplicate_seen[output_name] = duplicate_seen.get(output_name, 0) + 1
                output_name = f"{safe_instance_prefix(output_name)}_{duplicate_seen[output_name]}"
            if output_name in emitted_names:
                print(f"[{candidate.backend} reject] duplicate entity name '{output_name}'")
                continue

            entity = self._make_entity_from_assignment(assignment, name_override=output_name)
            bbox_text = ", ".join(f"{value:.1f}" for value in candidate.bbox)
            print(
                f"[{candidate.backend} assign] '{entity.name}' <- "
                f"prompt='{candidate.prompt}' label='{candidate.label}' "
                f"score={candidate.score:.3f} bbox=[{bbox_text}]"
            )
            emitted.append(entity)
            used_candidates.append(candidate)
            emitted_names.add(entity.name)
        return emitted

    # ------------------------------------------------------------------
    # Segmentation paths
    # ------------------------------------------------------------------
    @staticmethod
    def _instance_group_key(name):
        return " ".join(str(name or "").strip().lower().split())

    def _segment_langsam_compatible(self, backend, image_pil, image_np, orig_w, orig_h):
        groups = {}
        for entity in list(self.environment_description_list):
            key = self._instance_group_key(entity.name)
            if key:
                groups.setdefault(key, []).append(entity)

        if not groups:
            print("No VLM objects to segment.")
            self.environment_description_list = []
            return

        segmented_entities = []
        for grouped_entities in groups.values():
            prompt = grouped_entities[0].name
            desired_count = len(grouped_entities)
            duplicate_group = desired_count > 1
            candidates = self._collect_text_candidates(
                backend,
                image_pil,
                [prompt],
                image_np,
                orig_w,
                orig_h,
            )
            selected = sorted(candidates, key=lambda c: c.score, reverse=True)[:desired_count]
            if not selected:
                print(f"No segmentation found for '{prompt}', skipping.")
                continue
            if duplicate_group:
                print(
                    f"[base+duplicates segmentation] prompt='{prompt}' "
                    f"duplicate_count={desired_count} -> kept {len(selected)} mask(s)"
                )
            else:
                print(f"[base segmentation] prompt='{prompt}' -> kept best mask")

            used_in_group = []
            for instance_idx, candidate in enumerate(selected, start=1):
                if any(mask_iou(candidate.mask, used.mask) >= 0.75 for used in used_in_group):
                    continue
                if duplicate_group:
                    entity_name = f"{safe_instance_prefix(prompt)}_{instance_idx}"
                    entity = Entity(
                        entity_name,
                        self.robot_camera,
                        base_name=prompt,
                        source_name=prompt,
                        segmentation_prompt=prompt,
                        instance_index=instance_idx,
                        instance_count=desired_count,
                    )
                else:
                    entity = grouped_entities[0]
                ref = VisualReference(
                    entity=entity,
                    raw_name=prompt,
                    norm_name=self._instance_group_key(prompt),
                    class_label=prompt,
                    canonical_prompt=prompt,
                    prompt_variants=[prompt],
                )
                assignment = AssignedDetection(ref, candidate, candidate.score)
                segmented_entities.append(self._make_entity_from_assignment(assignment))
                used_in_group.append(candidate)

        self.environment_description_list = segmented_entities

    def _segment_text_prompt_backend(self, backend, image_pil, image_np, orig_w, orig_h):
        refs = [self.reference_parser.parse(entity) for entity in self.environment_description_list]
        groups: dict[str, list[VisualReference]] = {}
        for ref in refs:
            if ref.group_key:
                groups.setdefault(ref.group_key, []).append(ref)

        segmented_entities = []
        used_candidates: list[DetectionCandidate] = []
        emitted_names: set[str] = set()

        for group_refs in groups.values():
            prompt_variants = []
            for ref in group_refs:
                prompt_variants.extend(ref.prompt_variants)
            prompt_variants = list(dict.fromkeys(prompt_variants))
            ref_names = [ref.raw_name for ref in group_refs]
            print(f"[{backend.name} group] refs={ref_names} prompts={prompt_variants}")

            candidates = self._collect_text_candidates(
                backend,
                image_pil,
                prompt_variants,
                image_np,
                orig_w,
                orig_h,
            )
            if not candidates:
                print(f"[{backend.name} reject] no candidates for refs={ref_names}")
                continue
            if len(group_refs) > 1 and len(candidates) < len(group_refs):
                print(
                    f"[{backend.name} reject] insufficient unique candidates for "
                    f"refs={ref_names}: candidates={len(candidates)}"
                )
                continue

            assignments = self.assigner.assign_text_prompt_group(
                group_refs,
                candidates,
                image_width=orig_w,
                image_height=orig_h,
            )
            duplicate_counts = {}
            for ref in group_refs:
                duplicate_counts[ref.raw_name] = duplicate_counts.get(ref.raw_name, 0) + 1
            segmented_entities.extend(
                self._emit_assignments(
                    assignments,
                    used_candidates=used_candidates,
                    emitted_names=emitted_names,
                    duplicate_name_counts=duplicate_counts,
                    duplicate_seen={},
                )
            )

        self.environment_description_list = segmented_entities

    def _segment_reference_grounding_backend(self, backend, image_pil, image_np, orig_w, orig_h):
        refs = [self.reference_parser.parse(entity) for entity in self.environment_description_list]
        if not refs:
            print(f"[{backend.name} reject] no VLM references to localize")
            self.environment_description_list = []
            return

        print(f"[{backend.name}] refs={[ref.raw_name for ref in refs]}")
        candidates = self._collect_reference_candidates(
            backend,
            image_pil,
            refs,
            image_np,
            orig_w,
            orig_h,
        )
        if not candidates:
            print(f"[{backend.name} reject] no usable bbox/SAM candidates")
            self.environment_description_list = []
            return

        assignments = self.assigner.assign_reference_grounding(
            refs,
            candidates,
            parser=self.reference_parser,
            image_width=orig_w,
            image_height=orig_h,
        )
        if not assignments:
            print(f"[{backend.name} reject] no valid semantic/geometric assignments")
            self.environment_description_list = []
            return

        self.environment_description_list = self._emit_assignments(
            assignments,
            used_candidates=[],
            emitted_names=set(),
        )

    def segmentation(self, image_pil: Image.Image | None = None):
        backend = self._get_segmentation_backend()
        print(f"Run Image Segmentation model {backend.name}")

        source_image = image_pil if image_pil is not None else self.image
        image_pil = source_image.convert("RGB").copy()
        image_np = np.array(image_pil)
        orig_w, orig_h = image_pil.size

        if self.segmentation_backend == "langsam":
            self._segment_langsam_compatible(backend, image_pil, image_np, orig_w, orig_h)
        elif backend.supports_text_prompts:
            self._segment_text_prompt_backend(backend, image_pil, image_np, orig_w, orig_h)
        elif backend.supports_reference_grounding:
            self._segment_reference_grounding_backend(backend, image_pil, image_np, orig_w, orig_h)
        else:
            raise RuntimeError(f"Backend {backend.name} has no supported perception mode.")

        if not self.environment_description_list:
            print(f"No objects found in {backend.name} segmentation.")
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(image_np)
        self._refresh_debug_records()

    def segment_one_entity(self, entity_name: str):
        print(f"Run Image Segmentation model {self.seg_model_name} for entity '{entity_name}'")
        backend = self._get_segmentation_backend()
        image_source = (
            self.segmentation_image
            if self.segmentation_use_vlm_image and self.segmentation_image is not None
            else self.image
        )
        image_pil = image_source.convert("RGB").copy()
        image_np = np.array(image_pil)
        orig_w, orig_h = image_pil.size

        entity = Entity(entity_name, self.robot_camera)
        ref = self.reference_parser.parse(entity)
        if backend.supports_text_prompts:
            candidates = self._collect_text_candidates(
                backend,
                image_pil,
                ref.prompt_variants or [entity_name],
                image_np,
                orig_w,
                orig_h,
            )
            assignments = [
                AssignedDetection(ref, candidate, candidate.score)
                for candidate in sorted(candidates, key=lambda c: c.score, reverse=True)[:1]
            ]
        elif backend.supports_reference_grounding:
            candidates = self._collect_reference_candidates(
                backend,
                image_pil,
                [ref],
                image_np,
                orig_w,
                orig_h,
            )
            assignments = self.assigner.assign_reference_grounding(
                [ref],
                candidates,
                parser=self.reference_parser,
                image_width=orig_w,
                image_height=orig_h,
            )
        else:
            assignments = []

        if not assignments:
            print(f"No segmentation found for '{entity_name}', skipping.")
            return False

        entity = self._make_entity_from_assignment(assignments[0], name_override=entity_name)
        entity.found = True
        entity.tracked = True

        if self.enable_edgetam_tracking:
            session = self.edgetam_processor.init_video_session(
                inference_device=self.device, dtype=torch.float16
            )
            inputs = self.edgetam_processor(
                self.image.convert("RGB"), device=self.device, return_tensors="pt"
            )
            x0, y0, x1, y1 = map(int, entity.bbox)
            self.edgetam_processor.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=[[[x0, y0, x1, y1]]],
                original_size=inputs.original_sizes[0],
            )
            self.inference_sessions[entity_name] = session

        for idx, existing_entity in enumerate(self.environment_description_list):
            if existing_entity.name == entity_name:
                self.environment_description_list[idx] = entity
                self._update_scene_graph()
                self.build_frame_with_masks_and_centers(np.array(self.image.convert("RGB")))
                self._refresh_debug_records()
                return True
        self.environment_description_list.append(entity)
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(np.array(self.image.convert("RGB")))
        self._refresh_debug_records()
        return True

    def run(self, image, depth_image_m=None, vlm_image=None):
        self.depth_image_m = depth_image_m
        self.debug_records = []

        self.image = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        image_rgb_np = np.array(self.image.convert("RGB"))

        vlm_source = vlm_image if vlm_image is not None else image
        vlm_pil = Image.fromarray(cv.cvtColor(vlm_source, cv.COLOR_BGR2RGB))
        self.segmentation_image = self._select_segmentation_image(vlm_pil)
        self._save_input_debug_images(vlm_pil, self.segmentation_image)
        buffered = BytesIO()
        vlm_pil.save(buffered, format="JPEG")
        ollama_image = base64.b64encode(buffered.getvalue()).decode("utf-8")
        if vlm_image is not None:
            print("Starting VLM with alternate RGB image")
        else:
            print("Starting VLM")
        vlm = VLM(
            self.vlm_name,
            ollama_image,
            candidate_objects=self.vlm_candidate_objects,
            candidate_guidance=self.vlm_candidate_guidance,
        )
        entities_name_found = vlm.run_and_parse()
        self.environment_description_list = [
            Entity(name, self.robot_camera) for name in entities_name_found
        ]

        print("Starting Segmentation")
        self.segmentation(self.segmentation_image)

        self.update_object_distances(depth_image_m)
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(image_rgb_np)
        self._refresh_debug_records()
        self.initialize_trackers()

        return (
            self.environment_description_list,
            vlm.raw_output,
            self.frame_with_masks_and_centers,
        )
