from __future__ import annotations

import base64
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from typing import Iterable

import cv2 as cv
import numpy as np
import torch
from PIL import Image

from src.entity import Entity
from src.object_distance_estimator import ObjectDistanceEstimator
from src.perception_assignment import (
    CandidateAssigner,
    SUPPORT_CLASS_LABELS,
    VisualReferenceParser,
    candidate_overlaps_used,
    candidates_share_same_region,
    dedupe_candidates,
    reference_classes_allow_overlap,
)
from src.perception_backends import (
    SegmentationBackendConfig,
    create_segmentation_backend,
)
from src.perception_candidate_refinement import (
    classify_candidate_batch,
    classify_candidate_batch_with_context,
    combine_grounding_queries,
    separate_nested_candidate_masks,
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
from src.perspective_pick import PerspectivePickConfig, PerspectivePickCorrector
from src.vlm import COLORABLE_ALLOWED_LABELS, VLM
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
        enable_vlm_known_object_context: bool = False,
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
        perception_labo_dir: str | None = None,
        enable_candidate_vlm_refinement: bool = False,
        candidate_grounding_query_mode: str = "separate",
        candidate_refinement_prompt_file: str | None = None,
        candidate_context_prompt_file: str | None = None,
        candidate_audit_prompt_file: str | None = None,
        candidate_refinement_crop_long_side: int = 256,
        separate_nested_candidates: bool = False,
    ):
        self.robot_camera = robot_camera
        self.debug_rgbd = bool(debug_rgbd)
        self.vlm_name = vlm_name
        self.vlm_provider = vlm_provider
        self.vlm_candidate_objects = list(vlm_candidate_objects or [])
        self.vlm_candidate_guidance = str(vlm_candidate_guidance or "")
        self.enable_vlm_known_object_context = bool(
            enable_vlm_known_object_context
        )
        self.vlm_known_object_names = []
        self.last_vlm_seconds = 0.0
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
        perspective_config = {}
        if self.robot_camera is not None:
            robot_info = getattr(self.robot_camera, "robot_info", {}) or {}
            perspective_config = robot_info.get(
                "perspective_pick_correction",
                {},
            )
        self.perspective_pick_corrector = PerspectivePickCorrector(
            PerspectivePickConfig.from_mapping(perspective_config)
        )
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
        default_labo_dir = (
            Path(__file__).resolve().parent.parent
            / "diagnostics"
            / "perception_lab"
        )
        self.perception_labo_dir = Path(
            perception_labo_dir or default_labo_dir
        ).expanduser()
        self._labo_capture_enabled = False
        self._labo_context: dict = {}
        self._labo_episode_dir: Path | None = None
        self.enable_candidate_vlm_refinement = bool(
            enable_candidate_vlm_refinement
        )
        self.candidate_grounding_query_mode = str(
            candidate_grounding_query_mode or "separate"
        ).strip().lower()
        if self.candidate_grounding_query_mode not in {"separate", "combined"}:
            raise ValueError(
                "candidate_grounding_query_mode must be separate or combined"
            )
        self.candidate_refinement_prompt_file = str(
            candidate_refinement_prompt_file or ""
        ).strip()
        self.candidate_context_prompt_file = str(
            candidate_context_prompt_file or ""
        ).strip()
        self.candidate_audit_prompt_file = str(
            candidate_audit_prompt_file or ""
        ).strip()
        self.candidate_refinement_crop_long_side = int(
            candidate_refinement_crop_long_side
        )
        if self.candidate_refinement_crop_long_side < 1:
            raise ValueError("candidate_refinement_crop_long_side must be positive")
        self.separate_nested_candidates = bool(separate_nested_candidates)
        self.candidate_refinement_seconds = 0.0
        self.candidate_refinement_raw_output = ""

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

        # Kept for historical logs/UI.
        self.seg_model_name = self._get_segmentation_backend().name

    def _remember_vlm_object_names(self, observed_names):
        """Accumulate first-seen VLM names for later prompt context."""
        if not self.enable_vlm_known_object_context:
            return

        seen = set(self.vlm_known_object_names)
        for item in observed_names or []:
            name = str(item).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            self.vlm_known_object_names.append(name)

    @staticmethod
    def _safe_labo_component(value, fallback: str) -> str:
        text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
        return text.strip("._-") or fallback

    def _write_labo_metadata(self, updates: dict | None = None) -> None:
        if self._labo_episode_dir is None:
            return
        metadata_path = self._labo_episode_dir / "metadata.json"
        metadata = dict(self._labo_context)
        if metadata_path.is_file():
            try:
                stored = json.loads(metadata_path.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    metadata.update(stored)
            except (OSError, ValueError):
                pass
        if updates:
            metadata.update(updates)
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    def configure_labo_capture(
        self,
        enabled: bool,
        context: dict | None = None,
    ) -> dict:
        """Select an isolated per-episode directory for exact perception inputs."""
        self._labo_capture_enabled = bool(enabled)
        self._labo_context = dict(context or {})
        self._labo_episode_dir = None
        if not self._labo_capture_enabled:
            print("[perception lab] capture disabled")
            return {"ok": True, "enabled": False, "path": None}

        task_name = self._safe_labo_component(
            self._labo_context.get("task_name"), "unknown_task"
        )
        run_id = self._safe_labo_component(
            self._labo_context.get("run_id"), "manual_run"
        )
        try:
            episode_index = int(self._labo_context.get("episode_index", 0))
        except (TypeError, ValueError):
            episode_index = 0
        seed = self._safe_labo_component(
            self._labo_context.get("seed"), "unknown"
        )
        episode_name = f"episode_{episode_index:04d}_seed_{seed}"
        self._labo_episode_dir = (
            self.perception_labo_dir / task_name / run_id / episode_name
        )
        self._labo_episode_dir.mkdir(parents=True, exist_ok=True)
        self._write_labo_metadata(
            {
                "capture_enabled": True,
                "configured_at_utc": datetime.now(timezone.utc).isoformat(),
                "vlm_model": self.vlm_name,
                "segmentation_backend": self.segmentation_backend,
            }
        )
        print(f"[perception lab] episode capture directory: {self._labo_episode_dir}")
        return {
            "ok": True,
            "enabled": True,
            # Do not expose an absolute local path through a Gradio JSON output:
            # gradio_client may treat path-looking strings as downloadable files
            # and reject them when they are outside its allow-list.
            "capture_id": f"{task_name}/{run_id}/{episode_name}",
        }

    @staticmethod
    def _image_pixel_sha256(image: Image.Image) -> str:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return hashlib.sha256(rgb.tobytes()).hexdigest()

    def _save_labo_input_bundle(
        self,
        vlm_image_pil: Image.Image,
        segmentation_image_pil: Image.Image,
    ) -> None:
        if not self._labo_capture_enabled or self._labo_episode_dir is None:
            return
        try:
            vlm_image = vlm_image_pil.convert("RGB")
            segmentation_image = segmentation_image_pil.convert("RGB")
            vlm_image.save(self._labo_episode_dir / "vlm_input.png")
            segmentation_image.save(
                self._labo_episode_dir / "grounded_sam2_input.png"
            )
            segmentation_image.save(
                self._labo_episode_dir / "segmentation_input.png"
            )

            depth = None
            if self.depth_image_m is not None:
                depth = np.asarray(self.depth_image_m, dtype=np.float32)
                np.save(self._labo_episode_dir / "depth_m.npy", depth)

            world_xyz = getattr(
                getattr(self.robot_camera, "args", None),
                "camera_world_xyz_image_m",
                None,
            )
            if world_xyz is not None:
                world_xyz = np.asarray(world_xyz, dtype=np.float32)
                np.save(self._labo_episode_dir / "world_xyz_m.npy", world_xyz)

            vlm_hash = self._image_pixel_sha256(vlm_image)
            segmentation_hash = self._image_pixel_sha256(segmentation_image)
            self._write_labo_metadata(
                {
                    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
                    "vlm_input_size": list(vlm_image.size),
                    "grounded_sam2_input_size": list(segmentation_image.size),
                    "vlm_input_pixel_sha256": vlm_hash,
                    "grounded_sam2_input_pixel_sha256": segmentation_hash,
                    "vlm_and_grounded_sam2_same_pixels": vlm_hash
                    == segmentation_hash,
                    "depth_shape": list(depth.shape) if depth is not None else None,
                    "world_xyz_shape": (
                        list(world_xyz.shape) if world_xyz is not None else None
                    ),
                }
            )
            print(
                "[perception lab] saved exact VLM/Grounded-SAM2 inputs to "
                f"{self._labo_episode_dir}"
            )
        except Exception as exc:
            print(f"[perception lab] failed to save input bundle: {exc}")

    def _save_labo_text(self, filename: str, content: str) -> None:
        if not self._labo_capture_enabled or self._labo_episode_dir is None:
            return
        (self._labo_episode_dir / filename).write_text(
            str(content or "") + "\n", encoding="utf-8"
        )

    def _save_labo_final_outputs(self) -> None:
        if not self._labo_capture_enabled or self._labo_episode_dir is None:
            return
        try:
            if self.frame_with_masks_and_centers is not None:
                Image.fromarray(
                    np.asarray(self.frame_with_masks_and_centers, dtype=np.uint8)
                ).save(self._labo_episode_dir / "perception_overlay.png")
            (self._labo_episode_dir / "perception_result.json").write_text(
                json.dumps(self.debug_records, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            print(f"[perception lab] failed to save final outputs: {exc}")

    def _save_input_debug_images(
        self,
        vlm_image_pil: Image.Image,
        segmentation_image_pil: Image.Image,
    ):
        self._save_labo_input_bundle(vlm_image_pil, segmentation_image_pil)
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
            # Masks are unchanged in this path, so keep the correction computed
            # at perception time instead of refitting a plane on every video frame.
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
        self._apply_perspective_pick_correction()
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

    @staticmethod
    def _visible_slot_count(entity: Entity) -> int | None:
        """Read an explicitly observed compartment count from visual labels.

        This deliberately uses only perception output (backend prompt/label and
        VLM category text), never the user instruction or task name.  It is a
        generic way to preserve repeated destination geometry that would
        otherwise be collapsed into one entity center.
        """
        metadata = getattr(entity, "debug_metadata", {}) or {}
        texts = [
            getattr(entity, "segmentation_prompt", ""),
            getattr(entity, "detection_label", ""),
            getattr(entity, "source_name", ""),
            metadata.get("prompt", ""),
            metadata.get("label", ""),
        ]
        number_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
        }
        pattern = re.compile(
            r"\b(one|two|three|four|five|six|seven|eight|[1-8])\b"
            r"(?:\s+\w+){0,2}\s+"
            r"(slot|slots|compartment|compartments|cell|cells)\b"
        )
        for text in texts:
            match = pattern.search(str(text or "").lower().replace("_", " "))
            if match is None:
                continue
            token = match.group(1)
            count = number_words.get(token, int(token) if token.isdigit() else 0)
            if 2 <= count <= 8:
                return count
        return None

    def _world_pose_at_pixel(self, pixel, bbox=None):
        camera = self.robot_camera
        if camera is None or not hasattr(camera, "pixel_to_sim_world_robot_pose"):
            return None
        pose = camera.pixel_to_sim_world_robot_pose(pixel, bbox=bbox)
        try:
            values = [float(value) for value in pose[:3]]
        except (TypeError, ValueError, IndexError):
            return None
        return values if np.isfinite(values).all() else None

    def _annotate_visible_destination_subregions(self):
        """Attach RGB-D positions for repeated visible slots/compartments."""
        for entity in self.environment_description_list:
            count = self._visible_slot_count(entity)
            if count is None or entity.bbox is None:
                continue
            try:
                x0, y0, x1, y1 = [float(value) for value in entity.bbox]
            except (TypeError, ValueError):
                continue
            width, height = x1 - x0, y1 - y0
            if width < 4.0 or height < 4.0:
                continue

            repeats_along_x = width >= height
            subregions = []
            for index in range(count):
                if repeats_along_x:
                    sx0 = x0 + width * index / count
                    sx1 = x0 + width * (index + 1) / count
                    sy0, sy1 = y0, y1
                    center = [(sx0 + sx1) / 2.0, (y0 + y1) / 2.0]
                    labels = (
                        ["left", "right"]
                        if count == 2
                        else ["left", "middle", "right"]
                        if count == 3
                        else [str(item + 1) for item in range(count)]
                    )
                else:
                    sx0, sx1 = x0, x1
                    sy0 = y0 + height * index / count
                    sy1 = y0 + height * (index + 1) / count
                    center = [(x0 + x1) / 2.0, (sy0 + sy1) / 2.0]
                    labels = (
                        ["top", "bottom"]
                        if count == 2
                        else ["top", "middle", "bottom"]
                        if count == 3
                        else [str(item + 1) for item in range(count)]
                    )

                sub_bbox = [sx0, sy0, sx1, sy1]
                position = self._world_pose_at_pixel(center, bbox=sub_bbox)
                if position is None:
                    continue
                label = f"{labels[index]} slot"
                subregions.append(
                    {
                        "label": label,
                        "robot_xyz": position,
                        "pixel": [float(center[0]), float(center[1])],
                        "bbox": [float(value) for value in sub_bbox],
                    }
                )

            if len(subregions) != count:
                continue
            entity.debug_metadata = dict(entity.debug_metadata or {})
            entity.debug_metadata["destination_subregions"] = subregions
            print(
                "[visible destination subregions] "
                f"entity={entity.name!r} count={count} subregions={subregions}"
            )

    def _update_scene_graph(self):
        self.scene_graph_builder.update_entities(self.environment_description_list)

    @staticmethod
    def _perspective_geometry_mask(entity):
        """Return the complete silhouette reserved for perspective geometry."""
        full_mask = getattr(entity, "geometry_mask", None)
        return full_mask if full_mask is not None else getattr(entity, "mask", None)

    def _apply_perspective_pick_correction(self):
        """Apply the green perception-lab correction to PANDA action targets.

        The complete pre-depth-cleaning mask drives silhouette geometry.
        ``entity.mask`` remains the depth/noise gate for a local depth median
        around the corrected pixel.
        """
        camera = self.robot_camera
        corrector = self.perspective_pick_corrector
        robot_name = str(getattr(camera, "robot_name", "")).strip().upper()
        if (
            camera is None
            or robot_name != "PANDA"
            or not corrector.config.enabled
        ):
            return

        entities = [
            entity
            for entity in self.environment_description_list
            if getattr(entity, "found", False)
            and self._perspective_geometry_mask(entity) is not None
            and getattr(entity, "pixel_pos", None) is not None
        ]
        if not entities:
            return

        intrinsics = getattr(
            getattr(camera, "args", None),
            "camera_intrinsics",
            None,
        )
        support = corrector.fit_support_plane(
            self.depth_image_m,
            [
                self._perspective_geometry_mask(entity)
                for entity in entities
            ],
            intrinsics,
        )

        for entity in entities:
            metadata = dict(getattr(entity, "debug_metadata", {}) or {})
            geometry_mask = self._perspective_geometry_mask(entity)
            depth_mask = getattr(entity, "mask", None)
            depth = (
                float(entity.distance_m)
                if getattr(entity, "distance_valid", False)
                and entity.distance_m is not None
                else None
            )

            # Reconstruct the previous production target first. This is the
            # deterministic fallback if any correction gate below fails.
            try:
                baseline_camera = camera.pixel_to_camera_coordinates(
                    list(entity.pixel_pos),
                    projection_depth_m=depth,
                )
                baseline_robot = camera.camera_to_robot(
                    list(baseline_camera),
                )
            except (TypeError, ValueError, KeyError, np.linalg.LinAlgError):
                baseline_camera = None
                baseline_robot = None
            if baseline_camera is not None and baseline_robot is not None:
                entity.camera_frame_pos = list(
                    np.asarray(baseline_camera, dtype=np.float64).reshape(3)
                )
                entity.robot_frame_pos = list(baseline_robot)

            result = corrector.correct(
                geometry_mask,
                self.depth_image_m,
                intrinsics,
                support,
            )
            debug = result.debug_dict()
            debug["production_pixel"] = [
                float(entity.pixel_pos[0]),
                float(entity.pixel_pos[1]),
            ]
            debug["production_depth_m"] = depth
            debug["applied_to_robot_target"] = False
            debug["xy_mask_source"] = str(
                getattr(entity, "geometry_mask_source", None)
                or (
                    "pre_depth_cleaning"
                    if getattr(entity, "geometry_mask", None) is not None
                    else "entity_mask"
                )
            )
            debug["xy_mask_pixels"] = int(
                np.count_nonzero(np.asarray(geometry_mask) > 0)
            )
            debug["depth_mask_pixels"] = (
                int(np.count_nonzero(np.asarray(depth_mask) > 0))
                if depth_mask is not None
                else None
            )

            if result.valid and result.corrected_pixel is not None:
                local_depth = corrector.estimate_local_depth(
                    result.corrected_pixel,
                    self.depth_image_m,
                    depth_mask,
                )
                corrected_depth = (
                    float(local_depth.depth_m)
                    if local_depth.valid and local_depth.depth_m is not None
                    else depth
                )
                debug["corrected_local_depth"] = local_depth.debug_dict()
                debug["projection_depth_m"] = corrected_depth
                debug["depth_source"] = (
                    "corrected_pixel_local_median"
                    if local_depth.valid
                    else "production_fallback"
                )
                try:
                    corrected_camera = camera.pixel_to_camera_coordinates(
                        list(result.corrected_pixel),
                        projection_depth_m=corrected_depth,
                    )
                    corrected_robot = camera.camera_to_robot(
                        list(corrected_camera),
                    )
                    corrected_camera_array = np.asarray(
                        corrected_camera,
                        dtype=np.float64,
                    ).reshape(3)
                    corrected_robot_array = np.asarray(
                        corrected_robot,
                        dtype=np.float64,
                    ).reshape(-1)
                    transform_valid = (
                        corrected_robot_array.size >= 3
                        and np.isfinite(corrected_camera_array).all()
                        and np.isfinite(corrected_robot_array[:3]).all()
                    )
                except (
                    TypeError,
                    ValueError,
                    KeyError,
                    np.linalg.LinAlgError,
                ):
                    transform_valid = False

                if transform_valid:
                    entity.camera_frame_pos = corrected_camera_array.tolist()
                    entity.robot_frame_pos = corrected_robot_array.tolist()
                    metadata["action_point_source"] = "perspective_corrected"
                    debug["applied_to_robot_target"] = True
                    debug["robot_xyz"] = (
                        corrected_robot_array[:3].astype(float).tolist()
                    )
                    print(
                        "[perspective pick] "
                        f"entity={entity.name!r} "
                        f"production_pixel={debug['production_pixel']} "
                        f"corrected_pixel={list(result.corrected_pixel)} "
                        f"height_m={result.object_height_m:.4f} "
                        f"shift_px={list(result.applied_shift_px)} "
                        f"depth_m={corrected_depth:.4f} "
                        f"depth_source={debug['depth_source']} "
                        f"xy_mask={debug['xy_mask_source']} "
                        f"xy/depth_pixels={debug['xy_mask_pixels']}/"
                        f"{debug['depth_mask_pixels']} "
                        f"support_inliers={result.support_inlier_ratio:.3f}"
                    )
                else:
                    debug["reason"] = "camera_robot_transform_failed"

            if not debug["applied_to_robot_target"]:
                if metadata.get("action_point_source") == "perspective_corrected":
                    metadata.pop("action_point_source", None)
                print(
                    "[perspective pick fallback] "
                    f"entity={entity.name!r} reason={debug['reason']} "
                    f"support_inliers={result.support_inlier_ratio:.3f}"
                )

            metadata["perspective_pick_correction"] = debug
            entity.debug_metadata = metadata

    def build_frame_with_masks_and_centers(self, original_rgb):
        self._update_action_point_pixels()
        self.frame_with_masks_and_centers = self.overlay_renderer.render(
            original_rgb,
            self.environment_description_list,
        )

    def _action_point_for_overlay(self, entity):
        """Return the XYZ that the active pick primitive will consume.

        RMBench can replace the generic entity position with a reliable grasp
        affordance. PANDA consumes ``robot_frame_pos`` directly. Keeping this
        selection here aligned with the action code makes the Gradio marker a
        representation of the actual pick target instead of merely another
        segmentation center.
        """
        robot_name = str(
            getattr(self.robot_camera, "robot_name", "")
        ).strip().upper()
        if robot_name == "RMBENCH":
            stats = getattr(entity, "world_xyz_stats", {}) or {}
            affordance = stats.get("grasp_affordance", {})
            selected = affordance.get("selected", {})
            if (
                affordance.get("affordance_reliable", False)
                and selected.get("reliable", False)
            ):
                try:
                    position = np.asarray(
                        selected["proposed_grasp_pose"]["tcp_position_world_m"],
                        dtype=np.float64,
                    ).reshape(3)
                except (KeyError, TypeError, ValueError):
                    position = None
                if position is not None and np.isfinite(position).all():
                    return position

        try:
            position = np.asarray(
                entity.robot_frame_pos,
                dtype=np.float64,
            ).reshape(-1)[:3]
        except (TypeError, ValueError):
            return None
        if position.size != 3 or not np.isfinite(position).all():
            return None
        position = position.copy()
        if robot_name == "PANDA":
            robot_info = getattr(self.robot_camera, "robot_info", {}) or {}
            try:
                z_min = float(robot_info.get("z_min", -0.07))
            except (TypeError, ValueError, AttributeError):
                z_min = -0.07
            position[2] = max(position[2], z_min)
        return position

    def _visible_action_point_for_overlay(self, entity, pick_position):
        """Place a lateral pick correction on a visible surface for drawing.

        The returned point is only used for the 2D projection. The true command
        remains available in ``pick_robot_frame_pos`` and in the overlay label.
        """
        position = np.asarray(pick_position, dtype=np.float64).reshape(3).copy()
        robot_name = str(
            getattr(self.robot_camera, "robot_name", "")
        ).strip().upper()
        if robot_name == "PANDA":
            return position
        metadata = getattr(entity, "debug_metadata", {}) or {}
        if metadata.get("action_point_source") != "asymmetric_narrow_section":
            stats = getattr(entity, "world_xyz_stats", {}) or {}
            top_surface = stats.get("top_surface", {})
            top_z = top_surface.get("top_surface_z_m")
            try:
                top_z = float(top_z)
            except (TypeError, ValueError):
                top_z = None
            if top_z is not None and np.isfinite(top_z):
                position[2] = top_z
        return position

    def _update_action_point_pixels(self):
        camera = self.robot_camera
        can_project = camera is not None and hasattr(camera, "world_to_image_pixel")
        for entity in self.environment_description_list:
            entity.action_pixel_pos = None
            entity.pick_robot_frame_pos = None
            if not getattr(entity, "found", False) or not can_project:
                continue
            position = self._action_point_for_overlay(entity)
            if position is None:
                continue
            entity.pick_robot_frame_pos = position.astype(float).tolist()
            projection_position = self._visible_action_point_for_overlay(
                entity,
                position,
            )
            projected = camera.world_to_image_pixel(
                projection_position,
                mask=entity.mask,
                bbox=entity.bbox,
            )
            if projected is None:
                # The generic/legacy camera path itself starts from pixel_pos,
                # so this remains an honest fallback when inverse projection
                # metadata is unavailable.
                try:
                    projected = [
                        float(entity.pixel_pos[0]),
                        float(entity.pixel_pos[1]),
                    ]
                except (TypeError, ValueError, IndexError):
                    projected = None
            entity.action_pixel_pos = projected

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
        # RMBench supplies a dense, aligned world-XYZ image.  Record robust 3-D
        # shape statistics before semantic assignment so visually similar 2-D
        # detections (for example, a raised object and a flat support) can be
        # disambiguated using observed geometry rather than detector confidence
        # alone.  Real-camera paths without dense world XYZ remain unchanged.
        camera = self.robot_camera
        if camera is not None and hasattr(camera, "sim_world_robot_stats"):
            for candidate in candidates:
                stats = camera.sim_world_robot_stats(
                    candidate.center,
                    mask=candidate.mask,
                    bbox=candidate.bbox,
                    affordance_mask=candidate.geometry_mask,
                )
                if stats is not None:
                    candidate.metadata["world_xyz_stats"] = stats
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
                    if self._is_aberrant_full_frame_candidate(
                        candidate, orig_w, orig_h
                    ):
                        print(
                            f"[{backend.name} reject] prompt={prompt!r} "
                            f"near-full-frame bbox={candidate.bbox}"
                        )
                        continue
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
            if self._is_aberrant_full_frame_candidate(candidate, orig_w, orig_h):
                print(
                    f"[{backend.name} reject] label={label!r} "
                    f"near-full-frame bbox={candidate.bbox}"
                )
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

    @staticmethod
    def _is_aberrant_full_frame_candidate(
        candidate: DetectionCandidate,
        image_width: int,
        image_height: int,
        max_fraction: float = 0.75,
    ) -> bool:
        frame_area = max(1.0, float(image_width) * float(image_height))
        return bbox_area(candidate.bbox) / frame_area >= float(max_fraction)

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
            affordance_mask=candidate.geometry_mask,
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
        duplicate_ordinals = self._duplicate_instance_ordinals(
            assignments, duplicate_name_counts
        )
        for assignment in assignments:
            ref = assignment.reference
            candidate = assignment.candidate
            has_overlap_conflict = any(
                (
                    ref.class_label
                    == used.metadata.get("_svlr_assigned_class", "")
                    and candidates_share_same_region(
                        candidate,
                        used,
                        include_containment=True,
                    )
                )
                or (
                    candidate_overlaps_used(candidate, [used])
                    and (
                        not reference_classes_allow_overlap(
                            ref.class_label,
                            used.metadata.get("_svlr_assigned_class", ""),
                        )
                        or candidates_share_same_region(candidate, used)
                    )
                )
                for used in used_candidates
            )
            if has_overlap_conflict:
                print(
                    f"[{candidate.backend} reject] '{ref.raw_name}' candidate overlaps "
                    "an already assigned bbox/mask."
                )
                continue

            output_name = ref.raw_name
            if duplicate_name_counts.get(output_name, 0) > 1:
                ordinal = duplicate_ordinals.get(id(candidate))
                if ordinal is None:
                    duplicate_seen[output_name] = duplicate_seen.get(output_name, 0) + 1
                    ordinal = duplicate_seen[output_name]
                output_name = f"{safe_instance_prefix(output_name)}_{ordinal}"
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
            candidate.metadata["_svlr_assigned_class"] = ref.class_label
            used_candidates.append(candidate)
            emitted_names.add(entity.name)
        return emitted

    @staticmethod
    def _duplicate_instance_ordinals(
        assignments: list[AssignedDetection], duplicate_name_counts: dict[str, int]
    ) -> dict[int, int]:
        """Number unnamed repeated detections by left-to-right image order."""
        ordinals = {}
        for raw_name, count in duplicate_name_counts.items():
            if count <= 1:
                continue
            matches = [
                assignment
                for assignment in assignments
                if assignment.reference.raw_name == raw_name
            ]
            matches.sort(
                key=lambda assignment: (
                    assignment.candidate.center[0],
                    assignment.candidate.center[1],
                    -assignment.candidate.score,
                )
            )
            for ordinal, assignment in enumerate(matches, start=1):
                ordinals[id(assignment.candidate)] = ordinal
        return ordinals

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

    @staticmethod
    def _read_candidate_prompt(path_value: str, description: str) -> str:
        if not path_value:
            raise ValueError(
                f"candidate VLM refinement requires a global {description} prompt file"
            )
        path = Path(path_value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"candidate {description} prompt not found: {path}"
            )
        return path.read_text(encoding="utf-8").strip()

    def _candidate_refinement_template(self) -> str:
        return self._read_candidate_prompt(
            self.candidate_refinement_prompt_file, "isolated-region"
        )

    def _candidate_context_template(self) -> str:
        return self._read_candidate_prompt(
            self.candidate_context_prompt_file, "context"
        )

    def _candidate_audit_template(self) -> str:
        return self._read_candidate_prompt(
            self.candidate_audit_prompt_file, "audit"
        )

    def _save_candidate_refinement_debug(self, result) -> None:
        if self._labo_capture_enabled and self._labo_episode_dir is not None:
            result.model_input.save(
                self._labo_episode_dir / "candidate_vlm_input.png"
            )
            self._save_labo_text(
                "candidate_vlm_prompt.txt",
                result.isolated_prompt or result.prompt,
            )
            self._save_labo_text(
                "candidate_vlm_raw.txt",
                result.isolated_raw_output or result.raw_output,
            )
            self._save_labo_text(
                "candidate_vlm_parsed.json",
                json.dumps(result.isolated_labels or result.labels, indent=2),
            )
            if result.context_model_input is not None:
                result.context_model_input.save(
                    self._labo_episode_dir / "candidate_context_vlm_input.png"
                )
                self._save_labo_text(
                    "candidate_context_vlm_prompt.txt", result.context_prompt
                )
                self._save_labo_text(
                    "candidate_context_vlm_raw.txt", result.context_raw_output
                )
                self._save_labo_text(
                    "candidate_context_vlm_parsed.json",
                    json.dumps(result.context_labels, indent=2),
                )
            if result.audit_labels:
                self._save_labo_text(
                    "candidate_audit_vlm_prompt.txt", result.audit_prompt
                )
                self._save_labo_text(
                    "candidate_audit_vlm_raw.txt", result.audit_raw_output
                )
                self._save_labo_text(
                    "candidate_audit_vlm_parsed.json",
                    json.dumps(result.audit_labels, indent=2),
                )
            self._save_labo_text(
                "candidate_final_labels.json",
                json.dumps(result.labels, indent=2),
            )
        if not self.debug_input_image_dir:
            return
        output_dir = Path(self.debug_input_image_dir).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{self._debug_input_image_counter:04d}"
        result.model_input.save(output_dir / "latest_candidate_vlm_input.png")
        result.model_input.save(output_dir / f"{prefix}_candidate_vlm_input.png")
        if result.context_model_input is not None:
            result.context_model_input.save(
                output_dir / "latest_candidate_context_vlm_input.png"
            )
            result.context_model_input.save(
                output_dir / f"{prefix}_candidate_context_vlm_input.png"
            )
        for filename, content in (
            (
                "latest_candidate_vlm_prompt.txt",
                result.isolated_prompt or result.prompt,
            ),
            (
                "latest_candidate_vlm_raw.txt",
                result.isolated_raw_output or result.raw_output,
            ),
            (
                "latest_candidate_vlm_parsed.json",
                json.dumps(result.isolated_labels or result.labels, indent=2),
            ),
            ("latest_candidate_context_vlm_prompt.txt", result.context_prompt),
            ("latest_candidate_context_vlm_raw.txt", result.context_raw_output),
            (
                "latest_candidate_context_vlm_parsed.json",
                json.dumps(result.context_labels, indent=2),
            ),
            ("latest_candidate_audit_vlm_prompt.txt", result.audit_prompt),
            ("latest_candidate_audit_vlm_raw.txt", result.audit_raw_output),
            (
                "latest_candidate_audit_vlm_parsed.json",
                json.dumps(result.audit_labels, indent=2),
            ),
            (
                "latest_candidate_final_labels.json",
                json.dumps(result.labels, indent=2),
            ),
        ):
            if content:
                (output_dir / filename).write_text(
                    content + "\n", encoding="utf-8"
                )

    def _segment_refined_text_candidates(
        self,
        backend,
        image_pil,
        image_np,
        orig_w,
        orig_h,
        refs,
    ) -> None:
        prompt_variants = list(
            dict.fromkeys(
                prompt
                for ref in refs
                for prompt in ref.prompt_variants
                if str(prompt).strip()
            )
        )
        if self.candidate_grounding_query_mode == "combined":
            prompt_variants = combine_grounding_queries(prompt_variants)
        print(
            f"[{backend.name} refinement] refs={[ref.raw_name for ref in refs]} "
            f"prompts={prompt_variants}"
        )
        candidates = self._collect_text_candidates(
            backend,
            image_pil,
            prompt_variants,
            image_np,
            orig_w,
            orig_h,
        )
        if self.separate_nested_candidates:
            world_xyz = getattr(
                getattr(self.robot_camera, "args", None),
                "camera_world_xyz_image_m",
                None,
            )
            candidates = separate_nested_candidate_masks(
                candidates,
                image_np,
                world_xyz=world_xyz,
            )
            # Nested-mask subtraction changes both the support footprint and
            # its observed height distribution. Recompute depth/world stats
            # from the final mask before asking the VLM to classify it.
            candidates = self._validate_candidates_with_depth(
                candidates, image_np
            )
        if not candidates:
            print(f"[{backend.name} refinement reject] no usable candidates")
            self.environment_description_list = []
            return

        use_context_audit = bool(
            self.candidate_context_prompt_file and self.candidate_audit_prompt_file
        )
        if bool(self.candidate_context_prompt_file) != bool(
            self.candidate_audit_prompt_file
        ):
            raise ValueError(
                "candidate context and audit prompt files must be configured together"
            )
        if use_context_audit:
            result = classify_candidate_batch_with_context(
                candidates=candidates,
                image=image_pil,
                initial_inventory=[ref.raw_name for ref in refs],
                vlm_name=self.vlm_name,
                candidate_objects=self.vlm_candidate_objects,
                candidate_guidance=self.vlm_candidate_guidance,
                isolated_prompt_template=self._candidate_refinement_template(),
                context_prompt_template=self._candidate_context_template(),
                audit_prompt_template=self._candidate_audit_template(),
                parser=self.reference_parser,
                crop_long_side=self.candidate_refinement_crop_long_side,
            )
        else:
            result = classify_candidate_batch(
                candidates=candidates,
                image=image_pil,
                vlm_name=self.vlm_name,
                candidate_objects=self.vlm_candidate_objects,
                candidate_guidance=self.vlm_candidate_guidance,
                prompt_template=self._candidate_refinement_template(),
                parser=self.reference_parser,
                crop_long_side=self.candidate_refinement_crop_long_side,
            )
        self.candidate_refinement_seconds = result.seconds
        self.candidate_refinement_raw_output = result.raw_output
        self._save_candidate_refinement_debug(result)

        assignments = []
        duplicate_counts = {}
        for label, candidate in result.accepted:
            entity = Entity(label, self.robot_camera)
            reference = self.reference_parser.parse(entity)
            duplicate_counts[label] = duplicate_counts.get(label, 0) + 1
            assignments.append(
                AssignedDetection(reference, candidate, candidate.score)
            )
        self.environment_description_list = self._emit_assignments(
            assignments,
            used_candidates=[],
            emitted_names=set(),
            duplicate_name_counts=duplicate_counts,
            duplicate_seen={},
        )

    def _segment_text_prompt_backend(
        self, backend, image_pil, image_np, orig_w, orig_h
    ):
        refs = [self.reference_parser.parse(entity) for entity in self.environment_description_list]
        if self.enable_candidate_vlm_refinement:
            self._segment_refined_text_candidates(
                backend,
                image_pil,
                image_np,
                orig_w,
                orig_h,
                refs,
            )
            return
        groups: dict[str, list[VisualReference]] = {}
        for ref in refs:
            if ref.group_key:
                groups.setdefault(ref.group_key, []).append(ref)

        assignable_refs: list[VisualReference] = []
        global_candidates: list[DetectionCandidate] = []
        duplicate_counts = {}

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
                    f"[{backend.name} warn] fewer unique candidates than refs for "
                    f"{ref_names}: candidates={len(candidates)}"
                )

            assignable_refs.extend(group_refs)
            global_candidates.extend(candidates)

        for ref in assignable_refs:
            duplicate_counts[ref.raw_name] = duplicate_counts.get(ref.raw_name, 0) + 1

        if not assignable_refs or not global_candidates:
            self.environment_description_list = []
            return

        self._annotate_candidate_support_context(global_candidates)

        assignments = self.assigner.assign_text_prompt_global(
            assignable_refs,
            global_candidates,
            parser=self.reference_parser,
            image_width=orig_w,
            image_height=orig_h,
        )
        assigned_ref_ids = {id(assignment.reference) for assignment in assignments}
        for ref in assignable_refs:
            if id(ref) not in assigned_ref_ids:
                print(f"[{backend.name} reject] no global assignment for '{ref.raw_name}'")

        self.environment_description_list = self._emit_assignments(
            assignments,
            used_candidates=[],
            emitted_names=set(),
            duplicate_name_counts=duplicate_counts,
            duplicate_seen={},
        )

    def _annotate_candidate_support_context(
        self, candidates: list[DetectionCandidate]
    ) -> None:
        """Record containment in an observed support without assigning semantics.

        GroundingDINO may return the same small red object for both cube and
        button prompts.  Containment of a compact candidate inside a much larger
        observed support is useful visual evidence for later category scoring.
        """
        supports = []
        for candidate in candidates:
            label = candidate.label or candidate.prompt
            parsed = self.reference_parser.parse_label(label)
            if parsed.class_label in SUPPORT_CLASS_LABELS:
                supports.append(candidate)

        for candidate in candidates:
            candidate.metadata.pop("inside_support_region", None)
            candidate_area = max(1.0, bbox_area(candidate.bbox))
            center_x, center_y = candidate.center
            containing = []
            for support in supports:
                if support is candidate:
                    continue
                support_area = max(1.0, bbox_area(support.bbox))
                if candidate_area >= 0.50 * support_area:
                    continue
                x0, y0, x1, y1 = support.bbox
                if x0 <= center_x <= x1 and y0 <= center_y <= y1:
                    containing.append(support)
            if containing:
                closest = min(containing, key=lambda item: bbox_area(item.bbox))
                candidate.metadata["inside_support_region"] = {
                    "support_source_id": closest.source_id,
                    "candidate_to_support_area_ratio": candidate_area
                    / max(1.0, bbox_area(closest.bbox)),
                }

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
                self._apply_perspective_pick_correction()
                self._update_scene_graph()
                self.build_frame_with_masks_and_centers(np.array(self.image.convert("RGB")))
                self._refresh_debug_records()
                return True
        self.environment_description_list.append(entity)
        self._apply_perspective_pick_correction()
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(np.array(self.image.convert("RGB")))
        self._refresh_debug_records()
        return True

    def _entity_display_label(self, entity: Entity) -> str:
        base_name = str(entity.base_name or entity.name).strip()
        parsed = self.reference_parser.parse(entity)
        if base_name in COLORABLE_ALLOWED_LABELS and parsed.color:
            return f"{parsed.color} {base_name}"
        return base_name

    @staticmethod
    def _encode_vlm_image(image: Image.Image) -> str:
        buffered = BytesIO()
        image.convert("RGB").save(buffered, format="PNG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _annotate_spatial_instance_roles(self):
        """Expose geometry-derived aliases for small repeated-instance groups.

        Executable entity names remain stable internal identifiers.  Spatial
        language must not infer a role from those identifiers, so groups of two
        or three visually identical instances receive explicit aliases derived
        from their final pixel geometry.
        """
        groups = {}
        for entity in self.environment_description_list:
            display_label = self._entity_display_label(entity)
            groups.setdefault(display_label, []).append(entity)

        for display_label, members in groups.items():
            for entity in members:
                entity.debug_metadata = dict(entity.debug_metadata or {})
                entity.debug_metadata.pop("spatial_alias", None)

            positioned = [
                entity
                for entity in members
                if getattr(entity, "pixel_pos", None) is not None
            ]
            if len(positioned) != len(members) or len(members) not in {2, 3}:
                continue

            positioned.sort(
                key=lambda entity: (
                    float(entity.pixel_pos[0]),
                    float(entity.pixel_pos[1]),
                    str(entity.name),
                )
            )
            roles = ("left", "right") if len(positioned) == 2 else (
                "left",
                "middle",
                "right",
            )
            for role, entity in zip(roles, positioned):
                entity.image_position_hint = role
                entity.debug_metadata["spatial_alias"] = f"{role} {display_label}"

    def run(self, image, depth_image_m=None, vlm_image=None):
        self.depth_image_m = depth_image_m
        self.debug_records = []
        self.candidate_refinement_seconds = 0.0
        self.candidate_refinement_raw_output = ""

        self.image = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        image_rgb_np = np.array(self.image.convert("RGB"))

        vlm_source = vlm_image if vlm_image is not None else image
        vlm_pil = Image.fromarray(cv.cvtColor(vlm_source, cv.COLOR_BGR2RGB))
        self.segmentation_image = self._select_segmentation_image(vlm_pil)
        self._save_input_debug_images(vlm_pil, self.segmentation_image)
        ollama_image = self._encode_vlm_image(vlm_pil)
        if vlm_image is not None:
            print("Starting VLM with alternate RGB image")
        else:
            print("Starting VLM")
        vlm = VLM(
            self.vlm_name,
            ollama_image,
            candidate_objects=self.vlm_candidate_objects,
            candidate_guidance=self.vlm_candidate_guidance,
            known_object_names=(
                self.vlm_known_object_names
                if self.enable_vlm_known_object_context
                else None
            ),
        )
        entities_name_found = vlm.run_and_parse()
        self._save_labo_text("initial_vlm_prompt.txt", vlm.prompt)
        self._save_labo_text("initial_vlm_raw.txt", vlm.raw_output)
        self._save_labo_text(
            "initial_vlm_parsed.json",
            json.dumps(entities_name_found, indent=2),
        )
        self.environment_description_list = [
            Entity(name, self.robot_camera) for name in entities_name_found
        ]

        print("Starting Segmentation")
        self.segmentation(self.segmentation_image)
        self._remember_vlm_object_names(
            [
                entity.name
                for entity in self.environment_description_list
                if getattr(entity, "found", True)
            ]
        )

        self.last_vlm_seconds = (
            vlm.last_inference_seconds + self.candidate_refinement_seconds
        )
        print(f"VLM Total Inference time = {self.last_vlm_seconds}s")

        self.update_object_distances(depth_image_m)
        self._apply_perspective_pick_correction()
        self._annotate_spatial_instance_roles()
        self._annotate_visible_destination_subregions()
        self._update_scene_graph()
        self.build_frame_with_masks_and_centers(image_rgb_np)
        self._refresh_debug_records()
        self._save_labo_final_outputs()
        self.initialize_trackers()

        return (
            self.environment_description_list,
            vlm.raw_output,
            self.frame_with_masks_and_centers,
        )
