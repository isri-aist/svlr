from xml.parsers.expat import model
from src.vlm import VLM
from src.entity import Entity
from src.object_distance_estimator import ObjectDistanceEstimator

from transformers import EdgeTamVideoModel, Sam2VideoProcessor
import torch

from tools.robot_tool import RobotCamera
import matplotlib.pyplot as plt
import numpy as np
import cv2 as cv
import base64
from PIL import Image
from lang_sam import LangSAM
from io import BytesIO
import skimage.measure as sim
import skimage.transform as sit
import textwrap

TARGET_W = 640
TARGET_H = 360


def resize_frame_for_inference(frame):
    """
    Downscale frame to 640x360 for EdgeTAM/SAM2 inference,
    keep aspect ratio safe, and return:
    - small frame (for model)
    - original frame
    - scale ratios to convert masks back
    """
    orig_h, orig_w = frame.shape[:2]

    small = cv.resize(frame, (TARGET_W, TARGET_H), interpolation=cv.INTER_AREA)

    scale_x = orig_w / TARGET_W
    scale_y = orig_h / TARGET_H

    return small, frame, (scale_x, scale_y)


class Perception:
    def __init__(
        self,
        robot_camera: RobotCamera,
        vlm_name: str,
        vlm_provider: str,
        debug_rgbd: bool = False,
        vlm_candidate_objects=None,
    ):
        self.robot_camera = robot_camera
        self.debug_rgbd = bool(debug_rgbd)
        self.vlm_name = vlm_name
        self.vlm_provider = vlm_provider
        self.vlm_candidate_objects = list(vlm_candidate_objects or [])
        if vlm_provider != "Ollama":
            raise NotImplementedError(
                f"VLM provider {vlm_provider} not implemented yet, only Ollama is supported."
            )
        self.seg_model_name = "language-segment-anything"

        self.environment_description_list = []  # entity class list
        self.mask_opacity = 0.2
        self.distance_estimator = ObjectDistanceEstimator()

        self.image = None
        self.depth_image_m = None
        self.frame_with_masks_and_centers = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.edgetam_model = EdgeTamVideoModel.from_pretrained(
            "yonigozlan/EdgeTAM-hf"
        ).to(self.device, dtype=torch.float16)
        self.edgetam_processor = Sam2VideoProcessor.from_pretrained(
            "yonigozlan/EdgeTAM-hf"
        )
        self.inference_sessions = {}  # key: entity_name -> session

        self.session_reset_interval = 100  # reset every N frames to avoid memory leak
        self.local_frame_idx = {}  # key: entity_name -> local frame index
        self.edgetam_session = None

    def initialize_trackers(self):
        frame_np = np.array(self.image.convert("RGB")).copy()

        # Downscale for EdgeTAM
        small_frame, original_frame, (sx, sy) = resize_frame_for_inference(frame_np)

        for entity in self.environment_description_list:
            if not entity.found:
                continue

            session = self.edgetam_processor.init_video_session(
                inference_device=self.device, dtype=torch.float16
            )

            # Scale bbox to small frame
            x0, y0, x1, y1 = map(int, entity.bbox)
            x0 = int(x0 / sx)
            y0 = int(y0 / sy)
            x1 = int(x1 / sx)
            y1 = int(y1 / sy)
            input_boxes = [[[x0, y0, x1, y1]]]

            rgb_small_pil = Image.fromarray(small_frame)
            inputs = self.edgetam_processor(
                rgb_small_pil, device=self.device, return_tensors="pt"
            )
            original_size = inputs.original_sizes[0]

            self.edgetam_processor.add_inputs_to_inference_session(
                inference_session=session,
                frame_idx=0,
                obj_ids=1,
                input_boxes=input_boxes,
                original_size=original_size,
            )

            self.inference_sessions[entity.name] = session
            self.local_frame_idx[entity.name] = 1
            entity.tracked = True

    def reset_all_session(self):
        """Safely resets all EdgeTAM sessions to prevent memory leaks."""
        for entity in self.environment_description_list:
            # Delete old session
            old_session = self.inference_sessions.get(entity.name, None)
            if old_session:
                del old_session
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def _reset_session(self, entity, current_frame_np):
        """Safely resets an EdgeTAM session for a single entity."""
        print(
            f"[EdgeTAM] Resetting session for '{entity.name}' to prevent memory leak..."
        )

        # Delete old session
        old_session = self.inference_sessions.get(entity.name, None)
        if old_session:
            del old_session

        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

        # Downscale frame
        small_frame, original_frame, (sx, sy) = resize_frame_for_inference(
            current_frame_np
        )

        # Recreate session
        session = self.edgetam_processor.init_video_session(
            inference_device=self.device,
            dtype=torch.float16,
        )

        # Scale bbox to small frame
        x0, y0, x1, y1 = map(int, entity.bbox)
        x0 = int(x0 / sx)
        y0 = int(y0 / sy)
        x1 = int(x1 / sx)
        y1 = int(y1 / sy)
        input_boxes = [[[x0, y0, x1, y1]]]

        rgb_small_pil = Image.fromarray(small_frame)
        inputs = self.edgetam_processor(
            rgb_small_pil, device=self.device, return_tensors="pt"
        )
        original_size = inputs.original_sizes[0]

        self.edgetam_processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=1,
            input_boxes=input_boxes,
            original_size=original_size,
        )

        self.inference_sessions[entity.name] = session
        self.local_frame_idx[entity.name] = 1

    def update_trackers(self, frame, depth_image_m=None):
        if depth_image_m is not None:
            self.depth_image_m = depth_image_m

        frame_np = np.array(
            Image.fromarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        ).copy()

        # Downscale for EdgeTAM
        small_frame, original_frame, (sx, sy) = resize_frame_for_inference(frame_np)

        for entity in self.environment_description_list:
            if not entity.found or not entity.tracked:
                continue

            session = self.inference_sessions.get(entity.name, None)
            if session is None:
                continue

            # Handle VRAM-safe session reset
            if self.local_frame_idx[entity.name] % self.session_reset_interval == 0:
                self._reset_session(entity, frame_np)
                session = self.inference_sessions[entity.name]

            # Prepare input
            rgb_small_pil = Image.fromarray(small_frame)
            with torch.inference_mode():
                inputs = self.edgetam_processor(
                    images=rgb_small_pil, device=self.device, return_tensors="pt"
                )

                pixel_values = inputs.pixel_values[0].half().contiguous()

                with torch.cuda.amp.autocast(dtype=torch.float16):
                    outputs = self.edgetam_model(
                        inference_session=session, frame=pixel_values
                    )

                mask_tensor = self.edgetam_processor.post_process_masks(
                    [outputs.pred_masks],
                    original_sizes=inputs.original_sizes,
                    binarize=True,
                )[0]

            # Mask to numpy
            mask_np = mask_tensor.squeeze().cpu().numpy()
            if mask_np.size == 0 or np.isnan(mask_np).any():
                mask_np = np.zeros(small_frame.shape[:2], dtype=np.uint8)
            else:
                mask_np = (mask_np * 255).astype(np.uint8)

            # Upscale mask back to original frame
            mask_np = cv.resize(
                mask_np,
                (original_frame.shape[1], original_frame.shape[0]),
                interpolation=cv.INTER_NEAREST,
            )

            # Compute centroid and bbox
            centroid, bbox = self.centroid_segmentation(mask_np)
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

            # increment local index
            self.local_frame_idx[entity.name] += 1

        self.update_object_distances(depth_image_m)

        # Build visualization
        self.build_frame_with_masks_and_centers(original_frame)
        return self.environment_description_list, cv.cvtColor(
            self.frame_with_masks_and_centers, cv.COLOR_RGB2BGR
        )

    @staticmethod
    def _pixel_from_estimate_or_centroid(estimate, centroid):
        if (
            estimate is not None
            and getattr(estimate, "distance_valid", False)
            and getattr(estimate, "pixel_pos", None) is not None
        ):
            return tuple(int(value) for value in estimate.pixel_pos)
        return (int(centroid[0]), int(centroid[1]))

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
        """Update detected entities with robust camera-to-object distance.

        Distance is computed from valid depth pixels in the entity mask when
        available, then from the central part of the bounding box as fallback.
        This enriches perception metadata and provides the depth used by the
        pixel-to-camera projection path.
        """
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
    def _resize_mask_to_shape(mask, shape):
        if mask is None:
            return None
        height, width = shape[:2]
        mask_np = np.asarray(mask)
        if mask_np.ndim == 3:
            mask_np = np.squeeze(mask_np)
        if mask_np.ndim != 2:
            return None
        if mask_np.shape[:2] != (height, width):
            mask_np = cv.resize(
                mask_np.astype(np.uint8),
                (width, height),
                interpolation=cv.INTER_NEAREST,
            )
        return mask_np

    def build_frame_with_masks_and_centers(self, original_frame):
        """
        Combine original frame + yellow semi-transparent masks + red centroids with labels.
        """

        masks = []
        labels = []
        bboxes = []
        centers = []
        robot_coords = []
        distance_labels = []
        for entity in self.environment_description_list:
            if not entity.found or entity.mask is None or not entity.tracked:
                continue
            masks.append(entity.mask)
            labels.append(entity.name)
            centers.append(entity.pixel_pos)
            bboxes.append(entity.bbox)
            robot_coords.append(entity.robot_frame_pos)
            if entity.distance_valid and entity.distance_m is not None:
                distance_labels.append(f"d={entity.distance_m:.2f}m")
            else:
                distance_labels.append("")
            # print(f"Entity '{entity.name}' at pixel {entity.pixel_pos} and robot frame {entity.robot_frame_pos}")

        # Ensure frame is BGR uint8
        frame = original_frame.copy()
        if frame.dtype != np.uint8:
            frame = (frame * 255).astype(np.uint8)
        if frame.shape[2] == 3:
            # If this was in RGB (from PIL), convert to BGR
            frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)

        # Create an overlay for mask blending
        overlay = frame.copy()
        mask_color = (0, 255, 255)  # yellow in BGR

        for mask in masks:
            if mask is None:
                continue

            # Ensure mask is binary uint8
            if mask.max() <= 1.0:
                mask = (mask * 255).astype(np.uint8)
            mask_bin = (mask > 127).astype(np.uint8)

            # Colorize the mask and overlay it
            colored_mask = np.zeros_like(frame, dtype=np.uint8)
            colored_mask[:, :] = mask_color
            overlay = np.where(mask_bin[..., None].astype(bool), colored_mask, overlay)

        # Blend the overlay and the original frame
        blended = cv.addWeighted(
            frame, 1 - self.mask_opacity, overlay, self.mask_opacity, 0
        )

        # Draw bounding boxes, centroids and labels
        for bbox, label, (x, y), robot_coord, distance_label in zip(
            bboxes, labels, centers, robot_coords, distance_labels
        ):
            x0, y0, x1, y1 = map(int, bbox)
            cv.rectangle(blended, (x0, y0), (x1, y1), (0, 255, 255), 2)  # yellow box
            x, y = int(x), int(y)
            cv.circle(blended, (x, y), 6, (0, 0, 255), -1)  # red dot
            cv.putText(
                blended,
                label,
                (x + 10, y - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv.LINE_AA,
            )
            text_y = y + 10
            if robot_coord is not None:
                coord_text = f"({robot_coord[0]*1000:.0f}, {robot_coord[1]*1000:.0f}, {robot_coord[2]*1000:.0f})mm"
                wrapped_text = textwrap.fill(coord_text, width=30)
                cv.putText(
                    blended,
                    wrapped_text,
                    (x + 10, text_y),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 255),
                    1,
                    cv.LINE_AA,
                )
                text_y += 18
            if distance_label:
                cv.putText(
                    blended,
                    distance_label,
                    (x + 10, text_y),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 0, 0),
                    1,
                    cv.LINE_AA,
                )

        # Save result (keep as RGB for consistency with self.image)
        self.frame_with_masks_and_centers = blended

    def centroid_segmentation(self, map):
        """
        Connected component analysis to find the region with the highest median value, and return the centroid of each region.
        """
        resize_image_format = (64, 64)
        im_resized = sit.resize(map, resize_image_format)
        # Apply gaussian blur, threshold and finally labeling the image
        label_map = sim.label(cv.GaussianBlur(im_resized, ksize=(5, 5), sigmaX=1) > 0.3)

        # segmentation
        regions = sim.regionprops(label_map)

        # If no regions are found, return None
        if regions == []:
            return None, None

        # find the region with the highest median value
        median, best_region = -1, None
        for region in regions:
            values = im_resized[region.coords[:, 0], region.coords[:, 1]]
            if np.median(values) > median:
                median = np.median(values)
                best_region = region

        # Calculate the centroid and bounding box of the best region
        centroid = list(best_region.centroid)
        centroid[0] *= map.shape[0] / resize_image_format[0]
        centroid[1] *= map.shape[1] / resize_image_format[1]

        bbox = list(best_region.bbox)
        bbox[0] *= map.shape[0] / resize_image_format[0]
        bbox[2] *= map.shape[0] / resize_image_format[0]
        bbox[1] *= map.shape[1] / resize_image_format[1]
        bbox[3] *= map.shape[1] / resize_image_format[1]

        centroid = centroid[::-1]
        bbox = [bbox[1], bbox[0], bbox[3], bbox[2]]

        return centroid, bbox

    @staticmethod
    def _instance_group_key(name):
        """Exact-label grouping key for duplicate VLM outputs.

        This intentionally does NOT canonicalize labels like "left red cube"
        into "cube". It only groups truly identical VLM strings, which keeps
        the perception behavior close to the original SVLR pipeline while still
        allowing outputs such as ["cube", "cube"] to produce cube_1/cube_2.
        """
        return " ".join(str(name or "").strip().lower().split())

    @staticmethod
    def _safe_instance_prefix(name):
        text = str(name or "object").strip().replace(" ", "_")
        text = "".join(ch for ch in text if ch.isalnum() or ch in "_-")
        return text or "object"

    @staticmethod
    def _to_numpy_array(values):
        if values is None:
            return None
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        return np.asarray(values)

    def _mask_to_uint8(self, mask):
        mask_np = self._to_numpy_array(mask)
        if mask_np is None:
            return None
        mask_np = np.squeeze(mask_np)
        if mask_np.ndim != 2:
            return None
        if mask_np.dtype != np.uint8:
            if mask_np.max() <= 1.0:
                mask_np = (mask_np > 0.5).astype(np.uint8) * 255
            else:
                mask_np = (mask_np > 127).astype(np.uint8) * 255
        else:
            mask_np = (mask_np > 127).astype(np.uint8) * 255
        return mask_np

    @staticmethod
    def _mask_iou(mask_a, mask_b):
        if mask_a is None or mask_b is None:
            return 0.0
        a = np.asarray(mask_a) > 127
        b = np.asarray(mask_b) > 127
        if a.shape != b.shape:
            return 0.0
        inter = np.logical_and(a, b).sum()
        union = np.logical_or(a, b).sum()
        if union == 0:
            return 0.0
        return float(inter) / float(union)

    def _select_best_masks(self, masks, scores, desired_count):
        """Return up to desired_count high-score, non-duplicate masks.

        For normal single labels this is equivalent to the original SVLR behavior:
        keep only the best mask. For duplicate VLM labels, keep top-K masks so
        multiple identical/similar objects can be represented.
        """
        if masks is None or len(masks) == 0:
            return []
        scores_np = self._to_numpy_array(scores)
        if scores_np is None or np.size(scores_np) == 0:
            return []
        scores_np = np.asarray(scores_np, dtype=np.float32).reshape(-1)
        n = min(len(masks), len(scores_np))
        selected = []
        for idx in np.argsort(scores_np[:n])[::-1]:
            mask = self._mask_to_uint8(masks[int(idx)])
            if mask is None:
                continue
            # Avoid returning the same mask twice if the backend duplicates boxes.
            if any(self._mask_iou(mask, existing_mask) >= 0.75 for existing_mask, _ in selected):
                continue
            selected.append((mask, float(scores_np[int(idx)])))
            if len(selected) >= max(1, int(desired_count)):
                break
        return selected

    def segmentation(self):
        print(f"Run Image Segmentation model {self.seg_model_name}")
        model = LangSAM()

        image_pil = self.image.convert("RGB").copy()
        image_np = np.array(image_pil)
        orig_w, orig_h = self.image.size

        # Original SVLR behavior: use the VLM text itself as segmentation prompt.
        # Minimal extension: if the VLM lists the exact same object label multiple
        # times, keep top-K masks and rename them label_1, label_2, ... .
        groups = {}
        for entity in list(self.environment_description_list):
            key = self._instance_group_key(entity.name)
            if not key:
                continue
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

            with torch.cuda.amp.autocast(dtype=torch.float16):
                result = model.predict([image_pil], [prompt])[0]

            masks = result.get("masks") if isinstance(result, dict) else None
            scores = result.get("scores") if isinstance(result, dict) else None
            selected_masks = self._select_best_masks(masks, scores, desired_count)

            if not selected_masks:
                print(f"No segmentation found for '{prompt}', skipping.")
                continue

            if duplicate_group:
                print(
                    f"[base+duplicates segmentation] prompt='{prompt}' "
                    f"duplicate_count={desired_count} -> kept {len(selected_masks)} mask(s)"
                )
            else:
                print(f"[base segmentation] prompt='{prompt}' -> kept best mask")

            for instance_idx, (raw_mask, score) in enumerate(selected_masks, start=1):
                center, bbox = self.centroid_segmentation(raw_mask)
                if center is None or bbox is None:
                    continue

                mask_h, mask_w = raw_mask.shape[:2]
                center = [
                    center[0] * orig_w / mask_w,
                    center[1] * orig_h / mask_h,
                ]
                x0, y0, x1, y1 = bbox
                bbox = [
                    x0 * orig_w / mask_w,
                    y0 * orig_h / mask_h,
                    x1 * orig_w / mask_w,
                    y1 * orig_h / mask_h,
                ]

                if duplicate_group:
                    entity_name = f"{self._safe_instance_prefix(prompt)}_{instance_idx}"
                    entity = Entity(entity_name, self.robot_camera)
                else:
                    entity = grouped_entities[0]

                mask = self._resize_mask_to_shape(raw_mask, image_np.shape)
                estimate = self.distance_estimator.estimate(
                    self.depth_image_m, bbox=bbox, mask=mask
                )
                pixel_pos = self._pixel_from_estimate_or_centroid(estimate, center)
                entity.update_position(
                    pixel_pos,
                    bbox=bbox,
                    mask=mask,
                    distance_estimate=estimate,
                )
                self._log_rgbd_position_estimate(entity, estimate, bbox)
                segmented_entities.append(entity)

        if not segmented_entities:
            print("No objects found in segmentation.")
            self.environment_description_list = []
            return

        self.environment_description_list = segmented_entities
        self.build_frame_with_masks_and_centers(image_np)

    def segment_one_entity(self, entity_name: str):
        """
        Segment one entity from the image and add it to the environment description list.
        Returns True if successful, False otherwise.
        """
        print(
            f"Run Image Segmentation model {self.seg_model_name} for entity '{entity_name}'"
        )
        # Initialize model
        model = LangSAM()

        # Convert PIL to RGB and keep original NumPy for processing
        image_pil = self.image.convert("RGB").copy()
        # image_np = np.array(image_pil)

        with torch.cuda.amp.autocast(dtype=torch.float16):
            result = model.predict([image_pil], [entity_name])[0]

        # Take only the highest‑confidence mask
        masks = result["masks"]
        scores = result["scores"]
        if scores is None or np.size(scores) == 0 or masks is None or len(masks) == 0:
            print(f"No segmentation found for '{entity_name}', skipping.")
            return False

        best_idx = int(np.argmax(scores))
        best_mask = masks[best_idx].astype(np.uint8) * 255

        # Compute centroid & bbox
        center, bbox = self.centroid_segmentation(best_mask)
        if center is None or bbox is None:
            return False
        # Store 2D center
        center[0] = center[0] * self.image.size[0] / best_mask.shape[1]
        center[1] = center[1] * self.image.size[1] / best_mask.shape[0]
        # Scale bounding boxes
        x0, y0, x1, y1 = bbox
        bbox = [
            x0 * self.image.size[0] / best_mask.shape[1],
            y0 * self.image.size[1] / best_mask.shape[0],
            x1 * self.image.size[0] / best_mask.shape[1],
            y1 * self.image.size[1] / best_mask.shape[0],
        ]

        # After computing mask and bbox
        entity = Entity(entity_name, self.robot_camera)
        mask = self._resize_mask_to_shape(
            best_mask, (self.image.size[1], self.image.size[0])
        )
        estimate = self.distance_estimator.estimate(
            self.depth_image_m, bbox=bbox, mask=mask
        )
        pixel_pos = self._pixel_from_estimate_or_centroid(estimate, center)
        entity.update_position(
            pixel_pos,
            bbox=bbox,
            mask=mask,
            distance_estimate=estimate,
        )
        self._log_rgbd_position_estimate(entity, estimate, bbox)

        # Initialize EdgeTam session
        session = self.edgetam_processor.init_video_session(
            inference_device=self.device, dtype=torch.float16
        )
        inputs = self.edgetam_processor(
            self.image.convert("RGB"), device=self.device, return_tensors="pt"
        )
        original_size = inputs.original_sizes[0]
        x0, y0, x1, y1 = map(int, bbox)
        input_boxes = [[[x0, y0, x1, y1]]]
        self.edgetam_processor.add_inputs_to_inference_session(
            inference_session=session,
            frame_idx=0,
            obj_ids=1,
            input_boxes=input_boxes,
            original_size=original_size,
        )
        self.inference_sessions[entity_name] = session
        entity.tracked = True
        entity.found = True

        #  Check if entity with same name already exists, if so replace it
        for i, existing_entity in enumerate(self.environment_description_list):
            if existing_entity.name == entity_name:
                self.environment_description_list[i] = entity
                return True

        self.environment_description_list.append(entity)

        return True

    def run(self, image, depth_image_m=None):
        self.depth_image_m = depth_image_m

        # Convert BGR (OpenCV) to RGB
        self.image = Image.fromarray(cv.cvtColor(image, cv.COLOR_BGR2RGB))

        # Convert to base64 string
        buffered = BytesIO()
        self.image.save(buffered, format="JPEG")
        ollama_image = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # VLM
        print("Starting VLM")
        vlm = VLM(
            self.vlm_name,
            ollama_image,
            candidate_objects=self.vlm_candidate_objects,
        )
        entities_name_found = vlm.run_and_parse()
        self.environment_description_list = [
            Entity(name, self.robot_camera) for name in entities_name_found
        ]

        # Segmentation
        print("Starting Segmentation")
        self.segmentation()

        # Estimate camera-to-object distance when depth is available.
        self.update_object_distances(depth_image_m)
        self.build_frame_with_masks_and_centers(np.array(self.image.convert("RGB")))

        # Initialize trackers
        self.initialize_trackers()

        return (
            self.environment_description_list,
            vlm.raw_output,
            cv.cvtColor(self.frame_with_masks_and_centers, cv.COLOR_RGB2BGR),
        )
