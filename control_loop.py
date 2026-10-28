from src.llm import LLM
from src.perception import Perception
from src.perception_backends import resolve_segmentation_backend
from src.vlm import VLM
from src.prompt_generator import PromptGenerator
from src.action import ActionManager
from src.action_retry import run_llm_with_retry
from src.world_memory import WorldMemory
from tools.read_json import read_robot_json
from tools.robot_tool import RobotCamera
from src.entity import Entity
from typing import List

import argparse
import torch


class ControlLoop:
    def __init__(self, args: argparse.Namespace, node=None):

        # Initialize the robot information
        self.robot_name = args.robot_name
        self.robot_info = read_robot_json(self.robot_name)

        # Save LLM parameters
        self.llm_temperature = args.llm_temperature
        self.llm_name = args.llm_name
        self.enable_llm_retry = bool(getattr(args, "enable_llm_retry", False))
        # Full text of the last prompt sent to the LLM, shown in the UI.
        self.last_llm_prompt = ""
        self.llm_provider = args.llm_provider
        self.llm_is_chat = args.llm_is_chat
        self.llm_thinking = getattr(args, "llm_thinking", False)
        self.llm = None

        self.vlm_name = args.vlm_name
        self.vlm_provider = args.vlm_provider
        self.vlm_candidate_objects = self._resolve_vlm_candidate_objects(args)
        self.vlm_candidate_guidance = self._resolve_vlm_candidate_guidance(args)
        self.enable_vlm_known_object_context = bool(
            getattr(args, "enable_vlm_known_object_context", False)
        )
        if self.vlm_candidate_objects:
            print(
                "VLM object hints enabled: "
                f"{len(self.vlm_candidate_objects)} candidate labels"
            )
        if self.enable_vlm_known_object_context:
            print("VLM known-object context enabled from the second observation")

        self.llm_is_vlm = True if self.llm_name == self.vlm_name else False
        if self.llm_is_vlm:
            print("LLM is VLM")
        print("LLM thinking mode: " f"{'enabled' if self.llm_thinking else 'disabled'}")

        self.node = node  # ROS node will be initialized in main.py

        robot_camera = RobotCamera(args, node=self.node)
        requested_segmentation_backend = getattr(args, "segmentation_backend", "auto")
        segmentation_backend = resolve_segmentation_backend(
            requested_segmentation_backend,
            self.robot_name,
            simulation=bool(getattr(args, "simulation", False)),
        )
        if str(requested_segmentation_backend).strip().lower().replace("-", "_") in {
            "auto",
            "default",
        }:
            print(f"Perception backend auto-selected: {segmentation_backend}")

        # Initialize perception
        self.perception = Perception(
            robot_camera=robot_camera,
            vlm_name=self.vlm_name,
            vlm_provider=self.vlm_provider,
            debug_rgbd=getattr(args, "debug_rgbd_perception", False),
            vlm_candidate_objects=self.vlm_candidate_objects,
            vlm_candidate_guidance=self.vlm_candidate_guidance,
            enable_vlm_known_object_context=self.enable_vlm_known_object_context,
            segmentation_backend=segmentation_backend,
            grounded_sam2_repo_path=getattr(args, "grounded_sam2_repo_path", None),
            grounded_sam2_sam2_checkpoint=getattr(
                args, "grounded_sam2_sam2_checkpoint", None
            ),
            grounded_sam2_sam2_config=getattr(
                args, "grounded_sam2_sam2_config", "configs/sam2.1/sam2.1_hiera_l.yaml"
            ),
            grounded_sam2_grounding_dino_config=getattr(
                args, "grounded_sam2_grounding_dino_config", None
            ),
            grounded_sam2_grounding_dino_checkpoint=getattr(
                args, "grounded_sam2_grounding_dino_checkpoint", None
            ),
            grounded_sam2_box_threshold=getattr(
                args, "grounded_sam2_box_threshold", 0.35
            ),
            grounded_sam2_text_threshold=getattr(
                args, "grounded_sam2_text_threshold", 0.25
            ),
            qwen3_vl_bbox_provider=getattr(args, "qwen3_vl_bbox_provider", "ollama"),
            qwen3_vl_bbox_model=getattr(args, "qwen3_vl_bbox_model", "qwen3-vl"),
            qwen3_vl_bbox_ollama_url=getattr(
                args, "qwen3_vl_bbox_ollama_url", "http://127.0.0.1:11434"
            ),
            qwen3_vl_bbox_timeout=getattr(args, "qwen3_vl_bbox_timeout", 120.0),
            qwen3_vl_bbox_temperature=getattr(args, "qwen3_vl_bbox_temperature", 0.0),
            qwen3_vl_bbox_coordinate_mode=getattr(
                args, "qwen3_vl_bbox_coordinate_mode", "qwen_relative_1000"
            ),
            sam3_provider=getattr(args, "sam3_provider", "http"),
            sam3_server_url=getattr(args, "sam3_server_url", "http://127.0.0.1:7868"),
            sam3_repo_path=getattr(args, "sam3_repo_path", None),
            sam3_score_threshold=getattr(args, "sam3_score_threshold", 0.0),
            sam3_max_detections=getattr(args, "sam3_max_detections", 20),
            sam3_timeout=getattr(args, "sam3_timeout", 120.0),
            locateanything_provider=getattr(args, "locateanything_provider", "http"),
            locateanything_server_url=getattr(
                args, "locateanything_server_url", "http://127.0.0.1:7869"
            ),
            locateanything_model=getattr(
                args, "locateanything_model", "nvidia/LocateAnything-3B"
            ),
            locateanything_generation_mode=getattr(
                args, "locateanything_generation_mode", "hybrid"
            ),
            locateanything_temperature=getattr(args, "locateanything_temperature", 0.0),
            locateanything_max_new_tokens=getattr(
                args, "locateanything_max_new_tokens", 256
            ),
            locateanything_timeout=getattr(args, "locateanything_timeout", 120.0),
            locateanything_mask_backend=getattr(
                args, "locateanything_mask_backend", "sam2"
            ),
            locateanything_max_boxes_per_reference=getattr(
                args, "locateanything_max_boxes_per_reference", 3
            ),
            enable_depth_mask_validation=getattr(
                args, "enable_depth_mask_validation", False
            ),
            depth_mask_min_valid_ratio=getattr(
                args, "depth_mask_min_valid_ratio", 0.03
            ),
            depth_mask_min_valid_pixels=getattr(
                args, "depth_mask_min_valid_pixels", 12
            ),
            depth_mask_outlier_threshold_m=getattr(
                args, "depth_mask_outlier_threshold_m", 0.035
            ),
            depth_mask_max_depth_span_m=getattr(
                args, "depth_mask_max_depth_span_m", 0.12
            ),
            depth_mask_min_clean_pixels=getattr(
                args, "depth_mask_min_clean_pixels", 20
            ),
            enable_scene_graph=getattr(args, "enable_scene_graph", False),
            scene_graph_near_distance_m=getattr(
                args, "scene_graph_near_distance_m", 0.12
            ),
            scene_graph_vertical_threshold_m=getattr(
                args, "scene_graph_vertical_threshold_m", 0.04
            ),
            scene_graph_lateral_threshold_m=getattr(
                args, "scene_graph_lateral_threshold_m", 0.03
            ),
            scene_graph_max_relations_per_entity=getattr(
                args, "scene_graph_max_relations_per_entity", 6
            ),
            enable_edgetam_tracking=getattr(args, "enable_edgetam_tracking", False),
            segmentation_use_vlm_image=getattr(
                args, "segmentation_use_vlm_image", False
            ),
            debug_input_image_dir=getattr(
                args, "perception_input_debug_dir", "/tmp/svlr_perception_inputs"
            ),
            perception_labo_dir=getattr(args, "perception_labo_dir", None),
            enable_candidate_vlm_refinement=getattr(
                args, "enable_candidate_vlm_refinement", False
            ),
            candidate_grounding_query_mode=getattr(
                args, "candidate_grounding_query_mode", "separate"
            ),
            candidate_refinement_prompt_file=getattr(
                args, "candidate_refinement_prompt_file", None
            ),
            candidate_context_prompt_file=getattr(
                args, "candidate_context_prompt_file", None
            ),
            candidate_audit_prompt_file=getattr(
                args, "candidate_audit_prompt_file", None
            ),
            candidate_refinement_crop_long_side=getattr(
                args, "candidate_refinement_crop_long_side", 256
            ),
            separate_nested_candidates=getattr(
                args, "separate_nested_candidates", False
            ),
        )

        # Initialize world memory shared by the prompt generator and action manager
        self.world_memory = WorldMemory()

        # Initialize the prompt generator
        self.prompt_generator = PromptGenerator(
            robot_info=self.robot_info,
            perception=self.perception,
            world_memory=self.world_memory,
        )

        # Initialize action
        self.action = ActionManager(
            robot_info=self.robot_info,
            perception=self.perception,
            world_memory=self.world_memory,
        )
        print("Control loop initialized")

    def _resolve_vlm_candidate_objects(self, args):
        """Resolve optional object-label hints for the VLM.

        This is intentionally generic and only enabled by CLI flags, so real
        robot runs keep their previous open-vocabulary behavior by default.
        """
        if getattr(args, "disable_vlm_object_hints", False):
            return []

        candidates = []
        preset = getattr(args, "vlm_object_preset", "none")
        if preset == "auto":
            preset = (
                "rmbench" if getattr(args, "robot_name", "") == "RMBENCH" else "none"
            )
        if preset and preset != "none":
            candidates.extend(VLM.candidates_from_preset(preset))

        csv_candidates = getattr(args, "vlm_candidate_objects", "")
        if csv_candidates:
            candidates.extend(VLM.candidates_from_csv(csv_candidates))

        candidate_file = getattr(args, "vlm_candidate_objects_file", "")
        if candidate_file:
            candidates.extend(VLM.candidates_from_file(candidate_file))

        # Deduplicate while preserving order.
        resolved = []
        seen = set()
        for item in candidates:
            name = str(item).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            resolved.append(name)
        return resolved

    def _resolve_vlm_candidate_guidance(self, args):
        if getattr(args, "disable_vlm_object_hints", False):
            return ""

        guidance_parts = []
        preset = getattr(args, "vlm_object_preset", "none")
        if preset == "auto":
            preset = (
                "rmbench" if getattr(args, "robot_name", "") == "RMBENCH" else "none"
            )
        if preset and preset != "none":
            guidance = VLM.guidance_from_preset(preset)
            if guidance:
                guidance_parts.append(guidance)

        guidance_file = getattr(args, "vlm_candidate_guidance_file", "")
        if guidance_file:
            from pathlib import Path

            guidance_parts.append(
                Path(guidance_file).expanduser().read_text(encoding="utf-8").strip()
            )

        return "\n".join(part for part in guidance_parts if part)

    def perception_run(self, image, depth_image_m=None, vlm_image=None):
        environment_description_list, vlm_raw_output, frame_with_masks_and_centers = (
            self.perception.run(
                image,
                depth_image_m=depth_image_m,
                vlm_image=vlm_image,
            )
        )
        self.world_memory.update_from_observation(environment_description_list)
        return (
            environment_description_list,
            vlm_raw_output,
            frame_with_masks_and_centers,
        )

    def language_run(self, user_input, environment_description_list: List[Entity]):
        prompt = self.prompt_generator.run(user_input, environment_description_list)
        # Initialize the LLM model
        print("Starting LLM")
        self.llm = LLM(
            model_name=self.llm_name,
            temperature=self.llm_temperature,
            provider=self.llm_provider,
            is_chat=self.llm_is_chat,
            llm_is_vlm=self.llm_is_vlm,
            thinking=self.llm_thinking,
        )
        print(f"Generated Prompt:\n{self.llm.render_prompt(prompt)}")
        self.action.notifications.clear()

        def ask(text: str) -> str:
            self.last_llm_prompt = self.llm.render_prompt(text)
            return self.llm.run(text)

        result = run_llm_with_retry(
            ask,
            prompt,
            self.action,
            retry=self.enable_llm_retry,
        )
        llm_output = result.output
        # Reset the LLM model to free up GPU memory
        self.llm = None
        torch.cuda.empty_cache()
        print(f"LLM Response:\n{llm_output}")
        if result.executable:
            self.action_run(
                llm_output,
                environment_description_list,
                clear_notifications=False,
            )
        else:
            self.action.robot_action_class.reset_actions()
        print(f"Generated actions:\n{self.get_actions()}")
        return self.get_actions(), llm_output

    def sync_environment_positions_from_memory(
        self, environment_description_list: List[Entity]
    ):
        """Apply completed robot-side poses before a no-VLM continuation round."""
        for entity in environment_description_list or []:
            name = getattr(entity, "name", "")
            record = self.world_memory.objects.get(name)
            if record is None or record.current_position_robot is None:
                continue
            entity.robot_frame_pos = list(record.current_position_robot)

    def action_run(
        self,
        llm_output: str,
        environment_description_list: List[Entity],
        clear_notifications: bool = True,
    ):
        self.action.run(
            llm_output,
            environment_description_list,
            clear_notifications=clear_notifications,
        )

    def reset_session(self):
        """Reset per-episode state while keeping models/controllers configured."""
        self.llm = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.world_memory = WorldMemory()
        self.action.notifications.clear()
        self.last_llm_prompt = ""
        self.prompt_generator.world_memory = self.world_memory
        self.action.world_memory = self.world_memory
        self.action.pending_memory_updates = []
        self.action.robot_action_class.reset_actions()

        self.perception.reset_all_session()
        self.perception.environment_description_list = []
        self.perception.vlm_known_object_names = []
        self.perception.debug_records = []
        self.perception.frame_with_masks_and_centers = None
        self.perception.image = None
        self.perception.segmentation_image = None
        self.perception.depth_image_m = None
        self.perception.inference_sessions.clear()
        self.perception.local_frame_idx.clear()

    def action_tracking(self, environment_description_list: List[Entity]):
        return self.action.action_tracking(environment_description_list)

    def get_current_action(self):
        return self.action.robot_action_class.current_action()

    def action_step_success(self):
        all_steps_successful = self.action.robot_action_class.action_step_success()
        if all_steps_successful:
            self.action.commit_completed_actions()
        return all_steps_successful

    def get_actions(self):
        return self.action.robot_action_class.action_names

    def all_actions_finished(self):
        return self.action.robot_action_class.all_actions_finished

    def action_counter(self):
        return (
            self.action.robot_action_class.action_step,
            self.action.robot_action_class.current_action_step,
        )

    def set_robot_pose(self, pose: List[float]):
        self.perception.robot_camera.robot_last_pose = pose

    def get_readable_actions(self):
        return self.action.robot_action_class.get_readable_actions()

    def get_readable_current_low_level_action(self):
        return self.action.robot_action_class.get_readable_current_low_level_action()
