import time
import copy
from actions.call_actions import call_robot_class
from src.entity import Entity
from src.perception import Perception

try:
    from sentence_transformers import SentenceTransformer, util
except Exception as exc:
    SentenceTransformer = None
    util = None
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = exc
else:
    _SENTENCE_TRANSFORMERS_IMPORT_ERROR = None

from difflib import SequenceMatcher
import json
import re
import os
import statistics
import math
import numpy as np

from typing import List, Optional

from src.world_memory import WorldMemory


class ActionManager:
    def __init__(
        self,
        robot_info: dict,
        perception: Perception,
        world_memory: Optional[WorldMemory] = None,
    ):
        self.robot_info = robot_info
        self.robot_actions = self.robot_info["actions"]
        self.robot_actions_name = [action["name"] for action in self.robot_actions]
        self.robot_action_class = call_robot_class(self.robot_info["robot_name"])
        if hasattr(self.robot_action_class, "set_runtime_context"):
            self.robot_action_class.set_runtime_context(perception=perception)
        self.perception = perception
        self.world_memory = world_memory or WorldMemory()
        self.pending_memory_updates = []

        # Initialize the similarity model when sentence-transformers is compatible.
        # Grounded-SAM-2/GroundingDINO currently requires an older transformers version,
        # so sentence-transformers may fail to import. In that case we fall back to
        # deterministic text matching, which is enough for RMBench action names.
        self.similarity_model = None
        self.robot_actions_embedding = None

        if SentenceTransformer is not None:
            try:
                model_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "similarity_model",
                    "all-MiniLM-L6-v2",
                )
                self.similarity_model = SentenceTransformer(model_path)
                self.robot_actions_embedding = self.similarity_model.encode(
                    self.robot_actions_name, convert_to_tensor=True
                ).cpu()
            except Exception as exc:
                print(f"Warning: sentence-transformers disabled, using text matching fallback: {exc}")
                self.similarity_model = None
                self.robot_actions_embedding = None
        else:
            print(
                "Warning: sentence-transformers unavailable, using text matching fallback: "
                f"{_SENTENCE_TRANSFORMERS_IMPORT_ERROR}"
            )

    def run(
        self,
        action_text: str,
        environment_description_list: List[Entity],
        user_instruction: str | None = None,
    ):
        action_list = []
        self.pending_memory_updates = []
        self.world_memory.update_from_observation(environment_description_list)
        llm_output_action_list = parse_action_text(action_text=action_text)
        print(f"Actions found in the LLM Response:\n{llm_output_action_list}")

        planning_entities = self._planning_entities_from_environment(
            environment_description_list
        )

        # Use sentence similarity to ensure that LLM output matches actions defined in robot_action.json and parameters defined by the VLM (environment_description_list)
        for llm_action in llm_output_action_list:
            parameters = []  # List of Entity objects corresponding to the parameters
            action_name = self.most_similar(
                target=llm_action["action"],
                compare_list=self.robot_actions_name,
                embedded_compare_list=self.robot_actions_embedding,
            )

            if llm_action["param"] != "None":
                for llm_parameter in llm_action["param"]:
                    # Prefer exact unique instance names such as cube_1/cube_2.
                    # Fall back to simple spatial words (left/right/top/bottom), then
                    # sentence similarity for legacy prompts.
                    p = self._match_entity_parameter(
                        llm_parameter,
                        list(planning_entities.values()),
                    )
                    parameters.append(p)
            else:
                parameters = None

            print(f"Formatted Action: {action_name}, Parameters: {parameters}")
            action_list.append({"action": action_name, "param": parameters})
            self._remember_pending_action(action_name, parameters)
            self._apply_planned_action_effect(
                action_name,
                parameters,
                planning_entities,
            )

        self._apply_explicit_orientation_constraint(
            action_list,
            user_instruction=user_instruction,
        )

        if not action_list:
            print("No executable robot actions in LLM response.")
            self.robot_action_class.reset_actions()
            return

        plan_errors = self._validate_executable_plan(action_list)
        if plan_errors:
            print("Rejected impossible robot action plan:")
            for error in plan_errors:
                print(f"- {error}")
            self.world_memory.record_rejected_plan(action_list, plan_errors)
            self.pending_memory_updates = []
            self.robot_action_class.reset_actions()
            return

        for executable_action in action_list:
            if executable_action["param"] is None:
                param = (None,)
            else:
                param = executable_action["param"]

            self.robot_action_class.add_actions(executable_action["action"], *param)

        self.robot_action_class.action_finished = False

    @staticmethod
    def _instruction_requires_opposite_orientations(user_instruction: str | None):
        """Return whether natural language explicitly requires orientation contrast."""
        return bool(
            re.search(
                r"\b(?:different|opposite|reversed|contrasting)\s+orientations?\b",
                str(user_instruction or ""),
                flags=re.IGNORECASE,
            )
        )

    def _apply_explicit_orientation_constraint(
        self,
        action_list: list[dict],
        user_instruction: str | None,
    ):
        """Map an explicit two-object orientation contrast to action metadata.

        The LLM still selects the objects and observed destination subregions. This
        generic executable-plan normalization only makes the already-supported
        orientation modifier reliable when the instruction explicitly requests two
        different/opposite orientations and the plan contains exactly two subregion
        placements.
        """
        if not self._instruction_requires_opposite_orientations(user_instruction):
            return

        subregion_destinations = []
        for item in action_list:
            if item.get("action") != "pick_and_place":
                continue
            params = item.get("param") or []
            if len(params) < 2:
                continue
            destination = params[1]
            if bool(getattr(destination, "is_destination_subregion", False)):
                subregion_destinations.append(destination)

        # "Opposite" is unambiguous for a pair. Do not guess a multi-object
        # orientation pattern when the command or plan contains more placements.
        if len(subregion_destinations) != 2:
            print(
                "[orientation constraint] explicit contrast not normalized: "
                f"resolved_subregion_placements={len(subregion_destinations)}"
            )
            return

        reversed_destinations = []
        for destination in subregion_destinations:
            metadata = getattr(destination, "debug_metadata", {}).get(
                "destination_subregion", {}
            )
            try:
                delta = float(metadata.get("orientation_delta_degrees", 0.0))
            except (TypeError, ValueError):
                delta = 0.0
            if abs(delta) >= 90.0:
                reversed_destinations.append(destination)

        if len(reversed_destinations) == 1:
            print(
                "[orientation constraint] explicit contrast already represented "
                "by exactly one reversed subregion destination"
            )
            return
        if reversed_destinations:
            print(
                "[orientation constraint] ambiguous plan not normalized: "
                f"reversed_subregion_placements={len(reversed_destinations)}"
            )
            return

        destination = subregion_destinations[-1]
        metadata = destination.debug_metadata["destination_subregion"]
        metadata["orientation_delta_degrees"] = 180.0
        if not re.search(
            r"\b(?:reversed|opposite) orientation\b",
            str(destination.name),
            flags=re.IGNORECASE,
        ):
            destination.name = f"{destination.name} with reversed orientation"
        print(
            "[orientation constraint] applied explicit two-object contrast to "
            f"destination={destination.name!r}"
        )

    def _validate_executable_plan(self, action_list: list[dict]) -> list[str]:
        errors = []
        for idx, executable_action in enumerate(action_list, start=1):
            action_name = executable_action.get("action")
            params = executable_action.get("param")
            if action_name not in self.robot_actions_name:
                errors.append(f"step {idx}: unknown action '{action_name}'")
                continue

            if action_name == "pick_and_place":
                if not params or len(params) < 2:
                    errors.append(f"step {idx}: pick_and_place requires two parameters")
                    continue
                pick_entity, destination_entity = params[0], params[1]
                if pick_entity is None or destination_entity is None:
                    errors.append(f"step {idx}: pick_and_place has an unresolved parameter")
                    continue
                if bool(getattr(pick_entity, "is_symbolic_position", False)):
                    errors.append(f"step {idx}: cannot pick a symbolic position")
                if bool(getattr(pick_entity, "is_destination_subregion", False)):
                    errors.append(f"step {idx}: cannot pick a destination subregion")
                if getattr(pick_entity, "name", None) == getattr(destination_entity, "name", None):
                    errors.append(f"step {idx}: cannot place an object onto itself")
            elif action_name == "pick_up":
                if not params or params[0] is None:
                    errors.append(f"step {idx}: pick_up requires one resolved object")
                elif bool(getattr(params[0], "is_symbolic_position", False)):
                    errors.append(f"step {idx}: cannot pick up a symbolic position")
                elif bool(getattr(params[0], "is_destination_subregion", False)):
                    errors.append(f"step {idx}: cannot pick up a destination subregion")
            elif action_name == "press":
                if not params or params[0] is None:
                    errors.append(f"step {idx}: press requires one resolved target")
                elif bool(getattr(params[0], "is_symbolic_position", False)):
                    errors.append(f"step {idx}: cannot press a symbolic position")
            elif params is not None and any(param is None for param in params):
                errors.append(f"step {idx}: action '{action_name}' has an unresolved parameter")

        # Symbolic initial locations are single-occupancy slots. Track only
        # objects that this plan intends to pick, leaving ordinary support and
        # container placements untouched. A direct A -> B-initial move while B
        # is still there is unsafe and must use the generic temporary buffer.
        picked_names = {
            getattr(item.get("param", [None])[0], "name", None)
            for item in action_list
            if item.get("action") == "pick_and_place" and item.get("param")
        }
        picked_names.discard(None)
        remembered_arrangement = self.world_memory._current_symbolic_arrangement()
        # Only objects manipulated by this plan occupy exchange slots.  Static
        # supports naturally coincide with their own initial coordinates; they
        # are surfaces, not blockers for placing a movable object there.
        occupied = {
            slot: name
            for name, slot in remembered_arrangement.items()
            if name in picked_names and slot.endswith(" initial position")
        }
        # Keep the full mapping for checked-arrangement cycle detection. Only
        # ``occupied`` above is restricted to manipulated objects.
        current_slots = dict(remembered_arrangement)
        for name in picked_names:
            current_slots.setdefault(name, f"{name} initial position")
            occupied.setdefault(current_slots[name], name)
        for idx, executable_action in enumerate(action_list, start=1):
            if executable_action.get("action") != "pick_and_place":
                continue
            params = executable_action.get("param") or []
            if len(params) < 2 or params[0] is None or params[1] is None:
                continue
            pick_name = getattr(params[0], "name", None)
            destination_name = getattr(params[1], "name", None)
            if pick_name not in picked_names or not destination_name:
                continue
            source_slot = current_slots.get(pick_name)
            if source_slot and occupied.get(source_slot) == pick_name:
                occupied.pop(source_slot, None)
            is_initial_slot = destination_name.endswith(" initial position")
            is_workspace_slot = destination_name == "free workspace position"
            if not (is_initial_slot or is_workspace_slot):
                current_slots[pick_name] = None
                continue
            occupant = occupied.get(destination_name)
            if occupant is not None and occupant != pick_name:
                errors.append(
                    f"step {idx}: destination '{destination_name}' "
                    f"is still occupied by '{occupant}'"
                )
            occupied[destination_name] = pick_name
            current_slots[pick_name] = destination_name

        # A check/press is the boundary at which WorldMemory records a tested
        # arrangement. Reject a plan whose simulated final symbolic mapping has
        # already been checked, so a stochastic planner cannot waste robot
        # motion by cycling between known configurations. This is generic state
        # validation: it neither chooses the next arrangement nor reads task
        # names, simulator goals, or validator state.
        pressed_targets = {
            getattr((item.get("param") or [None])[0], "name", None)
            for item in action_list
            if item.get("action") == "press" and item.get("param")
        }
        pressed_targets.discard(None)
        if pressed_targets and self.world_memory.checked_arrangements:
            final_arrangement = {
                name: slot
                for name, slot in current_slots.items()
                if name not in pressed_targets and slot is not None
            }
            if final_arrangement in self.world_memory.checked_arrangements:
                errors.append(
                    "final symbolic arrangement was already followed by the "
                    "requested check action"
                )
        return errors

    def _remember_pending_action(self, action_name: str, parameters):
        if action_name == "pick_and_place" and parameters and len(parameters) >= 2:
            picked_object = parameters[0]
            destination_object = parameters[1]
            if picked_object is not None and destination_object is not None:
                self.pending_memory_updates.append(
                    {
                        "action": "pick_and_place",
                        "object": picked_object.name,
                        "destination": destination_object.name,
                        "object_position_before_pick": self._position_from_entity(picked_object),
                        "destination_position": self._position_from_entity(destination_object),
                    }
                )
        elif action_name == "press" and parameters and len(parameters) >= 1:
            target = parameters[0]
            if target is not None:
                self.pending_memory_updates.append(
                    {
                        "action": "press",
                        "target": target.name,
                    }
                )
        elif action_name == "pick_up" and parameters and len(parameters) >= 1:
            target = parameters[0]
            if target is not None:
                self.pending_memory_updates.append(
                    {
                        "action": "pick_up",
                        "object": target.name,
                        "object_position_before_pick": self._position_from_entity(target),
                    }
                )

    def commit_completed_actions(self):
        if not self.pending_memory_updates:
            return

        for pending_update in self.pending_memory_updates:
            if pending_update["action"] == "pick_and_place":
                self.world_memory.apply_successful_pick_and_place(
                    object_name=pending_update["object"],
                    destination_name=pending_update["destination"],
                    object_position_before_pick=pending_update.get("object_position_before_pick"),
                    destination_position=pending_update.get("destination_position"),
                )
            elif pending_update["action"] == "press":
                self.world_memory.apply_successful_press(pending_update["target"])
            elif pending_update["action"] == "pick_up":
                self.world_memory.apply_successful_pick_up(
                    pending_update["object"],
                    pending_update.get("object_position_before_pick"),
                )

        self.pending_memory_updates = []
        print("World memory updated after successful action sequence")
        print(self.world_memory.to_prompt())

    @staticmethod
    def _position_from_entity(entity: Entity):
        position = getattr(entity, "robot_frame_pos", None)
        if position is None:
            return None
        try:
            return [float(value) for value in list(position)[:3]]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _copy_position(position):
        if position is None:
            return None
        try:
            return [float(value) for value in list(position)]
        except (TypeError, ValueError):
            return None

    def _clone_entity_for_plan(
        self,
        entity: Entity,
        *,
        name_override: str | None = None,
        position_override=None,
        symbolic_position: dict | None = None,
    ) -> Entity:
        clone = Entity(
            name_override or entity.name,
            getattr(entity, "robot_camera", None),
            base_name=getattr(entity, "base_name", None),
            source_name=getattr(entity, "source_name", None),
            segmentation_prompt=getattr(entity, "segmentation_prompt", None),
            instance_index=getattr(entity, "instance_index", None),
            instance_count=getattr(entity, "instance_count", None),
            image_position_hint=getattr(entity, "image_position_hint", None),
        )
        clone.pixel_pos = getattr(entity, "pixel_pos", None)
        clone.camera_frame_pos = self._copy_position(getattr(entity, "camera_frame_pos", None))
        clone.robot_frame_pos = self._copy_position(
            position_override
            if position_override is not None
            else getattr(entity, "robot_frame_pos", None)
        )
        clone.found = bool(getattr(entity, "found", True))
        clone.tracked = bool(getattr(entity, "tracked", False))
        clone.need_to_be_tracked = bool(getattr(entity, "need_to_be_tracked", False))
        clone.bbox = getattr(entity, "bbox", None)
        clone.mask = getattr(entity, "mask", None)
        clone.distance_m = getattr(entity, "distance_m", None)
        clone.distance_valid = bool(getattr(entity, "distance_valid", False))
        clone.distance_sample_count = int(getattr(entity, "distance_sample_count", 0))
        clone.distance_valid_ratio = float(getattr(entity, "distance_valid_ratio", 0.0))
        clone.distance_source = getattr(entity, "distance_source", "invalid")
        clone.distance_candidate_count = int(getattr(entity, "distance_candidate_count", 0))
        clone.distance_raw_valid_count = int(getattr(entity, "distance_raw_valid_count", 0))
        clone.distance_raw_median_m = getattr(entity, "distance_raw_median_m", None)
        clone.distance_mask_pixel_count = int(getattr(entity, "distance_mask_pixel_count", 0))
        clone.detection_score = getattr(entity, "detection_score", None)
        clone.detection_label = getattr(entity, "detection_label", None)
        clone.perception_backend = getattr(entity, "perception_backend", None)
        clone.debug_metadata = copy.deepcopy(
            getattr(entity, "debug_metadata", {}) or {}
        )
        clone.world_xyz_stats = copy.deepcopy(
            getattr(entity, "world_xyz_stats", {}) or {}
        )
        clone.scene_relations = list(getattr(entity, "scene_relations", []) or [])
        source_position = self._position_from_entity(entity)
        target_position = self._position_from_entity(clone)
        if source_position is not None and target_position is not None:
            delta = np.asarray(target_position[:3], dtype=np.float64) - np.asarray(
                source_position[:3], dtype=np.float64
            )
            if np.isfinite(delta).all() and float(np.linalg.norm(delta)) > 0.0:
                clone.world_xyz_stats = self._translate_planned_geometry(
                    clone.world_xyz_stats,
                    delta,
                )
                clone.debug_metadata["world_xyz_stats"] = copy.deepcopy(
                    clone.world_xyz_stats
                )
                transient = clone.debug_metadata.get("transient_held_geometry")
                if isinstance(transient, dict):
                    clone.debug_metadata["transient_held_geometry"] = (
                        self._translate_planned_geometry(transient, delta)
                    )
        if symbolic_position is not None:
            clone.debug_metadata["symbolic_position"] = dict(symbolic_position)
            clone.is_symbolic_position = True
        return clone

    @classmethod
    def _translate_planned_geometry(cls, value, delta):
        """Translate observed world coordinates while preserving local geometry.

        Planning clones may represent an object after an earlier action in the
        same LLM batch.  Their extents and rigid offsets remain unchanged, but
        every absolute world-space point must follow the planned translation.
        """
        vector3_keys = {
            "q05_m",
            "median_m",
            "q95_m",
            "asymmetric_grasp_point_m",
            "tcp_position_world_m",
            "grasp_tcp_world_m",
        }
        vector2_keys = {
            "center_world_xy_m",
            "object_center_world_xy_m",
        }
        absolute_z_keys = {
            "z_visible_q01_m",
            "z_visible_q99_m",
            "observation_z_q01_m",
            "observation_z_q99_m",
            "body_top_z_m",
            "body_surface_z_m",
            "candidate_bottom_z_m",
            "top_surface_z_m",
            "median_z_m",
            "z_q10_m",
            "z_q90_m",
            "jaw_contact_z_m",
            "lowest_finger_z_m",
            "object_bottom_world_z_m",
            "source_support_plane_world_z_m",
        }

        def translated(item, key=None):
            if isinstance(item, dict):
                return {name: translated(child, name) for name, child in item.items()}
            if isinstance(item, list):
                if key in vector3_keys and len(item) >= 3:
                    result = list(item)
                    for index in range(3):
                        result[index] = float(result[index]) + float(delta[index])
                    return result
                if key in vector2_keys and len(item) >= 2:
                    result = list(item)
                    for index in range(2):
                        result[index] = float(result[index]) + float(delta[index])
                    return result
                return [translated(child) for child in item]
            if key in absolute_z_keys:
                try:
                    return float(item) + float(delta[2])
                except (TypeError, ValueError):
                    return item
            return item

        return translated(copy.deepcopy(value))

    def _planning_entities_from_environment(
        self,
        environment_description_list: List[Entity],
    ) -> dict[str, Entity]:
        planning_entities = {}
        for entity in environment_description_list or []:
            name = getattr(entity, "name", "")
            if entity is None or not name:
                continue
            planning_entities[str(name)] = self._clone_entity_for_plan(entity)

        # Repeated instances of one visual class are normally the same physical
        # size. A mask that captures only a top face can severely under-estimate
        # Z span while sibling masks include the side walls. Use the class median
        # as a robust held-height estimate, without changing singleton geometry.
        groups = {}
        for entity in planning_entities.values():
            key = getattr(entity, "base_name", None) or entity.name
            groups.setdefault(str(key), []).append(entity)
        for key, entities in groups.items():
            heights = []
            for entity in entities:
                stats = getattr(entity, "world_xyz_stats", None)
                if not isinstance(stats, dict):
                    continue
                try:
                    height = float(stats.get("z_extent_m", 0.0))
                except (TypeError, ValueError):
                    continue
                if 0.002 < height < 0.5:
                    heights.append(height)
            if len(heights) < 2:
                continue
            robust_height = float(statistics.median(heights))
            print(
                f"[planned geometry] class={key!r} z_extents={heights} "
                f"robust_median={robust_height:.4f}"
            )
            for entity in entities:
                stats = dict(getattr(entity, "world_xyz_stats", {}) or {})
                stats["robust_instance_z_extent_m"] = robust_height
                entity.world_xyz_stats = stats
                entity.debug_metadata["world_xyz_stats"] = dict(stats)
        return planning_entities

    def _planned_held_height(self, pick_entity: Entity, destination_entity: Entity) -> float:
        height_fn = getattr(self.robot_action_class, "_entity_height_m", None)
        if callable(height_fn):
            try:
                height = float(height_fn(pick_entity))
                if height > 0.0:
                    return height
            except (TypeError, ValueError):
                pass

        pick_pos = self._position_from_entity(pick_entity)
        destination_pos = self._position_from_entity(destination_entity)
        if pick_pos is None or destination_pos is None:
            return 0.0
        try:
            return max(0.0, float(pick_pos[2]) - float(destination_pos[2]))
        except (TypeError, ValueError, IndexError):
            return 0.0

    def _planned_destination_position(
        self,
        pick_entity: Entity,
        destination_entity: Entity,
    ):
        destination_pos = self._position_from_entity(destination_entity)
        if destination_pos is None:
            return self._position_from_entity(pick_entity)

        prepare_geometry_fn = getattr(
            self.robot_action_class,
            "_prepare_transient_held_geometry",
            None,
        )
        if callable(prepare_geometry_fn):
            prepare_geometry_fn(pick_entity)

        center_fn = getattr(self.robot_action_class, "_planned_object_center_xyz", None)
        if callable(center_fn):
            try:
                center = center_fn(destination_entity, held_entity=pick_entity)
                return [float(value) for value in center[:3]]
            except (TypeError, ValueError, IndexError):
                pass

        target_fn = getattr(self.robot_action_class, "_place_target_tcp_xyz", None)
        if callable(target_fn):
            try:
                target_pos, _height, _enclosing, _symbolic = target_fn(
                    destination_entity,
                    held_entity=pick_entity,
                )
                return [float(value) for value in target_pos[:3]]
            except (TypeError, ValueError, IndexError):
                pass

        planned_pos = list(destination_pos)
        if (
            len(planned_pos) >= 3
            and not bool(getattr(destination_entity, "is_symbolic_position", False))
        ):
            planned_pos[2] += self._planned_held_height(
                pick_entity,
                destination_entity,
            )
        return planned_pos

    def _apply_planned_action_effect(
        self,
        action_name: str,
        parameters,
        planning_entities: dict[str, Entity],
    ):
        if action_name != "pick_and_place" or not parameters or len(parameters) < 2:
            return

        pick_entity = parameters[0]
        destination_entity = parameters[1]
        if pick_entity is None or destination_entity is None:
            return
        if getattr(pick_entity, "name", None) not in planning_entities:
            return

        planned_pos = self._planned_destination_position(
            pick_entity,
            destination_entity,
        )
        updated = self._clone_entity_for_plan(
            pick_entity,
            position_override=planned_pos,
        )

        place_quaternion_fn = getattr(
            self.robot_action_class,
            "_place_quaternion",
            None,
        )
        if callable(place_quaternion_fn):
            try:
                planned_quaternion = [
                    float(value)
                    for value in place_quaternion_fn(destination_entity, pick_entity)
                ]
            except (TypeError, ValueError):
                planned_quaternion = None
            if planned_quaternion is not None and len(planned_quaternion) == 4:
                updated.debug_metadata["work_quaternion"] = planned_quaternion

        symbolic_pose_fn = getattr(
            self.robot_action_class,
            "_is_symbolic_object_pose",
            None,
        )
        heading_fn = getattr(
            self.robot_action_class,
            "_entity_heading_xy",
            None,
        )
        if (
            callable(symbolic_pose_fn)
            and callable(heading_fn)
            and symbolic_pose_fn(destination_entity)
        ):
            target_heading = heading_fn(destination_entity)
            if target_heading is not None:
                stats = dict(getattr(updated, "world_xyz_stats", {}) or {})
                stats["oriented_heading_xy"] = [
                    float(target_heading[0]),
                    float(target_heading[1]),
                ]
                updated.world_xyz_stats = stats
                updated.debug_metadata["world_xyz_stats"] = dict(stats)
        updated.scene_relations = [
            {
                "type": "planned_on_or_near",
                "target": destination_entity.name,
            }
        ]
        planning_entities[pick_entity.name] = updated

    def action_tracking(self, environment_description_list: List[Entity]):
        """Update current action_dict_list with the robot coordinates of the objects in the environment based on the latest perception results."""

        current_low_level_action = self.robot_action_class.current_low_level_action()
        if current_low_level_action is None:
            print("No current action to track.")
            return False, environment_description_list
        entity_involved = current_low_level_action["entity"]
        if entity_involved is None:
            print("No entity involved in the current action.")
            return False, environment_description_list
        if current_low_level_action["tracking"] is False:
            return False, environment_description_list

        # Set the need_to_be_tracked flag for the entity involved in the low level action
        # Reset tracking flags for all others entities
        matched_entity = None
        for entity in environment_description_list:
            if entity.name == entity_involved.name:
                matched_entity = entity
                if not entity.tracked:
                    entity.need_to_be_tracked = True
            else:
                entity.reset_tracking()

        # # Check if the involved entity is still tracked
        # if matched_entity is None or not matched_entity.found:
        #     entity_involved.found = False
        #     try_count = 0
        #     while not entity_involved.found and try_count < self.max_try_to_find_entity:
        #         print(f"Entity {entity_involved.name} lost, trying to find it again ({try_count+1}/{self.max_try_to_find_entity})...")
        #         if self.perception.segment_one_entity(entity_involved.name):
        #             print(f"Entity {entity_involved.name} found again.")
        #         else:
        #             print(f"Entity {entity_involved.name} not found, please adjust the camera.")
        #             time.sleep(1)  # Wait before trying again
        #         try_count += 1
        #     if not entity_involved.found:
        #         print(f"Failed to find entity {entity_involved.name} after {self.max_try_to_find_entity} attempts. Resetting action.")
        #         self.robot_action_class.reset_action()
        #         return False, environment_description_list
        #     else:
        #         matched_entity = next((ent for ent in environment_description_list if ent.name == entity_involved.name), None)

        # print(f'Entity {entity_involved.name}, pos: {matched_entity.robot_frame_pos}, found: {matched_entity.found}')
        # Update the entity involved in the action with the latest perception results
        self.robot_action_class.sync_action(matched_entity)

        return True, environment_description_list

    @staticmethod
    def _normalize_match_text(text: str) -> str:
        text = str(text or "").strip().lower()
        text = re.sub(r"[_\-]+", " ", text)
        text = re.sub(r"[^a-z0-9 ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _match_entity_parameter(
        self,
        llm_parameter: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        if not environment_description_list:
            return None

        target_norm = self._normalize_match_text(llm_parameter)
        if not target_norm:
            return None

        # 1) Exact match against a geometry-derived spatial alias or executable
        # instance name.  Aliases deliberately avoid assigning semantics to
        # detector/instance ordinals.
        for entity in environment_description_list:
            spatial_alias = getattr(entity, "debug_metadata", {}).get("spatial_alias")
            if spatial_alias and target_norm == self._normalize_match_text(spatial_alias):
                return entity

        for entity in environment_description_list:
            if target_norm == self._normalize_match_text(entity.name):
                return entity

        subregion_entity = self._match_visible_subregion_parameter(
            target_norm,
            environment_description_list,
        )
        if subregion_entity is not None:
            return subregion_entity

        symbolic_entity = self._match_symbolic_position_parameter(
            target_norm,
            environment_description_list,
        )
        if symbolic_entity is not None:
            return symbolic_entity
        if any(
            self._extract_symbolic_position_object(target_norm, symbol)
            for symbol in ("initial", "previous", "current", "final")
        ):
            return None

        free_workspace_entity = self._match_free_workspace_parameter(
            target_norm,
            environment_description_list,
        )
        if free_workspace_entity is not None:
            return free_workspace_entity

        group_center_entity = self._match_group_center_parameter(
            target_norm,
            environment_description_list,
        )
        if group_center_entity is not None:
            return group_center_entity
        if self._parse_group_center_text(target_norm) is not None:
            return None

        # 2) Spatial disambiguation for LLM outputs such as "left cube".
        spatial_words = {"left", "right", "top", "bottom", "center", "middle"}
        requested_spatial = [word for word in spatial_words if word in target_norm.split()]
        class_candidates = []
        for entity in environment_description_list:
            names_to_check = [
                getattr(entity, "name", ""),
                getattr(entity, "base_name", ""),
                getattr(entity, "source_name", ""),
            ]
            if any(
                self._normalize_match_text(name) in target_norm
                or target_norm in self._normalize_match_text(name)
                for name in names_to_check
                if name
            ):
                class_candidates.append(entity)
        if requested_spatial and class_candidates:
            if "left" in requested_spatial:
                return min(class_candidates, key=lambda ent: (ent.pixel_pos or (1e9, 1e9))[0])
            if "right" in requested_spatial:
                return max(class_candidates, key=lambda ent: (ent.pixel_pos or (-1e9, -1e9))[0])
            if "top" in requested_spatial:
                return min(class_candidates, key=lambda ent: (ent.pixel_pos or (1e9, 1e9))[1])
            if "bottom" in requested_spatial:
                return max(class_candidates, key=lambda ent: (ent.pixel_pos or (-1e9, -1e9))[1])
            if "middle" in requested_spatial:
                ordered = sorted(
                    class_candidates,
                    key=lambda ent: (
                        (ent.pixel_pos or (float("inf"), float("inf")))[0],
                        (ent.pixel_pos or (float("inf"), float("inf")))[1],
                    ),
                )
                return ordered[(len(ordered) - 1) // 2]
            if "center" in requested_spatial:
                valid_positions = [
                    ent.pixel_pos for ent in class_candidates if ent.pixel_pos is not None
                ]
                if valid_positions:
                    center_x = sum(float(pos[0]) for pos in valid_positions) / len(valid_positions)
                    center_y = sum(float(pos[1]) for pos in valid_positions) / len(valid_positions)
                    return min(
                        class_candidates,
                        key=lambda ent: (
                            float("inf")
                            if ent.pixel_pos is None
                            else abs(float(ent.pixel_pos[0]) - center_x)
                            + abs(float(ent.pixel_pos[1]) - center_y)
                        ),
                    )
                return sorted(
                    class_candidates,
                    key=lambda ent: getattr(ent, "instance_index", None) or 0,
                )[0]

        # 3) If the LLM only says the base class and there are multiple instances,
        # choose the first deterministic instance rather than failing. The prompt now
        # tells the LLM to use exact names, but this keeps legacy commands usable.
        if class_candidates:
            return sorted(
                class_candidates,
                key=lambda ent: getattr(ent, "instance_index", None) or 0,
            )[0]

        # 4) Legacy sentence similarity over richer instance descriptions.
        compare_list = []
        for entity in environment_description_list:
            compare_list.append(
                " ".join(
                    part
                    for part in [
                        entity.name,
                        getattr(entity, "base_name", ""),
                        getattr(entity, "image_position_hint", ""),
                    ]
                    if part
                )
            )
        matched_text = self.most_similar(target=llm_parameter, compare_list=compare_list)
        matched_index = compare_list.index(matched_text)
        return environment_description_list[matched_index]

    def _match_visible_subregion_parameter(
        self,
        target_norm: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        """Resolve an observed destination subregion without task knowledge."""
        reversed_orientation = bool(
            re.search(r"\b(?:reversed|opposite) orientation\b", target_norm)
        )
        destination_text = re.sub(
            r"\s+(?:with\s+)?(?:reversed|opposite) orientation\b",
            "",
            target_norm,
        ).strip()

        for entity in environment_description_list or []:
            subregions = getattr(entity, "debug_metadata", {}).get(
                "destination_subregions", []
            )
            if not isinstance(subregions, list):
                continue
            entity_name = self._normalize_match_text(getattr(entity, "name", ""))
            for subregion in subregions:
                if not isinstance(subregion, dict):
                    continue
                label = self._normalize_match_text(subregion.get("label", ""))
                if not label or not entity_name:
                    continue
                accepted = {
                    f"{label} of {entity_name}",
                    f"{entity_name} {label}",
                }
                if destination_text not in accepted:
                    continue
                position = subregion.get("robot_xyz")
                try:
                    position = [float(value) for value in position[:3]]
                except (TypeError, ValueError, IndexError):
                    return None
                if len(position) != 3 or not all(math.isfinite(value) for value in position):
                    return None

                canonical_name = f"{subregion.get('label')} of {entity.name}"
                if reversed_orientation:
                    canonical_name += " with reversed orientation"
                destination = self._clone_entity_for_plan(
                    entity,
                    name_override=canonical_name,
                    position_override=position,
                )
                destination.is_destination_subregion = True
                destination.debug_metadata["destination_subregion"] = {
                    "parent": entity.name,
                    "label": subregion.get("label"),
                    "robot_xyz": position,
                    "pixel": subregion.get("pixel"),
                    "bbox": subregion.get("bbox"),
                    "axis_heading_xy": subregion.get("axis_heading_xy"),
                    "orientation_delta_degrees": (
                        180.0 if reversed_orientation else 0.0
                    ),
                }
                axis = subregion.get("axis_heading_xy")
                try:
                    axis = [float(axis[0]), float(axis[1])]
                except (TypeError, ValueError, IndexError):
                    axis = None
                if axis is not None and all(math.isfinite(value) for value in axis):
                    stats = dict(getattr(destination, "world_xyz_stats", {}) or {})
                    stats["principal_axis_xy"] = axis
                    destination.world_xyz_stats = stats
                    destination.debug_metadata["world_xyz_stats"] = dict(stats)
                print(
                    "[visible destination resolve] "
                    f"request={target_norm!r} parent={entity.name!r} "
                    f"label={subregion.get('label')!r} xyz={position} "
                    f"reversed={reversed_orientation}"
                )
                return destination
        return None

    def _match_symbolic_position_parameter(
        self,
        target_norm: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        for symbol in ("initial", "previous", "current", "final"):
            object_text = self._extract_symbolic_position_object(target_norm, symbol)
            if not object_text:
                continue

            base_entity = self._find_entity_by_normalized_text(
                object_text,
                environment_description_list,
            )
            if base_entity is None:
                continue

            position = self._position_for_symbol(base_entity, symbol)
            if position is None:
                continue

            symbolic_entity = self._clone_entity_for_plan(
                base_entity,
                name_override=f"{base_entity.name} {symbol} position",
                position_override=position,
                symbolic_position={
                    "object": base_entity.name,
                    "symbol": symbol,
                },
            )
            record = self.world_memory.objects.get(base_entity.name)
            if symbol == "initial" and record is not None:
                initial_heading = getattr(record, "initial_heading_xy", None)
                if initial_heading is not None:
                    stats = dict(
                        getattr(symbolic_entity, "world_xyz_stats", {}) or {}
                    )
                    stats["oriented_heading_xy"] = [
                        float(initial_heading[0]),
                        float(initial_heading[1]),
                    ]
                    symbolic_entity.world_xyz_stats = stats
                    symbolic_entity.debug_metadata["world_xyz_stats"] = dict(stats)
            return symbolic_entity
        return None

    def _match_group_center_parameter(
        self,
        target_norm: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        """Resolve a requested group center from visible entity coordinates."""
        parsed = self._parse_group_center_text(target_norm)
        if parsed is None:
            return None

        group_text, requested_count = parsed
        candidates = [
            entity
            for entity in environment_description_list or []
            if self._entity_matches_group_text(entity, group_text)
            and self._position_from_entity(entity) is not None
        ]
        if requested_count is not None and len(candidates) != requested_count:
            reconciled = self._reconcile_square_support_group(
                group_text,
                requested_count,
                environment_description_list,
            )
            if reconciled is None:
                print(
                    f"Could not resolve '{target_norm}': expected {requested_count} "
                    f"matches for '{group_text}', got {len(candidates)}"
                )
                return None
            candidates = reconciled
        if len(candidates) < 2:
            return None

        positions = [self._position_from_entity(entity) for entity in candidates]
        positions = [position for position in positions if position is not None]
        center = [
            sum(position[0] for position in positions) / len(positions),
            sum(position[1] for position in positions) / len(positions),
            statistics.median(position[2] for position in positions),
        ]
        name = f"center of the {len(positions)} {group_text}"
        entity = Entity(name, None, base_name="symbolic_position", source_name=target_norm)
        entity.robot_frame_pos = center
        entity.camera_frame_pos = list(center)
        entity.pixel_pos = None
        entity.found = True
        entity.is_symbolic_position = True
        entity.debug_metadata["symbolic_position"] = {
            "source": "visible_group_center",
            "group": group_text,
            "count": len(positions),
            "members": [candidate.name for candidate in candidates],
        }
        return entity

    def _reconcile_square_support_group(
        self,
        group_text: str,
        requested_count: int,
        environment_description_list: List[Entity],
    ) -> Optional[List[Entity]]:
        """Reconcile user/VLM names for a counted same-color square group.

        Thin square supports can be called cubes, pads, or mats in natural
        language and may receive mixed visual labels when one is partly
        occluded.  Reconciliation is accepted only when the requested color is
        explicit and the observed union has exactly the requested count.
        """
        tokens = set(self._normalize_match_text(group_text).split())
        colors = tokens.intersection(
            {
                "red",
                "blue",
                "green",
                "yellow",
                "orange",
                "purple",
                "pink",
                "cyan",
                "black",
                "white",
                "gray",
                "grey",
                "brown",
                "tan",
            }
        )
        requested_classes = tokens.intersection({"cube", "pad", "mat"})
        if len(colors) != 1 or not requested_classes:
            return None

        color = next(iter(colors))
        compatible = []
        for entity in environment_description_list or []:
            base_name = self._normalize_match_text(
                getattr(entity, "base_name", "")
            )
            if base_name not in {"cube", "pad", "mat"}:
                continue
            entity_text = self._normalize_match_text(
                " ".join(
                    str(value or "")
                    for value in (
                        getattr(entity, "name", ""),
                        getattr(entity, "source_name", ""),
                        getattr(entity, "segmentation_prompt", ""),
                        getattr(entity, "detection_label", ""),
                    )
                )
            )
            if color not in entity_text.split():
                continue
            if self._position_from_entity(entity) is not None:
                compatible.append(entity)

        if len(compatible) != requested_count:
            return None
        print(
            "[group center category reconciliation] "
            f"request={group_text!r} members={[item.name for item in compatible]}"
        )
        return compatible

    def _match_free_workspace_parameter(
        self,
        target_norm: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        if target_norm not in {
            "free workspace position",
            "free workspace location",
            "temporary workspace position",
            "temporary buffer position",
        }:
            return None

        observed = []
        support_estimates = []
        max_radius = 0.04
        for entity in environment_description_list or []:
            position = self._position_from_entity(entity)
            if position is None:
                continue
            stats = getattr(entity, "world_xyz_stats", {}) or {}
            radius = 0.04
            try:
                q05, q95 = stats.get("q05_m"), stats.get("q95_m")
                dx = max(0.0, float(q95[0]) - float(q05[0]))
                dy = max(0.0, float(q95[1]) - float(q05[1]))
                radius = max(radius, 0.5 * math.hypot(dx, dy))
                height = float(
                    stats.get("robust_instance_z_extent_m", stats.get("z_extent_m", 0.0))
                )
                if height > 0.002:
                    support_estimates.append(float(q95[2]) - height)
            except (TypeError, ValueError, IndexError):
                pass
            max_radius = max(max_radius, radius)
            observed.append(
                (
                    float(position[0]),
                    float(position[1]),
                    float(position[2]),
                    radius,
                )
            )
        if not observed:
            return None

        bounds = self.robot_info.get("workspace_bounds_m", {})
        try:
            x_min, x_max = [float(value) for value in bounds.get("x", [-0.32, 0.32])]
            y_min, y_max = [float(value) for value in bounds.get("y", [-0.28, 0.10])]
        except (TypeError, ValueError):
            return None
        centroid_x = sum(item[0] for item in observed) / len(observed)
        centroid_y = sum(item[1] for item in observed) / len(observed)
        # ``clearance`` below already subtracts each observed object's radius.
        # The remaining separation must fit the buffered object plus a small
        # collision margin.
        required_clearance = max_radius + 0.025
        candidates = []
        step = 0.04
        x = x_min
        while x <= x_max + 1e-9:
            y = y_min
            while y <= y_max + 1e-9:
                clearance = min(
                    math.hypot(x - ox, y - oy) - radius
                    for ox, oy, _oz, radius in observed
                )
                if clearance >= required_clearance:
                    travel = math.hypot(x - centroid_x, y - centroid_y)
                    candidates.append((travel, -clearance, x, y))
                y += step
            x += step
        if not candidates:
            return None
        _travel, _clearance, x, y = min(candidates)
        if support_estimates:
            z = float(statistics.median(support_estimates))
        else:
            z = float(statistics.median(item[2] for item in observed))

        entity = Entity(
            "free workspace position",
            None,
            base_name="symbolic_position",
            source_name=target_norm,
        )
        entity.robot_frame_pos = [float(x), float(y), z]
        entity.camera_frame_pos = list(entity.robot_frame_pos)
        entity.pixel_pos = None
        entity.found = True
        entity.is_symbolic_position = True
        entity.debug_metadata["symbolic_position"] = {
            "source": "free_workspace",
            "clearance_m": float(-_clearance),
            "workspace_bounds_m": {"x": [x_min, x_max], "y": [y_min, y_max]},
        }
        return entity

    @staticmethod
    def _parse_group_center_text(target_norm: str) -> Optional[tuple[str, Optional[int]]]:
        patterns = [
            r"^(?:center|centre|middle) of (?:the )?(?:(\d+) )?(.+)$",
            r"^(?:the )?(?:center|centre|middle) (?:of|between) (?:the )?(?:(\d+) )?(.+)$",
        ]
        for pattern in patterns:
            match = re.match(pattern, target_norm)
            if match is None:
                continue
            count_text, group_text = match.groups()
            group_text = re.sub(
                r"\b(visible|objects|items|supports|supporting)\b",
                " ",
                group_text,
            )
            group_text = re.sub(r"\s+", " ", group_text).strip()
            if group_text:
                return group_text, int(count_text) if count_text else None
        return None

    def _entity_matches_group_text(self, entity: Entity, group_text: str) -> bool:
        singular = lambda token: token[:-1] if token.endswith("s") else token
        stop_words = {"the", "a", "an", "of", "all"}
        wanted = {
            singular(token)
            for token in self._normalize_match_text(group_text).split()
            if token not in stop_words
        }
        entity_text = " ".join(
            str(value or "")
            for value in (
                getattr(entity, "name", ""),
                getattr(entity, "base_name", ""),
                getattr(entity, "source_name", ""),
                getattr(entity, "segmentation_prompt", ""),
                getattr(entity, "detection_label", ""),
            )
        )
        available = {
            singular(token)
            for token in self._normalize_match_text(entity_text).split()
        }
        return bool(wanted) and wanted.issubset(available)

    @staticmethod
    def _extract_symbolic_position_object(target_norm: str, symbol: str) -> str | None:
        suffixes = [
            f" {symbol} position",
            f" {symbol} pose",
            f" {symbol} location",
        ]
        for suffix in suffixes:
            if target_norm.endswith(suffix):
                object_text = target_norm[: -len(suffix)].strip()
                return object_text or None

        prefixes = [
            f"{symbol} position of ",
            f"{symbol} pose of ",
            f"{symbol} location of ",
        ]
        for prefix in prefixes:
            if target_norm.startswith(prefix):
                object_text = target_norm[len(prefix):].strip()
                return object_text or None
        return None

    def _find_entity_by_normalized_text(
        self,
        object_text: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        object_norm = self._normalize_match_text(object_text)
        if not object_norm:
            return None

        for entity in environment_description_list:
            spatial_alias = getattr(entity, "debug_metadata", {}).get("spatial_alias")
            if spatial_alias and object_norm == self._normalize_match_text(spatial_alias):
                return entity

        for entity in environment_description_list:
            if object_norm == self._normalize_match_text(getattr(entity, "name", "")):
                return entity

        candidates = []
        for entity in environment_description_list:
            names_to_check = [
                getattr(entity, "name", ""),
                getattr(entity, "base_name", ""),
                getattr(entity, "source_name", ""),
            ]
            if any(
                self._normalize_match_text(name) == object_norm
                for name in names_to_check
                if name
            ):
                candidates.append(entity)
        if len(candidates) == 1:
            return candidates[0]
        return None

    def _position_for_symbol(self, entity: Entity, symbol: str):
        if symbol == "current":
            return self._position_from_entity(entity)

        record = self.world_memory.objects.get(getattr(entity, "name", ""))
        if record is None:
            return None
        return {
            "initial": record.initial_position_robot,
            "previous": record.previous_position_robot,
            "final": record.final_position_robot,
        }.get(symbol)

    def most_similar(self, target: str, compare_list: list, embedded_compare_list=None):
        if not compare_list:
            return None

        if self.similarity_model is not None and util is not None:
            try:
                embedded_target = self.similarity_model.encode(
                    target, convert_to_tensor=True
                ).cpu()

                if embedded_compare_list is None:
                    embedded_compare_list = self.similarity_model.encode(
                        compare_list, convert_to_tensor=True
                    ).cpu()

                similarities = util.cos_sim(embedded_target, embedded_compare_list)[0]
                most_similar_index = similarities.argmax().item()
                return compare_list[most_similar_index]
            except Exception as exc:
                print(f"Warning: similarity model failed, using text fallback: {exc}")

        def norm(value: str) -> str:
            value = str(value or "").lower().strip()
            value = re.sub(r"[_\-]+", " ", value)
            value = re.sub(r"[^a-z0-9 ]+", " ", value)
            value = re.sub(r"\s+", " ", value).strip()
            return value

        target_norm = norm(target)
        if not target_norm:
            return compare_list[0]

        # Prefer exact normalized match.
        for item in compare_list:
            if norm(item) == target_norm:
                return item

        target_tokens = set(target_norm.split())

        def score(item: str) -> float:
            item_norm = norm(item)
            item_tokens = set(item_norm.split())
            token_overlap = len(target_tokens & item_tokens) / max(1, len(target_tokens | item_tokens))
            seq = SequenceMatcher(None, target_norm, item_norm).ratio()
            substring_bonus = 0.25 if target_norm in item_norm or item_norm in target_norm else 0.0
            return seq + token_overlap + substring_bonus

        return max(compare_list, key=score)


def parse_action_text(action_text: str):
    """
    Parse the JSON output from the VLM/LLM that describes robot actions.

    Expected format:
    [
      { "action": "pick and place", "parameters": ["toothpaste tube", "cup"] },
      { "action": "open", "parameters": ["cup lid"] }
    ]

    Returns:
        list[dict]: A list of dicts with keys 'action' and 'param'.
    """
    # Try to extract valid JSON (in case the model includes markdown formatting)
    try:
        # Remove markdown-style code fences if present
        clean_text = re.sub(r"```(?:json)?", "", action_text).strip()
        action_list_raw = json.loads(clean_text)
    except json.JSONDecodeError:
        print("⚠️ Warning: JSON decoding failed. Attempting fallback parsing.")
        action_list_raw = []

    # Normalize the data to your expected internal format
    action_list = []
    for entry in action_list_raw:
        if not isinstance(entry, dict):
            continue
        action_name = entry.get("action", "").strip()
        parameters = entry.get("parameters", [])
        # Ensure parameters is always a list
        if isinstance(parameters, str):
            parameters = [parameters]
        elif not isinstance(parameters, list):
            parameters = []
        action_list.append(
            {
                "action": action_name,
                "param": [p.strip() for p in parameters if isinstance(p, str)],
            }
        )

    return action_list
