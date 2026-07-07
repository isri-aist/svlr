import time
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
    ):
        action_list = []
        self.pending_memory_updates = []
        self.world_memory.update_from_observation(environment_description_list)
        llm_output_action_list = parse_action_text(action_text=action_text)
        print(f"Actions found in the LLM Response:\n{llm_output_action_list}")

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
                        environment_description_list,
                    )
                    parameters.append(p)
            else:
                parameters = None

            print(f"Formatted Action: {action_name}, Parameters: {parameters}")
            action_list.append({"action": action_name, "param": parameters})
            self._remember_pending_action(action_name, parameters)

        for executable_action in action_list:
            if executable_action["param"] is None:
                param = (None,)
            else:
                param = executable_action["param"]

            self.robot_action_class.add_actions(executable_action["action"], *param)

        self.robot_action_class.action_finished = False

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

        # 1) Exact match against the executable instance name.
        for entity in environment_description_list:
            if target_norm == self._normalize_match_text(entity.name):
                return entity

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
            if "center" in requested_spatial or "middle" in requested_spatial:
                return sorted(
                    class_candidates,
                    key=lambda ent: abs((ent.pixel_pos or (0.5, 0.5))[0] - 0.5)
                    + abs((ent.pixel_pos or (0.5, 0.5))[1] - 0.5),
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
