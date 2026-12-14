import copy
from actions.call_actions import call_robot_class
from src.action_geometry import (
    entity_footprint_center_xy,
    home_view_box,
    home_view_box_points,
    xy_footprint_extent,
)
from src.entity import Entity
from src.perception import Perception
from src.placement_geometry import entity_height_m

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
import statistics
import math
import numpy as np

from typing import List, Optional

from src.grasp_check import EMPTY, read_grasp, width_text
from src.world_memory import WorldMemory

# Hugging Face id of the sentence-similarity model matching LLM output to actions.
SIMILARITY_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

# Directions of an offset, as seen in the home view.
OFFSET_DIRECTIONS = ("left", "right", "forward", "back")

# distance_cm of a vague amount ("a bit"): default_offset_cm of the robot config.
DEFAULT_DISTANCE = "default"
# direction of "a bit more": the direction of the last offset, from world memory.
SAME_DIRECTION = "same"

# Workspace for robot configs without workspace_bounds_m: the RMBench table.
DEFAULT_WORKSPACE_BOUNDS_M = {"x": (-0.32, 0.32), "y": (-0.28, 0.10)}

# How far the measured TCP pose may be from init_pose for the camera image to
# still count as the home view.
HOME_VIEW_POSITION_TOLERANCE_M = 0.01
HOME_VIEW_ANGLE_TOLERANCE_RAD = 0.05


def offset_problem(offset) -> Optional[str]:
    """Why an LLM ``offset`` value is malformed, or None when it is usable."""
    if not isinstance(offset, list) or not offset:
        return 'offset must be a non-empty list of {"direction", "distance_cm"} objects'
    for component in offset:
        if not isinstance(component, dict):
            return (
                "each offset component must be an object with direction and "
                "distance_cm"
            )
        direction = component.get("direction")
        if direction not in (*OFFSET_DIRECTIONS, SAME_DIRECTION):
            return (
                f"unknown offset direction {direction!r}; "
                f"use one of {', '.join((*OFFSET_DIRECTIONS, SAME_DIRECTION))}"
            )
        distance = component.get("distance_cm")
        if distance != DEFAULT_DISTANCE and not _positive_number(distance):
            return (
                "offset distance_cm must be a positive number of centimetres "
                f'or "{DEFAULT_DISTANCE}", got {distance!r}'
            )
    return None


def _positive_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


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
        self.world_memory = world_memory or WorldMemory()
        self.pending_memory_updates = []
        # Returns the gripper state dict of the robot bridge, or None. Injected
        # by the controller; without it, grasps are trusted, not verified.
        self.gripper_state_provider = None
        # Short messages for the operator (shown in the UI), e.g. a failed grasp.
        self.notifications: List[str] = []

        # Initialize the similarity model when sentence-transformers is compatible.
        # Grounded-SAM-2/GroundingDINO currently requires an older transformers version,
        # so sentence-transformers may fail to import. In that case we fall back to
        # deterministic text matching, which is enough for RMBench action names.
        self.similarity_model = None
        self.robot_actions_embedding = None

        if SentenceTransformer is not None:
            try:
                # Downloaded from Hugging Face on first use, then read from the
                # local cache (~/.cache/huggingface, or $HF_HOME).
                self.similarity_model = SentenceTransformer(SIMILARITY_MODEL_ID)
                self.robot_actions_embedding = self.similarity_model.encode(
                    self.robot_actions_name, convert_to_tensor=True
                ).cpu()
            except Exception as exc:
                print(
                    f"Warning: sentence-transformers disabled, using text matching fallback: {exc}"
                )
                self.similarity_model = None
                self.robot_actions_embedding = None
        else:
            print(
                "Warning: sentence-transformers unavailable, using text matching fallback: "
                f"{_SENTENCE_TRANSFORMERS_IMPORT_ERROR}"
            )

    def notify(self, message: str):
        """Tell the operator something went wrong, e.g. a lost grasp or a refusal."""
        print(f"[SVLR] {message}")
        self.notifications.append(message)
        del self.notifications[:-5]

    def holds_between_prompts(self) -> bool:
        """True for robots whose pick_up keeps the object for a later place."""
        return bool(getattr(self.robot_action_class, "hold_after_pick_up", False))

    def _held_object_lost(self) -> bool:
        """Re-read the gripper; forget the held object if it closed on nothing."""
        held_name = self.world_memory.held_object
        if not held_name:
            return False
        verdict, state = read_grasp(self.gripper_state_provider)
        if verdict != EMPTY:
            return False
        self.world_memory.release_held_object()
        self.notify(
            f"Lost {held_name}: the gripper closed on nothing "
            f"({width_text(state)}); it is no longer held."
        )
        return True

    @staticmethod
    def invalid_action_json(action_text: str) -> Optional[str]:
        """Why the LLM output is not a usable action list, or None if it is."""
        clean_text = re.sub(r"```(?:json)?", "", action_text or "").strip()
        try:
            parsed = json.loads(clean_text)
        except json.JSONDecodeError as exc:
            return f"invalid JSON syntax ({exc.msg} at line {exc.lineno} column {exc.colno})"
        if not isinstance(parsed, list):
            return "the answer is not a JSON array"
        for index, entry in enumerate(parsed, start=1):
            if not isinstance(entry, dict) or not isinstance(entry.get("action"), str):
                return f'item {index} is not an object with an "action" string'
            if "offset" in entry:
                malformed_offset = offset_problem(entry["offset"])
                if malformed_offset:
                    return f"item {index} has a malformed offset: {malformed_offset}"
        return None

    def unavailable_actions(self, action_text: str) -> list[str]:
        """Action names in the LLM output that this robot does not offer.

        Judged on the raw name, before ``most_similar`` would silently map it to
        the nearest listed action. Spelling variants (case, ``_`` vs space) of a
        listed action are accepted.
        """
        available = {self._action_key(name) for name in self.robot_actions_name}
        unavailable = []
        for llm_action in parse_action_text(action_text=action_text):
            name = llm_action["action"]
            if self._action_key(name) not in available and name not in unavailable:
                unavailable.append(name)
        return unavailable

    @staticmethod
    def _action_key(name: str) -> str:
        return re.sub(r"[\s_\-]+", " ", str(name or "")).strip().lower()

    def run(
        self,
        action_text: str,
        environment_description_list: List[Entity],
        clear_notifications: bool = True,
    ):
        action_list = []
        self.pending_memory_updates = []
        if clear_notifications:
            self.notifications.clear()
        self.world_memory.update_from_observation(environment_description_list)
        llm_output_action_list = parse_action_text(action_text=action_text)
        print(f"Actions found in the LLM Response:\n{llm_output_action_list}")

        planning_entities = self._planning_entities_from_environment(
            environment_description_list
        )

        # Object held by the gripper while the plan is built; a ``place`` takes it
        # as hidden last parameter, because the LLM only names the destination.
        planned_held = (
            self.world_memory.held_entity if self.world_memory.held_object else None
        )
        # Anchor of an offset place without a destination: the held object's
        # pre-pick position, remembered when it was held by an earlier command,
        # observed now when a pick_up in this answer grasps it.
        planned_held_anchor = (
            self._offset_anchor(
                planned_held,
                getattr(
                    self.world_memory.objects.get(self.world_memory.held_object),
                    "previous_position_robot",
                    None,
                ),
            )
            if planned_held is not None
            else None
        )

        # Use sentence similarity to ensure that LLM output matches actions defined in robot_action.json and parameters defined by the VLM (environment_description_list)
        for llm_action in llm_output_action_list:
            parameters = []  # List of Entity objects corresponding to the parameters
            offset_refusal = None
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

            if self.holds_between_prompts():
                if action_name == "place":
                    destination = parameters[-1] if parameters else None
                    if "offset" in llm_action:
                        anchor = (
                            self._offset_anchor(destination)
                            if destination is not None
                            else planned_held_anchor
                        )
                        offset, offset_refusal = self._resolve_offset(
                            llm_action["offset"]
                        )
                        destination = self._offset_target(planned_held, anchor, offset)
                    parameters = [destination, planned_held]
                    planned_held = planned_held_anchor = None
                elif action_name == "pick_up" and parameters:
                    planned_held = parameters[0]
                    planned_held_anchor = self._offset_anchor(planned_held)
                elif action_name == "pick_and_place":
                    planned_held = planned_held_anchor = None

            print(f"Formatted Action: {action_name}, Parameters: {parameters}")
            planned = {"action": action_name, "param": parameters}
            if "offset" in llm_action:
                planned["offset"] = llm_action["offset"]
                if offset_refusal:
                    planned["offset_refusal"] = offset_refusal
            action_list.append(planned)
            self._remember_pending_action(action_name, parameters)
            self._apply_planned_action_effect(
                action_name,
                parameters,
                planning_entities,
            )

        if not action_list:
            print("No executable robot actions in LLM response.")
            self.robot_action_class.reset_actions()
            return

        plan_errors = self._validate_executable_plan(
            action_list, scene=environment_description_list
        )
        if plan_errors:
            print("Rejected impossible robot action plan:")
            for error in plan_errors:
                print(f"- {error}")
            self.world_memory.record_rejected_plan(action_list, plan_errors)
            # A refusal is never retried: the operator has to rephrase.
            self.notify("Refused, nothing was executed: " + "; ".join(plan_errors))
            self.pending_memory_updates = []
            self.robot_action_class.reset_actions()
            return

        self._mark_orientation_relevant_pickups(action_list)

        for executable_action in action_list:
            if executable_action["param"] is None:
                param = (None,)
            else:
                param = executable_action["param"]

            queued_before = len(self.robot_action_class.robot_actions)
            self.robot_action_class.add_actions(executable_action["action"], *param)
            if executable_action.get("offset"):
                # Dry-run trace: nothing has moved yet when this is printed.
                for command in self.robot_action_class.robot_actions[queued_before:]:
                    for step in command or []:
                        pose = step.get("pos_end_effector")
                        if pose is not None:
                            xyz = ", ".join(f"{float(value):.4f}" for value in pose[:3])
                            print(f"[offset place] commanded xyz: [{xyz}]")

        # Robot-specific terminal motions belong to the complete LLM batch,
        # not to every high-level primitive. For Panda this appends one go_init
        # after all pick/place or press operations have been queued.
        self.robot_action_class.finalize_action_sequence()
        self.robot_action_class.action_finished = False

    def _mark_orientation_relevant_pickups(self, action_list: list[dict]):
        """Mark only objects whose batch contains a reliable oriented target."""
        relevant_names = set()
        for executable_action in action_list:
            if executable_action.get("action") != "pick_and_place":
                continue
            params = executable_action.get("param") or []
            if len(params) < 2:
                continue
            picked, destination = params[:2]
            source_period = self._yaw_period_from_entity(picked)
            target_period = self._yaw_period_from_entity(destination)
            if (
                self._yaw_from_entity(picked) is not None
                and self._target_yaw_from_entity(destination) is not None
                and source_period is not None
                and target_period is not None
                and np.isclose(source_period, target_period, atol=1e-6)
            ):
                name = getattr(picked, "name", None)
                if name:
                    relevant_names.add(name)

        if not relevant_names:
            return
        for executable_action in action_list:
            if executable_action.get("action") != "pick_and_place":
                continue
            params = executable_action.get("param") or []
            if params and getattr(params[0], "name", None) in relevant_names:
                params[0].orientation_manipulation_relevant = True

    def _validate_executable_plan(
        self, action_list: list[dict], scene: Optional[List[Entity]] = None
    ) -> list[str]:
        """Why the plan cannot run, one message per problem; empty when it can.

        ``scene`` is what perception reported, for the offset target checks.
        """
        errors = []
        holds = self.holds_between_prompts()
        if holds and any(item.get("action") == "place" for item in action_list):
            # The object may have slipped since the pick: check before moving.
            self._held_object_lost()
        holding_name = self.world_memory.held_object if holds else None
        for idx, executable_action in enumerate(action_list, start=1):
            action_name = executable_action.get("action")
            params = executable_action.get("param")
            if action_name not in self.robot_actions_name:
                errors.append(f"step {idx}: unknown action '{action_name}'")
                continue
            if "offset" in executable_action and action_name != "place":
                errors.append(f"step {idx}: offset is only supported for place")

            if holds and action_name == "place":
                destination = params[0] if params else None
                held = params[1] if params and len(params) > 1 else None
                malformed_offset = (
                    offset_problem(executable_action["offset"])
                    if "offset" in executable_action
                    else None
                )
                if malformed_offset:
                    errors.append(f"step {idx}: {malformed_offset}")
                elif executable_action.get("offset_refusal"):
                    errors.append(f"step {idx}: {executable_action['offset_refusal']}")
                elif destination is None:
                    errors.append(f"step {idx}: place has an unresolved destination")
                elif not holding_name:
                    errors.append(
                        f"step {idx}: place needs a held object, but the robot is "
                        "not holding anything; use pick_up first"
                    )
                elif held is None:
                    errors.append(
                        f"step {idx}: the grasp geometry of the held object "
                        f"'{holding_name}' is unavailable; pick it up again"
                    )
                else:
                    if getattr(held, "name", None) == getattr(
                        destination, "name", None
                    ):
                        errors.append(
                            f"step {idx}: cannot place the held object onto itself"
                        )
                    validator = getattr(
                        self.robot_action_class, "validate_pick_and_place", None
                    )
                    if callable(validator):
                        validation_error = validator(held, destination)
                        if validation_error:
                            errors.append(f"step {idx}: {validation_error}")
                    if self._is_offset_target(destination):
                        unsafe = self._offset_target_problem(
                            destination, held, scene or []
                        )
                        if unsafe:
                            errors.append(f"step {idx}: {unsafe}")
                holding_name = None
                continue

            if holds and action_name in ("pick_up", "pick_and_place") and holding_name:
                errors.append(
                    f"step {idx}: {action_name} is impossible while the robot is "
                    f"holding '{holding_name}'; place it first"
                )

            if action_name == "pick_and_place":
                if not params or len(params) < 2:
                    errors.append(f"step {idx}: pick_and_place requires two parameters")
                    continue
                pick_entity, destination_entity = params[0], params[1]
                if pick_entity is None or destination_entity is None:
                    errors.append(
                        f"step {idx}: pick_and_place has an unresolved parameter"
                    )
                    continue
                if bool(getattr(pick_entity, "is_symbolic_position", False)):
                    errors.append(f"step {idx}: cannot pick a symbolic position")
                if bool(getattr(pick_entity, "is_destination_subregion", False)):
                    errors.append(f"step {idx}: cannot pick a destination subregion")
                if getattr(pick_entity, "name", None) == getattr(
                    destination_entity, "name", None
                ):
                    errors.append(f"step {idx}: cannot place an object onto itself")
                validator = getattr(
                    self.robot_action_class,
                    "validate_pick_and_place",
                    None,
                )
                if callable(validator):
                    validation_error = validator(pick_entity, destination_entity)
                    if validation_error:
                        errors.append(f"step {idx}: {validation_error}")
            elif action_name == "pick_up":
                if params and params[0] is not None:
                    holding_name = getattr(params[0], "name", None)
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
                errors.append(
                    f"step {idx}: action '{action_name}' has an unresolved parameter"
                )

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
        known_movable_names = set(picked_names)
        for completed_batch in self.world_memory.completed_batch_history:
            known_movable_names.update(
                str(action.get("object"))
                for action in completed_batch.get("actions", [])
                if action.get("action") == "pick_and_place" and action.get("object")
            )
        # Only objects manipulated by this plan occupy exchange slots.  Static
        # supports naturally coincide with their own initial coordinates; they
        # are surfaces, not blockers for placing a movable object there.
        occupied = {
            slot: name
            for name, slot in remembered_arrangement.items()
            if name in known_movable_names and slot.endswith(" initial position")
        }
        # Keep the full mapping while ``occupied`` above is restricted to
        # manipulated objects.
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

        return errors

    @staticmethod
    def _offset_direction_words(offset: list) -> list[str]:
        """Home-view direction words of the net displacement of ``offset``."""
        right = forward = 0.0
        for component in offset:
            distance = float(component["distance_cm"])
            direction = component["direction"]
            right += {"right": distance, "left": -distance}.get(direction, 0.0)
            forward += {"forward": distance, "back": -distance}.get(direction, 0.0)
        words = []
        if abs(right) > 1e-9:
            words.append("right" if right > 0.0 else "left")
        if abs(forward) > 1e-9:
            words.append("forward" if forward > 0.0 else "back")
        return words

    @staticmethod
    def _is_offset_target(entity: Entity | None) -> bool:
        metadata = getattr(entity, "debug_metadata", None) or {}
        symbolic = metadata.get("symbolic_position") or {}
        return symbolic.get("source") == "offset"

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
                        "object_position_before_pick": self._position_from_entity(
                            picked_object
                        ),
                        "destination_position": self._position_from_entity(
                            destination_object
                        ),
                        "object_yaw_before_pick": self._yaw_from_entity(picked_object),
                        "destination_yaw": self._planned_destination_yaw(
                            picked_object,
                            destination_object,
                        ),
                        "yaw_period_rad": self._planned_destination_yaw_period(
                            picked_object,
                            destination_object,
                        ),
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
                        "object_position_before_pick": self._position_from_entity(
                            target
                        ),
                        # Same object as the one the pick builds its geometry on,
                        # so it carries the grasp geometry when committed.
                        "entity": target,
                    }
                )
        elif (
            action_name == "place"
            and self.holds_between_prompts()
            and parameters
            and len(parameters) >= 2
        ):
            destination, held = parameters[0], parameters[1]
            if destination is not None and held is not None:
                metadata = getattr(destination, "debug_metadata", None) or {}
                symbolic = metadata.get("symbolic_position") or {}
                is_offset = symbolic.get("source") == "offset"
                self.pending_memory_updates.append(
                    {
                        "action": "place",
                        "object": held.name,
                        "destination": destination.name,
                        "destination_position": self._position_from_entity(destination),
                        # An offset target is a point, not an object to remember.
                        "destination_is_object": not is_offset,
                        "offset_directions": (
                            self._offset_direction_words(symbolic["offset"])
                            if is_offset
                            else None
                        ),
                    }
                )

    def commit_completed_actions(self):
        if not self.pending_memory_updates:
            return

        completed_batch = list(self.pending_memory_updates)
        self._verify_final_grasp(completed_batch)
        for pending_update in completed_batch:
            if pending_update["action"] == "pick_and_place":
                self.world_memory.apply_successful_pick_and_place(
                    object_name=pending_update["object"],
                    destination_name=pending_update["destination"],
                    object_position_before_pick=pending_update.get(
                        "object_position_before_pick"
                    ),
                    destination_position=pending_update.get("destination_position"),
                    object_yaw_before_pick=pending_update.get("object_yaw_before_pick"),
                    destination_yaw=pending_update.get("destination_yaw"),
                    yaw_period_rad=pending_update.get("yaw_period_rad"),
                )
            elif pending_update["action"] == "press":
                self.world_memory.apply_successful_press(pending_update["target"])
            elif pending_update["action"] == "pick_up":
                held_entity = pending_update.get("entity")
                self.world_memory.apply_successful_pick_up(
                    pending_update["object"],
                    pending_update.get("object_position_before_pick"),
                    held_entity=(
                        self._clone_entity_for_plan(held_entity)
                        if held_entity is not None and self.holds_between_prompts()
                        else None
                    ),
                )
            elif pending_update["action"] == "place":
                self.world_memory.apply_successful_place(
                    pending_update["object"],
                    pending_update["destination"],
                    pending_update.get("destination_position"),
                    destination_is_object=pending_update.get(
                        "destination_is_object", True
                    ),
                    offset_directions=pending_update.get("offset_directions"),
                )

        self.world_memory.record_completed_batch(completed_batch)
        self.pending_memory_updates = []
        print("World memory updated after successful action sequence")
        print(self.world_memory.to_prompt())

    def _verify_final_grasp(self, completed_batch: list[dict]):
        """Drop a pick_up from ``completed_batch`` when the gripper closed on nothing.

        Only a pick_up that is still held at the end of the batch can be checked:
        a later place in the same batch has already opened the gripper.
        """
        if not self.holds_between_prompts():
            return
        held_update = None
        for update in completed_batch:
            if update["action"] == "pick_up":
                held_update = update
            elif update["action"] in ("place", "pick_and_place"):
                held_update = None
        if held_update is None:
            return

        verdict, state = read_grasp(self.gripper_state_provider)
        if verdict != EMPTY:
            return
        completed_batch.remove(held_update)
        self.world_memory.release_held_object()
        self.notify(
            f"Pick up {held_update['object']} failed: the gripper closed on "
            f"nothing ({width_text(state)}); no object was grasped."
        )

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

    @staticmethod
    def _yaw_from_entity(entity: Entity | None):
        if entity is None:
            return None
        try:
            yaw_rad = float(getattr(entity, "orientation_yaw_rad", None))
        except (TypeError, ValueError):
            return None
        return yaw_rad if math.isfinite(yaw_rad) else None

    @staticmethod
    def _target_yaw_from_entity(entity: Entity | None):
        if entity is None:
            return None
        try:
            yaw_rad = float(getattr(entity, "target_orientation_yaw_rad", None))
        except (TypeError, ValueError):
            return None
        return yaw_rad if math.isfinite(yaw_rad) else None

    @staticmethod
    def _yaw_period_from_entity(entity: Entity | None):
        if entity is None:
            return None
        try:
            period_rad = float(getattr(entity, "orientation_period_rad", None))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(period_rad) or period_rad <= 0.0:
            return None
        return period_rad

    def _planned_destination_yaw(
        self,
        pick_entity: Entity | None,
        destination_entity: Entity | None,
    ):
        source_yaw = self._yaw_from_entity(pick_entity)
        target_yaw = self._target_yaw_from_entity(destination_entity)
        source_period = self._yaw_period_from_entity(pick_entity)
        target_period = self._yaw_period_from_entity(destination_entity)
        if target_yaw is None:
            return source_yaw
        if (
            source_period is None
            or target_period is None
            or not np.isclose(source_period, target_period, atol=1e-6)
        ):
            return source_yaw
        return target_yaw

    def _planned_destination_yaw_period(
        self,
        pick_entity: Entity | None,
        destination_entity: Entity | None,
    ):
        source_period = self._yaw_period_from_entity(pick_entity)
        target_period = self._yaw_period_from_entity(destination_entity)
        if self._target_yaw_from_entity(destination_entity) is None:
            return source_period
        if (
            source_period is not None
            and target_period is not None
            and np.isclose(source_period, target_period, atol=1e-6)
        ):
            return target_period
        return source_period

    def _planned_yaw_delta(
        self,
        pick_entity: Entity | None,
        destination_entity: Entity | None,
    ) -> float:
        source_yaw = self._yaw_from_entity(pick_entity)
        target_yaw = self._target_yaw_from_entity(destination_entity)
        source_period = self._yaw_period_from_entity(pick_entity)
        target_period = self._yaw_period_from_entity(destination_entity)
        if (
            source_yaw is None
            or target_yaw is None
            or source_period is None
            or target_period is None
            or not np.isclose(source_period, target_period, atol=1e-6)
        ):
            return 0.0
        return float(
            (target_yaw - source_yaw + 0.5 * source_period) % source_period
            - 0.5 * source_period
        )

    def _clone_entity_for_plan(
        self,
        entity: Entity,
        *,
        name_override: str | None = None,
        position_override=None,
        symbolic_position: dict | None = None,
        yaw_delta_rad: float = 0.0,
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
        clone.camera_frame_pos = self._copy_position(
            getattr(entity, "camera_frame_pos", None)
        )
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
        clone.distance_candidate_count = int(
            getattr(entity, "distance_candidate_count", 0)
        )
        clone.distance_raw_valid_count = int(
            getattr(entity, "distance_raw_valid_count", 0)
        )
        clone.distance_raw_median_m = getattr(entity, "distance_raw_median_m", None)
        clone.distance_mask_pixel_count = int(
            getattr(entity, "distance_mask_pixel_count", 0)
        )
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
        clone.orientation_yaw_rad = self._yaw_from_entity(entity)
        clone.orientation_period_rad = self._yaw_period_from_entity(entity)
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
        if abs(float(yaw_delta_rad)) > 1e-12:
            for key in (
                "grasp_affordance",
                "asymmetric_grasp_point_m",
                "planar_orientation",
                "planar_shape",
            ):
                clone.world_xyz_stats.pop(key, None)
            clone.debug_metadata["world_xyz_stats"] = copy.deepcopy(
                clone.world_xyz_stats
            )
            clone.debug_metadata.pop("transient_held_geometry", None)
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

    def _planned_held_height(
        self, pick_entity: Entity, destination_entity: Entity
    ) -> float:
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
        yaw_delta_rad: float = 0.0,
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
                center = center_fn(
                    destination_entity,
                    held_entity=pick_entity,
                    yaw_delta_rad=yaw_delta_rad,
                )
                return [float(value) for value in center[:3]]
            except (TypeError, ValueError, IndexError) as error:
                print(
                    "[plan geometry] _planned_object_center_xyz failed for "
                    f"{getattr(destination_entity, 'name', None)!r}: "
                    f"{type(error).__name__}: {error}"
                )

        target_fn = getattr(self.robot_action_class, "_place_target_tcp_xyz", None)
        if callable(target_fn):
            try:
                target_pos, _height, _enclosing, _symbolic = target_fn(
                    destination_entity,
                    held_entity=pick_entity,
                    yaw_delta_rad=yaw_delta_rad,
                )
                return [float(value) for value in target_pos[:3]]
            except (TypeError, ValueError, IndexError) as error:
                print(
                    "[plan geometry] _place_target_tcp_xyz failed for "
                    f"{getattr(destination_entity, 'name', None)!r}: "
                    f"{type(error).__name__}: {error}"
                )

        planned_pos = list(destination_pos)
        if len(planned_pos) >= 3 and not bool(
            getattr(destination_entity, "is_symbolic_position", False)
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

        yaw_delta_rad = self._planned_yaw_delta(
            pick_entity,
            destination_entity,
        )
        planned_pos = self._planned_destination_position(
            pick_entity,
            destination_entity,
            yaw_delta_rad=yaw_delta_rad,
        )
        updated = self._clone_entity_for_plan(
            pick_entity,
            position_override=planned_pos,
            yaw_delta_rad=yaw_delta_rad,
        )
        updated.orientation_yaw_rad = self._planned_destination_yaw(
            pick_entity,
            destination_entity,
        )
        updated.orientation_period_rad = self._planned_destination_yaw_period(
            pick_entity,
            destination_entity,
        )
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
            if spatial_alias and target_norm == self._normalize_match_text(
                spatial_alias
            ):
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
        requested_spatial = [
            word for word in spatial_words if word in target_norm.split()
        ]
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
                return min(
                    class_candidates, key=lambda ent: (ent.pixel_pos or (1e9, 1e9))[0]
                )
            if "right" in requested_spatial:
                return max(
                    class_candidates, key=lambda ent: (ent.pixel_pos or (-1e9, -1e9))[0]
                )
            if "top" in requested_spatial:
                return min(
                    class_candidates, key=lambda ent: (ent.pixel_pos or (1e9, 1e9))[1]
                )
            if "bottom" in requested_spatial:
                return max(
                    class_candidates, key=lambda ent: (ent.pixel_pos or (-1e9, -1e9))[1]
                )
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
                    ent.pixel_pos
                    for ent in class_candidates
                    if ent.pixel_pos is not None
                ]
                if valid_positions:
                    center_x = sum(float(pos[0]) for pos in valid_positions) / len(
                        valid_positions
                    )
                    center_y = sum(float(pos[1]) for pos in valid_positions) / len(
                        valid_positions
                    )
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
        matched_text = self.most_similar(
            target=llm_parameter, compare_list=compare_list
        )
        matched_index = compare_list.index(matched_text)
        return environment_description_list[matched_index]

    def _match_visible_subregion_parameter(
        self,
        target_norm: str,
        environment_description_list: List[Entity],
    ) -> Optional[Entity]:
        """Resolve an observed destination subregion without task knowledge."""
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
                if target_norm not in accepted:
                    continue
                position = subregion.get("robot_xyz")
                try:
                    position = [float(value) for value in position[:3]]
                except (TypeError, ValueError, IndexError):
                    return None
                if len(position) != 3 or not all(
                    math.isfinite(value) for value in position
                ):
                    return None

                canonical_name = f"{subregion.get('label')} of {entity.name}"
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
                }
                print(
                    "[visible destination resolve] "
                    f"request={target_norm!r} parent={entity.name!r} "
                    f"label={subregion.get('label')!r} xyz={position}"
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

            symbolic_metadata = {
                "object": base_entity.name,
                "symbol": symbol,
            }
            if symbol == "initial":
                record = self.world_memory.objects.get(base_entity.name)
                support_z = (
                    getattr(record, "initial_support_surface_z_m", None)
                    if record is not None
                    else None
                )
                reference_height = (
                    getattr(record, "initial_object_height_m", None)
                    if record is not None
                    else None
                )
                if reference_height is None:
                    reference_height = entity_height_m(base_entity)
                if support_z is None and reference_height is not None:
                    support_z = float(position[2]) - float(reference_height)
                if support_z is not None:
                    symbolic_metadata["placement_surface_z_m"] = float(support_z)
                if reference_height is not None:
                    symbolic_metadata["reference_object_height_m"] = float(
                        reference_height
                    )

            symbolic_entity = self._clone_entity_for_plan(
                base_entity,
                name_override=f"{base_entity.name} {symbol} position",
                position_override=position,
                symbolic_position=symbolic_metadata,
            )
            symbolic_entity.orientation_yaw_rad = self._yaw_for_symbol(
                base_entity,
                symbol,
            )
            symbolic_entity.orientation_period_rad = self._yaw_period_for_symbol(
                base_entity,
                symbol,
            )
            if (
                symbolic_entity.orientation_yaw_rad is not None
                and symbolic_entity.orientation_period_rad is not None
            ):
                symbolic_entity.target_orientation_yaw_rad = (
                    symbolic_entity.orientation_yaw_rad
                )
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
        entity = Entity(
            name, None, base_name="symbolic_position", source_name=target_norm
        )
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
            base_name = self._normalize_match_text(getattr(entity, "base_name", ""))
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
                    stats.get(
                        "robust_instance_z_extent_m", stats.get("z_extent_m", 0.0)
                    )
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

        workspace = self._workspace_bounds()
        if workspace is None:
            return None
        (x_min, x_max), (y_min, y_max) = workspace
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

    def _workspace_bounds(self):
        """``((x_min, x_max), (y_min, y_max))`` in the base frame, None if malformed.

        From ``workspace_bounds_m`` in the robot config, else the defaults.
        """
        bounds = self.robot_info.get("workspace_bounds_m", {})
        default = DEFAULT_WORKSPACE_BOUNDS_M
        try:
            x_min, x_max = (float(value) for value in bounds.get("x", default["x"]))
            y_min, y_max = (float(value) for value in bounds.get("y", default["y"]))
        except (TypeError, ValueError):
            return None
        return (x_min, x_max), (y_min, y_max)

    def _offset_target_problem(
        self, target: Entity, held: Entity, scene: List[Entity]
    ) -> Optional[str]:
        """Why the stand-in ``target`` of an offset place is unsafe, or None."""
        x, y = (float(value) for value in target.robot_frame_pos[:2])
        workspace = self._workspace_bounds()
        if workspace is None:
            return "workspace_bounds_m in the robot config is malformed"
        (x_min, x_max), (y_min, y_max) = workspace
        if not (x_min <= x <= x_max and y_min <= y <= y_max):
            return (
                f"offset target ({x:.3f}, {y:.3f}) m is outside the workspace "
                f"x [{x_min:g}, {x_max:g}], y [{y_min:g}, {y_max:g}]"
            )
        overlap = self._offset_target_overlap_problem(target, held, scene)
        return overlap or self._offset_target_depth_problem(target, held, scene)

    @staticmethod
    def _held_footprint_at(target: Entity, held: Entity):
        """Centre xy and xy extent of ``held`` set down at ``target``."""
        centre = [float(value) for value in target.robot_frame_pos[:2]]
        extent = xy_footprint_extent(held)
        if extent is None:
            # No observed footprint: the target point itself.
            extent = [0.0, 0.0]
        return centre, extent

    def _offset_target_overlap_problem(
        self, target: Entity, held: Entity, scene: List[Entity]
    ) -> Optional[str]:
        """Which object the held footprint at ``target`` comes too close to, if any.

        Footprint boxes are compared along the home-view directions; the held
        one is grown by ``obstacle_clearance_m``: ``left_right`` sideways and
        ``forward_back`` to the front and back. Every reported object counts,
        a named destination included, except the held object itself.
        """
        clearance = self.robot_info.get("obstacle_clearance_m") or {}
        left_right = float(clearance.get("left_right", 0.025))
        forward_back = float(clearance.get("forward_back", 0.025))
        directions = self.robot_action_class.home_view_directions_xy
        held_centre, held_half = home_view_box(
            *self._held_footprint_at(target, held), directions
        )
        reach = held_half + np.array([left_right, forward_back])
        for entity in scene:
            name = getattr(entity, "name", None)
            footprint = self._observed_footprint_box(entity)
            if name == held.name or footprint is None:
                continue
            lower, upper = (np.asarray(corner) for corner in footprint)
            centre, half = home_view_box(
                (lower + upper) / 2.0, upper - lower, directions
            )
            if np.all(np.abs(centre - held_centre) < reach + half):
                return (
                    f"offset target is too close to '{name}': obstacle clearance "
                    f"is {left_right:g} m left/right and {forward_back:g} m "
                    "forward/back"
                )
        return None

    def _offset_target_depth_problem(
        self, target: Entity, held: Entity, scene: List[Entity]
    ) -> Optional[str]:
        """Why the home-view depth says ``held`` would not stand on the table there.

        Every point of the held footprint at the target, on the table height the
        target was built on, is projected into the home-view depth image. The
        depth seen there must be within ``table_depth_tolerance_m`` of that height,
        except where it sees the held object itself, still on the table when it
        is picked up in the same answer.
        """
        perception = getattr(self.robot_action_class, "perception", None)
        depth = getattr(perception, "depth_image_m", None)
        camera = getattr(perception, "robot_camera", None)
        no_image = (
            "no home-view depth image to check that the offset target is on the table"
        )
        if depth is None or camera is None:
            return no_image
        depth = np.asarray(depth, dtype=np.float64)
        if depth.ndim != 2:
            return no_image
        not_home = self._home_view_problem(camera)
        if not_home:
            return not_home

        tolerance = float(self.robot_info.get("table_depth_tolerance_m", 0.01))
        table_z = float(target.robot_frame_pos[2])
        rows, columns = depth.shape
        directions = self.robot_action_class.home_view_directions_xy
        centre, extent = self._held_footprint_at(target, held)
        _centre, half_sizes = home_view_box(centre, extent, directions)
        itself = self._observed_footprint_box(
            next(
                (item for item in scene if getattr(item, "name", None) == held.name),
                None,
            ),
            margin_m=0.005,
        )
        for point_xy in home_view_box_points(centre, half_sizes, directions):
            pixel = camera.robot_point_to_pixel([*point_xy, table_z])
            if pixel is None:
                return "offset target is outside the home-view image"
            u, v = (int(round(float(value))) for value in pixel)
            if not (0 <= u < columns and 0 <= v < rows):
                return "offset target is outside the home-view image"
            seen = camera.robot_point_at_pixel([u, v], float(depth[v, u]))
            if seen is None:
                return "the home-view depth image has no depth under the offset target"
            if itself is not None and self._xy_in_box(seen, itself):
                continue
            height = float(seen[2]) - table_z
            if abs(height) > tolerance:
                side = "above" if height > 0.0 else "below"
                return (
                    "offset target is not on the table: the home-view depth there "
                    f"is {abs(height) * 100:.1f} cm {side} the table height"
                )
        return None

    @staticmethod
    def _observed_footprint_box(entity: Entity | None, margin_m: float = 0.0):
        """``(lower_xy, upper_xy)`` of an observed footprint, grown by ``margin_m``."""
        if entity is None or xy_footprint_extent(entity) is None:
            return None
        stats = entity.world_xyz_stats
        lower = [float(value) - margin_m for value in stats["q05_m"][:2]]
        upper = [float(value) + margin_m for value in stats["q95_m"][:2]]
        return lower, upper

    @staticmethod
    def _xy_in_box(point, footprint_box) -> bool:
        lower, upper = footprint_box
        return all(lower[i] <= float(point[i]) <= upper[i] for i in range(2))

    def _home_view_problem(self, camera) -> Optional[str]:
        """Why the camera image was not taken from the home view, or None.

        Perception runs at the home posture; the measured TCP pose (xyzw) must
        still be ``init_pose`` (wxyz), so the depth image is the home view.
        """
        home = self.robot_info["init_pose"]["pos_end_effector"]
        try:
            pose = [float(value) for value in camera.robot_last_pose[:7]]
            home = [float(value) for value in home[:7]]
            measured_quaternion = np.asarray(pose[3:7])
            w, x, y, z = home[3:7]
            home_quaternion = np.asarray([x, y, z, w])
            alignment = abs(
                float(measured_quaternion @ home_quaternion)
                / float(
                    np.linalg.norm(measured_quaternion)
                    * np.linalg.norm(home_quaternion)
                )
            )
            distance = math.dist(pose[:3], home[:3])
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            alignment, distance = 0.0, math.inf
        angle = (
            2.0 * math.acos(min(1.0, alignment))
            if math.isfinite(alignment)
            else math.inf
        )
        if (
            not math.isfinite(distance)
            or distance > HOME_VIEW_POSITION_TOLERANCE_M
            or angle > HOME_VIEW_ANGLE_TOLERANCE_RAD
        ):
            return (
                "the depth image was not taken from the home view, so the offset "
                "target cannot be checked against the table"
            )
        return None

    def _offset_anchor(
        self, entity: Entity | None, position: list[float] | None = None
    ) -> Optional[list[float]]:
        """Centre xy of ``entity`` and z of the surface it rests on.

        ``position`` is where it stood, e.g. a remembered pre-pick position;
        without it, the observed footprint centre is used.
        """
        if entity is None:
            return None
        if position is None:
            position = self._position_from_entity(entity)
            centre = entity_footprint_center_xy(entity)
            if position is not None and centre is not None:
                position[:2] = centre
        if position is None:
            return None
        x, y, z = (float(value) for value in position[:3])
        # Positions are the object's top: it rests on its top minus its height.
        height = entity_height_m(entity)
        if height is not None:
            z -= height
        return [x, y, z]

    def _resolve_offset(self, offset) -> tuple[Optional[list], Optional[str]]:
        """``offset`` in home-view directions and centimetres, and why it cannot be.

        A ``"default"`` distance becomes ``default_offset_cm`` of the robot
        config. The ``"same"`` direction becomes the directions of the last
        offset in world memory, sharing the distance so that it is the length
        of the move. A malformed ``offset`` is returned as it is, for the plan
        check to report.
        """
        if offset_problem(offset) is not None:
            return offset, None
        resolved = []
        for component in offset:
            distance = component["distance_cm"]
            if distance == DEFAULT_DISTANCE:
                distance = self.robot_info.get("default_offset_cm")
                if not _positive_number(distance):
                    return None, "no default_offset_cm in the robot config; say how far"
            directions = [component["direction"]]
            if directions == [SAME_DIRECTION]:
                last_offset = self.world_memory.last_offset or {}
                directions = list(last_offset.get("directions") or [])
                if not directions:
                    return None, "no previous offset direction; say which direction"
            share = float(distance) / math.sqrt(len(directions))
            resolved.extend(
                {"direction": direction, "distance_cm": share}
                for direction in directions
            )
        return resolved, None

    def _offset_target(
        self, held: Entity | None, anchor: list[float] | None, offset: list
    ) -> Optional[Entity]:
        """Stand-in place target at ``anchor`` + ``offset``, on the anchor's surface.

        Built like the free workspace position, so the place pipeline runs on it
        unchanged and adds the held height above the surface. ``anchor`` comes
        from ``_offset_anchor``; ``offset`` is a list of ``{direction,
        distance_cm}``.
        """
        directions = getattr(self.robot_action_class, "home_view_directions_xy", None)
        if (
            held is None
            or not directions
            or anchor is None
            or offset_problem(offset) is not None
        ):
            return None
        x, y, z = anchor
        for component in offset:
            unit_x, unit_y = directions[component["direction"]]
            distance_m = float(component["distance_cm"]) / 100.0
            x += unit_x * distance_m
            y += unit_y * distance_m

        entity = Entity(
            "offset position",
            None,
            base_name="symbolic_position",
            source_name="offset position",
        )
        entity.robot_frame_pos = [x, y, z]
        entity.camera_frame_pos = list(entity.robot_frame_pos)
        entity.pixel_pos = None
        entity.found = True
        entity.is_symbolic_position = True
        entity.debug_metadata["symbolic_position"] = {
            "source": "offset",
            "object": held.name,
            "anchor_robot_m": list(anchor),
            "offset": offset,
        }
        return entity

    @staticmethod
    def _parse_group_center_text(
        target_norm: str,
    ) -> Optional[tuple[str, Optional[int]]]:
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
            singular(token) for token in self._normalize_match_text(entity_text).split()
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
                object_text = target_norm[len(prefix) :].strip()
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
            if spatial_alias and object_norm == self._normalize_match_text(
                spatial_alias
            ):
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

    def _yaw_for_symbol(self, entity: Entity, symbol: str):
        record = self.world_memory.objects.get(getattr(entity, "name", ""))
        if symbol == "current":
            value = (
                record.current_yaw_robot_rad
                if record is not None
                else self._yaw_from_entity(entity)
            )
        elif record is None:
            return None
        else:
            value = {
                "initial": record.initial_yaw_robot_rad,
                "previous": record.previous_yaw_robot_rad,
                "final": record.final_yaw_robot_rad,
            }.get(symbol)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _yaw_period_for_symbol(self, entity: Entity, symbol: str):
        record = self.world_memory.objects.get(getattr(entity, "name", ""))
        if symbol == "current":
            value = (
                record.current_yaw_period_rad
                if record is not None
                else self._yaw_period_from_entity(entity)
            )
        elif record is None:
            return None
        else:
            value = {
                "initial": record.initial_yaw_period_rad,
                "previous": record.previous_yaw_period_rad,
                "final": record.final_yaw_period_rad,
            }.get(symbol)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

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
            token_overlap = len(target_tokens & item_tokens) / max(
                1, len(target_tokens | item_tokens)
            )
            seq = SequenceMatcher(None, target_norm, item_norm).ratio()
            substring_bonus = (
                0.25 if target_norm in item_norm or item_norm in target_norm else 0.0
            )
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
        parsed = {
            "action": action_name,
            "param": [p.strip() for p in parameters if isinstance(p, str)],
        }
        # Top-level, so every parameter string stays an object name.
        if "offset" in entry:
            parsed["offset"] = entry["offset"]
        action_list.append(parsed)

    return action_list
