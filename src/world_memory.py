from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from src.placement_geometry import entity_height_m

Position = List[float]


@dataclass
class ObjectMemory:
    """Small per-object memory record.

    Coordinates are intentionally kept inside Python and are never exposed to the
    LLM. The prompt only receives symbolic availability flags.
    """

    name: str
    visible: bool = False
    initial_position_robot: Optional[Position] = None
    initial_yaw_robot_rad: Optional[float] = None
    initial_yaw_period_rad: Optional[float] = None
    initial_object_height_m: Optional[float] = None
    initial_support_surface_z_m: Optional[float] = None
    previous_position_robot: Optional[Position] = None
    previous_yaw_robot_rad: Optional[float] = None
    previous_yaw_period_rad: Optional[float] = None
    current_position_robot: Optional[Position] = None
    current_yaw_robot_rad: Optional[float] = None
    current_yaw_period_rad: Optional[float] = None
    final_position_robot: Optional[Position] = None
    final_yaw_robot_rad: Optional[float] = None
    final_yaw_period_rad: Optional[float] = None
    relations: List[Dict[str, str]] = field(default_factory=list)


class WorldMemory:
    """Minimal world memory for SVLR.

    It stores observations and completed high-level action history. It does not
    resolve symbolic destinations, execute invisible objects, infer occlusions,
    or add Python-side semantic reasoning.
    """

    SCHEMA = "svlr_world_memory_v1"

    def __init__(self):
        self.objects: Dict[str, ObjectMemory] = {}
        self.last_successful_action: Optional[Dict[str, str]] = None
        self.last_successful_pick_and_place: Optional[Dict[str, str]] = None
        self.completed_action_history: List[Dict[str, str]] = []
        self.completed_batch_history: List[Dict[str, object]] = []
        self.rejected_plans: List[Dict[str, object]] = []
        # Object grasped by a pick_up and not released yet. ``held_entity`` is a
        # snapshot taken when the pick finished, with the grasp geometry that a
        # later ``place`` needs: the object is occluded by the gripper and no
        # longer where it was observed.
        self.held_object: Optional[str] = None
        self.held_entity: Optional[object] = None
        # The object of the last completed offset place and the home-view
        # direction words of its displacement, e.g. {"object": "cup",
        # "directions": ["left"]}, for "a bit more". Never a distance.
        self.last_offset: Optional[Dict[str, object]] = None

    # ------------------------------------------------------------------
    # Observation updates
    # ------------------------------------------------------------------

    def get_or_create(self, object_name: str) -> ObjectMemory:
        clean_name = object_name.strip()
        if clean_name not in self.objects:
            self.objects[clean_name] = ObjectMemory(name=clean_name)
        return self.objects[clean_name]

    def update_from_observation(self, environment_description_list: Iterable[object]):
        """Update memory from the current perception result.

        Objects not seen in the current observation are kept in memory and simply
        marked as not visible. Their last known positions are preserved.
        """

        visible_names = set()

        for entity in environment_description_list or []:
            name = getattr(entity, "name", "")
            if entity is None or not name:
                continue

            clean_name = str(name).strip()
            if not clean_name:
                continue

            record = self.get_or_create(clean_name)
            is_visible = bool(getattr(entity, "found", True))
            record.visible = is_visible

            if is_visible:
                visible_names.add(clean_name)

            position = self._position_from_entity(entity)
            if position is None:
                continue

            yaw_rad = self._yaw_from_entity(entity)
            yaw_period_rad = self._yaw_period_from_entity(entity)

            if record.initial_position_robot is None:
                record.initial_position_robot = position.copy()
                # Freeze pose components from the same first observation. Never
                # backfill an absent initial yaw after the object may have moved.
                record.initial_yaw_robot_rad = yaw_rad
                record.initial_yaw_period_rad = (
                    yaw_period_rad if yaw_rad is not None else None
                )
                initial_height = entity_height_m(entity)
                if initial_height is not None:
                    record.initial_object_height_m = initial_height
                    record.initial_support_surface_z_m = (
                        float(position[2]) - initial_height
                    )
            record.current_position_robot = position.copy()
            record.current_yaw_robot_rad = yaw_rad
            record.current_yaw_period_rad = (
                yaw_period_rad if yaw_rad is not None else None
            )

            # If the object is observed by the camera, the last known final pose
            # is also camera-confirmed again.
            record.final_position_robot = position.copy()
            record.final_yaw_robot_rad = yaw_rad
            record.final_yaw_period_rad = (
                yaw_period_rad if yaw_rad is not None else None
            )

        for name, record in self.objects.items():
            if name not in visible_names:
                record.visible = False

    # ------------------------------------------------------------------
    # Completed action history
    # ------------------------------------------------------------------

    def apply_successful_pick_and_place(
        self,
        object_name: str,
        destination_name: str,
        object_position_before_pick: Optional[Position] = None,
        destination_position: Optional[Position] = None,
        object_yaw_before_pick: Optional[float] = None,
        destination_yaw: Optional[float] = None,
        yaw_period_rad: Optional[float] = None,
    ):
        """Record a completed pick_and_place.

        destination_position is an expected robot-side final pose until the next
        camera observation confirms it. This PR stores it only as memory context;
        it does not use it to pick invisible objects.
        """

        object_record = self.get_or_create(object_name)
        destination_record = self.get_or_create(destination_name)

        previous_position = (
            object_position_before_pick or object_record.current_position_robot
        )
        if previous_position is not None:
            object_record.previous_position_robot = list(previous_position)
        previous_yaw = (
            object_yaw_before_pick
            if object_yaw_before_pick is not None
            else object_record.current_yaw_robot_rad
        )
        if previous_yaw is not None and math.isfinite(float(previous_yaw)):
            object_record.previous_yaw_robot_rad = float(previous_yaw)
            object_record.previous_yaw_period_rad = object_record.current_yaw_period_rad

        if destination_position is not None:
            estimated_position = list(destination_position)
            object_record.current_position_robot = estimated_position.copy()
            object_record.final_position_robot = estimated_position.copy()
        if destination_yaw is not None and math.isfinite(float(destination_yaw)):
            object_record.current_yaw_robot_rad = float(destination_yaw)
            object_record.final_yaw_robot_rad = float(destination_yaw)
        if (
            yaw_period_rad is not None
            and math.isfinite(float(yaw_period_rad))
            and float(yaw_period_rad) > 0.0
        ):
            object_record.current_yaw_period_rad = float(yaw_period_rad)
            object_record.final_yaw_period_rad = float(yaw_period_rad)

        object_record.visible = True

        relation = {"type": "placed_on_or_near", "target": destination_record.name}
        if relation not in object_record.relations:
            object_record.relations.append(relation)

        self.last_successful_action = {
            "action": "pick_and_place",
            "object": object_record.name,
            "destination": destination_record.name,
        }
        self.last_successful_pick_and_place = {
            "object": object_record.name,
            "destination": destination_record.name,
        }
        self._append_bounded(
            self.completed_action_history,
            dict(self.last_successful_action),
            limit=48,
        )

    def apply_successful_press(self, target_name: str):
        self.last_successful_action = {
            "action": "press",
            "target": target_name.strip(),
        }
        self._append_bounded(
            self.completed_action_history,
            dict(self.last_successful_action),
            limit=48,
        )

    def apply_successful_pick_up(
        self,
        object_name: str,
        object_position_before_pick: Optional[Position] = None,
        held_entity: Optional[object] = None,
    ):
        """Record that an object was grasped and remains held above the scene."""
        object_record = self.get_or_create(object_name)
        self.held_object = object_record.name
        self.held_entity = held_entity
        previous_position = (
            object_position_before_pick or object_record.current_position_robot
        )
        if previous_position is not None:
            object_record.previous_position_robot = list(previous_position)
        object_record.visible = True
        self.last_successful_action = {
            "action": "pick_up",
            "object": object_record.name,
        }
        self._append_bounded(
            self.completed_action_history,
            dict(self.last_successful_action),
            limit=48,
        )

    def apply_successful_place(
        self,
        object_name: str,
        destination_name: str,
        destination_position: Optional[Position] = None,
        destination_is_object: bool = True,
        offset_directions: Optional[List[str]] = None,
    ):
        """Record that the held object was released on a destination.

        A destination that is only a point (``destination_is_object=False``),
        such as an offset target, gets no object record and no relation, so the
        next prompt does not list it as an object. ``offset_directions`` are the
        direction words of an offset place; they become the last offset.
        """
        object_record = self.get_or_create(object_name)
        destination_name = destination_name.strip()

        if destination_position is not None:
            estimated_position = list(destination_position)
            object_record.current_position_robot = estimated_position.copy()
            object_record.final_position_robot = estimated_position.copy()
        object_record.visible = True

        if destination_is_object:
            destination_name = self.get_or_create(destination_name).name
            relation = {"type": "placed_on_or_near", "target": destination_name}
            if relation not in object_record.relations:
                object_record.relations.append(relation)

        if offset_directions is not None:
            self.last_offset = (
                {"object": object_record.name, "directions": list(offset_directions)}
                if offset_directions
                else None
            )

        self.held_object = None
        self.held_entity = None
        self.last_successful_action = {
            "action": "place",
            "object": object_record.name,
            "destination": destination_name,
        }
        self._append_bounded(
            self.completed_action_history,
            dict(self.last_successful_action),
            limit=48,
        )

    def release_held_object(self):
        """Forget the held object, e.g. because the gripper lost it."""
        self.held_object = None
        self.held_entity = None

    def record_rejected_plan(self, actions: List[Dict[str, object]], errors: List[str]):
        """Retain compact generic feedback for a later LLM continuation."""
        compact_actions = []
        for item in actions or []:
            params = item.get("param")
            compact_actions.append(
                {
                    "action": str(item.get("action", "")),
                    "parameters": [
                        str(getattr(param, "name", param)) for param in (params or [])
                    ],
                }
            )
        rejected = {
            "actions": compact_actions,
            "errors": [str(error) for error in errors],
        }
        if rejected not in self.rejected_plans:
            self._append_bounded(self.rejected_plans, rejected, limit=8)

    def record_completed_batch(self, actions: List[Dict[str, object]]):
        """Group one acknowledged LLM batch for later iterative reasoning."""
        compact_actions = []
        for item in actions or []:
            compact_action: Dict[str, str] = {"action": str(item.get("action", ""))}
            for key in ("object", "destination", "target"):
                value = item.get(key)
                if value is not None:
                    compact_action[key] = str(value)
            compact_actions.append(compact_action)

        if not compact_actions:
            return

        self._append_bounded(
            self.completed_batch_history,
            {
                "actions": compact_actions,
                "arrangement_after": self._current_symbolic_arrangement(),
                "external_outcome": "pending",
            },
            limit=12,
        )

    def record_latest_batch_outcome(
        self,
        outcome: str,
        *,
        cycle: Optional[int] = None,
        observed_arrangement: Optional[Dict[str, str]] = None,
    ) -> bool:
        """Attach generic external feedback to the latest acknowledged batch."""
        if not self.completed_batch_history:
            return False

        latest = self.completed_batch_history[-1]
        latest["external_outcome"] = str(outcome)
        if cycle is not None:
            latest["cycle"] = int(cycle)
        if observed_arrangement is not None:
            latest["observed_arrangement_after"] = dict(observed_arrangement)
        return True

    @staticmethod
    def trial_arrangement_after(batch: Dict[str, object]) -> Dict[str, str]:
        """Return the freshest observed arrangement, falling back to prediction."""
        observed = batch.get("observed_arrangement_after")
        if isinstance(observed, dict) and observed:
            return observed
        predicted = batch.get("arrangement_after")
        return predicted if isinstance(predicted, dict) else {}

    def _current_symbolic_arrangement(self) -> Dict[str, str]:
        """Describe current poses only in terms of camera-observed initial slots."""
        initial_slots = {
            name: record.initial_position_robot
            for name, record in self.objects.items()
            if record.initial_position_robot is not None
        }
        arrangement = {}
        for name, record in sorted(self.objects.items()):
            if record.current_position_robot is None:
                continue
            nearest_name = None
            nearest_distance = None
            for slot_name, slot_position in initial_slots.items():
                distance = (
                    sum(
                        (float(a) - float(b)) ** 2
                        for a, b in zip(
                            record.current_position_robot[:3], slot_position[:3]
                        )
                    )
                    ** 0.5
                )
                if nearest_distance is None or distance < nearest_distance:
                    nearest_name = slot_name
                    nearest_distance = distance
            if (
                nearest_name is not None
                and nearest_distance is not None
                and nearest_distance <= 0.08
            ):
                arrangement[name] = f"{nearest_name} initial position"
            else:
                arrangement[name] = "other observed workspace position"
        return arrangement

    @staticmethod
    def _append_bounded(items: List[dict], item: dict, limit: int):
        items.append(item)
        if len(items) > limit:
            del items[:-limit]

    # ------------------------------------------------------------------
    # Prompt serialization
    # ------------------------------------------------------------------

    def to_prompt_json(
        self, environment_description_list: Optional[Iterable[object]] = None
    ) -> Dict[str, object]:
        """Return compact abstract JSON for the LLM.

        Robot coordinates stay private to Python. The LLM sees names, visibility,
        available symbolic position labels, simple relations, and action history.
        """

        if environment_description_list is None:
            visible_objects = [
                self.objects[name].name
                for name in sorted(self.objects)
                if self.objects[name].visible
            ]
        else:
            visible_objects = [
                getattr(entity, "name")
                for entity in environment_description_list or []
                if entity is not None
                and getattr(entity, "name", None)
                and getattr(entity, "found", True)
            ]

        prompt_json: Dict[str, object] = {
            "schema": self.SCHEMA,
            "objects": [
                self._record_to_prompt_object(self.objects[name])
                for name in sorted(self.objects)
            ],
            "visible_objects": visible_objects,
            "last_successful_action": self.last_successful_action,
            "last_successful_pick_and_place": self.last_successful_pick_and_place,
            "completed_action_history": list(self.completed_action_history),
            "completed_batch_history": list(self.completed_batch_history),
            "current_arrangement": self._current_symbolic_arrangement(),
            "rejected_plans": list(self.rejected_plans),
        }
        if self.held_object:
            # Only present while the gripper holds something, so prompts of
            # robots that never hold an object between commands are unchanged.
            prompt_json["currently_holding"] = self.held_object
        if self.last_offset:
            prompt_json["last_offset"] = dict(self.last_offset)
        return prompt_json

    def to_prompt(
        self, environment_description_list: Optional[Iterable[object]] = None
    ) -> str:
        prompt_json = self.to_prompt_json(environment_description_list)
        current_arrangement = prompt_json["current_arrangement"]
        if current_arrangement:
            occupancy_lines = "\n".join(
                f"- {object_name} occupies {slot_name}"
                for object_name, slot_name in current_arrangement.items()
            )
        else:
            occupancy_lines = "- None"
        return (
            "Current symbolic slot occupancy (use these exact slot names for the next exchange):\n"
            f"{occupancy_lines}\n\n"
            "World memory JSON:\n"
            "```json\n"
            f"{json.dumps(prompt_json, ensure_ascii=False, indent=2)}\n"
            "```"
        )

    def _record_to_prompt_object(self, record: ObjectMemory) -> Dict[str, object]:
        prompt_object: Dict[str, object] = {
            "name": record.name,
            "visible": record.visible,
            "positions": self._available_position_symbols(record),
        }
        if record.relations:
            prompt_object["relations"] = list(record.relations)
        return prompt_object

    @staticmethod
    def _available_position_symbols(record: ObjectMemory) -> List[str]:
        positions = []
        if record.initial_position_robot is not None:
            positions.append("initial")
        if record.previous_position_robot is not None:
            positions.append("previous")
        if record.current_position_robot is not None:
            positions.append("current")
        if record.final_position_robot is not None:
            positions.append("final")
        return positions

    @staticmethod
    def _position_from_entity(entity: object) -> Optional[Position]:
        position = getattr(entity, "robot_frame_pos", None)
        if position is None:
            return None
        try:
            return [float(value) for value in list(position)[:3]]
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _yaw_from_entity(entity: object) -> Optional[float]:
        try:
            yaw_rad = float(getattr(entity, "orientation_yaw_rad", None))
        except (TypeError, ValueError):
            return None
        return yaw_rad if math.isfinite(yaw_rad) else None

    @staticmethod
    def _yaw_period_from_entity(entity: object) -> Optional[float]:
        try:
            period_rad = float(getattr(entity, "orientation_period_rad", None))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(period_rad) or period_rad <= 0.0:
            return None
        return period_rad
