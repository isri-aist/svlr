from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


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
    previous_position_robot: Optional[Position] = None
    current_position_robot: Optional[Position] = None
    final_position_robot: Optional[Position] = None
    # Geometry stays private to Python, like metric positions. It lets symbolic
    # initial poses preserve an observed planar orientation without exposing
    # coordinates or simulator state to the language model.
    initial_heading_xy: Optional[Position] = None
    current_heading_xy: Optional[Position] = None
    relations: List[Dict[str, str]] = field(default_factory=list)


class WorldMemory:
    """Minimal world memory for SVLR.

    This PR only stores observations and completed high-level action history. It
    does not resolve symbolic destinations, execute invisible objects, infer
    occlusions, or add Python-side semantic reasoning.
    """

    SCHEMA = "svlr_world_memory_v1"

    def __init__(self):
        self.objects: Dict[str, ObjectMemory] = {}
        self.last_successful_action: Optional[Dict[str, str]] = None
        self.last_successful_pick_and_place: Optional[Dict[str, str]] = None
        self.completed_action_history: List[Dict[str, str]] = []
        self.checked_arrangements: List[Dict[str, str]] = []
        self.rejected_plans: List[Dict[str, object]] = []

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

            if record.initial_position_robot is None:
                record.initial_position_robot = position.copy()
            record.current_position_robot = position.copy()

            heading = self._heading_from_entity(entity)
            if heading is not None:
                if record.initial_heading_xy is None:
                    record.initial_heading_xy = heading.copy()
                record.current_heading_xy = heading.copy()

            # If the object is observed by the camera, the last known final pose
            # is also camera-confirmed again.
            record.final_position_robot = position.copy()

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
    ):
        """Record a completed pick_and_place.

        destination_position is an expected robot-side final pose until the next
        camera observation confirms it. This PR stores it only as memory context;
        it does not use it to pick invisible objects.
        """

        object_record = self.get_or_create(object_name)
        destination_record = self.get_or_create(destination_name)

        previous_position = object_position_before_pick or object_record.current_position_robot
        if previous_position is not None:
            object_record.previous_position_robot = list(previous_position)

        if destination_position is not None:
            estimated_position = list(destination_position)
            object_record.current_position_robot = estimated_position.copy()
            object_record.final_position_robot = estimated_position.copy()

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
        target_record = self.get_or_create(target_name)
        self.last_successful_action = {
            "action": "press",
            "target": target_record.name,
        }
        self._append_bounded(
            self.completed_action_history,
            dict(self.last_successful_action),
            limit=48,
        )
        arrangement = self._current_symbolic_arrangement(exclude={target_record.name})
        if arrangement and arrangement not in self.checked_arrangements:
            self._append_bounded(self.checked_arrangements, arrangement, limit=16)

    def apply_successful_pick_up(
        self,
        object_name: str,
        object_position_before_pick: Optional[Position] = None,
    ):
        """Record that an object was grasped and remains held above the scene."""
        object_record = self.get_or_create(object_name)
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

    def _current_symbolic_arrangement(self, exclude=None) -> Dict[str, str]:
        """Describe current poses only in terms of camera-observed initial slots."""
        excluded = set(exclude or [])
        initial_slots = {
            name: record.initial_position_robot
            for name, record in self.objects.items()
            if record.initial_position_robot is not None and name not in excluded
        }
        arrangement = {}
        for name, record in sorted(self.objects.items()):
            if name in excluded or record.current_position_robot is None:
                continue
            nearest_name = None
            nearest_distance = None
            for slot_name, slot_position in initial_slots.items():
                distance = sum(
                    (float(a) - float(b)) ** 2
                    for a, b in zip(record.current_position_robot[:3], slot_position[:3])
                ) ** 0.5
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

    def unchecked_neighbor_arrangements(self) -> List[Dict[str, str]]:
        """Return unchecked states reachable by exchanging one object pair.

        This is a compact symbolic state-space description for the LLM, not an
        action plan. Participants come only from an arrangement previously
        observed and checked through normal execution; no task metadata,
        simulator goal, or validator state is consulted.
        """
        if not self.checked_arrangements:
            return []
        participant_names = sorted(self.checked_arrangements[-1])
        current_all = self._current_symbolic_arrangement()
        if any(name not in current_all for name in participant_names):
            return []
        current = {name: current_all[name] for name in participant_names}
        candidates = []
        for first_index, first_name in enumerate(participant_names):
            for second_name in participant_names[first_index + 1 :]:
                candidate = dict(current)
                candidate[first_name], candidate[second_name] = (
                    candidate[second_name],
                    candidate[first_name],
                )
                if (
                    candidate != current
                    and candidate not in self.checked_arrangements
                    and candidate not in candidates
                ):
                    candidates.append(candidate)
        return candidates

    @staticmethod
    def _append_bounded(items: List[dict], item: dict, limit: int):
        items.append(item)
        if len(items) > limit:
            del items[:-limit]

    # ------------------------------------------------------------------
    # Prompt serialization
    # ------------------------------------------------------------------

    def to_prompt_json(self, environment_description_list: Optional[Iterable[object]] = None) -> Dict[str, object]:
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

        return {
            "schema": self.SCHEMA,
            "objects": [
                self._record_to_prompt_object(self.objects[name])
                for name in sorted(self.objects)
            ],
            "visible_objects": visible_objects,
            "last_successful_action": self.last_successful_action,
            "last_successful_pick_and_place": self.last_successful_pick_and_place,
            "completed_action_history": list(self.completed_action_history),
            "current_arrangement": self._current_symbolic_arrangement(),
            "unchecked_neighbor_arrangements": self.unchecked_neighbor_arrangements(),
            "checked_arrangements": list(self.checked_arrangements),
            "rejected_plans": list(self.rejected_plans),
        }

    def to_prompt(self, environment_description_list: Optional[Iterable[object]] = None) -> str:
        prompt_json = self.to_prompt_json(environment_description_list)
        current_arrangement = prompt_json["current_arrangement"]
        if current_arrangement:
            occupancy_lines = "\n".join(
                f"- {object_name} occupies {slot_name}"
                for object_name, slot_name in current_arrangement.items()
            )
        else:
            occupancy_lines = "- None"
        unchecked_neighbors = prompt_json["unchecked_neighbor_arrangements"]
        if unchecked_neighbors:
            neighbor_lines = "\n".join(
                f"- {json.dumps(candidate, ensure_ascii=False, sort_keys=True)}"
                for candidate in unchecked_neighbors
            )
        else:
            neighbor_lines = "- None available yet"
        return (
            "Current symbolic slot occupancy (use these exact slot names for the next exchange):\n"
            f"{occupancy_lines}\n\n"
            "Unchecked one-exchange final arrangements (choose one final mapping exactly):\n"
            f"{neighbor_lines}\n\n"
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
    def _heading_from_entity(entity: object) -> Optional[Position]:
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            return None
        heading = stats.get("oriented_heading_xy")
        try:
            values = [float(value) for value in list(heading)[:2]]
        except (TypeError, ValueError):
            return None
        if len(values) != 2:
            return None
        norm = (values[0] ** 2 + values[1] ** 2) ** 0.5
        if norm <= 0.0:
            return None
        return [values[0] / norm, values[1] / norm]
