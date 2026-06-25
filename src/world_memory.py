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

    def apply_successful_press(self, target_name: str):
        target_record = self.get_or_create(target_name)
        self.last_successful_action = {
            "action": "press",
            "target": target_record.name,
        }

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
        }

    def to_prompt(self, environment_description_list: Optional[Iterable[object]] = None) -> str:
        return (
            "World memory JSON:\n"
            "```json\n"
            f"{json.dumps(self.to_prompt_json(environment_description_list), ensure_ascii=False, indent=2)}\n"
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
