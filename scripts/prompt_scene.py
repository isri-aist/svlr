#!/usr/bin/env python3
"""Rebuild the deployment scene that an llm_input prompt was generated from.

``src/prompt_generator.py`` serialises a list of ``src.entity.Entity`` objects
into the prompt text. This module inverts that serialisation, so an evaluation
can replay an LLM answer through the real ``src/action.py`` resolver instead of
diffing JSON strings.

Recovered verbatim from the prompt: the robot profile, executable names, visual
class, VLM label, image_position hints, ``action_alias``, destination
subregions, observed attributes, scene relations, and the left-to-right image
order of every repeated class.

Not in the prompt, therefore synthesised: metric coordinates. Prompts carry no
XYZ, so objects are laid out on a deterministic tabletop that preserves the
declared left-to-right order inside each visual class. That order is the only
geometry the resolver reads when it binds a name to an instance, and both the
expected answer and the model answer are replayed against the very same layout,
so the comparison stays apples-to-apples.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from src.entity import Entity


class SceneReconstructionError(ValueError):
    """The prompt could not be turned back into a deployment scene."""


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIONS_DIR = os.path.join(REPO_ROOT, "actions")

# Tabletop the reconstructed objects stand on. The Z value only has to be
# self-consistent with the robot profile's workspace; identity resolution never
# reads it.
TABLE_Z_M = 0.80
OBJECT_HEIGHT_M = 0.04
OBJECT_FOOTPRINT_M = 0.04

# Objects are packed into the near half of the workspace so the far strip always
# stays clear. ActionManager._match_free_workspace_parameter needs a free cell to
# resolve 'free workspace position', which several golden plans use.
LAYOUT_X_MARGIN_M = 0.06
LAYOUT_Y_MIN_M = -0.26
LAYOUT_Y_MAX_M = -0.06

# Rank used when a class has no "Image x-order" line to order it by.
IMAGE_POSITION_RANK = {
    "left": 0,
    "middle": 1,
    "center": 1,
    "centre": 1,
    "right": 2,
    "top": 0,
    "bottom": 2,
}


@dataclass
class SceneObject:
    """One object exactly as the prompt declared it."""

    name: str
    base_name: str | None = None
    source_name: str | None = None
    image_position_hint: str | None = None
    alias: str | None = None
    subregion_labels: list[str] = field(default_factory=list)
    observed_attributes: dict[str, Any] = field(default_factory=dict)
    relations: list[dict[str, str]] = field(default_factory=list)

    @property
    def category(self) -> str:
        return self.base_name or self.name


@dataclass
class PromptScene:
    """A deployment scene recovered from one llm_input prompt."""

    robot_name: str
    robot_info: dict
    objects: list[SceneObject]
    order_by_category: dict[str, list[str]] = field(default_factory=dict)

    def build_entities(self) -> list[Entity]:
        """Fresh Entity objects for one replay.

        Every replay gets its own instances: ``ActionManager.run`` mutates
        planning state, so the expected answer and the model answer must never
        share entities.
        """

        entities = {obj.name: _entity_from_object(obj) for obj in self.objects}
        self._apply_layout(entities)
        return [entities[obj.name] for obj in self.objects]

    # -- geometry ---------------------------------------------------------

    def _ordered_names_by_category(self) -> dict[str, list[str]]:
        by_category: dict[str, list[SceneObject]] = {}
        for obj in self.objects:
            by_category.setdefault(obj.category, []).append(obj)

        ordered: dict[str, list[str]] = {}
        for category, members in by_category.items():
            declared = self.order_by_category.get(category)
            if declared and len(declared) == len(members):
                known = {obj.name for obj in members}
                if set(declared) == known:
                    ordered[category] = list(declared)
                    continue
            ordered[category] = [
                obj.name
                for obj in sorted(
                    members,
                    key=lambda item: (
                        IMAGE_POSITION_RANK.get(
                            (item.image_position_hint or "").strip().lower(), 99
                        ),
                        self.objects.index(item),
                    ),
                )
            ]
        return ordered

    def _apply_layout(self, entities: dict[str, Entity]) -> None:
        bounds = self.robot_info.get("workspace_bounds_m", {}) or {}
        try:
            x_min, x_max = (float(value) for value in bounds.get("x", [-0.32, 0.32]))
        except (TypeError, ValueError):
            x_min, x_max = -0.32, 0.32
        x_min += LAYOUT_X_MARGIN_M
        x_max -= LAYOUT_X_MARGIN_M

        ordered = self._ordered_names_by_category()
        rows = sorted(ordered)
        row_count = max(1, len(rows))
        row_span = LAYOUT_Y_MAX_M - LAYOUT_Y_MIN_M
        row_step = row_span / row_count if row_count > 1 else 0.0

        for row_index, category in enumerate(rows):
            names = ordered[category]
            y = LAYOUT_Y_MIN_M + row_index * row_step
            for column, name in enumerate(names):
                fraction = 0.5 if len(names) == 1 else column / (len(names) - 1)
                x = x_min + fraction * (x_max - x_min)
                _place(entities[name], x, y, TABLE_Z_M)

        # A supported object stands on its support, so it is one object height
        # higher. Its X/Y stays on the class row: the declared image order is the
        # only geometry the resolver reads, and it must hold unconditionally.
        for obj in self.objects:
            support_names = [
                rel["target"]
                for rel in obj.relations
                if rel.get("type") == "supported_by" and rel.get("target") in entities
            ]
            if not support_names:
                continue
            support = entities[support_names[0]]
            entity = entities[obj.name]
            position = list(entity.robot_frame_pos)
            position[2] = float(support.robot_frame_pos[2]) + OBJECT_HEIGHT_M
            _place(
                entity, position[0], position[1], position[2] - OBJECT_HEIGHT_M / 2.0
            )

        for obj in self.objects:
            if obj.subregion_labels:
                _attach_subregions(entities[obj.name], obj.subregion_labels)


def _place(entity: Entity, x: float, y: float, surface_z: float) -> None:
    """Stand ``entity`` on a surface at ``surface_z`` and mirror it into pixels."""

    center_z = surface_z + OBJECT_HEIGHT_M / 2.0
    entity.robot_frame_pos = [float(x), float(y), float(center_z)]
    entity.camera_frame_pos = list(entity.robot_frame_pos)
    # Image X must increase with robot X: ActionManager resolves "left"/"right"
    # from pixel_pos, and the prompt's x-order is what we are reproducing.
    entity.pixel_pos = (320.0 + x * 800.0, 240.0 - y * 800.0)
    entity.found = True
    half = OBJECT_FOOTPRINT_M / 2.0
    entity.world_xyz_stats = {
        "q05_m": [x - half, y - half, surface_z],
        "q95_m": [x + half, y + half, surface_z + OBJECT_HEIGHT_M],
        "z_extent_m": OBJECT_HEIGHT_M,
    }
    entity.debug_metadata["world_xyz_stats"] = dict(entity.world_xyz_stats)


def _attach_subregions(entity: Entity, labels: list[str]) -> None:
    """Spread declared subregions across the parent's footprint, left to right."""

    x, y, z = (float(value) for value in entity.robot_frame_pos)
    span = OBJECT_FOOTPRINT_M
    for index, label in enumerate(labels):
        fraction = 0.5 if len(labels) == 1 else index / (len(labels) - 1)
        offset = (fraction - 0.5) * span
        entity.debug_metadata.setdefault("destination_subregions", []).append(
            {
                "label": label,
                "robot_xyz": [x + offset, y, z],
                "pixel": [entity.pixel_pos[0] + offset * 800.0, entity.pixel_pos[1]],
                "bbox": None,
            }
        )


def _entity_from_object(obj: SceneObject) -> Entity:
    entity = Entity(
        obj.name,
        None,
        base_name=obj.base_name,
        source_name=obj.source_name,
        image_position_hint=obj.image_position_hint,
        observed_attributes=dict(obj.observed_attributes),
    )
    if obj.alias:
        entity.debug_metadata["spatial_alias"] = obj.alias
    entity.scene_relations = [dict(rel) for rel in obj.relations]
    entity.found = True
    return entity


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

# "- <name> (type: cube; image_position: left; vlm: red cube)", the inverse of
# Entity.prompt_description.
_DETAIL_KEYS = ("type", "image_position", "vlm")
_ENTRY_RE = re.compile(r"^-\s+(?P<name>.+?)(?:\s*\((?P<details>[^()]*)\))?\s*$")
_ALIAS_RE = re.compile(r"^action_alias:\s*(?P<alias>.+?)\s*$")
_SUBREGION_RE = re.compile(r"^visible destination subregions:\s*(?P<items>.+?)\s*$")
_EXECUTABLE_RE = re.compile(r"^-\s*executable_name:\s*(?P<name>.+?)\s*$")
_ORDER_RE = re.compile(r"^-\s+(?P<category>.+?):\s+(?P<names>.+?)\s*$")


def _section(prompt_text: str, header: str, stop_headers: tuple[str, ...]) -> list[str]:
    """Lines of one prompt section, without the header and without blanks."""

    lines = prompt_text.splitlines()
    try:
        start = lines.index(header)
    except ValueError:
        return []
    collected = []
    for line in lines[start + 1 :]:
        if line.strip() in stop_headers or (
            line
            and not line[0].isspace()
            and not line.startswith("-")
            and line.rstrip().endswith(":")
        ):
            break
        if line.strip():
            collected.append(line)
    return collected


_ENVIRONMENT_STOP = (
    "Image x-order by category (left to right):",
    "Observed object attributes:",
    "Scene graph:",
)


def _parse_environment(prompt_text: str) -> list[SceneObject]:
    objects: list[SceneObject] = []
    current: SceneObject | None = None

    for line in _section(prompt_text, "Environment Description:", _ENVIRONMENT_STOP):
        stripped = line.strip()
        if stripped == "None":
            break
        if not line.startswith("-"):
            alias_match = _ALIAS_RE.match(stripped)
            if alias_match and current is not None:
                current.alias = alias_match.group("alias")
                continue
            subregion_match = _SUBREGION_RE.match(stripped)
            if subregion_match and current is not None:
                for item in subregion_match.group("items").split(";"):
                    label = item.strip()
                    suffix = f" of {current.name}"
                    if label.endswith(suffix):
                        label = label[: -len(suffix)]
                    if label:
                        current.subregion_labels.append(label)
            continue

        entry = _ENTRY_RE.match(stripped)
        if entry is None:
            continue
        details = _parse_details(entry.group("details"))
        current = SceneObject(
            name=entry.group("name").strip(),
            base_name=details.get("type"),
            source_name=details.get("vlm"),
            image_position_hint=details.get("image_position"),
        )
        objects.append(current)

    if not objects:
        raise SceneReconstructionError(
            "prompt declares no Environment Description objects"
        )
    return objects


def _parse_details(details: str | None) -> dict[str, str]:
    """Parse "type: cube; image_position: left; vlm: red cube"."""

    parsed: dict[str, str] = {}
    for part in (details or "").split(";"):
        key, separator, value = part.partition(":")
        key = key.strip()
        if separator and key in _DETAIL_KEYS:
            parsed[key] = value.strip()
    return parsed


def _parse_image_order(
    prompt_text: str, objects: list[SceneObject]
) -> dict[str, list[str]]:
    """Turn "- cube: left red cube -> right red cube" back into executable names."""

    by_alias = {obj.alias: obj.name for obj in objects if obj.alias}
    by_name = {obj.name: obj.name for obj in objects}

    order: dict[str, list[str]] = {}
    for line in _section(
        prompt_text,
        "Image x-order by category (left to right):",
        ("Observed object attributes:", "Scene graph:"),
    ):
        match = _ORDER_RE.match(line.strip())
        if match is None:
            continue
        names = []
        for token in match.group("names").split("->"):
            token = token.strip()
            resolved = by_name.get(token) or by_alias.get(token)
            if resolved is None:
                names = []
                break
            names.append(resolved)
        if names:
            order[match.group("category").strip()] = names
    return order


def _parse_observed_attributes(prompt_text: str, objects: list[SceneObject]) -> None:
    by_name = {obj.name: obj for obj in objects}
    current: SceneObject | None = None

    for line in _section(prompt_text, "Observed object attributes:", ("Scene graph:",)):
        stripped = line.strip()
        executable = _EXECUTABLE_RE.match(stripped)
        if executable:
            current = by_name.get(executable.group("name").strip())
            continue
        if current is None or line.startswith("-"):
            continue
        key, separator, value = stripped.partition(":")
        key = key.strip()
        if not separator or key == "action_alias":
            continue
        current.observed_attributes[key] = _coerce_attribute(value.strip())


def _coerce_attribute(value: str) -> Any:
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    if value in ("True", "False"):
        return value == "True"
    return value


def _parse_scene_graph(prompt_text: str, objects: list[SceneObject]) -> None:
    """Read back the "Strong support/free facts:" block."""

    by_name = {obj.name: obj for obj in objects}
    names_longest_first = sorted(by_name, key=len, reverse=True)

    for line in _section(
        prompt_text,
        "Strong support/free facts:",
        (
            "Current symbolic slot occupancy (use these exact slot names for the next exchange):",
        ),
    ):
        stripped = line.strip()
        if not stripped.startswith("- "):
            continue
        fact = stripped[2:]
        source = next(
            (name for name in names_longest_first if fact.startswith(name + " ")), None
        )
        if source is None:
            continue
        remainder = fact[len(source) + 1 :].strip()
        if remainder == "free":
            by_name[source].relations.append({"type": "free"})
            continue
        for relation in ("supported_by", "supports"):
            if not remainder.startswith(relation + " "):
                continue
            target = remainder[len(relation) + 1 :].strip()
            if target in by_name:
                by_name[source].relations.append({"type": relation, "target": target})
            break
        # "<name> not supported_by any visible support" is derived by the prompt
        # generator from the absence of a relation, so there is nothing to restore.


def _robot_profiles() -> dict[str, tuple[str, dict]]:
    profiles: dict[str, tuple[str, dict]] = {}
    for path in sorted(glob.glob(os.path.join(ACTIONS_DIR, "*_action.json"))):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                robot_info = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        description = str(robot_info.get("description", "")).strip()
        robot_name = str(robot_info.get("robot_name", "")).strip()
        if description and robot_name:
            profiles.setdefault(description, (robot_name, robot_info))
    return profiles


def _parse_robot_profile(prompt_text: str) -> tuple[str, dict]:
    """Identify the robot from the description PromptGenerator copied verbatim."""

    match = re.search(
        r"^Description of the robot:\n(?P<description>.+?)\n\n",
        prompt_text,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise SceneReconstructionError(
            "prompt has no 'Description of the robot:' section"
        )

    description = match.group("description").strip()
    profiles = _robot_profiles()
    if description not in profiles:
        raise SceneReconstructionError(
            f"no actions/*_action.json declares the robot description {description[:60]!r}"
        )
    return profiles[description]


def parse_prompt_scene(prompt_text: str) -> PromptScene:
    """Rebuild the scene one llm_input prompt was generated from."""

    robot_name, robot_info = _parse_robot_profile(prompt_text)
    objects = _parse_environment(prompt_text)
    _parse_observed_attributes(prompt_text, objects)
    _parse_scene_graph(prompt_text, objects)
    order = _parse_image_order(prompt_text, objects)
    return PromptScene(
        robot_name=robot_name,
        robot_info=robot_info,
        objects=objects,
        order_by_category=order,
    )
