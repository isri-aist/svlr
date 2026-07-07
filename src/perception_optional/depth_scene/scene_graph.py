from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SceneGraphConfig:
    enabled: bool = False
    near_distance_m: float = 0.12
    vertical_threshold_m: float = 0.04
    lateral_threshold_m: float = 0.03
    max_relations_per_entity: int = 6


class SceneGraphBuilder:
    """Build simple 3D spatial relations from detected Entity robot positions."""

    def __init__(self, config: SceneGraphConfig | None = None):
        self.config = config or SceneGraphConfig()

    def update_entities(self, entities) -> list[dict]:
        if not self.config.enabled:
            for entity in entities or []:
                entity.scene_relations = []
            return []

        valid = [
            entity
            for entity in entities or []
            if getattr(entity, "found", False)
            and getattr(entity, "robot_frame_pos", None) is not None
        ]
        graph = []
        for entity in valid:
            relations = []
            src = self._xyz(entity)
            for other in valid:
                if other is entity:
                    continue
                dst = self._xyz(other)
                rels = self._relations(src, dst)
                for rel_type, value in rels:
                    relations.append(
                        {
                            "type": rel_type,
                            "target": other.name,
                            "distance_m": round(float(value), 4),
                        }
                    )
            relations.sort(key=lambda item: (item["distance_m"], item["type"], item["target"]))
            entity.scene_relations = relations[: self.config.max_relations_per_entity]
            graph.append({"name": entity.name, "relations": entity.scene_relations})
        return graph

    @staticmethod
    def _xyz(entity):
        return np.asarray(entity.robot_frame_pos[:3], dtype=np.float32)

    def _relations(self, src, dst):
        delta = dst - src
        dist = float(np.linalg.norm(delta))
        rels = []
        if dist <= self.config.near_distance_m:
            rels.append(("near", dist))
        if abs(float(delta[0])) > self.config.lateral_threshold_m:
            rels.append(("left_of" if delta[0] > 0 else "right_of", abs(float(delta[0]))))
        if abs(float(delta[1])) > self.config.lateral_threshold_m:
            rels.append(("behind" if delta[1] > 0 else "in_front_of", abs(float(delta[1]))))
        if abs(float(delta[2])) > self.config.vertical_threshold_m:
            rels.append(("below" if delta[2] > 0 else "above", abs(float(delta[2]))))
        return rels
