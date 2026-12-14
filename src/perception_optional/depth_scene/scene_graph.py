from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.perception_assignment import SUPPORT_CLASS_LABELS


@dataclass
class SceneGraphConfig:
    enabled: bool = False
    near_distance_m: float = 0.12
    vertical_threshold_m: float = 0.04
    lateral_threshold_m: float = 0.03
    max_relations_per_entity: int = 6
    support_xy_distance_m: float = 0.08
    support_max_vertical_gap_m: float = 0.08
    support_max_vertical_overlap_m: float = 0.04
    support_min_bbox_area_ratio: float = 1.15
    support_min_score: float = 3.0
    support_mask_probe_radius_px: int = 4


class SceneGraphBuilder:
    """Build generic geometric relations from detected Entity geometry.

    Strong support/free relations are inferred from geometry only. Object names
    are deliberately ignored so the same code works for trays, shelves, boxes,
    cards, or any broad object that can physically support another object.
    """

    STRONG_TYPES = {"supported_by", "supports", "free"}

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
        geometries = {entity.name: self._geometry(entity) for entity in valid}
        strong_relations = {entity.name: [] for entity in valid}
        weak_relations = {entity.name: [] for entity in valid}

        support_edges = self._infer_support_edges(valid, geometries)
        supported_by = {}
        supports = {entity.name: [] for entity in valid}
        for object_name, support_name, relation in support_edges:
            supported_by[object_name] = support_name
            supports[support_name].append(object_name)
            strong_relations[object_name].append(
                {
                    "type": "supported_by",
                    "target": support_name,
                    "score": relation["score"],
                    "xy_distance_m": relation.get("xy_distance_m"),
                    "z_gap_m": relation.get("z_gap_m"),
                    "evidence": relation.get("evidence", []),
                }
            )
            strong_relations[support_name].append(
                {
                    "type": "supports",
                    "target": object_name,
                    "score": relation["score"],
                    "xy_distance_m": relation.get("xy_distance_m"),
                    "z_gap_m": relation.get("z_gap_m"),
                    "evidence": relation.get("evidence", []),
                }
            )

        for entity in valid:
            geom = geometries[entity.name]
            if supports[entity.name]:
                continue
            if entity.name in supported_by:
                continue
            if self._looks_like_free_support_candidate(geom, geometries.values()):
                strong_relations[entity.name].append({"type": "free", "target": None})

        for entity in valid:
            src = geometries[entity.name]
            for other in valid:
                if other is entity:
                    continue
                dst = geometries[other.name]
                for rel_type, value in self._weak_relations(src, dst):
                    weak_relations[entity.name].append(
                        {
                            "type": rel_type,
                            "target": other.name,
                            "distance_m": round(float(value), 4),
                        }
                    )

        graph = []
        for entity in valid:
            strong = sorted(
                strong_relations[entity.name],
                key=lambda item: (
                    item["type"] != "supported_by",
                    item["type"] != "supports",
                    item.get("target") or "",
                ),
            )
            weak = sorted(
                weak_relations[entity.name],
                key=lambda item: (item["distance_m"], item["type"], item["target"]),
            )
            room_for_weak = max(0, self.config.max_relations_per_entity - len(strong))
            entity.scene_relations = strong + weak[:room_for_weak]
            graph.append({"name": entity.name, "relations": entity.scene_relations})
        return graph

    def _infer_support_edges(self, valid, geometries):
        support_edges = []
        for obj in valid:
            obj_geom = geometries[obj.name]
            candidates = []
            for support in valid:
                if support is obj:
                    continue
                support_geom = geometries[support.name]
                relation = self._support_relation(obj_geom, support_geom)
                if relation is not None:
                    candidates.append((support.name, relation))
            if not candidates:
                continue
            candidates.sort(
                key=lambda item: (
                    -item[1]["score"],
                    abs(float(item[1].get("z_gap_m") or 0.0)),
                    float(item[1].get("xy_distance_m") or 1e9),
                    item[0],
                )
            )
            support_name, relation = candidates[0]
            support_edges.append((obj.name, support_name, relation))
        return support_edges

    def _support_relation(self, obj: dict[str, Any], support: dict[str, Any]):
        object_is_known_support = obj["class_label"] in SUPPORT_CLASS_LABELS
        support_is_known_support = support["class_label"] in SUPPORT_CLASS_LABELS
        # Category semantics only constrain the direction of a relation.  They
        # never create one without the same geometric overlap/proximity evidence
        # required below.  This prevents an object and its flat support from
        # becoming reciprocal supports when a detector returns co-segmented masks.
        if object_is_known_support and not support_is_known_support:
            return None

        z_gap = self._support_z_gap(obj, support)
        if z_gap is None:
            return None
        max_vertical_overlap = self.config.support_max_vertical_overlap_m
        if support_is_known_support and not object_is_known_support:
            # A flat support mask can include the object sitting on it.  In that
            # observable co-segmentation case both masks inherit the object's
            # height, so allow at most one object-height of vertical overlap.
            max_vertical_overlap = max(
                max_vertical_overlap,
                float(obj.get("height_m") or 0.0) + 0.005,
            )
        if z_gap < -max_vertical_overlap:
            return None
        if z_gap > self.config.support_max_vertical_gap_m:
            return None
        if obj["xyz"][2] < support["xyz"][2] - self.config.vertical_threshold_m:
            return None

        xy_distance = float(np.linalg.norm(obj["xyz"][:2] - support["xyz"][:2]))
        xy_threshold = max(
            self.config.support_xy_distance_m,
            0.75 * support["xy_radius_m"] + 0.25 * obj["xy_radius_m"],
        )
        xy_near = xy_distance <= xy_threshold

        center_in_bbox = self._point_in_bbox(obj["center_px"], support["bbox"])
        bottom_in_bbox = self._point_in_bbox(obj["bottom_center_px"], support["bbox"])
        center_in_mask = self._point_in_mask(obj["center_px"], support["mask"])
        bottom_in_mask = self._point_in_mask(obj["bottom_center_px"], support["mask"])
        size_ok = self._support_size_ok(obj, support)

        evidence = []
        score = 0.0
        if -max_vertical_overlap <= z_gap <= self.config.support_max_vertical_gap_m:
            evidence.append("height_consistent")
            score += 1.4
        if support_is_known_support and not object_is_known_support:
            evidence.append("support_category_direction")
            score += 0.3
        if xy_near:
            evidence.append("xy_close")
            score += 0.8
        if center_in_bbox:
            evidence.append("center_in_bbox")
            score += 0.7
        if bottom_in_bbox:
            evidence.append("bottom_center_in_bbox")
            score += 0.9
        if center_in_mask:
            evidence.append("center_in_mask")
            score += 1.0
        if bottom_in_mask:
            evidence.append("bottom_center_in_mask")
            score += 1.2
        if size_ok:
            evidence.append("support_larger_footprint")
            score += 0.7

        has_spatial_evidence = (
            xy_near
            or center_in_bbox
            or bottom_in_bbox
            or center_in_mask
            or bottom_in_mask
        )
        if not has_spatial_evidence:
            return None
        if not size_ok and not (bottom_in_mask or (center_in_bbox and bottom_in_bbox)):
            return None
        if score < self.config.support_min_score:
            return None

        return {
            "score": round(float(score), 3),
            "xy_distance_m": round(float(xy_distance), 4),
            "z_gap_m": round(float(z_gap), 4),
            "evidence": evidence,
        }

    def _looks_like_free_support_candidate(
        self, geom: dict[str, Any], all_geometries
    ) -> bool:
        class_label = geom.get("class_label", "")
        if class_label and class_label not in SUPPORT_CLASS_LABELS:
            return False
        if geom["bbox_area"] <= 0:
            return False
        other_areas = [
            other["bbox_area"]
            for other in all_geometries
            if other is not geom and other["bbox_area"] > 0
        ]
        median_area = (
            float(np.median(other_areas)) if other_areas else geom["bbox_area"]
        )
        area_ok = (
            geom["bbox_area"] >= median_area * self.config.support_min_bbox_area_ratio
        )

        other_radii = [
            other["xy_radius_m"]
            for other in all_geometries
            if other is not geom and other["xy_radius_m"] > 0.0
        ]
        median_radius = (
            float(np.median(other_radii)) if other_radii else geom["xy_radius_m"]
        )
        footprint_ok = (
            geom["xy_radius_m"] >= median_radius * 1.15
            if median_radius > 0.0
            else area_ok
        )

        if geom["height_m"] > 0.0 and geom["xy_radius_m"] > 0.0:
            flat_enough = geom["height_m"] <= max(0.12, geom["xy_radius_m"] * 0.85)
        else:
            flat_enough = True
        return bool((area_ok or footprint_ok) and flat_enough)

    def _geometry(self, entity) -> dict[str, Any]:
        bbox = self._bbox(entity)
        center_px = self._center_px(entity, bbox)
        bottom_center_px = (
            ((bbox[0] + bbox[2]) / 2.0, bbox[3]) if bbox is not None else center_px
        )
        stats = self._stats(entity)
        q05 = stats.get("q05_m")
        q95 = stats.get("q95_m")
        if q05 is not None and q95 is not None:
            q05 = np.asarray(q05, dtype=np.float32)
            q95 = np.asarray(q95, dtype=np.float32)
            footprint = np.maximum(q95[:2] - q05[:2], 0.0)
            xy_radius = float(np.linalg.norm(footprint) / 2.0)
            height = float(max(0.0, q95[2] - q05[2]))
        else:
            xy_radius = 0.0
            height = 0.0

        return {
            "entity": entity,
            "name": entity.name,
            "class_label": str(getattr(entity, "base_name", "") or "").strip(),
            "xyz": self._xyz(entity),
            "bbox": bbox,
            "bbox_area": self._bbox_area(bbox),
            "center_px": center_px,
            "bottom_center_px": bottom_center_px,
            "mask": getattr(entity, "mask", None),
            "stats": stats,
            "xy_radius_m": xy_radius,
            "height_m": height,
        }

    @staticmethod
    def _stats(entity) -> dict[str, Any]:
        stats = getattr(entity, "world_xyz_stats", None)
        if not isinstance(stats, dict):
            stats = getattr(entity, "debug_metadata", {}).get("world_xyz_stats", {})
        return stats if isinstance(stats, dict) else {}

    @staticmethod
    def _xyz(entity):
        return np.asarray(entity.robot_frame_pos[:3], dtype=np.float32)

    @staticmethod
    def _bbox(entity):
        bbox = getattr(entity, "bbox", None)
        if bbox is None:
            return None
        try:
            x0, y0, x1, y1 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return None
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    @staticmethod
    def _center_px(entity, bbox):
        pixel_pos = getattr(entity, "pixel_pos", None)
        if pixel_pos is not None:
            try:
                return (float(pixel_pos[0]), float(pixel_pos[1]))
            except (TypeError, ValueError, IndexError):
                pass
        if bbox is None:
            return None
        return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)

    @staticmethod
    def _bbox_area(bbox):
        if bbox is None:
            return 0.0
        return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))

    @staticmethod
    def _point_in_bbox(point, bbox):
        if point is None or bbox is None:
            return False
        x, y = point
        x0, y0, x1, y1 = bbox
        return x0 <= x <= x1 and y0 <= y <= y1

    def _point_in_mask(self, point, mask):
        if point is None or mask is None:
            return False
        mask_np = np.asarray(mask)
        if mask_np.ndim > 2:
            mask_np = np.squeeze(mask_np)
        if mask_np.ndim != 2 or mask_np.size == 0:
            return False
        h, w = mask_np.shape[:2]
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        radius = max(0, int(self.config.support_mask_probe_radius_px))
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return False
        return bool(np.any(mask_np[y0:y1, x0:x1] > 127))

    def _support_z_gap(self, obj, support):
        obj_bottom = self._bottom_z(obj)
        support_top = self._top_z(support)
        if obj_bottom is None or support_top is None:
            return None
        return float(obj_bottom - support_top)

    @staticmethod
    def _bottom_z(geom):
        q05 = geom["stats"].get("q05_m")
        if q05 is not None:
            try:
                return float(q05[2])
            except (TypeError, ValueError, IndexError):
                pass
        height = float(geom.get("height_m") or 0.0)
        return float(geom["xyz"][2] - height / 2.0)

    @staticmethod
    def _top_z(geom):
        q95 = geom["stats"].get("q95_m")
        if q95 is not None:
            try:
                return float(q95[2])
            except (TypeError, ValueError, IndexError):
                pass
        height = float(geom.get("height_m") or 0.0)
        return float(geom["xyz"][2] + height / 2.0)

    def _support_size_ok(self, obj, support):
        if support["bbox_area"] > 0.0 and obj["bbox_area"] > 0.0:
            if (
                support["bbox_area"]
                >= obj["bbox_area"] * self.config.support_min_bbox_area_ratio
            ):
                return True
        if support["xy_radius_m"] > 0.0 and obj["xy_radius_m"] > 0.0:
            return support["xy_radius_m"] >= obj["xy_radius_m"] * 0.85
        return False

    def _weak_relations(self, src, dst):
        delta = dst["xyz"] - src["xyz"]
        dist = float(np.linalg.norm(delta))
        rels = []
        if dist <= self.config.near_distance_m:
            rels.append(("near", dist))
        if abs(float(delta[0])) > self.config.lateral_threshold_m:
            rels.append(
                ("left_of" if delta[0] > 0 else "right_of", abs(float(delta[0])))
            )
        if abs(float(delta[1])) > self.config.lateral_threshold_m:
            rels.append(
                ("behind" if delta[1] > 0 else "in_front_of", abs(float(delta[1])))
            )
        if abs(float(delta[2])) > self.config.vertical_threshold_m:
            rels.append(("below" if delta[2] > 0 else "above", abs(float(delta[2]))))
        return rels
