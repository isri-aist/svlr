from __future__ import annotations

import math


MIN_OBJECT_HEIGHT_M = 0.002
MAX_OBJECT_HEIGHT_M = 0.50


def _valid_height(value) -> float | None:
    try:
        height = float(value)
    except (TypeError, ValueError):
        return None
    if (
        not math.isfinite(height)
        or height <= MIN_OBJECT_HEIGHT_M
        or height > MAX_OBJECT_HEIGHT_M
    ):
        return None
    return height


def entity_height_m(entity) -> float | None:
    """Return the best generic metric height available for an entity.

    Every robot now reports height the same way, through dense world-XYZ
    extents: the simulation bridge sends them directly and a depth camera has
    them reprojected. Keeping the lookup here gives the action and memory
    layers one category-independent interface.
    """
    if entity is None:
        return None

    metadata = getattr(entity, "debug_metadata", {}) or {}
    stats = getattr(entity, "world_xyz_stats", None)
    if not isinstance(stats, dict):
        stats = metadata.get("world_xyz_stats", {})
    if not isinstance(stats, dict):
        return None

    for key in (
        "robust_instance_z_extent_m",
        "z_extent_m",
        "z_visible_extent_m",
    ):
        height = _valid_height(stats.get(key))
        if height is not None:
            return height

    affordance = stats.get("grasp_affordance", {})
    surface_model = (
        affordance.get("surface_model", {})
        if isinstance(affordance, dict)
        else {}
    )
    if isinstance(surface_model, dict):
        return _valid_height(surface_model.get("observation_z_extent_m"))
    return None
