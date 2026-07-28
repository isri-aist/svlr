"""Generic raised-surface grasp affordance detection from aligned world XYZ.

The detector is semantic- and task-agnostic.  It identifies disconnected,
locally horizontal surfaces inside one object mask, treats the largest as the
main body surface, and evaluates higher surfaces against gripper geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class GripperGeometry:
    max_opening_m: float
    finger_closing_thickness_m: float
    finger_tangent_width_m: float
    finger_length_m: float
    tcp_to_fingertip_m: float

    @classmethod
    def from_mapping(cls, values) -> "GripperGeometry | None":
        if not isinstance(values, dict):
            return None
        try:
            geometry = cls(
                max_opening_m=float(values["max_opening_m"]),
                finger_closing_thickness_m=float(values["finger_closing_thickness_m"]),
                finger_tangent_width_m=float(values["finger_tangent_width_m"]),
                finger_length_m=float(values["finger_length_m"]),
                tcp_to_fingertip_m=float(values["tcp_to_fingertip_m"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
        numbers = np.asarray(
            [
                geometry.max_opening_m,
                geometry.finger_closing_thickness_m,
                geometry.finger_tangent_width_m,
                geometry.finger_length_m,
                geometry.tcp_to_fingertip_m,
            ],
            dtype=np.float64,
        )
        if not np.isfinite(numbers).all() or np.any(numbers <= 0.0):
            return None
        return geometry


def _pca_axes(points_xy: np.ndarray) -> np.ndarray:
    centered = points_xy - np.mean(points_xy, axis=0)
    covariance = centered.T @ centered / max(1, len(points_xy) - 1)
    values, vectors = np.linalg.eigh(covariance)
    axes = vectors[:, np.argsort(values)[::-1]]
    if np.linalg.det(axes) < 0:
        axes[:, 1] *= -1.0
    return axes


def _robust_extent(points_xy: np.ndarray, axes: np.ndarray) -> np.ndarray:
    projected = (points_xy - np.median(points_xy, axis=0)) @ axes
    low = np.quantile(projected, 0.05, axis=0)
    high = np.quantile(projected, 0.95, axis=0)
    return high - low


def horizontal_surface_mask(
    object_mask: np.ndarray,
    world_xyz: np.ndarray,
    max_tilt_deg: float = 25.0,
) -> np.ndarray | None:
    """Return the masked pixels whose surface normal is near world vertical.

    Perspective always adds an object's camera-facing vertical faces to its
    mask, and those faces carry no usable planar information: in world XY they
    collapse onto the silhouette edge.  Selecting near-horizontal surfaces is
    therefore the way to tell an observed top face from a wall.

    Returns ``None`` when the inputs are not aligned or carry too few valid
    points for normals to mean anything.
    """
    world = np.asarray(world_xyz, dtype=np.float64)
    mask = np.asarray(object_mask, dtype=bool)
    if world.ndim != 3 or world.shape[-1] != 3 or mask.shape != world.shape[:2]:
        return None
    valid = mask & np.isfinite(world).all(axis=2)
    if np.count_nonzero(valid) < 32:
        return None

    interior = cv.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    dx = np.zeros_like(world, dtype=np.float64)
    dy = np.zeros_like(world, dtype=np.float64)
    dx[:, 1:-1] = world[:, 2:] - world[:, :-2]
    dy[1:-1, :] = world[2:, :] - world[:-2, :]
    normals = np.cross(dx, dy)
    norm = np.linalg.norm(normals, axis=2)
    alignment = np.zeros_like(norm)
    good = norm > np.finfo(np.float64).eps
    alignment[good] = np.abs(normals[:, :, 2][good]) / norm[good]
    return interior & (alignment >= math.cos(math.radians(max_tilt_deg)))


def horizontal_surface_components(
    object_mask: np.ndarray, world_xyz: np.ndarray
) -> list[np.ndarray]:
    """Return connected surfaces whose normals are near world vertical."""
    horizontal = horizontal_surface_mask(object_mask, world_xyz)
    if horizontal is None:
        return []
    world = np.asarray(world_xyz, dtype=np.float64)
    valid = np.asarray(object_mask, dtype=bool) & np.isfinite(world).all(axis=2)

    count, labels, stats, _ = cv.connectedComponentsWithStats(
        horizontal.astype(np.uint8), 8
    )
    minimum_pixels = max(8, int(math.ceil(0.002 * np.count_nonzero(valid))))
    return [
        labels == label
        for label in range(1, count)
        if int(stats[label, cv.CC_STAT_AREA]) >= minimum_pixels
    ]


def _component_metrics(
    component: np.ndarray,
    object_mask: np.ndarray,
    world: np.ndarray,
    body_component: np.ndarray,
    body_top_z: float,
    z_noise: float,
    gripper: GripperGeometry,
) -> dict:
    points = world[component]
    body_points = world[body_component]
    center_xy = np.median(points[:, :2], axis=0)
    axes = _pca_axes(points[:, :2])
    extents = _robust_extent(points[:, :2], axes)
    top_z = float(np.quantile(points[:, 2], 0.75))
    candidate_bottom_z = float(np.quantile(points[:, 2], 0.10))
    body_surface_z = float(np.median(body_points[:, 2]))
    vertical_clearance = max(0.0, candidate_bottom_z - body_top_z)

    distance = cv.distanceTransform(object_mask.astype(np.uint8), cv.DIST_L2, 5)
    max_distance = max(float(np.max(distance)), 1.0)
    interior_ratio = float(np.median(distance[component]) / max_distance)
    boundary = cv.morphologyEx(
        object_mask.astype(np.uint8), cv.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
    ).astype(bool)
    boundary_fraction = float(
        np.count_nonzero(component & boundary) / np.count_nonzero(component)
    )

    obstacle_points = world[object_mask & ~component]
    orientation_trials = []
    for axis_index in range(2):
        closing_axis = axes[:, axis_index]
        tangent_axis = axes[:, 1 - axis_index]
        closing_span = float(extents[axis_index])
        tangent_span = float(extents[1 - axis_index])
        relative = obstacle_points[:, :2] - center_xy
        close_coord = relative @ closing_axis
        tangent_coord = relative @ tangent_axis
        jaw_center = closing_span * 0.5 + gripper.finger_closing_thickness_m * 0.5
        in_tangent = np.abs(tangent_coord) <= (
            tangent_span * 0.5 + gripper.finger_tangent_width_m * 0.5
        )
        in_jaws = np.zeros(len(obstacle_points), dtype=bool)
        for sign in (-1.0, 1.0):
            in_jaws |= (
                np.abs(close_coord - sign * jaw_center)
                <= gripper.finger_closing_thickness_m * 0.5
            ) & in_tangent
        obstacles = in_jaws & (
            obstacle_points[:, 2] > body_top_z + max(3.0 * z_noise, 0.0)
        )
        collision_fraction = float(
            np.count_nonzero(obstacles) / max(1, np.count_nonzero(in_jaws))
        )
        opening_margin = float(gripper.max_opening_m - closing_span)
        orientation_trials.append(
            {
                "closing_axis_world_xy": closing_axis.astype(float).tolist(),
                "tangent_axis_world_xy": tangent_axis.astype(float).tolist(),
                "closing_span_m": closing_span,
                "tangent_span_m": tangent_span,
                "opening_margin_m": opening_margin,
                "collision_fraction": collision_fraction,
            }
        )
    best = max(
        orientation_trials,
        key=lambda item: (
            item["opening_margin_m"] > 0,
            -item["collision_fraction"],
            item["opening_margin_m"],
        ),
    )
    signal_to_noise = vertical_clearance / max(z_noise, np.finfo(float).eps)
    relative_area = float(np.count_nonzero(component) / np.count_nonzero(object_mask))
    score = (
        2.0 * interior_ratio
        - boundary_fraction
        - best["collision_fraction"]
        + min(signal_to_noise / 8.0, 1.0)
        + min(
            max(best["opening_margin_m"], -gripper.max_opening_m)
            / gripper.max_opening_m,
            1.0,
        )
        - relative_area
    )
    reliable = bool(
        best["opening_margin_m"] > 0
        and best["collision_fraction"] <= 0.15
        and signal_to_noise >= 4.0
        and interior_ratio >= 0.20
        and boundary_fraction <= 0.20
        and relative_area <= 0.35
    )
    safety_above_body = max(3.0 * z_noise, 0.1 * vertical_clearance)
    lowest_finger_z = min(top_z, body_top_z + safety_above_body)
    # RMBench's runtime calibration converts this visually useful TCP/gripper
    # target into the commanded EE frame.  Therefore this value must remain in
    # the observed world frame and must not add the TCP-to-fingertip distance a
    # second time.  The top of the raised surface matches the convention used by
    # ordinary RGB-D picks while remaining strictly above the main body plane.
    tcp_z = top_z
    yaw = math.atan2(best["closing_axis_world_xy"][1], best["closing_axis_world_xy"][0])
    return {
        "center_world_xy_m": center_xy.astype(float).tolist(),
        "top_surface_z_m": top_z,
        "candidate_bottom_z_m": candidate_bottom_z,
        "body_surface_z_m": body_surface_z,
        "body_top_z_m": body_top_z,
        "vertical_clearance_m": vertical_clearance,
        "signal_to_noise": float(signal_to_noise),
        "interior_ratio": interior_ratio,
        "boundary_fraction": boundary_fraction,
        "relative_mask_area": relative_area,
        "orientation_trials": orientation_trials,
        "selected_orientation": best,
        "proposed_grasp_pose": {
            "tcp_position_world_m": [
                float(center_xy[0]),
                float(center_xy[1]),
                float(tcp_z),
            ],
            "jaw_contact_z_m": float(body_top_z + 0.5 * vertical_clearance),
            "lowest_finger_z_m": float(lowest_finger_z),
            "approach_axis_world": [0.0, 0.0, -1.0],
            "jaw_closing_axis_world_xy": best["closing_axis_world_xy"],
            "yaw_about_world_z_rad": float(yaw),
        },
        "score": float(score),
        "reliable": reliable,
    }


def analyze_grasp_affordance_mask(
    world_xyz: np.ndarray,
    object_mask: np.ndarray,
    gripper: GripperGeometry,
) -> dict:
    """Analyze one mask and return a JSON-serializable affordance record."""
    world = np.asarray(world_xyz, dtype=np.float64)
    mask = np.asarray(object_mask)
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = mask > 0
    if world.ndim != 3 or world.shape[-1] != 3 or mask.shape != world.shape[:2]:
        return {"affordance_reliable": False, "reason": "invalid_aligned_inputs"}
    valid = mask & np.isfinite(world).all(axis=2)
    if np.count_nonzero(valid) < 32:
        return {"affordance_reliable": False, "reason": "too_few_world_points"}

    z = world[:, :, 2]
    observed_z_q01, observed_z_q99 = np.quantile(z[valid], [0.01, 0.99])
    surfaces = horizontal_surface_components(valid, world)
    surface_records = []
    for component in surfaces:
        values = z[component]
        surface_records.append(
            {
                "pixel_count": int(np.count_nonzero(component)),
                "median_z_m": float(np.median(values)),
                "z_q10_m": float(np.quantile(values, 0.10)),
                "z_q90_m": float(np.quantile(values, 0.90)),
            }
        )
    body_index = (
        max(range(len(surfaces)), key=lambda idx: surface_records[idx]["pixel_count"])
        if surfaces
        else None
    )
    if body_index is None:
        return {"affordance_reliable": False, "reason": "no_horizontal_surface"}
    body_component = surfaces[body_index]
    body_top_z = surface_records[body_index]["z_q90_m"]
    body_values = z[body_component]
    body_mad = float(np.median(np.abs(body_values - np.median(body_values))))
    body_noise = float(max(1.4826 * body_mad, float(np.finfo(np.float32).eps)))

    components = []
    candidate_surface_indices = []
    for index, component in enumerate(surfaces):
        if index == body_index or surface_records[index]["z_q10_m"] <= body_top_z:
            continue
        components.append(
            _component_metrics(
                component,
                valid,
                world,
                body_component,
                float(body_top_z),
                body_noise,
                gripper,
            )
        )
        candidate_surface_indices.append(index)
    selected_index = (
        max(range(len(components)), key=lambda idx: components[idx]["score"])
        if components
        else None
    )
    selected = components[selected_index] if selected_index is not None else None
    selected_surface_index = (
        candidate_surface_indices[selected_index]
        if selected_index is not None
        else None
    )
    return {
        "surface_model": {
            "method": "connected_horizontal_world_xyz_surfaces",
            "body_top_z_m": float(body_top_z),
            "body_surface_index": body_index,
            "body_z_noise_m": body_noise,
            "valid_object_points": int(np.count_nonzero(valid)),
            "observation_z_q01_m": float(observed_z_q01),
            "observation_z_q99_m": float(observed_z_q99),
            "observation_z_extent_m": float(
                max(0.0, observed_z_q99 - observed_z_q01)
            ),
            "horizontal_surfaces": surface_records,
        },
        "components": components,
        "candidate_surface_indices": candidate_surface_indices,
        "selected_component_index": selected_index,
        "selected_surface_index": selected_surface_index,
        "selected": selected,
        "affordance_reliable": bool(selected and selected["reliable"]),
        "reason": (
            "reliable" if selected and selected["reliable"] else "no_reliable_candidate"
        ),
    }
