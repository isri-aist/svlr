"""Exact synthetic RGB-D scenes for perception geometry tests.

A pinhole camera is ray-cast against axis-aligned boxes standing on a table,
which produces the same dense world-XYZ image the RMBench bridge sends while
keeping the true object pose known analytically.  That is what makes it
possible to measure a positioning error in millimetres instead of eyeballing an
overlay.

World frame matches the robot frame used by the bridge: X right, Y away from
the camera, Z up, table at Z = 0. A test can pass its own ``PinholeCamera``,
table height and table rectangle instead, e.g. to look from a robot's home
posture.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIDTH, HEIGHT = 640, 480
FX = FY = 600.0
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
CAMERA_POSITION = np.array([0.0, -0.60, 0.50])


def camera_rotation() -> np.ndarray:
    """Camera looks at the world origin; returns the camera->world rotation."""
    forward = -CAMERA_POSITION / np.linalg.norm(CAMERA_POSITION)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.stack([right, down, forward], axis=1)


@dataclass(frozen=True)
class PinholeCamera:
    """Where a pinhole camera is and how it images, in the world frame.

    ``rotation`` is camera->world: its columns are the optical x (image right),
    y (image down) and z (viewing direction) axes.
    """

    position: tuple
    rotation: np.ndarray
    fx: float = FX
    fy: float = FY
    cx: float = CX
    cy: float = CY
    width: int = WIDTH
    height: int = HEIGHT


DEFAULT_CAMERA = PinholeCamera(tuple(CAMERA_POSITION), camera_rotation())


def _pixel_rays(camera: PinholeCamera = DEFAULT_CAMERA) -> np.ndarray:
    u, v = np.meshgrid(np.arange(camera.width), np.arange(camera.height))
    rays = (
        np.stack(
            [
                (u - camera.cx) / camera.fx,
                (v - camera.cy) / camera.fy,
                np.ones_like(u, dtype=float),
            ],
            axis=-1,
        )
        @ np.asarray(camera.rotation, float).T
    )
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def project_to_pixel(
    point_world, camera: PinholeCamera = DEFAULT_CAMERA
) -> tuple[float, float]:
    """Project a world point back into the image, for overlays."""
    local = np.asarray(camera.rotation, float).T @ (
        np.asarray(point_world, float) - np.asarray(camera.position, float)
    )
    return (
        float(camera.fx * local[0] / local[2] + camera.cx),
        float(camera.fy * local[1] / local[2] + camera.cy),
    )


def _plane_hits(rays, origin, z, xy_rect=None):
    """Ray parameter of the hit with the plane at height ``z``, or inf."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (z - origin[2]) / rays[..., 2]
    hit = t > 0.0
    if xy_rect is not None:
        (x_min, x_max), (y_min, y_max) = xy_rect
        points = origin + rays * np.where(hit, t, 0.0)[..., None]
        hit &= (points[..., 0] >= x_min) & (points[..., 0] <= x_max)
        hit &= (points[..., 1] >= y_min) & (points[..., 1] <= y_max)
    return np.where(hit, t, np.inf)


def render(
    boxes,
    with_table: bool = True,
    *,
    camera: PinholeCamera = DEFAULT_CAMERA,
    table_z: float = 0.0,
    table_xy=None,
    floor_z: float | None = None,
):
    """Ray-cast ``boxes`` and return (world_xyz HxWx3 float32, object mask HxW).

    ``boxes`` is a sequence of (lower_corner, upper_corner) world-space pairs.
    The mask covers the boxes only; table pixels carry world XYZ but stay out of
    the mask, exactly like a segmentation mask on a real frame.

    The table is the plane at ``table_z``, limited to the ``table_xy``
    rectangle ``((x_min, x_max), (y_min, y_max))`` when given. Past its edge a
    ray reaches the floor at ``floor_z``, or nothing (no depth) without one.
    """
    origin = np.asarray(camera.position, float)
    rays = _pixel_rays(camera)
    nearest = np.full((camera.height, camera.width), np.inf)
    hit_box = np.zeros((camera.height, camera.width), dtype=bool)

    for lower, upper in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_lower = (np.asarray(lower, float) - origin) / rays
            t_upper = (np.asarray(upper, float) - origin) / rays
            t_near = np.max(np.minimum(t_lower, t_upper), axis=-1)
            t_far = np.min(np.maximum(t_lower, t_upper), axis=-1)
        hit = (t_far >= np.maximum(t_near, 0.0)) & (t_near > 0.0)
        nearest = np.where(hit & (t_near < nearest), t_near, nearest)
        hit_box |= hit

    if with_table:
        surface = _plane_hits(rays, origin, table_z, table_xy)
        if floor_z is not None:
            surface = np.minimum(surface, _plane_hits(rays, origin, floor_z))
        nearest = np.where(~hit_box, np.minimum(nearest, surface), nearest)
    hit_any = np.isfinite(nearest)

    world = origin + rays * np.where(hit_any, nearest, np.nan)[..., None]
    world[~hit_any] = np.nan
    return world.astype(np.float32), hit_box


def depth_image(world, camera: PinholeCamera = DEFAULT_CAMERA):
    """Optical-axis distance for every rendered pixel, as a depth camera reports.

    ``render`` returns world XYZ; a real RGB-D robot delivers this instead and
    the depth-histogram estimator reads it directly, so tests that exercise that
    path need the same frame the sensor would have produced.
    """
    optical_axis = np.asarray(camera.rotation, float)[:, 2]
    return (
        (np.asarray(world, float) - np.asarray(camera.position, float)) @ optical_axis
    ).astype(np.float32)


def box(center_xy, width, depth, height, base_z: float = 0.0):
    """Box standing on the table, described by its footprint and height."""
    x, y = center_xy
    return (
        [x - width / 2.0, y - depth / 2.0, base_z],
        [x + width / 2.0, y + depth / 2.0, base_z + height],
    )


# Each scene states whether the planar-asymmetry heuristic *should* fire.
# Symmetric objects must not fire: any elongation they show comes from their
# camera-facing walls.  Elongated tools must still fire, and their grasp point
# must land on the narrow handle rather than the broad end.
SCENES = {
    "cube 6cm, 8cm tall": {
        "boxes": [box((0.20, 0.0), 0.06, 0.06, 0.08)],
        "asymmetric": False,
        "center_xy": (0.20, 0.0),
    },
    "cube 6cm, 2cm tall": {
        "boxes": [box((0.20, 0.0), 0.06, 0.06, 0.02)],
        "asymmetric": False,
        "center_xy": (0.20, 0.0),
    },
    "cube 6cm, far right": {
        "boxes": [box((0.35, 0.10), 0.06, 0.06, 0.08)],
        "asymmetric": False,
        "center_xy": (0.35, 0.10),
    },
    "cube 6cm, far left": {
        "boxes": [box((-0.30, 0.05), 0.06, 0.06, 0.08)],
        "asymmetric": False,
        "center_xy": (-0.30, 0.05),
    },
    "flat card, 5mm tall": {
        "boxes": [box((0.20, 0.0), 0.06, 0.06, 0.005)],
        "asymmetric": False,
        "center_xy": (0.20, 0.0),
    },
    "bottle, 2cm neck": {
        "boxes": [
            box((0.20, 0.0), 0.06, 0.06, 0.06),
            box((0.20, 0.0), 0.02, 0.02, 0.12),
        ],
        "asymmetric": False,
        "center_xy": (0.20, 0.0),
    },
    "spoon": {
        "boxes": [
            box((0.21, 0.0), 0.10, 0.016, 0.004),
            box((0.15, 0.0), 0.04, 0.03, 0.012),
        ],
        "asymmetric": True,
        "handle_x_range": (0.17, 0.26),
    },
    "hammer": {
        "boxes": [
            box((0.21, 0.0), 0.10, 0.020, 0.010),
            box((0.15, 0.0), 0.04, 0.04, 0.025),
        ],
        "asymmetric": True,
        "handle_x_range": (0.17, 0.26),
    },
}
