"""Exact synthetic RGB-D scenes for perception geometry tests.

A pinhole camera is ray-cast against axis-aligned boxes standing on a table,
which produces the same dense world-XYZ image the RMBench bridge sends while
keeping the true object pose known analytically.  That is what makes it
possible to measure a positioning error in millimetres instead of eyeballing an
overlay.

World frame matches the robot frame used by the bridge: X right, Y away from
the camera, Z up, table at Z = 0.
"""

from __future__ import annotations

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


def _pixel_rays() -> np.ndarray:
    u, v = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    rays = np.stack(
        [(u - CX) / FX, (v - CY) / FY, np.ones_like(u, dtype=float)], axis=-1
    ) @ camera_rotation().T
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def project_to_pixel(point_world) -> tuple[float, float]:
    """Project a world point back into the image, for overlays."""
    local = camera_rotation().T @ (np.asarray(point_world, float) - CAMERA_POSITION)
    return float(FX * local[0] / local[2] + CX), float(FY * local[1] / local[2] + CY)


def render(boxes, with_table: bool = True):
    """Ray-cast ``boxes`` and return (world_xyz HxWx3 float32, object mask HxW).

    ``boxes`` is a sequence of (lower_corner, upper_corner) world-space pairs.
    The mask covers the boxes only; table pixels carry world XYZ but stay out of
    the mask, exactly like a segmentation mask on a real frame.
    """
    rays = _pixel_rays()
    nearest = np.full((HEIGHT, WIDTH), np.inf)
    hit_box = np.zeros((HEIGHT, WIDTH), dtype=bool)

    for lower, upper in boxes:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_lower = (np.asarray(lower, float) - CAMERA_POSITION) / rays
            t_upper = (np.asarray(upper, float) - CAMERA_POSITION) / rays
            t_near = np.max(np.minimum(t_lower, t_upper), axis=-1)
            t_far = np.min(np.maximum(t_lower, t_upper), axis=-1)
        hit = (t_far >= np.maximum(t_near, 0.0)) & (t_near > 0.0)
        nearest = np.where(hit & (t_near < nearest), t_near, nearest)
        hit_box |= hit

    hit_any = hit_box.copy()
    if with_table:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_table = (0.0 - CAMERA_POSITION[2]) / rays[..., 2]
        table = (t_table > 0.0) & ~hit_box
        nearest = np.where(table, t_table, nearest)
        hit_any |= table

    world = CAMERA_POSITION + rays * np.where(hit_any, nearest, np.nan)[..., None]
    world[~hit_any] = np.nan
    return world.astype(np.float32), hit_box


def depth_image(world):
    """Optical-axis distance for every rendered pixel, as a depth camera reports.

    ``render`` returns world XYZ; a real RGB-D robot delivers this instead and
    the depth-histogram estimator reads it directly, so tests that exercise that
    path need the same frame the sensor would have produced.
    """
    optical_axis = camera_rotation()[:, 2]
    return ((np.asarray(world, float) - CAMERA_POSITION) @ optical_axis).astype(
        np.float32
    )


def box(center_xy, width, depth, height):
    """Box standing on the table, described by its footprint and height."""
    x, y = center_xy
    return (
        [x - width / 2.0, y - depth / 2.0, 0.0],
        [x + width / 2.0, y + depth / 2.0, height],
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
        "boxes": [box((0.20, 0.0), 0.06, 0.06, 0.06), box((0.20, 0.0), 0.02, 0.02, 0.12)],
        "asymmetric": False,
        "center_xy": (0.20, 0.0),
    },
    "spoon": {
        "boxes": [box((0.21, 0.0), 0.10, 0.016, 0.004), box((0.15, 0.0), 0.04, 0.03, 0.012)],
        "asymmetric": True,
        "handle_x_range": (0.17, 0.26),
    },
    "hammer": {
        "boxes": [box((0.21, 0.0), 0.10, 0.020, 0.010), box((0.15, 0.0), 0.04, 0.04, 0.025)],
        "asymmetric": True,
        "handle_x_range": (0.17, 0.26),
    },
}
