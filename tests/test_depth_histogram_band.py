"""The lateral action point comes from the depth band the detection box sits on.

Instead of finding the object's highest horizontal surface from its normals,
this estimator histograms the depth inside the mask, keeps the bin nearest the
depth measured at the centre of the detection box, and centres on those points.
Two properties are worth pinning down, because they are what the method buys and
what it costs:

  it follows the box   the same mask with the box over a tall face and over a
                       low one must produce two different faces, not one
                       compromise between them. That is the whole mechanism.
  it is a slab, not a  bins are perpendicular to the optical axis, so at
  horizontal slice     obliquity a band cuts down the object's near wall and its
                       centroid slides along the line of sight. Measured here so
                       the limit is a number rather than a surprise.

``tests/test_lateral_perspective_skew.py`` holds the same budget for the
top-surface estimator this one replaced, which stays as the fallback wherever
there is no depth frame -- RMBench sends world XYZ without one.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import tests.synthetic_scene as scene_module
from tests.synthetic_scene import (
    CX,
    CY,
    FX,
    FY,
    box,
    depth_image,
    project_to_pixel,
    render,
)
from tools.robot_tool import RobotCamera

# Nearly straight down, like a wrist camera over a table. This is the geometry
# the estimator is meant for: a depth bin and a height band coincide.
TOP_DOWN = np.array([0.0, -0.06, 0.55])
# Far enough off vertical that an iso-depth slab is visibly not horizontal.
OBLIQUE = np.array([0.0, -0.60, 0.50])

MAX_RESIDUAL_MM = 3.0


@pytest.fixture
def camera_at():
    """A RobotCamera holding both the world XYZ and the depth frame of a scene."""
    original = scene_module.CAMERA_POSITION

    def build(position, boxes):
        scene_module.CAMERA_POSITION = np.asarray(position, dtype=float)
        world, mask = render(boxes)
        instance = object.__new__(RobotCamera)
        instance.robot_name = "PANDA"
        instance.robot_info = {"init_pose": {"pos_end_effector": [0, 0, 0, 1, 0, 0, 0]}}
        instance.args = SimpleNamespace(
            camera_intrinsics=SimpleNamespace(fx=FX, fy=FY, ppx=CX, ppy=CY),
            camera_world_xyz_image_m=world,
            depth_image_m=depth_image(world),
            depth_histogram_action_point=True,
        )
        instance.robot_last_pose = [0.0] * 6 + [1.0]
        return instance, world, mask

    yield build
    scene_module.CAMERA_POSITION = original


def band_of(camera, world, mask, bbox=None, pixel=None):
    if pixel is None:
        rows, columns = np.nonzero(mask)
        pixel = [float(np.median(columns)), float(np.median(rows))]
    if bbox is None:
        rows, columns = np.nonzero(mask)
        bbox = [
            float(columns.min()),
            float(rows.min()),
            float(columns.max()),
            float(rows.max()),
        ]
    return camera._depth_band_center(
        world, mask, camera._camera_depth_image(world), bbox=bbox, pixel=pixel
    )


def box_at(camera, world, point, half=14):
    """A detection box centred on where a world point lands in the image."""
    u, v = project_to_pixel(point)
    return [u - half, v - half, u + half, v + half], [u, v]


# ---------------------------------------------------------------------------
# What the band is


def test_the_band_lands_on_the_face_under_the_detection_box(camera_at):
    camera, world, mask = camera_at(TOP_DOWN, [box((0.05, 0.05), 0.06, 0.06, 0.08)])

    band = band_of(camera, world, mask)

    assert band is not None
    assert band["band_z_m"] == pytest.approx(0.08, abs=2e-3)
    assert band["center_world_xy_m"][0] == pytest.approx(
        0.05, abs=MAX_RESIDUAL_MM / 1000
    )
    assert band["center_world_xy_m"][1] == pytest.approx(
        0.05, abs=MAX_RESIDUAL_MM / 1000
    )
    # A 5 mm bin over an 8 cm object keeps one face, not the silhouette: the
    # tail below is the sliver of near wall whose depth overlaps the lid.
    selected = world[band["pixel_mask"]][:, 2]
    assert np.percentile(selected, 10) >= 0.078


def test_the_band_follows_the_box_from_a_tall_face_to_a_low_one(camera_at):
    """One mask, two detection boxes, two answers -- the point of the method."""
    camera, world, mask = camera_at(
        TOP_DOWN,
        [box((0.02, 0.05), 0.06, 0.06, 0.10), box((0.10, 0.05), 0.06, 0.06, 0.02)],
    )

    tall_box, tall_pixel = box_at(camera, world, [0.02, 0.05, 0.10])
    low_box, low_pixel = box_at(camera, world, [0.10, 0.05, 0.02])
    tall = band_of(camera, world, mask, bbox=tall_box, pixel=tall_pixel)
    low = band_of(camera, world, mask, bbox=low_box, pixel=low_pixel)

    assert tall["band_z_m"] == pytest.approx(0.10, abs=3e-3)
    assert low["band_z_m"] == pytest.approx(0.02, abs=3e-3)
    assert tall["center_world_xy_m"][0] == pytest.approx(0.02, abs=4e-3)
    assert low["center_world_xy_m"][0] == pytest.approx(0.10, abs=6e-3)


def test_a_bin_between_two_faces_never_wins(camera_at):
    """Only bins holding a real surface compete for "nearest to the reference".

    Without that gate the answer would be whichever bin the reference pixel
    happens to fall in, and the stray pixels straddling two faces -- an edge, a
    depth flyer -- would outrank both faces they sit between.
    """
    camera, world, mask = camera_at(
        TOP_DOWN,
        [box((0.02, 0.05), 0.06, 0.06, 0.10), box((0.10, 0.05), 0.06, 0.06, 0.02)],
    )

    band = band_of(camera, world, mask, *box_at(camera, world, [0.02, 0.05, 0.10]))

    assert band["point_count"] >= RobotCamera.MIN_DEPTH_BAND_POINTS
    assert band["populated_bin_count"] < band["bin_count"]


# ---------------------------------------------------------------------------
# Where the reference depth comes from, and what happens when it is unusable


def test_the_reference_falls_back_when_the_box_centre_misses_the_mask(camera_at):
    """A C-shaped mask puts background under its own box centre."""
    camera, world, mask = camera_at(TOP_DOWN, [box((0.05, 0.05), 0.06, 0.06, 0.08)])
    rows, columns = np.nonzero(mask)
    pixel = [float(np.median(columns)), float(np.median(rows))]

    off_object = band_of(camera, world, mask, bbox=[5, 5, 20, 20], pixel=pixel)
    nothing_usable = band_of(camera, world, mask, bbox=[5, 5, 20, 20], pixel=[3, 3])

    assert off_object["reference_source"] == "query_pixel"
    assert nothing_usable["reference_source"] == "mask_median"
    assert off_object["band_z_m"] == pytest.approx(0.08, abs=2e-3)


def test_a_frame_without_depth_has_no_band(camera_at):
    """RMBench sends world XYZ and no depth image; the top surface answers there."""
    camera, world, mask = camera_at(TOP_DOWN, [box((0.05, 0.05), 0.06, 0.06, 0.08)])

    assert camera._depth_band_center(world, mask, None) is None
    assert camera._top_surface_center(None, world=world, mask=mask) is not None


def test_the_flag_decides_which_estimator_reaches_the_action_point(camera_at):
    """--depth-histogram-action-point, and nothing else, makes the switch.

    Without it the run must be indistinguishable from before this estimator
    existed: every capture and every RMBench number was measured that way.
    """
    camera, world, mask = camera_at(TOP_DOWN, [box((0.05, 0.05), 0.06, 0.06, 0.08)])
    rows, columns = np.nonzero(mask)
    pixel = [float(np.median(columns)), float(np.median(rows))]
    band = band_of(camera, world, mask, pixel=pixel)
    top = camera._top_surface_center(None, world=world, mask=mask)

    with_flag = camera.pixel_to_sim_world_robot_pose(pixel, mask=mask.astype(np.uint8))
    camera.args.depth_histogram_action_point = False
    without_flag = camera.pixel_to_sim_world_robot_pose(
        pixel, mask=mask.astype(np.uint8)
    )

    assert with_flag[:2] == pytest.approx(band["center_world_xy_m"], abs=1e-9)
    assert without_flag[:2] == pytest.approx(top["center_world_xy_m"], abs=1e-9)


# ---------------------------------------------------------------------------
# The cost: a band is perpendicular to the optical axis, not to gravity


def test_an_oblique_view_slides_the_band_along_the_line_of_sight(camera_at):
    """Measured, so the fallback ordering is a choice and not an accident.

    Looking down, a depth bin and a horizontal slice are the same thing and the
    band is worth millimetres. Off axis, the bin cuts through the object's near
    wall as well as its top, and the centroid moves toward the camera -- an
    error along the viewing direction only, which is why the lateral sweep in
    ``test_lateral_perspective_skew`` cannot see it.
    """
    errors = {}
    for name, position in (("top_down", TOP_DOWN), ("oblique", OBLIQUE)):
        camera, world, mask = camera_at(position, [box((0.05, 0.05), 0.06, 0.06, 0.08)])
        band = band_of(camera, world, mask)
        top = camera._top_surface_center(None, world=world, mask=mask)
        errors[name] = (
            abs(band["center_world_xy_m"][1] - 0.05) * 1000.0,
            abs(top["center_world_xy_m"][1] - 0.05) * 1000.0,
        )

    band_top_down, surface_top_down = errors["top_down"]
    band_oblique, surface_oblique = errors["oblique"]
    assert band_top_down < MAX_RESIDUAL_MM
    assert surface_top_down < MAX_RESIDUAL_MM
    assert surface_oblique < MAX_RESIDUAL_MM
    # The known limit. If this ever drops below the budget the guard above it
    # has become unnecessary; if it grows, the geometry changed.
    assert 10.0 < band_oblique < 40.0
