"""Perspective skew correction in the dense world-XYZ pose path.

Two coupled behaviours are covered:

1. an object's mask always contains its camera-facing walls, so averaging the
   whole mask drags the world XY toward the camera -- the pose must instead be
   placed from the object's top surface;
2. those same walls collapse onto the silhouette edges in world XY and can make
   a symmetric object look elongated, which used to fire the planar-asymmetry
   grasp override and push the action point off the object entirely.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.grasp_affordance import horizontal_surface_components, horizontal_surface_mask
from tests.synthetic_scene import SCENES, project_to_pixel, render
from tools.robot_tool import RobotCamera, _command_pose_to_xyzw_pose


def make_camera(world_xyz) -> RobotCamera:
    """A RobotCamera wired to a rendered frame, without ROS or calibration."""
    camera = object.__new__(RobotCamera)
    camera.args = SimpleNamespace(camera_world_xyz_image_m=world_xyz)
    camera.robot_info = {"init_pose": {"pos_end_effector": [0, 0, 0, 0, 0, 0, 1]}}
    return camera


def observe(scene: dict):
    """Render a scene and return what perception would hand to the actions."""
    world, mask = render(scene["boxes"])
    ys, xs = np.nonzero(mask)
    pixel = (float(np.median(xs)), float(np.median(ys)))
    camera = make_camera(world)
    points = world[mask]
    points = points[np.isfinite(points).all(axis=1)]
    return SimpleNamespace(
        camera=camera,
        mask=mask.astype(np.uint8),
        pixel=pixel,
        points=points,
        pose=camera.pixel_to_sim_world_robot_pose(pixel, mask=mask.astype(np.uint8)),
        stats=camera.sim_world_robot_stats(pixel, mask=mask.astype(np.uint8)),
    )


SYMMETRIC = [name for name, scene in SCENES.items() if not scene["asymmetric"]]
ELONGATED = [name for name, scene in SCENES.items() if scene["asymmetric"]]


@pytest.mark.parametrize("name", SYMMETRIC)
def test_pose_lands_on_the_object_center(name):
    """The corrected pose must be within 5 mm of the true footprint center."""
    scene = SCENES[name]
    observation = observe(scene)
    error_mm = (
        np.linalg.norm(np.asarray(observation.pose[:2]) - scene["center_xy"]) * 1000.0
    )
    assert error_mm < 5.0, f"{name}: pose off by {error_mm:.1f} mm"


@pytest.mark.parametrize("name", SYMMETRIC)
def test_correction_beats_the_whole_mask_average(name):
    """The whole-mask average is the behaviour the correction replaces."""
    scene = SCENES[name]
    observation = observe(scene)
    truth = np.asarray(scene["center_xy"])
    whole_mask = np.linalg.norm(
        np.nanmedian(observation.points[:, :2], axis=0) - truth
    )
    corrected = np.linalg.norm(np.asarray(observation.pose[:2]) - truth)
    assert corrected <= whole_mask


def test_tall_object_skew_is_the_case_that_matters():
    """A tall object is where the wall bias is largest, so state the numbers."""
    scene = SCENES["cube 6cm, 8cm tall"]
    observation = observe(scene)
    truth = np.asarray(scene["center_xy"])
    whole_mask_mm = (
        np.linalg.norm(np.nanmedian(observation.points[:, :2], axis=0) - truth) * 1000.0
    )
    corrected_mm = np.linalg.norm(np.asarray(observation.pose[:2]) - truth) * 1000.0
    assert whole_mask_mm > 25.0, "expected a large uncorrected bias for an 8 cm object"
    assert corrected_mm < 5.0


def test_pose_depth_is_unchanged_by_the_lateral_correction():
    """Only XY is corrected; grasp depth must keep its previous definition."""
    observation = observe(SCENES["cube 6cm, 8cm tall"])
    uncorrected = observation.camera.pixel_to_sim_world_robot_pose(observation.pixel)
    assert observation.pose[2] == pytest.approx(uncorrected[2])


def test_pose_falls_back_without_a_usable_mask():
    """No mask, or a mask too small to trust, keeps the previous estimate."""
    observation = observe(SCENES["cube 6cm, 8cm tall"])
    ys, xs = np.nonzero(observation.mask)
    tiny = np.zeros_like(observation.mask)
    tiny[ys[:5], xs[:5]] = 1

    baseline = observation.camera.pixel_to_sim_world_robot_pose(observation.pixel)
    assert observation.camera.pixel_to_sim_world_robot_pose(
        observation.pixel, mask=tiny
    ) == pytest.approx(baseline)


@pytest.mark.parametrize("name", list(SCENES))
def test_final_action_position_projects_back_into_the_image(name):
    """The Gradio action marker must agree with the example figure projection."""
    observation = observe(SCENES[name])
    grasp = observation.stats.get("asymmetric_grasp_point_m")
    position = np.asarray(
        grasp if grasp is not None else observation.pose[:3],
        dtype=np.float64,
    )
    if grasp is None:
        position[2] = observation.stats["top_surface"]["top_surface_z_m"]

    projected = observation.camera.world_to_image_pixel(
        position,
        mask=observation.mask,
    )
    expected = project_to_pixel(position)
    error_px = np.linalg.norm(np.asarray(projected) - np.asarray(expected))

    assert error_px < 3.0, f"{name}: projected marker is off by {error_px:.2f}px"


def test_panda_robot_target_projects_back_through_eye_in_hand_calibration():
    """PANDA overlays invert the same transform used to build the robot target."""
    camera = object.__new__(RobotCamera)
    camera.args = SimpleNamespace(
        camera_world_xyz_image_m=None,
        camera_intrinsics=SimpleNamespace(
            fx=610.0,
            fy=608.0,
            ppx=320.0,
            ppy=240.0,
        ),
    )
    camera.robot_info = {
        "init_pose": {
            "pos_end_effector": [0.35, 0.0, 0.58, 1.0, 0.0, 0.0, 0.0]
        },
        "eye_in_hand": {
            "translation": {"x": 0.049, "y": -0.012, "z": -0.051},
            "rotation": {"x": 0.005, "y": 0.001, "z": 0.689, "w": 0.725},
            "offset": {"x": 0.020, "y": -0.001, "z": -0.030},
        },
    }
    camera.robot_last_pose = _command_pose_to_xyzw_pose(
        camera.robot_info["init_pose"]["pos_end_effector"]
    )

    expected_pixel = [371.0, 215.0]
    camera_position = camera._runtime_intrinsics_point(
        expected_pixel,
        projection_depth_m=0.31,
    )
    robot_position = camera.camera_to_robot(camera_position)
    projected = camera.world_to_image_pixel(robot_position)

    assert projected == pytest.approx(expected_pixel, abs=1e-6)


@pytest.mark.parametrize("name", SYMMETRIC)
def test_walls_do_not_fake_an_asymmetric_object(name):
    """Symmetric objects must not trigger the narrow-section grasp override."""
    observation = observe(SCENES[name])
    shape = observation.stats["planar_shape"]
    assert shape["source"] == "mask_horizontal_surfaces"
    assert "asymmetric_grasp_point_m" not in observation.stats, (
        f"{name}: fired with anisotropy={shape['anisotropy']:.2f} "
        f"end_width_ratio={shape['end_width_ratio']:.2f}"
    )


@pytest.mark.parametrize("name", ELONGATED)
def test_elongated_tools_still_trigger_the_narrow_section_grasp(name):
    """The discriminator must not silence the case the override exists for."""
    observation = observe(SCENES[name])
    assert "asymmetric_grasp_point_m" in observation.stats, (
        f"{name}: anisotropy={observation.stats['planar_shape']['anisotropy']:.2f}"
    )


@pytest.mark.parametrize("name", ELONGATED)
def test_narrow_section_grasp_lands_on_the_handle(name):
    """A wall-skewed grasp point drifts off the handle; this pins it down."""
    scene = SCENES[name]
    observation = observe(scene)
    grasp_x = observation.stats["asymmetric_grasp_point_m"][0]
    low, high = scene["handle_x_range"]
    assert low <= grasp_x <= high, f"{name}: grasp x={grasp_x:.4f} is off the handle"


def test_horizontal_surface_mask_keeps_tops_and_drops_walls():
    """The discriminator itself, on an object with two known top surfaces.

    ``horizontal_surface_mask`` was split out of ``horizontal_surface_components``
    so the pose path could reuse it, so both sides of that split are checked.
    """
    world, mask = render(SCENES["bottle, 2cm neck"]["boxes"])

    components = horizontal_surface_components(mask, world)
    assert len(components) == 2, "expected the body top and the neck top"
    heights = sorted(float(np.median(world[:, :, 2][part])) for part in components)
    assert heights == pytest.approx([0.06, 0.12], abs=2e-3)

    horizontal = horizontal_surface_mask(mask, world)
    assert np.all(np.logical_or.reduce(components) <= horizontal)

    selected_z = world[:, :, 2][horizontal]
    on_a_top = np.isclose(selected_z, 0.06, atol=3e-3) | np.isclose(
        selected_z, 0.12, atol=3e-3
    )
    assert on_a_top.mean() > 0.98, "wall pixels leaked into the horizontal mask"


def test_walls_are_what_faked_the_asymmetry():
    """Guards the discriminator itself: the raw mask really does look elongated.

    Without this, the two tests above would still pass if the anisotropy signal
    disappeared for some unrelated reason.
    """
    observation = observe(SCENES["cube 6cm, 8cm tall"])
    points = observation.points
    centered = points[:, :2] - np.nanmedian(points[:, :2], axis=0)
    values = np.sort(np.linalg.eigvalsh(np.cov(centered, rowvar=False)))
    whole_mask_anisotropy = values[-1] / max(values[0], 1e-9)

    assert whole_mask_anisotropy > 1.30, "whole mask should look elongated"
    assert observation.stats["planar_shape"]["anisotropy"] < 1.15
