from types import SimpleNamespace

import numpy as np
import pytest

from src.entity import Entity
from src.perception import Perception
from src.perspective_pick import PerspectivePickConfig, PerspectivePickCorrector
from tests.synthetic_scene import (
    CAMERA_POSITION,
    SCENES,
    camera_rotation,
    project_to_pixel,
    render,
)


INTRINSICS = SimpleNamespace(
    fx=600.0,
    fy=600.0,
    ppx=320.0,
    ppy=240.0,
)


def test_entity_keeps_complete_geometry_mask_separate_from_depth_mask():
    clean_mask = np.zeros((12, 16), dtype=np.uint8)
    clean_mask[4:8, 6:10] = 255
    full_mask = np.zeros_like(clean_mask)
    full_mask[2:11, 4:13] = 255
    entity = Entity("object")

    entity.update_position(
        (8, 6),
        bbox=[6, 4, 10, 8],
        mask=clean_mask,
        affordance_mask=full_mask,
    )

    np.testing.assert_array_equal(entity.mask, clean_mask)
    np.testing.assert_array_equal(entity.geometry_mask, full_mask)
    assert entity.geometry_mask_source == "pre_depth_cleaning"


def _camera_depth(world_xyz):
    camera_points = (
        np.asarray(world_xyz, dtype=np.float64) - CAMERA_POSITION
    ) @ camera_rotation()
    return camera_points[:, :, 2]


@pytest.mark.parametrize(
    "scene_name",
    [
        "cube 6cm, 8cm tall",
        "cube 6cm, 2cm tall",
        "cube 6cm, far right",
        "cube 6cm, far left",
    ],
)
def test_green_perspective_correction_beats_mask_centroid(scene_name):
    scene = SCENES[scene_name]
    world, mask = render(scene["boxes"])
    depth = _camera_depth(world)
    corrector = PerspectivePickCorrector(
        PerspectivePickConfig(enabled=True)
    )

    support = corrector.fit_support_plane(depth, [mask], INTRINSICS)
    result = corrector.correct(mask, depth, INTRINSICS, support)

    ys, xs = np.nonzero(mask)
    raw_centroid = np.asarray([np.mean(xs), np.mean(ys)])
    object_height = float(scene["boxes"][0][1][2])
    true_top_center = np.asarray(
        project_to_pixel([*scene["center_xy"], object_height])
    )
    corrected = np.asarray(result.corrected_pixel)

    assert support.valid
    assert result.valid
    assert np.linalg.norm(corrected - true_top_center) < 2.0
    assert np.linalg.norm(corrected - true_top_center) < np.linalg.norm(
        raw_centroid - true_top_center
    )


def test_correction_falls_back_without_a_support_plane():
    depth = np.full((80, 120), np.nan, dtype=np.float64)
    mask = np.zeros(depth.shape, dtype=np.uint8)
    mask[20:60, 40:80] = 1
    corrector = PerspectivePickCorrector(
        PerspectivePickConfig(enabled=True)
    )

    support = corrector.fit_support_plane(depth, [mask], INTRINSICS)
    result = corrector.correct(mask, depth, INTRINSICS, support)

    assert not support.valid
    assert not result.valid
    assert result.reason == "not_enough_support_points"


def test_local_depth_is_masked_median_around_corrected_pixel():
    depth = np.full((25, 25), 0.80, dtype=np.float64)
    clean_mask = np.zeros(depth.shape, dtype=np.uint8)
    clean_mask[8:17, 8:17] = 255
    depth[clean_mask > 0] = 0.32
    depth[12, 12] = 0.08
    corrector = PerspectivePickCorrector(
        PerspectivePickConfig(
            enabled=True,
            corrected_depth_radius_px=5,
            min_corrected_depth_samples=9,
        )
    )

    estimate = corrector.estimate_local_depth(
        (12.0, 12.0),
        depth,
        clean_mask,
    )

    assert estimate.valid
    assert estimate.depth_m == pytest.approx(0.32)
    assert estimate.sample_count > 9
    assert estimate.mad_m == pytest.approx(0.0)


class _IdentityRobotCamera:
    robot_name = "PANDA"
    robot_info = {}

    def __init__(self):
        self.args = SimpleNamespace(camera_intrinsics=INTRINSICS)

    @staticmethod
    def pixel_to_camera_coordinates(pixel, projection_depth_m=None):
        depth = float(projection_depth_m)
        return np.asarray(
            [
                (float(pixel[0]) - INTRINSICS.ppx)
                * depth
                / INTRINSICS.fx,
                (float(pixel[1]) - INTRINSICS.ppy)
                * depth
                / INTRINSICS.fy,
                depth,
            ]
        )

    @staticmethod
    def camera_to_robot(camera_position):
        return [*camera_position, 1.0, 0.0, 0.0, 0.0]


def test_panda_integration_uses_local_median_at_corrected_pixel():
    scene = SCENES["cube 6cm, 8cm tall"]
    world, mask = render(scene["boxes"])
    depth_image = _camera_depth(world)
    ys, xs = np.nonzero(mask)
    production_pixel = [float(np.mean(xs)), float(np.mean(ys))]
    production_depth = float(np.nanmedian(depth_image[mask]))
    entity = SimpleNamespace(
        name="cube",
        found=True,
        mask=mask,
        pixel_pos=production_pixel,
        distance_valid=True,
        distance_m=production_depth,
        camera_frame_pos=None,
        robot_frame_pos=None,
        debug_metadata={},
    )

    perception = object.__new__(Perception)
    perception.robot_camera = _IdentityRobotCamera()
    perception.depth_image_m = depth_image
    perception.environment_description_list = [entity]
    perception.perspective_pick_corrector = PerspectivePickCorrector(
        PerspectivePickConfig(enabled=True)
    )
    perception._apply_perspective_pick_correction()

    debug = entity.debug_metadata["perspective_pick_correction"]
    assert debug["applied_to_robot_target"]
    assert entity.debug_metadata["action_point_source"] == (
        "perspective_corrected"
    )
    local_depth = debug["corrected_local_depth"]
    assert local_depth["valid"]
    assert debug["depth_source"] == "corrected_pixel_local_median"
    assert entity.camera_frame_pos[2] == pytest.approx(local_depth["depth_m"])
    assert entity.robot_frame_pos[2] == pytest.approx(local_depth["depth_m"])
    assert not np.allclose(
        entity.robot_frame_pos[:2],
        _IdentityRobotCamera.pixel_to_camera_coordinates(
            production_pixel,
            production_depth,
        )[:2],
    )


def test_panda_uses_full_geometry_mask_without_replacing_clean_depth_mask():
    scene = SCENES["cube 6cm, 8cm tall"]
    world, full_mask = render(scene["boxes"])
    depth_image = _camera_depth(world)
    ys, _xs = np.nonzero(full_mask)
    cutoff = int(np.quantile(ys, 0.45))
    clean_mask = full_mask.copy()
    clean_mask[np.indices(clean_mask.shape)[0] > cutoff] = False

    clean_ys, clean_xs = np.nonzero(clean_mask)
    production_pixel = [
        float(np.mean(clean_xs)),
        float(np.mean(clean_ys)),
    ]
    production_depth = float(np.nanmedian(depth_image[clean_mask]))
    entity = SimpleNamespace(
        name="cube",
        found=True,
        mask=clean_mask.copy(),
        geometry_mask=full_mask.copy(),
        geometry_mask_source="pre_depth_cleaning",
        pixel_pos=production_pixel,
        distance_valid=True,
        distance_m=production_depth,
        camera_frame_pos=None,
        robot_frame_pos=None,
        debug_metadata={},
    )

    perception = object.__new__(Perception)
    perception.robot_camera = _IdentityRobotCamera()
    perception.depth_image_m = depth_image
    perception.environment_description_list = [entity]
    perception.perspective_pick_corrector = PerspectivePickCorrector(
        PerspectivePickConfig(enabled=True)
    )

    expected_support = perception.perspective_pick_corrector.fit_support_plane(
        depth_image,
        [full_mask],
        INTRINSICS,
    )
    expected = perception.perspective_pick_corrector.correct(
        full_mask,
        depth_image,
        INTRINSICS,
        expected_support,
    )
    perception._apply_perspective_pick_correction()

    debug = entity.debug_metadata["perspective_pick_correction"]
    np.testing.assert_array_equal(entity.mask, clean_mask)
    np.testing.assert_array_equal(entity.geometry_mask, full_mask)
    assert debug["xy_mask_source"] == "pre_depth_cleaning"
    assert debug["xy_mask_pixels"] == int(np.count_nonzero(full_mask))
    assert debug["depth_mask_pixels"] == int(np.count_nonzero(clean_mask))
    assert debug["depth_source"] == "corrected_pixel_local_median"
    assert entity.camera_frame_pos[:2] == pytest.approx(
        _IdentityRobotCamera.pixel_to_camera_coordinates(
            expected.corrected_pixel,
            debug["projection_depth_m"],
        )[:2]
    )


def test_corrected_depth_falls_back_to_production_without_clean_samples():
    scene = SCENES["cube 6cm, 8cm tall"]
    world, full_mask = render(scene["boxes"])
    depth_image = _camera_depth(world)
    ys, xs = np.nonzero(full_mask)
    production_pixel = [float(np.mean(xs)), float(np.mean(ys))]
    production_depth = float(np.nanmedian(depth_image[full_mask]))
    empty_depth_mask = np.zeros_like(full_mask)
    entity = SimpleNamespace(
        name="cube",
        found=True,
        mask=empty_depth_mask,
        geometry_mask=full_mask,
        geometry_mask_source="pre_depth_cleaning",
        pixel_pos=production_pixel,
        distance_valid=True,
        distance_m=production_depth,
        camera_frame_pos=None,
        robot_frame_pos=None,
        debug_metadata={},
    )

    perception = object.__new__(Perception)
    perception.robot_camera = _IdentityRobotCamera()
    perception.depth_image_m = depth_image
    perception.environment_description_list = [entity]
    perception.perspective_pick_corrector = PerspectivePickCorrector(
        PerspectivePickConfig(enabled=True)
    )
    perception._apply_perspective_pick_correction()

    debug = entity.debug_metadata["perspective_pick_correction"]
    assert debug["applied_to_robot_target"]
    assert not debug["corrected_local_depth"]["valid"]
    assert debug["corrected_local_depth"]["reason"] == (
        "not_enough_local_depth_samples"
    )
    assert debug["depth_source"] == "production_fallback"
    assert debug["projection_depth_m"] == pytest.approx(production_depth)
    assert entity.camera_frame_pos[2] == pytest.approx(production_depth)
