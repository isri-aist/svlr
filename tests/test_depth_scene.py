import unittest

import numpy as np

from src.perception_optional.depth_scene import (
    DepthMaskValidationConfig,
    DepthMaskValidator,
    SceneGraphBuilder,
    SceneGraphConfig,
)
from src.perception_types import DetectionCandidate


def candidate(mask):
    return DetectionCandidate(
        source_id="test",
        backend="test",
        prompt="object",
        label="object",
        score=1.0,
        bbox=[10, 10, 50, 50],
        center=(30, 30),
        mask=mask,
        area=1600,
    )


class EntityStub:
    def __init__(self, name, xyz, bbox=None, mask=None, stats=None):
        self.name = name
        self.found = True
        self.robot_frame_pos = xyz
        self.bbox = bbox
        self.pixel_pos = (
            [int(round((bbox[0] + bbox[2]) / 2.0)), int(round((bbox[1] + bbox[3]) / 2.0))]
            if bbox is not None
            else None
        )
        self.mask = mask
        self.world_xyz_stats = stats
        self.debug_metadata = {"world_xyz_stats": stats} if stats else {}
        self.scene_relations = []


class DepthSceneTests(unittest.TestCase):
    def test_depth_mask_validator_rejects_masks_without_depth(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[10:50, 10:50] = 255
        depth = np.zeros((80, 80), dtype=np.float32)
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        validator = DepthMaskValidator(
            DepthMaskValidationConfig(enabled=True, min_valid_ratio=0.1, min_valid_pixels=10)
        )

        self.assertIsNone(validator.clean_candidate(candidate(mask), depth_image_m=depth, image_np=image))

    def test_depth_mask_validator_cleans_depth_outliers(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[10:50, 10:50] = 255
        depth = np.zeros((80, 80), dtype=np.float32)
        depth[10:40, 10:50] = 1.0
        depth[40:50, 10:50] = 1.3
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        validator = DepthMaskValidator(
            DepthMaskValidationConfig(
                enabled=True,
                outlier_threshold_m=0.04,
                max_depth_span_m=0.05,
                min_clean_pixels=20,
            )
        )

        cleaned = validator.clean_candidate(candidate(mask), depth_image_m=depth, image_np=image)

        self.assertIsNotNone(cleaned)
        self.assertTrue(cleaned.metadata["depth_validation"]["depth_cleaned"])
        self.assertLessEqual(cleaned.bbox[3], 41.0)

    def test_scene_graph_builder_adds_generic_relations(self):
        left = EntityStub("left cube", [0.0, 0.0, 0.0])
        right = EntityStub("right cube", [0.08, 0.0, 0.0])
        builder = SceneGraphBuilder(
            SceneGraphConfig(enabled=True, near_distance_m=0.12, lateral_threshold_m=0.03)
        )

        graph = builder.update_entities([left, right])

        self.assertEqual(len(graph), 2)
        self.assertTrue(any(rel["target"] == "right cube" for rel in left.scene_relations))
        self.assertTrue(any(rel["type"] == "near" for rel in left.scene_relations))

    def test_scene_graph_infers_generic_support_and_free_surface(self):
        support_mask = np.zeros((120, 220), dtype=np.uint8)
        support_mask[30:100, 20:100] = 255
        free_mask = np.zeros((120, 220), dtype=np.uint8)
        free_mask[30:100, 120:200] = 255
        object_mask = np.zeros((120, 220), dtype=np.uint8)
        object_mask[45:65, 45:65] = 255
        support = EntityStub(
            "surface_1",
            [0.0, 0.0, 0.02],
            bbox=[20, 30, 100, 100],
            mask=support_mask,
            stats={"q05_m": [-0.04, -0.04, 0.0], "q95_m": [0.04, 0.04, 0.04]},
        )
        free_surface = EntityStub(
            "surface_2",
            [0.18, 0.0, 0.02],
            bbox=[120, 30, 200, 100],
            mask=free_mask,
            stats={"q05_m": [0.14, -0.04, 0.0], "q95_m": [0.22, 0.04, 0.04]},
        )
        obj = EntityStub(
            "object_1",
            [0.0, 0.0, 0.06],
            bbox=[45, 45, 65, 65],
            mask=object_mask,
            stats={"q05_m": [-0.01, -0.01, 0.04], "q95_m": [0.01, 0.01, 0.08]},
        )
        builder = SceneGraphBuilder(
            SceneGraphConfig(
                enabled=True,
                support_xy_distance_m=0.1,
                support_max_vertical_gap_m=0.05,
                max_relations_per_entity=12,
            )
        )

        builder.update_entities([obj, support, free_surface])

        self.assertTrue(
            any(rel["type"] == "supported_by" and rel["target"] == "surface_1" for rel in obj.scene_relations)
        )
        self.assertTrue(
            any(rel["type"] == "supports" and rel["target"] == "object_1" for rel in support.scene_relations)
        )
        self.assertTrue(any(rel["type"] == "free" for rel in free_surface.scene_relations))
        self.assertFalse(any(rel["type"] == "free" for rel in obj.scene_relations))


if __name__ == "__main__":
    unittest.main()
