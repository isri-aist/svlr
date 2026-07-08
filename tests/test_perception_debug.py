import unittest

import numpy as np

from src.perception_debug import PerceptionOverlayRenderer


class EntityStub:
    def __init__(self, name, bbox, score=0.9):
        self.name = name
        self.bbox = bbox
        self.pixel_pos = [
            int(round((bbox[0] + bbox[2]) / 2.0)),
            int(round((bbox[1] + bbox[3]) / 2.0)),
        ]
        self.mask = np.zeros((120, 180), dtype=np.uint8)
        self.mask[int(bbox[1]):int(bbox[3]), int(bbox[0]):int(bbox[2])] = 255
        self.found = True
        self.detection_score = score


class PerceptionOverlayRendererTests(unittest.TestCase):
    def test_label_placement_avoids_existing_labels_when_space_exists(self):
        renderer = PerceptionOverlayRenderer()
        image_shape = (240, 320, 3)
        label_size = (80, 18)
        bbox = (100, 100, 150, 150)
        center = (125, 125)

        first = renderer._choose_label_rect(
            image_shape=image_shape,
            label_size=label_size,
            bbox=bbox,
            center=center,
            used_rects=[],
        )
        second = renderer._choose_label_rect(
            image_shape=image_shape,
            label_size=label_size,
            bbox=bbox,
            center=center,
            used_rects=[first],
        )

        self.assertEqual(renderer._rect_overlap_area(first, second), 0)

    def test_render_keeps_overlay_shape_with_close_objects(self):
        renderer = PerceptionOverlayRenderer()
        image = np.full((120, 180, 3), 180, dtype=np.uint8)
        entities = [
            EntityStub("red cube", [40, 40, 80, 80], 0.91),
            EntityStub("red cube", [52, 46, 92, 86], 0.88),
            EntityStub("breadbasket", [78, 42, 130, 88], 0.84),
        ]

        rendered = renderer.render(image, entities)

        self.assertEqual(rendered.shape, image.shape)
        self.assertEqual(rendered.dtype, np.uint8)
        self.assertFalse(np.array_equal(rendered, image))


if __name__ == "__main__":
    unittest.main()
