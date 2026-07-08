import unittest

from PIL import Image

from src.perception_backends import (
    SegmentationBackendConfig,
    create_segmentation_backend,
    resolve_segmentation_backend,
)
from src.perception_optional.locate_anything_backend.backend import LocateAnythingBackend


class _FakeLocateAnythingProcessor:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("LocateAnything inputs must not use chat-template image content")

    def __call__(self, *, text, images, return_tensors):
        self.calls.append({"text": text, "images": images, "return_tensors": return_tensors})
        return {"input_ids": "ok"}


class OptionalBackendConfigTests(unittest.TestCase):
    def test_auto_backend_selects_grounded_sam2_only_for_rmbench(self):
        self.assertEqual(resolve_segmentation_backend("auto", "RMBENCH"), "grounded_sam2")
        self.assertEqual(resolve_segmentation_backend("default", "rmbench"), "grounded_sam2")
        self.assertEqual(resolve_segmentation_backend("auto", "PANDA"), "langsam")
        self.assertEqual(resolve_segmentation_backend("auto", ""), "langsam")

    def test_backend_aliases_are_normalized(self):
        cases = {
            "auto": "langsam",
            "sam3_scene": "sam3",
            "locate_anything": "locateanything_sam2",
            "locate_anything_sam2": "locateanything_sam2",
            "locate_anything_sam3": "locateanything_sam3",
            "qwen3_vl_bbox": "qwen3_vl_sam2",
            "qwen3_vl_bbox_sam3": "qwen3_vl_sam3",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(SegmentationBackendConfig(backend=value).normalized_backend(), expected)

    def test_optional_adapters_are_lazy_constructed(self):
        sam3 = create_segmentation_backend(SegmentationBackendConfig(backend="sam3"), "cpu")
        locate = create_segmentation_backend(
            SegmentationBackendConfig(backend="locateanything_sam3"),
            "cpu",
        )
        qwen_sam3 = create_segmentation_backend(
            SegmentationBackendConfig(backend="qwen3_vl_sam3"),
            "cpu",
        )

        self.assertEqual(sam3.name, "sam3")
        self.assertTrue(sam3.supports_text_prompts)
        self.assertEqual(locate.name, "locate-anything-sam3")
        self.assertTrue(locate.supports_reference_grounding)
        self.assertEqual(qwen_sam3.name, "qwen3-vl-bbox-sam3")
        self.assertTrue(qwen_sam3.supports_reference_grounding)

    def test_locateanything_token_boxes_are_scaled_to_pixels(self):
        boxes = LocateAnythingBackend._parse_boxes("target <100><200><400><800>", (640, 480))

        self.assertEqual(len(boxes), 1)
        self.assertAlmostEqual(boxes[0][0], 64.0)
        self.assertAlmostEqual(boxes[0][1], 96.0)
        self.assertAlmostEqual(boxes[0][2], 256.0)
        self.assertAlmostEqual(boxes[0][3], 384.0)

    def test_locateanything_inputs_use_image_placeholder(self):
        backend = LocateAnythingBackend(provider="local", mask_backend="none")
        processor = _FakeLocateAnythingProcessor()
        image = Image.new("RGB", (8, 8), "white")

        result = backend._build_inputs(processor, image, "Locate the left red cube.")

        self.assertEqual(result, {"input_ids": "ok"})
        self.assertEqual(len(processor.calls), 1)
        self.assertEqual(processor.calls[0]["text"], ["<image-1>\nLocate the left red cube."])
        self.assertEqual(processor.calls[0]["images"], [image])
        self.assertEqual(processor.calls[0]["return_tensors"], "pt")

    def test_locateanything_inputs_keep_existing_image_placeholder(self):
        backend = LocateAnythingBackend(provider="local", mask_backend="none")
        processor = _FakeLocateAnythingProcessor()
        image = Image.new("RGB", (8, 8), "white")

        backend._build_inputs(processor, image, "<image-2>\nLocate the target.")

        self.assertEqual(processor.calls[0]["text"], ["<image-2>\nLocate the target."])

    def test_locateanything_decode_accepts_model_text_output(self):
        self.assertEqual(
            LocateAnythingBackend._decode_generation_output("<10><20><30><40>", object()),
            "<10><20><30><40>",
        )
        self.assertEqual(
            LocateAnythingBackend._decode_generation_output(("<11><22><33><44>", [], ""), object()),
            "<11><22><33><44>",
        )


if __name__ == "__main__":
    unittest.main()
