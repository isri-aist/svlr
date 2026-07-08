import unittest

from src.vlm import VLM


class VLMScenePromptTests(unittest.TestCase):
    def test_prompt_contains_complete_compact_vocabulary(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("Allowed labels: " + ", ".join(labels) + ".", prompt)
        self.assertLess(len(prompt), 1200)

    def test_prompt_forbids_spatial_position_output(self):
        prompt = VLM._build_prompt(["cube", "breadbasket"], "")

        self.assertIn("No spatial words", prompt)
        self.assertIn("repeat duplicates", prompt)

    def test_prompt_forbids_colon_key_value_object_names(self):
        prompt = VLM._build_prompt(["cube", "plasticbox"], "")

        self.assertIn("double-quoted strings", prompt)
        self.assertIn("never object/dict/key:value", prompt)
        self.assertIn("Valid one-line JSON only", prompt)
        self.assertIn("repeated array", prompt)
        self.assertIn("<think>", prompt)
        self.assertIn("start with [ and end with ]", prompt)

    def test_prompt_includes_supports_after_small_objects(self):
        prompt = VLM._build_prompt(["red button", "cube", "breadbasket"], "")

        self.assertIn(
            "Include supports/containers too",
            prompt,
        )
        self.assertIn("do not stop after small objects", prompt)

    def test_prompt_repeats_identical_duplicate_cubes(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("plain cube only if color unknown", prompt)
        self.assertIn("repeat duplicates", prompt)
        self.assertIn('Example format only: ["blue cube", "blue cube", "mouse"]', prompt)

    def test_prompt_limits_color_descriptors_to_cube_only(self):
        prompt = VLM._build_prompt(["cube", "red button", "check_button", "breadbasket"], "")

        self.assertIn("Colored blocks: '<color> cube'", prompt)
        self.assertIn("plain cube only if color unknown", prompt)
        self.assertNotIn("color before cube or check_button", prompt)
        self.assertNotIn("color before red button", prompt)
        self.assertNotIn("color before breadbasket", prompt)

    def test_prompt_treats_button_labels_as_exact_names(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("red button: red round push-button", prompt)
        self.assertIn("check_button: check/confirm button only", prompt)
        self.assertIn("square blocks=cubes", prompt)
        self.assertIn("no color prefixes", prompt)
        self.assertNotIn("blue red button", prompt)

    def test_prompt_disambiguates_breadbasket_from_plasticbox(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("breadbasket: tan shallow rimmed tray/support", prompt)
        self.assertIn("empty or holding objects", prompt)
        self.assertIn("not plasticbox/numbercard", prompt)

    def test_prompt_defines_numbercard_as_printed_card(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("numbercard: printed flat card/pad", prompt)

    def test_prompt_defines_red_button_as_exact_label(self):
        labels = VLM.candidates_from_preset("rmbench")
        guidance = VLM.guidance_from_preset("rmbench")
        prompt = VLM._build_prompt(labels, guidance)

        self.assertIn("red button: red round push-button", prompt)
        self.assertIn("check_button: check/confirm button only", prompt)
        self.assertIn("square blocks=cubes", prompt)
        self.assertIn("no color prefixes", prompt)

    def test_parse_vlm_output_removes_spatial_descriptors(self):
        vlm = VLM("dummy-model")
        vlm.raw_output = '["left red cube", "middle breadbasket", "right blue cube"]'

        self.assertEqual(
            vlm.parse_vlm_output(),
            ["red cube", "breadbasket", "blue cube"],
        )

    def test_parse_vlm_output_keeps_duplicate_instances_after_spatial_cleanup(self):
        vlm = VLM("dummy-model")
        vlm.raw_output = '["left red cube", "right red cube"]'

        self.assertEqual(vlm.parse_vlm_output(), ["red cube", "red cube"])

    def test_parse_vlm_output_canonicalizes_colored_button_variants(self):
        vlm = VLM(
            "dummy-model",
            candidate_objects=["cube", "red button", "check_button", "box"],
        )
        vlm.raw_output = '["blue red button", "green check_button", "yellow box", "blue cube"]'

        self.assertEqual(
            vlm.parse_vlm_output(),
            ["red button", "check_button", "box", "blue cube"],
        )

    def test_parse_vlm_output_never_creates_colored_red_button_label(self):
        vlm = VLM(
            "dummy-model",
            candidate_objects=["cube", "red button", "check_button"],
        )
        vlm.raw_output = '["blue red button", "red red button", "red button"]'

        self.assertEqual(
            vlm.parse_vlm_output(),
            ["red button", "red button", "red button"],
        )

    def test_run_and_parse_exposes_sanitized_output_for_ui(self):
        class FakeVLM(VLM):
            def run(self):
                return '["left red cube", "right red cube"]'

        vlm = FakeVLM("dummy-model")

        self.assertEqual(vlm.run_and_parse(), ["red cube", "red cube"])
        self.assertEqual(vlm.raw_model_output, '["left red cube", "right red cube"]')
        self.assertEqual(vlm.raw_output, '["red cube", "red cube"]')


if __name__ == "__main__":
    unittest.main()
