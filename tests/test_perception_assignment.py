import unittest

import numpy as np

from src.perception_assignment import (
    CandidateAssigner,
    VisualReferenceParser,
    candidate_overlaps_used,
    dedupe_candidates,
)
from src.perception_types import DetectionCandidate


def candidate(source_id, x0, y0, x1, y1, label="", score=0.9, mask=None):
    if mask is None:
        mask = np.zeros((100, 200), dtype=np.uint8)
        mask[int(y0):int(y1), int(x0):int(x1)] = 255
    return DetectionCandidate(
        source_id=source_id,
        backend="test",
        prompt="object",
        label=label,
        score=score,
        bbox=[x0, y0, x1, y1],
        center=((x0 + x1) / 2.0, (y0 + y1) / 2.0),
        mask=mask,
        area=(x1 - x0) * (y1 - y0),
    )


class EntityStub:
    def __init__(self, name):
        self.name = name


class PerceptionAssignmentTests(unittest.TestCase):
    def test_parser_uses_configured_object_classes(self):
        parser = VisualReferenceParser(["breadbasket", "cube"])
        ref = parser.parse(EntityStub("left red cube"))

        self.assertEqual(ref.spatial, "left")
        self.assertEqual(ref.color, "red")
        self.assertEqual(ref.class_label, "cube")
        self.assertEqual(ref.canonical_prompt, "red cube")
        self.assertEqual(ref.prompt_variants, ["red cube", "cube"])

    def test_text_prompt_assignment_keeps_left_middle_right_unique(self):
        parser = VisualReferenceParser(["breadbasket"])
        refs = [
            parser.parse(EntityStub("left breadbasket")),
            parser.parse(EntityStub("middle breadbasket")),
            parser.parse(EntityStub("right breadbasket")),
        ]
        candidates = [
            candidate("left", 10, 20, 40, 70),
            candidate("middle", 80, 20, 110, 70),
            candidate("right", 150, 20, 180, 70),
        ]

        assignments = CandidateAssigner().assign_text_prompt_group(
            refs,
            candidates,
            image_width=200,
            image_height=100,
        )

        self.assertEqual(len(assignments), 3)
        self.assertEqual([a.candidate.source_id for a in assignments], ["left", "middle", "right"])
        self.assertEqual(len({id(a.candidate) for a in assignments}), 3)

    def test_text_prompt_assignment_rejects_missing_instances(self):
        parser = VisualReferenceParser(["cube"])
        refs = [
            parser.parse(EntityStub("left red cube")),
            parser.parse(EntityStub("right red cube")),
        ]
        candidates = [candidate("only", 20, 20, 50, 50)]

        assignments = CandidateAssigner().assign_text_prompt_group(
            refs,
            candidates,
            image_width=100,
            image_height=100,
        )

        self.assertEqual(assignments, [])

    def test_reference_grounding_rejects_color_only_semantic_match(self):
        parser = VisualReferenceParser(["cube", "red button"])
        ref = parser.parse(EntityStub("left red cube"))
        red_button = candidate("button", 10, 10, 30, 30, label="red button")

        assignments = CandidateAssigner().assign_reference_grounding(
            [ref],
            [red_button],
            parser=parser,
            image_width=100,
            image_height=100,
        )

        self.assertEqual(assignments, [])

    def test_dedupe_and_overlap_guard_reject_same_mask(self):
        mask = np.zeros((80, 80), dtype=np.uint8)
        mask[10:30, 10:30] = 255
        first = candidate("first", 10, 10, 30, 30, mask=mask, score=0.9)
        second = candidate("second", 10, 10, 30, 30, mask=mask.copy(), score=0.8)

        deduped = dedupe_candidates([second, first])

        self.assertEqual([c.source_id for c in deduped], ["first"])
        self.assertTrue(candidate_overlaps_used(second, [first]))


if __name__ == "__main__":
    unittest.main()
