from src.perception_assignment import CandidateAssigner
from src.perception_backends import resolve_segmentation_backend
from src.perception_types import DetectionCandidate, VisualReference


def test_simulation_uses_the_rmbench_backend():
    """--simulation rehearses the RMBench pipeline, so it must not fall back to langsam."""
    assert (
        resolve_segmentation_backend("auto", "UR10", simulation=True) == "grounded_sam2"
    )
    assert resolve_segmentation_backend("auto", "RMBENCH") == "grounded_sam2"


def test_real_robot_keeps_langsam():
    assert resolve_segmentation_backend("auto", "UR10") == "langsam"
    assert resolve_segmentation_backend("default", "panda") == "langsam"


def test_explicit_backend_survives_simulation():
    assert resolve_segmentation_backend("langsam", "UR10", simulation=True) == "langsam"
    assert (
        resolve_segmentation_backend("qwen3_vl_bbox", "UR10", simulation=True)
        == "qwen3_vl_sam2"
    )


def test_partial_mask_height_does_not_override_cube_text_grounding():
    cube = VisualReference(
        entity=None,
        raw_name="purple cube",
        norm_name="purple cube",
        class_label="cube",
        canonical_prompt="purple cube",
        color="purple",
    )
    shallow = DetectionCandidate(
        source_id="shallow",
        backend="test",
        prompt="purple cube",
        label="purple cube",
        score=0.8,
        bbox=[0, 0, 10, 10],
        center=(5, 5),
        metadata={"world_xyz_stats": {"z_extent_m": 0.004}},
    )
    tall = DetectionCandidate(
        source_id="tall",
        backend="test",
        prompt="purple cube",
        label="purple cube",
        score=0.4,
        bbox=[20, 0, 30, 10],
        center=(25, 5),
        metadata={"world_xyz_stats": {"z_extent_m": 0.02}},
    )

    assert CandidateAssigner.geometry_compatibility_score(cube, shallow) == 0.0
    assert CandidateAssigner.geometry_compatibility_score(cube, tall) == 0.0
