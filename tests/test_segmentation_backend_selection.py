from src.perception_backends import resolve_segmentation_backend


def test_simulation_uses_the_rmbench_backend():
    """--simulation rehearses the RMBench pipeline, so it must not fall back to langsam."""
    assert resolve_segmentation_backend("auto", "UR10", simulation=True) == "grounded_sam2"
    assert resolve_segmentation_backend("auto", "RMBENCH") == "grounded_sam2"


def test_real_robot_keeps_langsam():
    assert resolve_segmentation_backend("auto", "UR10") == "langsam"
    assert resolve_segmentation_backend("default", "panda") == "langsam"


def test_explicit_backend_survives_simulation():
    assert resolve_segmentation_backend("langsam", "UR10", simulation=True) == "langsam"
    assert resolve_segmentation_backend("qwen3_vl_bbox", "UR10", simulation=True) == "qwen3_vl_sam2"
