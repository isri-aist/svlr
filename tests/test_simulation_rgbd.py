"""RGB-D replay in --simulation: pictures/test_rgb.png + pictures/test_depth.npy."""

import os
import sys
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

import main
from controller.camera import StaticImageFrameSource

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PICTURES = os.path.join(REPO_ROOT, "pictures")
CALIBRATION = os.path.join(REPO_ROOT, "calibration.yaml")


def _source(image="test_rgb.png", depth="test_depth.npy", **kwargs):
    return StaticImageFrameSource(
        os.path.join(PICTURES, image),
        depth_path=os.path.join(PICTURES, depth) if depth else "",
        calibration_path=CALIBRATION,
        **kwargs,
    )


def test_rgb_and_depth_are_replayed_together():
    frame = _source().read()

    assert frame.color_bgr.shape[:2] == frame.depth_image_m.shape
    assert frame.depth_image_m.dtype == np.float32
    # The stored .npy is uint16 millimetres; the pipeline expects metres.
    valid = frame.depth_image_m[
        np.isfinite(frame.depth_image_m) & (frame.depth_image_m > 0)
    ]
    assert 0.2 < float(np.median(valid)) < 3.0
    assert frame.depth_frame.get_distance(424, 240) == pytest.approx(
        float(frame.depth_image_m[240, 424]), abs=1e-6
    )


def test_intrinsics_are_rescaled_to_the_replayed_resolution():
    frame = _source().read()
    height, width = frame.color_bgr.shape[:2]

    assert (frame.intrinsics.width, frame.intrinsics.height) == (width, height)
    # calibration.yaml is 1280x720; the principal point must track the rescale.
    assert frame.intrinsics.ppx == pytest.approx(width / 2.0, rel=0.15)
    assert frame.intrinsics.ppy == pytest.approx(height / 2.0, rel=0.15)


def test_depth_is_dropped_when_it_does_not_match_the_rgb():
    """A mismatched pair must degrade to RGB-only, never mix resolutions."""
    frame = _source(image="test.png").read()

    assert frame.color_bgr is not None
    assert frame.depth_image_m is None
    assert frame.intrinsics is None


def test_missing_depth_file_keeps_the_rgb_only_behaviour():
    frame = _source(depth="").read()

    assert frame.color_bgr is not None
    assert frame.depth_image_m is None


def test_cli_defaults_point_at_the_shipped_rgbd_pair(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--simulation"])
    args = main.parser_args()

    assert args.simulation_image_file == "test_rgb.png"
    assert args.simulation_depth_file == "test_depth.npy"
    assert os.path.exists(os.path.join(PICTURES, args.simulation_image_file))
    assert os.path.exists(os.path.join(PICTURES, args.simulation_depth_file))


def test_intrinsics_override_is_parsed_and_sized_by_the_image():
    override = main._parse_simulation_intrinsics("400,401,402,403")
    assert (override.fx, override.fy, override.ppx, override.ppy) == (
        400.0,
        401.0,
        402.0,
        403.0,
    )

    frame = _source(intrinsics=override).read()
    assert frame.intrinsics.fx == 400.0
    assert (frame.intrinsics.width, frame.intrinsics.height) == (
        frame.color_bgr.shape[1],
        frame.color_bgr.shape[0],
    )


def _ui(depth_frame_source, **overrides):
    """Minimal stand-in for SVLR, enough to exercise the depth-panel gating."""
    args = SimpleNamespace(
        use_depth_camera=False,
        remote_rgbd_server="",
        use_camera_in_simulation=False,
        **overrides,
    )
    ui = SimpleNamespace(
        args=args,
        simulation_mode=True,
        web_controller_mode=False,
        _simulation_depth_probe=None,
        camera_controller=SimpleNamespace(
            get_last_frame=lambda timeout_sec=0.1: depth_frame_source
        ),
    )
    ui._simulation_depth_available = MethodType(
        main.SVLR._simulation_depth_available, ui
    )
    return ui


def test_depth_panel_is_shown_when_simulation_replays_depth():
    ui = _ui(_source().read())
    assert main.SVLR._show_depth_camera(ui) is True


def test_no_depth_panel_when_simulation_has_no_depth():
    ui = _ui(_source(depth="").read())
    assert main.SVLR._show_depth_camera(ui) is False


def test_no_depth_panel_when_the_pair_is_mismatched():
    """A rejected depth file must not leave an empty panel in the UI."""
    ui = _ui(_source(image="test.png").read())
    assert main.SVLR._show_depth_camera(ui) is False


def test_depth_probe_runs_once():
    calls = []

    def read(timeout_sec=0.1):
        calls.append(timeout_sec)
        return _source().read()

    ui = _ui(None)
    ui.camera_controller.get_last_frame = read
    assert main.SVLR._show_depth_camera(ui) is True
    assert main.SVLR._show_depth_camera(ui) is True
    assert len(calls) == 1


def test_bad_intrinsics_override_is_ignored():
    assert main._parse_simulation_intrinsics("nonsense") is None
    assert main._parse_simulation_intrinsics("") is None
