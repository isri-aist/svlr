from types import SimpleNamespace

import cv2 as cv
import numpy as np

from src.perception import Perception
from src.perception_debug import PerceptionOverlayRenderer


def _entity(
    robot_frame_pos,
    action_pixel_pos=None,
    action_point_source=None,
    pick_robot_frame_pos=None,
):
    mask = np.zeros((120, 200), dtype=np.uint8)
    mask[30:91, 50:151] = 255
    return SimpleNamespace(
        found=True,
        name="elongated object",
        detection_score=0.91,
        mask=mask,
        bbox=[50, 30, 150, 90],
        pixel_pos=[100, 60],
        action_pixel_pos=action_pixel_pos,
        robot_frame_pos=robot_frame_pos,
        pick_robot_frame_pos=pick_robot_frame_pos,
        debug_metadata={"action_point_source": action_point_source},
    )


def test_overlay_label_includes_final_robot_position(monkeypatch):
    renderer = PerceptionOverlayRenderer()
    drawn_text = []
    original_put_text = cv.putText

    def record_put_text(image, text, *args, **kwargs):
        drawn_text.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv, "putText", record_put_text)
    rendered = renderer.render(
        np.zeros((120, 200, 3), dtype=np.uint8),
        [_entity([0.123456, -0.234567, 0.345678, 0, 0, 0, 1])],
    )

    assert rendered.shape == (120, 200, 3)
    assert "pick xyz [m]: 0.1235, -0.2346, 0.3457" in drawn_text


def test_overlay_label_prefers_the_effective_pick_position():
    renderer = PerceptionOverlayRenderer()
    entity = _entity(
        [0.1, 0.2, 0.3],
        pick_robot_frame_pos=[0.4, 0.5, 0.6],
    )

    assert renderer._robot_position_text(entity) == (
        "pick xyz [m]: 0.4000, 0.5000, 0.6000"
    )


def test_overlay_omits_invalid_robot_position():
    renderer = PerceptionOverlayRenderer()

    assert renderer._label_lines(_entity(None), 1) == [
        "1. elongated object 0.91"
    ]
    assert renderer._label_lines(_entity([np.nan, 0.0, 0.0]), 1) == [
        "1. elongated object 0.91"
    ]


def test_panda_overlay_uses_the_same_clamped_target_as_go_low():
    perception = object.__new__(Perception)
    perception.robot_camera = SimpleNamespace(
        robot_name="PANDA",
        robot_info={"z_min": -0.07},
    )
    entity = _entity([0.41, -0.08, -0.09])
    entity.world_xyz_stats = {
        "grasp_affordance": {
            "affordance_reliable": True,
            "selected": {
                "reliable": True,
                "proposed_grasp_pose": {
                    "tcp_position_world_m": [9.0, 9.0, 9.0],
                },
            },
        },
    }

    # PANDA ignores RMBench grasp affordances and clamps only the final Z.
    np.testing.assert_allclose(
        perception._action_point_for_overlay(entity),
        [0.41, -0.08, -0.07],
    )


def test_overlay_draws_projected_action_point_and_correction_arrow(monkeypatch):
    renderer = PerceptionOverlayRenderer()
    markers = []
    arrows = []
    drawn_text = []
    original_draw_marker = cv.drawMarker
    original_arrowed_line = cv.arrowedLine
    original_put_text = cv.putText

    def record_marker(image, position, *args, **kwargs):
        markers.append((position, kwargs.get("markerType")))
        return original_draw_marker(image, position, *args, **kwargs)

    def record_arrow(image, start, end, *args, **kwargs):
        arrows.append((start, end))
        return original_arrowed_line(image, start, end, *args, **kwargs)

    def record_put_text(image, text, *args, **kwargs):
        drawn_text.append(text)
        return original_put_text(image, text, *args, **kwargs)

    monkeypatch.setattr(cv, "drawMarker", record_marker)
    monkeypatch.setattr(cv, "arrowedLine", record_arrow)
    monkeypatch.setattr(cv, "putText", record_put_text)
    renderer.render(
        np.zeros((120, 200, 3), dtype=np.uint8),
        [
            _entity(
                [0.123, -0.234, 0.345],
                action_pixel_pos=[130, 55],
                action_point_source="asymmetric_narrow_section",
            )
        ],
    )

    assert ((100, 60), (130, 55)) in arrows
    assert ((130, 55), cv.MARKER_STAR) in markers
    assert "PICK TCP" in drawn_text
