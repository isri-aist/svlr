#!/usr/bin/env python3
"""Re-run action-point estimation on captures taken from a live robot.

Usage:
    python scripts/replay_pose_capture.py <session-or-sample-dir> [--overlays]

Reads sessions written by ``--save-pose-captures`` and recomputes each estimate
from the stored depth frame, masks, TCP pose and intrinsics. The point is to
make a bad grasp reproducible: the same inputs must always give the same
answer, so a fix can be judged against every capture at once.

The report separates three questions that a wrong grasp confuses together:

  fidelity  does replay reproduce what the robot actually did? A mismatch
            means the capture is missing an input, and nothing below it can
            be trusted.
  health    did the estimator run at all -- dense cloud present, mask shape
            agreeing with it, a top face visible? Each of these silently
            degrades to a worse answer rather than failing.
  accuracy  how far is the estimate from the annotated ground truth, and in
            which direction? Only answerable once ground_truth.json is filled
            in; a sign that flips with lateral position is perspective bias,
            a constant offset is calibration.

Run it once with --overlays to get an annotated PNG per sample showing the
mask and the chosen point, fill in ground_truth.json from those, then run it
again to get the accuracy column.

The overlay draws both lateral estimates so they can be judged against each
other on the same frame: the depth-histogram band (the pixels whose depth falls
in the bin nearest the detection box centre, tinted, with their centroid) and
the top-surface centre from the surface normals. Which one becomes the action
point is ``--depth-histogram-action-point`` on the robot, recorded in each
capture and overridable here with --depth-histogram / --no-depth-histogram.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.robot_tool import RobotCamera  # noqa: E402


def load_sample(sample_dir):
    with open(os.path.join(sample_dir, "capture.json")) as handle:
        capture = json.load(handle)
    arrays = {}
    for key, filename in (capture.get("arrays") or {}).items():
        path = os.path.join(sample_dir, filename)
        if not os.path.exists(path):
            continue
        arrays[key] = None if filename.endswith(".png") else np.load(path)
    return capture, arrays


def capture_used_depth_histogram(capture):
    """Whether the robot ran with --depth-histogram-action-point.

    Captures taken before the flag existed carry no ``estimator`` block, and
    every one of those was recorded on the top-surface centre.
    """
    estimator = capture.get("estimator") or {}
    return estimator.get("lateral_action_point") == "depth_histogram"


def rebuild_camera(capture, arrays, depth_histogram=None):
    """Reconstruct just enough RobotCamera to re-run the estimate."""
    intrinsics = capture["camera"]["intrinsics"] or {}
    camera = object.__new__(RobotCamera)
    camera.robot_name = capture.get("robot_name") or "robot"
    camera.robot_info = capture.get("robot_info") or {}
    camera.robot_last_pose = list(capture["camera"]["robot_last_pose_xyzw"] or [])
    camera.args = SimpleNamespace(
        camera_intrinsics=SimpleNamespace(**intrinsics) if intrinsics else None,
        depth_image_m=arrays.get("depth"),
        camera_world_xyz_image_m=arrays.get("world_xyz"),
        camera_control_metadata=capture["camera"].get("control_metadata") or {},
        save_pose_captures=False,
        depth_histogram_action_point=(
            capture_used_depth_histogram(capture)
            if depth_histogram is None
            else bool(depth_histogram)
        ),
    )
    return camera


def world_at_pixel(world, pixel, radius=3):
    """World XYZ at a pixel, widened slightly to survive a depth hole."""
    if world is None or pixel is None:
        return None
    height, width = world.shape[:2]
    u = int(round(float(pixel[0])))
    v = int(round(float(pixel[1])))
    if not (0 <= u < width and 0 <= v < height):
        return None
    patch = world[
        max(0, v - radius) : v + radius + 1, max(0, u - radius) : u + radius + 1
    ].reshape(-1, 3)
    patch = patch[np.isfinite(patch).all(axis=1)]
    if patch.size == 0:
        return None
    return np.nanmedian(patch, axis=0).astype(float)


def analyse(sample_dir, ground_truth, depth_histogram=None):
    capture, arrays = load_sample(sample_dir)
    camera = rebuild_camera(capture, arrays, depth_histogram=depth_histogram)
    name = capture.get("sample") or os.path.basename(sample_dir)
    label = capture.get("label", "")

    mask = arrays.get("mask")
    report = {
        "sample": name,
        "label": label,
        "notes": [],
        "recorded": capture["result"].get("robot_frame_pose"),
        "recorded_estimator": (
            "depth_histogram"
            if capture_used_depth_histogram(capture)
            else "top_surface"
        ),
        "replayed_estimator": (
            "depth_histogram"
            if camera.args.depth_histogram_action_point
            else "top_surface"
        ),
        "warnings_at_capture": capture.get("warnings_seen") or [],
    }

    world = camera._current_world_xyz_image()
    if world is None:
        report["notes"].append(
            "NO DENSE CLOUD: single-pixel deprojection only, full perspective bias"
        )
        report["replayed"] = None
        return report
    world = np.asarray(world, dtype=np.float32)
    report["world_shape"] = tuple(world.shape[:2])

    if mask is not None:
        mask_shape = tuple(np.asarray(mask).shape[:2])
        report["mask_shape"] = mask_shape
        if mask_shape != tuple(world.shape[:2]):
            report["notes"].append(
                f"MASK SHAPE {mask_shape} != cloud {tuple(world.shape[:2])}: "
                "compensation disabled"
            )
        else:
            mask_bool = np.asarray(mask)
            if mask_bool.ndim == 3:
                mask_bool = mask_bool[..., 0]
            mask_bool = mask_bool > 0
            inside = world[mask_bool]
            finite = int(np.isfinite(inside).all(axis=1).sum())
            report["mask_pixels"] = int(mask_bool.sum())
            report["depth_coverage"] = finite / max(1, int(mask_bool.sum()))
            if report["depth_coverage"] < 0.5:
                report["notes"].append(
                    f"DEPTH COVERAGE {report['depth_coverage']:.0%} inside the mask"
                )
            # What the estimate would be with no compensation at all.
            valid = inside[np.isfinite(inside).all(axis=1)]
            if valid.size:
                report["uncorrected_xy"] = np.nanmedian(valid, axis=0)[:2].tolist()

    pixel = (capture.get("query") or {}).get("pixel")
    replayed = camera.pixel_to_sim_world_robot_pose(
        list(pixel), mask=mask, bbox=(capture.get("query") or {}).get("bbox")
    )
    stats = camera.sim_world_robot_stats(
        list(pixel),
        mask=mask,
        bbox=(capture.get("query") or {}).get("bbox"),
        affordance_mask=arrays.get("affordance_mask"),
    )

    # Both lateral corrections are reported side by side: the depth-histogram
    # band that now drives the action point, and the top-surface centre it
    # replaced. --overlays draws the same pair on the image.
    band = (stats or {}).get("depth_band")
    top_centre = ((stats or {}).get("top_surface") or {}).get("center_world_xy_m")
    if band is not None:
        report["depth_band"] = {
            key: band.get(key)
            for key in (
                "point_count",
                "band_ratio",
                "band_depth_m",
                "reference_depth_m",
                "reference_source",
                "populated_bin_count",
                "band_z_m",
            )
        }
        report["depth_band_xy"] = band["center_world_xy_m"]
    if top_centre is not None:
        report["top_surface_xy"] = list(top_centre)
    if band is not None and top_centre is not None:
        report["band_vs_top_mm"] = float(
            np.linalg.norm(
                np.asarray(band["center_world_xy_m"], dtype=float)
                - np.asarray(top_centre, dtype=float)
            )
            * 1000.0
        )

    # Entity.update_position replaces the lateral centre outright when the mask
    # has a narrow section to grip. Reproduce it here, or every capture where it
    # fired reads as a broken replay.
    using_band = bool(camera.args.depth_histogram_action_point and band is not None)
    report["action_point_source"] = "depth_band" if using_band else "top_surface"
    # The same capture under the estimator that is *not* active. Kept so a
    # difference against the robot's recorded pose can be attributed to the
    # choice of estimator rather than to an input the capture is missing.
    other_centre = top_centre if using_band else (band or {}).get("center_world_xy_m")
    other_variant = None
    if replayed is not None and other_centre is not None:
        other_variant = [float(other_centre[0]), float(other_centre[1]), *replayed[2:]]
    if replayed is not None and stats is not None:
        try:
            grasp_point = [
                float(value) for value in stats["asymmetric_grasp_point_m"][:3]
            ]
        except (KeyError, TypeError, ValueError):
            grasp_point = None
        if grasp_point is not None and len(grasp_point) == 3:
            report["asymmetric_shift_mm"] = float(
                np.linalg.norm(np.asarray(grasp_point) - np.asarray(replayed[:3]))
                * 1000
            )
            replayed = [*grasp_point, *replayed[3:]]
            # The override discards the lateral centre entirely, so both
            # estimators land on the same point here.
            other_variant = list(replayed)
            report["action_point_source"] = "asymmetric_narrow_section"

    report["replayed"] = replayed

    recorded = report["recorded"]
    if replayed is not None and recorded is not None:
        drift = np.linalg.norm(
            np.asarray(replayed[:3], dtype=float)
            - np.asarray(recorded[:3], dtype=float)
        )
        report["replay_drift_mm"] = float(drift * 1000.0)
        other_name = "top-surface" if using_band else "depth-band"
        other_drift = None
        if other_variant is not None:
            other_drift = float(
                np.linalg.norm(
                    np.asarray(other_variant[:3], dtype=float)
                    - np.asarray(recorded[:3], dtype=float)
                )
            )
            report["other_estimator_replay_drift_mm"] = other_drift * 1000.0
        # Every path is reproduced above, so a difference under both estimators
        # means an input this capture does not carry. A difference under one of
        # them alone is the choice of estimator, which is the thing being judged.
        if drift > 0.001 and other_drift is not None and other_drift <= 0.001:
            report["notes"].append(
                f"replaying with a different estimator than the capture: "
                f"{drift * 1000:.1f} mm from what the robot acted on, which "
                f"replays exactly on the {other_name} path"
            )
        elif drift > 0.001:
            report["notes"].append(
                f"REPLAY DRIFT {drift * 1000:.1f} mm ({other_name} path "
                + (
                    f"{other_drift * 1000:.1f} mm"
                    if other_drift is not None
                    else "unavailable"
                )
                + "): this capture is missing an input, so the numbers below "
                "describe a different observation than the robot acted on"
            )

    top = (stats or {}).get("top_surface")
    if top is None:
        report["notes"].append(
            "NO TOP SURFACE: nothing horizontal in view, compensation skipped"
        )
    else:
        report["top_surface"] = {
            key: top.get(key)
            for key in (
                "point_count",
                "top_face_ratio",
                "mask_clipped",
                "top_surface_z_m",
                "source",
            )
        }
        if top.get("mask_clipped"):
            report["notes"].append(
                "MASK CLIPPED at the frame edge: the visible extent is truncated"
            )

    truth = (ground_truth.get(name) or {}).get("true_pixel")
    if truth is not None and replayed is not None:
        true_xyz = world_at_pixel(world, truth)
        if true_xyz is None:
            report["notes"].append("ground truth pixel has no valid depth")
        else:
            error = np.asarray(replayed[:3], dtype=float) - true_xyz
            report["truth"] = {
                "pixel": list(truth),
                "world_xyz": true_xyz.tolist(),
                "error_mm": (error * 1000.0).tolist(),
                "xy_error_mm": float(np.linalg.norm(error[:2]) * 1000.0),
            }
    return report


def put_label(image, text, origin, color, scale=0.36):
    """Text with a dark outline, because these frames are mostly white table."""
    import cv2

    width, height = image.shape[1], image.shape[0]
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1
    )
    x = int(min(max(2, origin[0]), max(2, width - text_width - 2)))
    y = int(min(max(text_height + 2, origin[1]), height - 2))
    for shade, thickness in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            shade,
            thickness,
            cv2.LINE_AA,
        )


def draw_world_point(image, camera, mask, world_xyz, color, marker, label, label_dy=0):
    """Mark a world-frame estimate on the image and name it. Returns the pixel.

    ``label_dy`` separates the two estimates' labels: on a small object they
    resolve to almost the same pixel, which is exactly the case worth reading.
    """
    import cv2

    if world_xyz is None:
        return None
    point = camera.world_to_image_pixel(world_xyz, mask=mask)
    if point is None:
        return None
    centre = (int(round(point[0])), int(round(point[1])))
    cv2.drawMarker(image, centre, (0, 0, 0), marker, 16, 3)
    cv2.drawMarker(image, centre, color, marker, 16, 1)
    put_label(image, label, (centre[0] + 11, centre[1] + label_dy), color, scale=0.34)
    return centre


def write_overlay(sample_dir, ground_truth, depth_histogram=None):
    """Annotated PNG: both lateral estimates, and ground-truth pixels by eye.

    Both are always drawn, whichever one the run selected: the depth-histogram
    band as a tint over the pixels it chose, so "did it lock onto the right
    face?" is answerable at a glance, with its centroid and the top-surface
    centre marked separately.
    """
    import cv2

    BAND_COLOR = (255, 0, 255)
    TOP_COLOR = (255, 190, 0)

    capture, arrays = load_sample(sample_dir)
    color_name = (capture.get("arrays") or {}).get("color")
    if not color_name:
        return None
    image = cv2.imread(os.path.join(sample_dir, color_name))
    if image is None:
        return None

    camera = rebuild_camera(capture, arrays, depth_histogram=depth_histogram)
    world = camera._current_world_xyz_image()
    if world is not None:
        world = np.asarray(world, dtype=np.float32)

    mask = arrays.get("mask")
    mask_bool = None
    if mask is not None and np.asarray(mask).shape[:2] == image.shape[:2]:
        mask_bool = np.asarray(mask)
        if mask_bool.ndim == 3:
            mask_bool = mask_bool[..., 0]
        mask_bool = mask_bool > 0
        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(image, contours, -1, (0, 200, 255), 1)

    bbox = (capture.get("query") or {}).get("bbox")
    legend = []
    band = top = None
    if world is not None and mask_bool is not None:
        band = camera._depth_band_center(
            world,
            mask_bool,
            camera._camera_depth_image(world),
            bbox=bbox,
            pixel=(capture.get("query") or {}).get("pixel"),
        )
        top = camera._top_surface_center(None, world=world, mask=mask_bool)

    if band is not None:
        selected = band["pixel_mask"]
        image[selected] = (
            0.55 * image[selected].astype(np.float32)
            + 0.45 * np.asarray(BAND_COLOR, dtype=np.float32)
        ).astype(np.uint8)
        low, high = band["band_depth_m"]
        legend.append(
            (
                f"depth band {low:.3f}-{high:.3f} m, {band['point_count']} px "
                f"({band['band_ratio']:.0%} of mask), ref {band['reference_depth_m']:.3f} m "
                f"({band['reference_source']})",
                BAND_COLOR,
            )
        )

    if bbox:
        try:
            x0, y0, x1, y1 = [int(round(float(value))) for value in bbox]
            cv2.rectangle(image, (x0, y0), (x1, y1), (170, 170, 170), 1)
            cv2.drawMarker(
                image,
                ((x0 + x1) // 2, (y0 + y1) // 2),
                (170, 170, 170),
                cv2.MARKER_TILTED_CROSS,
                8,
                1,
            )
        except (TypeError, ValueError):
            pass

    # The queried pixel goes down first: it is context, and the two estimates
    # being compared must stay readable where they land on top of it.
    pixel = (capture.get("query") or {}).get("pixel")
    if pixel:
        centre = (int(round(pixel[0])), int(round(pixel[1])))
        cv2.drawMarker(image, centre, (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
        put_label(
            image,
            f"{capture.get('label', '')} query {centre}",
            (centre[0] - 60, centre[1] - 12),
            (0, 0, 255),
            scale=0.4,
        )

    if top is not None:
        draw_world_point(
            image,
            camera,
            mask,
            [*top["center_world_xy_m"], top["top_surface_z_m"]],
            TOP_COLOR,
            cv2.MARKER_DIAMOND,
            "top surface",
            label_dy=-9,
        )
        legend.append(
            (
                f"top surface {top['point_count']} px, "
                f"{top['top_face_ratio']:.0%} of silhouette, z={top['top_surface_z_m']:.3f} m",
                TOP_COLOR,
            )
        )
    if band is not None:
        draw_world_point(
            image,
            camera,
            mask,
            [*band["center_world_xy_m"], band["band_z_m"]],
            BAND_COLOR,
            cv2.MARKER_CROSS,
            "depth band",
            label_dy=16,
        )
    if band is not None and top is not None:
        separation = (
            np.linalg.norm(
                np.asarray(band["center_world_xy_m"], dtype=float)
                - np.asarray(top["center_world_xy_m"], dtype=float)
            )
            * 1000.0
        )
        active = (
            "depth band" if camera.args.depth_histogram_action_point else "top surface"
        )
        legend.append(
            (
                f"the two disagree by {separation:.1f} mm in XY; "
                f"the action point came from the {active}",
                (255, 255, 255),
            )
        )

    for index, (text, color) in enumerate(legend):
        put_label(image, text, (8, 16 + 14 * index), color)

    truth = (ground_truth.get(capture.get("sample")) or {}).get("true_pixel")
    if truth:
        point = (int(round(truth[0])), int(round(truth[1])))
        cv2.drawMarker(image, point, (0, 0, 0), cv2.MARKER_TILTED_CROSS, 16, 3)
        cv2.drawMarker(image, point, (0, 255, 0), cv2.MARKER_TILTED_CROSS, 16, 1)

    path = os.path.join(sample_dir, "overlay.png")
    cv2.imwrite(path, image)
    return path


def sample_dirs(root):
    if os.path.exists(os.path.join(root, "capture.json")):
        return [root]
    entries = [
        os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if os.path.exists(os.path.join(root, name, "capture.json"))
    ]
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="A capture session directory or a single sample")
    parser.add_argument(
        "--overlays",
        action="store_true",
        help=(
            "Write overlay.png per sample: the depth-histogram band and its "
            "centroid against the top-surface centre, plus the mask and the "
            "queried pixel for reading off ground truth"
        ),
    )
    parser.add_argument(
        "--depth-histogram",
        dest="depth_histogram",
        action="store_true",
        default=None,
        help=(
            "Replay with --depth-histogram-action-point on, whatever the capture "
            "ran with. Both estimates are reported and drawn either way; this "
            "chooses which one becomes the action point."
        ),
    )
    parser.add_argument(
        "--no-depth-histogram",
        dest="depth_histogram",
        action="store_false",
        help="Replay on the top-surface centre instead.",
    )
    parser.add_argument("--json", action="store_true", help="Emit the report as JSON")
    options = parser.parse_args()

    root = os.path.abspath(options.path)
    samples = sample_dirs(root)
    if not samples:
        parser.error(f"no captures found under {root}")

    truth_path = os.path.join(root, "ground_truth.json")
    ground_truth = {}
    if os.path.exists(truth_path):
        with open(truth_path) as handle:
            ground_truth = (json.load(handle) or {}).get("samples", {}) or {}

    reports = []
    for sample_dir in samples:
        reports.append(analyse(sample_dir, ground_truth, options.depth_histogram))
        if options.overlays:
            write_overlay(sample_dir, ground_truth, options.depth_histogram)

    if options.json:
        print(json.dumps(reports, indent=2))
        return

    annotated = [r for r in reports if "truth" in r]
    print(f"\n{len(reports)} capture(s) from {root}")
    if not annotated:
        print("(no ground truth filled in yet -- accuracy column unavailable)")
    print()

    for report in reports:
        print(f"  {report['sample']}  [{report['label']}]")
        replayed = report.get("replayed")
        if replayed is None:
            print("    action point: FAILED to reproduce")
        else:
            print(
                "    action point: "
                + ", ".join(f"{value:+.4f}" for value in replayed[:3])
                + f" m  ({report.get('action_point_source', 'top_surface')})"
            )
        if "asymmetric_shift_mm" in report:
            print(
                f"    the narrow-section override moved it "
                f"{report['asymmetric_shift_mm']:.0f} mm off the top-surface centre"
            )
        # Both lateral estimates every time; the arrow marks the one the
        # replayed action point actually came from.
        active = report.get("action_point_source")
        band = report.get("depth_band")
        if band:
            low, high = band["band_depth_m"]
            print(
                "    depth band:   "
                + ", ".join(f"{value:+.4f}" for value in report["depth_band_xy"])
                + f" m ({band['point_count']} px, {band['band_ratio']:.0%} of mask, "
                f"{low:.3f}-{high:.3f} m, ref {band['reference_depth_m']:.3f} m "
                f"from {band['reference_source']})"
                + ("  <- action point" if active == "depth_band" else "")
            )
        if "top_surface_xy" in report:
            print(
                "    top surface:  "
                + ", ".join(f"{value:+.4f}" for value in report["top_surface_xy"])
                + " m (normals, highest horizontal face)"
                + ("  <- action point" if active == "top_surface" else "")
            )
        if "band_vs_top_mm" in report:
            print(
                f"    the two lateral estimates disagree by "
                f"{report['band_vs_top_mm']:.1f} mm"
            )
        if "uncorrected_xy" in report:
            print(
                "    uncorrected:  "
                + ", ".join(f"{value:+.4f}" for value in report["uncorrected_xy"])
                + " m (mask median, no compensation)"
            )
        if "depth_coverage" in report:
            print(
                f"    depth inside mask: {report['depth_coverage']:.0%} "
                f"of {report.get('mask_pixels', 0)} px"
            )
        top = report.get("top_surface")
        if top:
            print(
                f"    top face: {top['point_count']} px, "
                f"{top['top_face_ratio']:.1%} of silhouette, "
                f"z={top['top_surface_z_m']:.3f} m, "
                f"clipped={top['mask_clipped']}"
            )
        truth = report.get("truth")
        if truth:
            dx, dy, dz = truth["error_mm"]
            print(
                f"    vs ground truth: {truth['xy_error_mm']:.1f} mm in XY "
                f"(dx {dx:+.1f}, dy {dy:+.1f}, dz {dz:+.1f} mm)"
            )
        for note in report["notes"]:
            print(f"    ** {note}")
        print()

    if annotated:
        errors = [r["truth"]["xy_error_mm"] for r in annotated]
        dxs = [r["truth"]["error_mm"][0] for r in annotated]
        print(
            f"XY error over {len(errors)} annotated: "
            f"median {np.median(errors):.1f} mm, worst {max(errors):.1f} mm"
        )
        print(
            f"  signed dx: min {min(dxs):+.1f}, max {max(dxs):+.1f} mm "
            "(a sign that flips with position is perspective bias; "
            "a constant offset is calibration)"
        )


if __name__ == "__main__":
    main()
