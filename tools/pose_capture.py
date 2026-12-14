"""Record the exact inputs an action point was derived from, for offline replay.

A grasp that misses on real hardware is close to undiagnosable from the motion
alone: the depth frame, the segmentation mask and the TCP pose that produced
the estimate are all gone by the time the arm has moved. This writes all of
them to disk beside the estimate they produced, so the same estimate can be
recomputed offline as often as needed.

Nothing is normalised on the way in. A mask whose shape disagrees with the
depth image is one of the ways the estimator silently degrades, so quietly
reshaping it here would destroy the evidence the capture exists to preserve.
Arrays are stored verbatim, in the dtype and shape the estimator was handed.

Each session directory also carries a ``ground_truth.json`` listing every
sample with a ``true_pixel`` field left null, to be filled in by hand. The
replay script turns those pixels into world points through the same depth
frame, which is what makes "off by how much, in which direction" answerable
rather than a matter of impression.
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np

CAPTURE_FORMAT_VERSION = 1


def _json_safe(value):
    """Convert numpy scalars and arrays into something ``json`` accepts."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _intrinsics_dict(intrinsics):
    if intrinsics is None:
        return None
    fields = ("fx", "fy", "ppx", "ppy", "width", "height", "model", "coeffs")
    if isinstance(intrinsics, dict):
        return {name: _json_safe(intrinsics.get(name)) for name in fields}
    return {name: _json_safe(getattr(intrinsics, name, None)) for name in fields}


class PoseCaptureRecorder:
    """Writes one directory per observed object into a per-run session folder."""

    def __init__(self, directory, robot_name=""):
        self.robot_name = str(robot_name or "robot")
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.directory = os.path.join(str(directory), f"{self.robot_name}_{stamp}")
        os.makedirs(self.directory, exist_ok=True)
        self.count = 0
        self._index = {}
        self._disabled = False
        print(
            f"[{self.robot_name} pose] saving pose captures to {self.directory}",
            flush=True,
        )

    @classmethod
    def from_args(cls, args):
        """Build a recorder when the run asked for one, otherwise ``None``."""
        if not getattr(args, "save_pose_captures", False):
            return None
        directory = getattr(args, "pose_capture_dir", "") or "/tmp/svlr_pose_captures"
        return cls(directory, getattr(args, "robot_name", ""))

    # ------------------------------------------------------------------

    def record(
        self,
        camera,
        *,
        label="",
        pixel=None,
        mask=None,
        bbox=None,
        affordance_mask=None,
        pose=None,
        stats=None,
    ):
        """Save one observation. Never raises: a broken capture must not stop a run."""
        if self._disabled:
            return None
        try:
            return self._record(
                camera,
                label=label,
                pixel=pixel,
                mask=mask,
                bbox=bbox,
                affordance_mask=affordance_mask,
                pose=pose,
                stats=stats,
            )
        except Exception as error:  # noqa: BLE001 - diagnostics must never break a run
            self._disabled = True
            print(
                f"[{self.robot_name} pose] pose capture disabled after an error: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
            return None

    def _record(
        self, camera, *, label, pixel, mask, bbox, affordance_mask, pose, stats
    ):
        self.count += 1
        slug = "".join(
            character if character.isalnum() else "_" for character in str(label)
        ).strip("_")
        name = f"{self.count:04d}_{slug or 'object'}"
        sample_dir = os.path.join(self.directory, name)
        os.makedirs(sample_dir, exist_ok=True)

        args = getattr(camera, "args", None)
        arrays = {}

        color = getattr(args, "color_image_bgr", None)
        if color is not None:
            arrays["color"] = self._save_color(sample_dir, color)

        # Verbatim: the depth frame is the estimator's only 3-D input on a real
        # robot, and its NaN/zero pattern is itself diagnostic.
        depth = getattr(args, "depth_image_m", None)
        if depth is not None:
            arrays["depth"] = self._save_array(sample_dir, "depth.npy", depth)

        # Present only on the simulation bridge. Recomputable everywhere else,
        # so storing it would just be a large derived duplicate.
        world = getattr(args, "camera_world_xyz_image_m", None)
        if world is not None:
            arrays["world_xyz"] = self._save_array(sample_dir, "world_xyz.npy", world)

        if mask is not None:
            arrays["mask"] = self._save_array(sample_dir, "mask.npy", mask)
        if affordance_mask is not None:
            arrays["affordance_mask"] = self._save_array(
                sample_dir, "affordance_mask.npy", affordance_mask
            )

        estimated_pixel = _json_safe(list(pixel)) if pixel is not None else None
        capture = {
            "format_version": CAPTURE_FORMAT_VERSION,
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
            "sample": name,
            "robot_name": getattr(camera, "robot_name", self.robot_name),
            "label": str(label),
            "query": {
                "pixel": estimated_pixel,
                "bbox": _json_safe(bbox),
            },
            "camera": {
                "robot_last_pose_xyzw": _json_safe(
                    getattr(camera, "robot_last_pose", None)
                ),
                "intrinsics": _intrinsics_dict(
                    getattr(args, "camera_intrinsics", None)
                ),
                "control_metadata": _json_safe(
                    getattr(args, "camera_control_metadata", None)
                ),
            },
            "robot_info": _json_safe(getattr(camera, "robot_info", None)),
            # Which estimator produced the pose below. A replay that assumes the
            # wrong one reports the change of method as a broken capture.
            "estimator": {
                "lateral_action_point": (
                    "depth_histogram"
                    if getattr(args, "depth_histogram_action_point", False)
                    else "top_surface"
                )
            },
            "arrays": arrays,
            "result": {
                "robot_frame_pose": _json_safe(pose),
                "world_xyz_stats": _json_safe(stats),
            },
            # Which silent degradations had already fired when this was taken.
            "warnings_seen": sorted(getattr(camera, "_warned_keys", None) or []),
        }

        with open(os.path.join(sample_dir, "capture.json"), "w") as handle:
            json.dump(capture, handle, indent=2)

        self._index[name] = {
            "label": str(label),
            "estimated_pixel": estimated_pixel,
            "true_pixel": None,
        }
        self._write_ground_truth()
        return sample_dir

    # ------------------------------------------------------------------

    def _write_ground_truth(self):
        """Rewrite the annotation stub, preserving anything already filled in."""
        path = os.path.join(self.directory, "ground_truth.json")
        existing = {}
        if os.path.exists(path):
            try:
                with open(path) as handle:
                    existing = (json.load(handle) or {}).get("samples", {}) or {}
            except (OSError, ValueError):
                existing = {}

        samples = {}
        for name, entry in self._index.items():
            previous = existing.get(name) or {}
            samples[name] = {
                **entry,
                "true_pixel": previous.get("true_pixel", entry["true_pixel"]),
            }

        payload = {
            "_note": (
                "Fill in true_pixel as [u, v] in image space -- the pixel the "
                "action point should have landed on. Leave null to skip a "
                "sample. scripts/replay_pose_capture.py reads this file and "
                "reports the world-space error against it."
            ),
            "samples": samples,
        }
        with open(path, "w") as handle:
            json.dump(payload, handle, indent=2)

    @staticmethod
    def _save_array(sample_dir, filename, array):
        np.save(os.path.join(sample_dir, filename), np.asarray(array))
        return filename

    @staticmethod
    def _save_color(sample_dir, color):
        import cv2

        filename = "color.png"
        cv2.imwrite(os.path.join(sample_dir, filename), np.asarray(color))
        return filename
