"""Render what test_perspective_pose.py asserts, as one annotated figure.

Run: python tests/render_perspective_pose_figure.py [output.png]

Every marker is drawn at the object's top height so that what you see on the
image is the lateral error itself, not a mix of lateral and depth offsets.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.synthetic_scene import HEIGHT, SCENES, WIDTH, project_to_pixel, render
from tests.test_perspective_pose import observe

TRUTH_COLOR = "#2ecc71"
OLD_COLOR = "#e74c3c"
NEW_COLOR = "#3498db"
GRASP_COLOR = "#f39c12"


def panel(axis, name: str, scene: dict):
    observation = observe(scene)
    world, mask = render(scene["boxes"])
    stats = observation.stats
    shape = stats["planar_shape"]

    top_z = float(np.nanmax(world[:, :, 2][mask]))
    # Shade by world height: the bright end of the colormap is exactly the set
    # of points the correction is placed from.
    height = np.where(np.isfinite(world[:, :, 2]), world[:, :, 2], np.nan)
    axis.imshow(height, cmap="viridis", vmin=0.0, vmax=top_z, interpolation="nearest")
    axis.contour(mask.astype(float), levels=[0.5], colors="white", linewidths=1.0)

    # Zoom on the object; a full 640x480 frame renders it too small to read.
    ys, xs = np.nonzero(mask)
    span = min(max(max(xs.max() - xs.min(), ys.max() - ys.min()) * 2.0, 110.0), HEIGHT)
    half = span / 2.0
    mid_x = float(np.clip((xs.min() + xs.max()) / 2.0, half, WIDTH - half))
    mid_y = float(np.clip((ys.min() + ys.max()) / 2.0, half, HEIGHT - half))
    axis.set_xlim(mid_x - half, mid_x + half)
    axis.set_ylim(mid_y + half, mid_y - half)
    old_xy = np.nanmedian(observation.points[:, :2], axis=0)
    new_xy = np.asarray(observation.pose[:2])
    old_uv = project_to_pixel([old_xy[0], old_xy[1], top_z])
    new_uv = project_to_pixel([new_xy[0], new_xy[1], top_z])

    axis.annotate(
        "",
        xy=new_uv,
        xytext=old_uv,
        arrowprops=dict(arrowstyle="->", color="white", lw=1.4, alpha=0.9),
    )
    axis.plot(*old_uv, "x", color=OLD_COLOR, markersize=11, markeredgewidth=2.5)
    axis.plot(
        *new_uv, "P", color=NEW_COLOR, markersize=11, markeredgecolor="white", mew=1.0
    )

    lines = []
    truth = scene.get("center_xy")
    if truth is not None:
        truth_uv = project_to_pixel([truth[0], truth[1], top_z])
        axis.plot(
            *truth_uv,
            "o",
            color=TRUTH_COLOR,
            markersize=13,
            markerfacecolor="none",
            markeredgewidth=2.2,
        )
        old_mm = np.linalg.norm(old_xy - truth) * 1000.0
        new_mm = np.linalg.norm(new_xy - truth) * 1000.0
        lines.append(f"error  {old_mm:5.1f} mm  →  {new_mm:4.1f} mm")

    grasp = stats.get("asymmetric_grasp_point_m")
    if grasp is not None:
        axis.plot(
            *project_to_pixel([grasp[0], grasp[1], top_z]),
            "*",
            color=GRASP_COLOR,
            markersize=18,
            markeredgecolor="white",
            mew=0.8,
        )
        lines.append(f"narrow-section grasp at x={grasp[0]:.3f} m")
    else:
        lines.append("no narrow-section override")

    lines.append(
        f"anisotropy {shape['anisotropy']:.2f}   end ratio {shape['end_width_ratio']:.2f}"
    )
    expected = "elongated" if scene["asymmetric"] else "symmetric"
    fired = grasp is not None
    verdict = "PASS" if fired == scene["asymmetric"] else "FAIL"

    axis.set_title(
        f"{name}   ({expected})   {verdict}",
        fontsize=11,
        fontweight="bold",
        color="#1a7f37" if verdict == "PASS" else "#c62828",
        pad=6,
    )
    axis.text(
        0.5,
        0.02,
        "\n".join(lines),
        transform=axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontfamily="monospace",
        color="#111111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, lw=0),
    )
    axis.set_xticks([])
    axis.set_yticks([])
    return verdict == "PASS"


def main(output: Path):
    columns = 4
    rows = int(np.ceil(len(SCENES) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 4.6 * rows))

    passed = True
    for axis, (name, scene) in zip(axes.ravel(), SCENES.items(), strict=False):
        passed &= panel(axis, name, scene)
    for axis in axes.ravel()[len(SCENES) :]:
        axis.axis("off")

    handles = [
        plt.Line2D(
            [],
            [],
            marker="o",
            color=TRUTH_COLOR,
            markerfacecolor="none",
            markersize=11,
            mew=2.2,
            linestyle="",
            label="true object center",
        ),
        plt.Line2D(
            [],
            [],
            marker="x",
            color=OLD_COLOR,
            markersize=10,
            mew=2.5,
            linestyle="",
            label="whole-mask average (before)",
        ),
        plt.Line2D(
            [],
            [],
            marker="P",
            color=NEW_COLOR,
            markersize=11,
            linestyle="",
            label="top-surface pose (after)",
        ),
        plt.Line2D(
            [],
            [],
            marker="*",
            color=GRASP_COLOR,
            markersize=15,
            linestyle="",
            label="narrow-section grasp override",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.995),
    )
    figure.suptitle(
        "Perspective skew correction — camera at [0, -0.60, 0.50] m looking at the origin",
        fontsize=13,
        fontweight="bold",
        y=0.955,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.925), h_pad=3.0)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=110, facecolor="white")
    print(f"wrote {output}")
    return passed


if __name__ == "__main__":
    destination = Path(
        sys.argv[1] if len(sys.argv) > 1 else "/tmp/svlr_perspective_pose.png"
    )
    raise SystemExit(0 if main(destination) else 1)
