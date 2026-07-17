#!/usr/bin/env python3
"""Build one full-scene, color-selected panel per saved candidate mask."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-run-dir", type=Path, required=True)
    parser.add_argument("--mask-run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episode-glob", default="episode_*")
    return parser.parse_args()


def selected_scene(image_np: np.ndarray, mask: np.ndarray) -> Image.Image:
    gray = cv.cvtColor(image_np, cv.COLOR_RGB2GRAY)
    muted = np.repeat(gray[:, :, None], 3, axis=2)
    muted = np.clip(muted.astype(np.float32) * 0.65 + 45.0, 0, 255).astype(np.uint8)
    selected = np.asarray(mask) > 127
    muted[selected] = image_np[selected]
    return Image.fromarray(muted)


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for capture_episode in sorted(args.capture_run_dir.glob(args.episode_glob)):
        if not capture_episode.is_dir():
            continue
        mask_episode = args.mask_run_dir / capture_episode.name
        output_episode = args.output_dir / capture_episode.name
        output_episode.mkdir()
        image = Image.open(capture_episode / "vlm_input.png").convert("RGB")
        image_np = np.asarray(image)
        archive = np.load(mask_episode / "candidate_masks.npz")
        mask_names = sorted(name for name in archive.files if name.startswith("visible_"))
        panels = [selected_scene(image_np, archive[name]) for name in mask_names]
        gap = 8
        sheet = Image.new(
            "RGB",
            (image.width, len(panels) * image.height + gap * (len(panels) - 1)),
            (127, 127, 127),
        )
        for index, panel in enumerate(panels):
            sheet.paste(panel, (0, index * (image.height + gap)))
        sheet.save(output_episode / "context_candidate_sheet.png")
        shutil.copy2(mask_episode / "candidates.json", output_episode / "candidates.json")
        print(f"{capture_episode.name} panels={len(panels)}")
    print(f"Saved full-scene candidate sheets to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
