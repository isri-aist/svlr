#!/usr/bin/env python3
"""Convert saved perception-lab episodes into contextual replay inputs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--capture-output-dir", type=Path, required=True)
    parser.add_argument("--context-output-dir", type=Path, required=True)
    parser.add_argument("--episode-glob", default="repeat*")
    return parser.parse_args()


def selected_scene(image_np: np.ndarray, mask: np.ndarray) -> Image.Image:
    gray = cv.cvtColor(image_np, cv.COLOR_RGB2GRAY)
    muted = np.repeat(gray[:, :, None], 3, axis=2)
    muted = np.clip(muted.astype(np.float32) * 0.65 + 45.0, 0, 255).astype(np.uint8)
    selected = np.asarray(mask) > 127
    muted[selected] = image_np[selected]
    return Image.fromarray(muted)


def candidate_records(manifest: list[dict]) -> list[dict]:
    accepted = sorted(
        (entry for entry in manifest if entry.get("accepted")),
        key=lambda entry: int(entry["candidate_index"]),
    )
    source_to_index = {
        str(entry["proposal"].get("source_id")): index
        for index, entry in enumerate(accepted)
    }
    records = []
    for entry in accepted:
        proposal = entry["proposal"]
        exclusions = []
        for exclusion in proposal.get("metadata", {}).get(
            "nested_instance_exclusions", []
        ):
            excluded_index = source_to_index.get(str(exclusion.get("source_id")))
            if excluded_index is not None:
                exclusions.append(excluded_index)
        records.append(
            {
                "bbox": [float(value) for value in proposal["bbox"]],
                "label": str(proposal.get("label") or ""),
                "score": float(proposal.get("score") or 0.0),
                "excluded_inner_candidate_indices": exclusions,
            }
        )
    return records


def save_context_sheet(
    image: Image.Image, mask_paths: list[Path], output_path: Path
) -> None:
    image_np = np.asarray(image)
    panels = []
    for mask_path in mask_paths:
        mask = cv.imread(str(mask_path), cv.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"could not load mask: {mask_path}")
        panels.append(selected_scene(image_np, mask))
    gap = 8
    sheet = Image.new(
        "RGB",
        (image.width, len(panels) * image.height + gap * (len(panels) - 1)),
        (127, 127, 127),
    )
    for index, panel in enumerate(panels):
        sheet.paste(panel, (0, index * (image.height + gap)))
    sheet.save(output_path)


def main() -> int:
    args = parse_args()
    args.capture_output_dir.mkdir(parents=True, exist_ok=False)
    args.context_output_dir.mkdir(parents=True, exist_ok=False)
    for episode in sorted(args.run_dir.glob(args.episode_glob)):
        if not episode.is_dir():
            continue
        manifest = json.loads(
            (episode / "candidate_refinement_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        candidates = candidate_records(manifest)
        mask_paths = sorted((episode / "masks").glob("*.png"))
        if len(mask_paths) != len(candidates):
            raise ValueError(
                f"{episode}: {len(mask_paths)} masks for {len(candidates)} candidates"
            )

        capture_episode = args.capture_output_dir / episode.name
        context_episode = args.context_output_dir / episode.name
        capture_episode.mkdir()
        context_episode.mkdir()
        shutil.copy2(episode / "vlm_input.png", capture_episode / "vlm_input.png")
        shutil.copy2(
            episode / "vlm_parsed.json",
            capture_episode / "initial_vlm_parsed.json",
        )
        candidate_labels = json.loads(
            (episode / "candidate_batch_vlm_parsed.json").read_text(encoding="utf-8")
        )
        (capture_episode / "candidate_vlm_parsed.json").write_text(
            json.dumps(candidate_labels, indent=2) + "\n", encoding="utf-8"
        )

        image = Image.open(episode / "vlm_input.png").convert("RGB")
        save_context_sheet(
            image, mask_paths, context_episode / "context_candidate_sheet.png"
        )
        (context_episode / "candidates.json").write_text(
            json.dumps(candidates, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{episode.name} candidates={len(candidates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
