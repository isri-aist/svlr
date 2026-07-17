#!/usr/bin/env python3
"""Replay Grounded-SAM2 and contextual candidate classification offline.

The experiment is semantic-free until the final VLM call: Grounded-SAM2
proposes regions, exact nested masks are removed from the visible pixels of an
underlying proposal, and every candidate is shown with scene context at one
common image scale.  No task name, expected object list, height threshold, or
Python relabeling is used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image

from replay_candidate_vlm import encode_image, parse_labels, request_labels


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.grounded_sam2_backend import GroundedSAM2Backend
from src.perception_assignment import dedupe_candidates
from src.perception_geometry import bbox_area, centroid_and_bbox, masked_mean_rgb
from src.perception_optional.depth_scene.depth_mask_validator import (
    DepthMaskValidationConfig,
    DepthMaskValidator,
)
from src.perception_types import DetectionCandidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--grounded-sam2-repo", type=Path, required=True)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.20)
    parser.add_argument("--depth-outlier-threshold-m", type=float, default=0.02)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--episode-glob", default="episode_*")
    parser.add_argument("--skip-vlm", action="store_true")
    return parser.parse_args()


def exact_grounding_prompt(episode: Path) -> str:
    records = json.loads((episode / "perception_result.json").read_text(encoding="utf-8"))
    for record in records:
        prompt = ((record.get("debug_metadata") or {}).get("prompt") or "").strip()
        if prompt:
            return prompt
    raise ValueError(f"no recorded grounding prompt in {episode}")


def candidates_from_result(result: dict, image_np: np.ndarray) -> list[DetectionCandidate]:
    candidates = []
    raw_masks = result.get("masks")
    raw_scores = result.get("scores")
    masks = np.asarray([] if raw_masks is None else raw_masks)
    scores = np.asarray([] if raw_scores is None else raw_scores, dtype=np.float32).reshape(-1)
    labels = list(result.get("labels") or [])
    count = min(len(masks), len(scores))
    for index in range(count):
        mask = (np.squeeze(masks[index]) > 127).astype(np.uint8) * 255
        center, bbox = centroid_and_bbox(mask)
        if center is None or bbox is None:
            continue
        label = labels[index] if index < len(labels) else ""
        candidates.append(
            DetectionCandidate(
                source_id=f"grounded-sam-2:{index}",
                backend="grounded-sam-2",
                prompt="",
                label=str(label),
                score=float(scores[index]),
                bbox=[float(value) for value in bbox],
                center=(float(center[0]), float(center[1])),
                mask=mask,
                area=bbox_area(bbox),
                mean_rgb=masked_mean_rgb(image_np, mask),
                metadata={"raw_index": index},
            )
        )
    return dedupe_candidates(candidates)


def median_depth(candidate: DetectionCandidate, depth: np.ndarray) -> float:
    mask = np.asarray(candidate.mask) > 127
    valid = mask & np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return float("inf")
    return float(np.median(depth[valid]))


def strictly_contains(outer: list[float], inner: list[float]) -> bool:
    ox0, oy0, ox1, oy1 = outer
    ix0, iy0, ix1, iy1 = inner
    return (
        ix0 >= ox0
        and iy0 >= oy0
        and ix1 <= ox1
        and iy1 <= oy1
        and bbox_area(inner) < bbox_area(outer)
    )


def visible_masks(
    candidates: list[DetectionCandidate],
    depth: np.ndarray,
    world_xyz: np.ndarray,
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Remove actual nearer inner masks from enclosing visible regions."""
    raw_masks = [(np.asarray(candidate.mask) > 127) for candidate in candidates]
    depths = [median_depth(candidate, depth) for candidate in candidates]
    visible = [mask.copy() for mask in raw_masks]
    exclusions: list[list[int]] = [[] for _ in candidates]
    for outer_index, outer in enumerate(candidates):
        for inner_index, inner in enumerate(candidates):
            if outer_index == inner_index:
                continue
            if not strictly_contains(outer.bbox, inner.bbox):
                continue
            if not depths[inner_index] < depths[outer_index]:
                continue
            visible[outer_index] &= ~raw_masks[inner_index]
            exclusions[outer_index].append(inner_index)
        if exclusions[outer_index]:
            visible[outer_index] = retain_lowest_world_layer(
                visible[outer_index], world_xyz
            )
    return [mask.astype(np.uint8) * 255 for mask in visible], exclusions


def retain_lowest_world_layer(mask: np.ndarray, world_xyz: np.ndarray) -> np.ndarray:
    """Separate nested depth layers with a per-mask Otsu split.

    The split value is inferred from the current mask distribution.  It is used
    only to remove a nearer occluder from an already enclosing proposal and is
    never converted into an object category.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    world = np.asarray(world_xyz)
    if world.ndim != 3 or world.shape[:2] != mask_bool.shape or world.shape[2] < 3:
        return mask_bool
    z = world[:, :, 2]
    valid = mask_bool & np.isfinite(z)
    values = z[valid]
    if values.size < 2:
        return mask_bool
    z_min = float(np.min(values))
    z_max = float(np.max(values))
    if not z_max > z_min:
        return mask_bool

    scaled_values = np.clip(
        np.rint((values - z_min) * (255.0 / (z_max - z_min))), 0, 255
    ).astype(np.uint8)
    threshold, _ = cv.threshold(
        scaled_values.reshape(-1, 1), 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU
    )
    scaled_image = np.zeros(mask_bool.shape, dtype=np.uint8)
    scaled_image[valid] = np.clip(
        np.rint((z[valid] - z_min) * (255.0 / (z_max - z_min))), 0, 255
    ).astype(np.uint8)
    lower_layer = valid & (scaled_image <= int(threshold))
    return lower_layer if np.any(lower_layer) else mask_bool


def common_context_sheet(
    image: Image.Image,
    candidates: list[DetectionCandidate],
    masks: list[np.ndarray],
) -> Image.Image:
    image_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
    max_extent = max(
        max(candidate.bbox[2] - candidate.bbox[0], candidate.bbox[3] - candidate.bbox[1])
        for candidate in candidates
    )
    side = max(1, int(round(max_extent * 2.5)))
    output_side = 320
    gap = 10
    sheet = Image.new("RGB", (output_side, len(candidates) * output_side + gap * (len(candidates) - 1)), (127, 127, 127))

    for index, (candidate, mask) in enumerate(zip(candidates, masks)):
        center_x, center_y = candidate.center
        left = int(round(center_x - side / 2))
        top = int(round(center_y - side / 2))
        right = left + side
        bottom = top + side

        crop = np.full((side, side, 3), 127, dtype=np.uint8)
        mask_crop = np.zeros((side, side), dtype=np.uint8)
        src_x0, src_y0 = max(0, left), max(0, top)
        src_x1, src_y1 = min(image.width, right), min(image.height, bottom)
        dst_x0, dst_y0 = src_x0 - left, src_y0 - top
        dst_x1, dst_y1 = dst_x0 + (src_x1 - src_x0), dst_y0 + (src_y1 - src_y0)
        crop[dst_y0:dst_y1, dst_x0:dst_x1] = image_np[src_y0:src_y1, src_x0:src_x1]
        mask_crop[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]

        gray = cv.cvtColor(crop, cv.COLOR_RGB2GRAY)
        muted = np.repeat(gray[:, :, None], 3, axis=2)
        muted = np.clip(muted.astype(np.float32) * 0.65 + 45.0, 0, 255).astype(np.uint8)
        panel = muted
        selected = mask_crop > 127
        panel[selected] = crop[selected]
        panel_image = Image.fromarray(panel).resize((output_side, output_side), Image.Resampling.LANCZOS)
        sheet.paste(panel_image, (0, index * (output_side + gap)))
    return sheet


def serialize_candidate(candidate: DetectionCandidate, exclusions: list[int]) -> dict:
    mean_rgb = None
    if candidate.mean_rgb is not None:
        mean_rgb = [float(value) for value in np.asarray(candidate.mean_rgb)[:3]]
    return {
        "source_id": candidate.source_id,
        "label": candidate.label,
        "score": float(candidate.score),
        "bbox": [float(value) for value in candidate.bbox],
        "center": [float(value) for value in candidate.center],
        "mask_pixels": int(np.count_nonzero(np.asarray(candidate.mask) > 127)),
        "mean_rgb": mean_rgb,
        "excluded_inner_candidate_indices": exclusions,
        "metadata": candidate.metadata,
    }


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    prompt_template = args.prompt_file.read_text(encoding="utf-8")

    gsam_root = args.grounded_sam2_repo.expanduser().resolve()
    backend = GroundedSAM2Backend(
        repo_path=str(gsam_root),
        sam2_checkpoint=str(gsam_root / "checkpoints/sam2.1_hiera_large.pt"),
        sam2_config="configs/sam2.1/sam2.1_hiera_l.yaml",
        grounding_dino_config=str(
            gsam_root / "grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"
        ),
        grounding_dino_checkpoint=str(
            gsam_root / "gdino_checkpoints/groundingdino_swint_ogc.pth"
        ),
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device="cuda",
    )
    validator = DepthMaskValidator(
        DepthMaskValidationConfig(
            enabled=True,
            outlier_threshold_m=args.depth_outlier_threshold_m,
        )
    )

    summary_path = args.output_dir / "summary.jsonl"
    with summary_path.open("w", encoding="utf-8") as summary:
        for episode in sorted(args.run_dir.glob(args.episode_glob)):
            if not episode.is_dir():
                continue
            output = args.output_dir / episode.name
            output.mkdir()
            image = Image.open(episode / "grounded_sam2_input.png").convert("RGB")
            image_np = np.asarray(image)
            depth = np.load(episode / "depth_m.npy")
            world_xyz = np.load(episode / "world_xyz_m.npy")
            prompt = exact_grounding_prompt(episode)
            result = backend.predict(image, prompt)
            candidates = candidates_from_result(result, image_np)
            candidates = validator.clean_candidates(
                candidates,
                depth_image_m=depth,
                image_np=image_np,
            )
            masks, exclusions = visible_masks(candidates, depth, world_xyz)
            sheet = common_context_sheet(image, candidates, masks)
            sheet_path = output / "context_candidate_sheet.png"
            sheet.save(sheet_path)
            np.savez_compressed(
                output / "candidate_masks.npz",
                **{
                    **{f"raw_{index:02d}": np.asarray(candidate.mask) for index, candidate in enumerate(candidates)},
                    **{f"visible_{index:02d}": mask for index, mask in enumerate(masks)},
                },
            )
            (output / "candidates.json").write_text(
                json.dumps(
                    [
                        serialize_candidate(candidate, exclusions[index])
                        for index, candidate in enumerate(candidates)
                    ],
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            candidate_count = len(candidates)
            vlm_prompt = prompt_template.replace("{candidate_count}", str(candidate_count))
            (output / "prompt.txt").write_text(vlm_prompt, encoding="utf-8")
            image_b64 = encode_image(sheet_path)
            if args.skip_vlm:
                print(
                    f"{episode.name} candidates={candidate_count} "
                    "saved_context_without_vlm=true"
                )
                continue
            for repeat in range(args.repeats):
                raw, elapsed = request_labels(
                    url="http://127.0.0.1:11434/api/generate",
                    model=args.model,
                    prompt=vlm_prompt,
                    image_b64=image_b64,
                    seed=args.seed,
                    timeout=args.timeout,
                )
                labels = parse_labels(raw)
                record = {
                    "episode": episode.name,
                    "repeat": repeat,
                    "grounding_prompt": prompt,
                    "candidate_count": candidate_count,
                    "labels": labels,
                    "valid": len(labels) == candidate_count,
                    "elapsed_seconds": elapsed,
                    "raw": raw,
                }
                (output / f"repeat_{repeat:02d}.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                summary.write(json.dumps(record) + "\n")
                summary.flush()
                print(
                    f"{episode.name} candidates={candidate_count} repeat={repeat} "
                    f"seconds={elapsed:.3f} labels={labels}"
                )
    print(f"Saved context replay to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
