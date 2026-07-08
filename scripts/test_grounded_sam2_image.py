#!/usr/bin/env python3
"""Run Grounded-SAM-2 directly on a saved image and text prompt(s).

This bypasses the SVLR VLM, assignment, depth, and action pipeline so prompt
quality and raw Grounded-SAM-2 boxes/masks can be inspected quickly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_IMAGE = "/tmp/svlr_perception_inputs/latest_vlm_input.png"
DEFAULT_OUTPUT_DIR = "/tmp/svlr_grounded_sam2_direct"
PALETTE = [
    (255, 214, 48, 120),
    (56, 160, 255, 120),
    (74, 222, 128, 120),
    (244, 114, 182, 120),
    (251, 146, 60, 120),
    (167, 139, 250, 120),
    (45, 212, 191, 120),
    (248, 113, 113, 120),
]


def _expand_path(value: str | None) -> str | None:
    if not value:
        return None
    return str(Path(value).expanduser())


def _read_json_or_literal(value: str) -> Any:
    path = Path(value).expanduser()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(value)


def _split_prompts(value: str) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in re.split(r"[;,]", value) if part.strip()]


def _load_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = []
    prompts.extend(args.prompt or [])
    prompts.extend(_split_prompts(args.prompts or ""))

    if args.prompts_json:
        parsed = _read_json_or_literal(args.prompts_json)
        if not isinstance(parsed, list):
            raise ValueError("--prompts-json must be a JSON array of strings")
        prompts.extend(str(item) for item in parsed)

    if args.prompt_file:
        path = Path(args.prompt_file).expanduser()
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            parsed = json.loads(text)
            if not isinstance(parsed, list):
                raise ValueError("--prompt-file JSON must be an array of strings")
            prompts.extend(str(item) for item in parsed)
        else:
            prompts.extend(
                line.strip()
                for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            )

    prompts = [" ".join(str(prompt).split()) for prompt in prompts]
    return [prompt for prompt in prompts if prompt]


def _slug(text: str, fallback: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text.strip()).strip("_")
    return slug[:80] or fallback


def _normalise_masks(raw_masks: Any) -> list[np.ndarray]:
    if raw_masks is None:
        return []
    if isinstance(raw_masks, list):
        return [np.asarray(mask) for mask in raw_masks]

    masks = np.asarray(raw_masks)
    if masks.size == 0:
        return []
    if masks.ndim == 2:
        return [masks]
    if masks.ndim == 3:
        return [masks[idx] for idx in range(masks.shape[0])]
    if masks.ndim == 4 and masks.shape[1] == 1:
        return [masks[idx, 0] for idx in range(masks.shape[0])]
    return [np.squeeze(masks[idx]) for idx in range(masks.shape[0])]


def _mask_to_image(mask: Any, size: tuple[int, int]) -> Image.Image:
    mask_np = np.asarray(mask)
    if mask_np.ndim > 2:
        mask_np = np.squeeze(mask_np)
    mask_np = (mask_np > 0).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask_np, mode="L")
    if mask_img.size != size:
        resample = getattr(Image, "Resampling", Image).NEAREST
        mask_img = mask_img.resize(size, resample)
    return mask_img


def _text_size(draw: ImageDraw.ImageDraw, text: str) -> tuple[int, int]:
    try:
        box = draw.textbbox((0, 0), text)
        return box[2] - box[0], box[3] - box[1]
    except AttributeError:
        return draw.textsize(text)


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str, color: tuple[int, int, int, int], image_size):
    x, y = xy
    text_w, text_h = _text_size(draw, label)
    pad = 4
    width = text_w + 2 * pad
    height = text_h + 2 * pad
    image_w, image_h = image_size
    x = max(0, min(int(x), max(0, image_w - width - 1)))
    y = max(0, min(int(y), max(0, image_h - height - 1)))
    bg = (20, 20, 20, 220)
    draw.rectangle((x, y, x + width, y + height), fill=bg, outline=color[:3] + (255,))
    draw.text((x + pad, y + pad), label, fill=(255, 255, 255, 255))


def _extract_entries(
    *,
    result: dict[str, Any],
    prompt: str,
    image_size: tuple[int, int],
    output_dir: Path,
    start_index: int,
) -> list[dict[str, Any]]:
    boxes = np.asarray(result.get("boxes", []), dtype=np.float32)
    if boxes.size == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
    boxes = boxes.reshape(-1, 4)

    scores = np.asarray(result.get("scores", []), dtype=np.float32).reshape(-1)
    labels = list(result.get("labels") or [])
    masks = _normalise_masks(result.get("masks"))

    count = max(len(boxes), len(scores), len(labels), len(masks))
    entries = []
    for offset in range(count):
        idx = start_index + offset
        label = str(labels[offset]) if offset < len(labels) else prompt
        score = float(scores[offset]) if offset < len(scores) else None
        bbox = boxes[offset].tolist() if offset < len(boxes) else None
        mask_pixels = None
        mask_file = None

        if offset < len(masks):
            mask_img = _mask_to_image(masks[offset], image_size)
            mask_pixels = int(np.count_nonzero(np.asarray(mask_img) > 0))
            mask_file = f"mask_{idx:03d}_{_slug(label, 'object')}.png"
            mask_img.save(output_dir / mask_file)

        entries.append(
            {
                "index": idx,
                "prompt": prompt,
                "label": label,
                "score": score,
                "bbox_xyxy": [float(value) for value in bbox] if bbox is not None else None,
                "mask_pixels": mask_pixels,
                "mask_file": mask_file,
            }
        )
    return entries


def _render_overlay(image: Image.Image, entries: list[dict[str, Any]], output_dir: Path) -> Image.Image:
    base = image.convert("RGBA")
    image_w, image_h = base.size

    for entry in entries:
        mask_file = entry.get("mask_file")
        if not mask_file:
            continue
        color = PALETTE[int(entry["index"]) % len(PALETTE)]
        mask = Image.open(output_dir / mask_file).convert("L")
        layer = Image.new("RGBA", base.size, color)
        base = Image.composite(layer, base, mask.point(lambda value: color[3] if value > 0 else 0))

    draw = ImageDraw.Draw(base, "RGBA")
    for entry in entries:
        color = PALETTE[int(entry["index"]) % len(PALETTE)]
        outline = color[:3] + (255,)
        bbox = entry.get("bbox_xyxy")
        if bbox is not None:
            x0, y0, x1, y1 = [int(round(float(value))) for value in bbox]
            x0 = max(0, min(x0, image_w - 1))
            x1 = max(0, min(x1, image_w - 1))
            y0 = max(0, min(y0, image_h - 1))
            y1 = max(0, min(y1, image_h - 1))
            draw.rectangle((x0, y0, x1, y1), outline=outline, width=2)
            label_y = max(0, y0 - 18)
            label_x = x0
        else:
            label_x = 4
            label_y = 4 + 20 * int(entry["index"])

        score = entry.get("score")
        text = f'{entry["index"]}. {entry["label"]}'
        if score is not None:
            text += f" {score:.2f}"
        _draw_label(draw, (label_x, label_y), text, color, (image_w, image_h))

    return base.convert("RGB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Direct Grounded-SAM-2 test on a saved image.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="RGB image to segment.")
    parser.add_argument(
        "--prompt",
        action="append",
        help="Text prompt to test. Can be provided multiple times.",
    )
    parser.add_argument(
        "--prompts",
        default="",
        help="Comma- or semicolon-separated prompt list.",
    )
    parser.add_argument(
        "--prompts-json",
        default="",
        help='JSON array or path to a JSON array, e.g. \'["red cube", "breadbasket"]\'.',
    )
    parser.add_argument(
        "--prompt-file",
        default="",
        help="Text file with one prompt per line, or a JSON array file.",
    )
    parser.add_argument(
        "--combine-prompts",
        action="store_true",
        help="Send all prompts as one GroundingDINO caption instead of one call per prompt.",
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Directory for overlay, masks, and JSON.")
    parser.add_argument("--repo-path", default=os.environ.get("SVLR_GROUNDED_SAM2_REPO"), help="Grounded-SAM-2 repo path.")
    parser.add_argument("--sam2-checkpoint", default=os.environ.get("SVLR_SAM2_CHECKPOINT"), help="SAM2 checkpoint path.")
    parser.add_argument(
        "--sam2-config",
        default=os.environ.get("SVLR_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_l.yaml"),
        help="SAM2 config name/path.",
    )
    parser.add_argument(
        "--grounding-dino-config",
        default=os.environ.get("SVLR_GROUNDING_DINO_CONFIG"),
        help="GroundingDINO config path.",
    )
    parser.add_argument(
        "--grounding-dino-checkpoint",
        default=os.environ.get("SVLR_GROUNDING_DINO_CHECKPOINT"),
        help="GroundingDINO checkpoint path.",
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=float(os.environ.get("SVLR_GROUNDED_SAM2_BOX_THRESHOLD", "0.25")),
        help="GroundingDINO box threshold.",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=float(os.environ.get("SVLR_GROUNDED_SAM2_TEXT_THRESHOLD", "0.20")),
        help="GroundingDINO text threshold.",
    )
    parser.add_argument("--device", default=os.environ.get("SVLR_GROUNDED_SAM2_DEVICE"), help="cuda, cpu, or empty for auto.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    prompts = _load_prompts(args)
    if not prompts:
        raise SystemExit("Provide at least one --prompt, --prompts, --prompts-json, or --prompt-file.")

    if args.combine_prompts:
        prompts = [". ".join(prompt.rstrip(".") for prompt in prompts) + "."]

    image_path = Path(args.image).expanduser()
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    image.save(output_dir / "input.png")

    from src.grounded_sam2_backend import GroundedSAM2Backend

    model = GroundedSAM2Backend(
        repo_path=_expand_path(args.repo_path),
        sam2_checkpoint=_expand_path(args.sam2_checkpoint),
        sam2_config=args.sam2_config,
        grounding_dino_config=_expand_path(args.grounding_dino_config),
        grounding_dino_checkpoint=_expand_path(args.grounding_dino_checkpoint),
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        device=args.device or None,
    )

    entries: list[dict[str, Any]] = []
    for prompt in prompts:
        print(f"[grounded-sam2] prompt: {prompt}")
        result = model.predict(image, prompt)
        new_entries = _extract_entries(
            result=result,
            prompt=prompt,
            image_size=image.size,
            output_dir=output_dir,
            start_index=len(entries),
        )
        print(f"[grounded-sam2] detections: {len(new_entries)}")
        entries.extend(new_entries)

    overlay = _render_overlay(image, entries, output_dir)
    overlay.save(output_dir / "overlay.png")

    results = {
        "image": str(image_path),
        "image_size": list(image.size),
        "prompts": prompts,
        "box_threshold": args.box_threshold,
        "text_threshold": args.text_threshold,
        "detections": entries,
    }
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[grounded-sam2] wrote {output_dir / 'overlay.png'}")
    print(f"[grounded-sam2] wrote {output_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
