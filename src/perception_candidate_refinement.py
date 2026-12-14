from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any

import numpy as np
from PIL import Image

from src.perception_assignment import VisualReferenceParser
from src.perception_geometry import bbox_area, centroid_and_bbox, masked_mean_rgb
from src.vlm import VLM

COLOR_REQUIRED_CLASSES = {"cube", "pad", "mat"}
REJECTED_REGION_LABELS = {
    "none",
    "background",
    "table",
    "shadow",
    "invalid",
}


@dataclass
class CandidateRefinementResult:
    accepted: list[tuple[str, Any]]
    labels: list[str]
    raw_output: str
    prompt: str
    seconds: float
    model_input: Image.Image
    geometry: list[dict[str, Any]]
    isolated_labels: list[str] = field(default_factory=list)
    isolated_raw_output: str = ""
    isolated_prompt: str = ""
    isolated_seconds: float = 0.0
    context_labels: list[str] = field(default_factory=list)
    context_raw_output: str = ""
    context_prompt: str = ""
    context_seconds: float = 0.0
    context_model_input: Image.Image | None = None
    audit_labels: list[str] = field(default_factory=list)
    audit_raw_output: str = ""
    audit_prompt: str = ""
    audit_seconds: float = 0.0


def combine_grounding_queries(queries: Iterable[str]) -> list[str]:
    """Return one period-delimited Grounding-DINO category prompt."""
    unique = list(
        dict.fromkeys(
            str(query).strip().rstrip(". ")
            for query in queries
            if str(query).strip().rstrip(". ")
        )
    )
    return [". ".join(unique)] if unique else []


def _candidate_median_depth(candidate: Any) -> float | None:
    validation = dict((candidate.metadata or {}).get("depth_validation") or {})
    try:
        value = float(validation.get("raw_depth_median_m"))
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > 0 else None


def retain_lowest_world_layer(
    mask: np.ndarray, world_xyz: np.ndarray | None
) -> np.ndarray:
    """Keep the lower of two observed world-Z layers using a per-mask Otsu split.

    The split is inferred from the current distribution and is only used after
    an independently detected inner object has been removed.  It is never
    converted into an object label or compared with a fixed metric height.
    """
    mask_bool = np.asarray(mask, dtype=bool)
    if world_xyz is None:
        return mask_bool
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

    scale = 255.0 / (z_max - z_min)
    scaled_values = np.clip(np.rint((values - z_min) * scale), 0, 255).astype(np.uint8)
    threshold, _ = cv_threshold_otsu(scaled_values)
    scaled_image = np.zeros(mask_bool.shape, dtype=np.uint8)
    scaled_image[valid] = np.clip(np.rint((z[valid] - z_min) * scale), 0, 255).astype(
        np.uint8
    )
    lower_layer = valid & (scaled_image <= threshold)
    return lower_layer if np.any(lower_layer) else mask_bool


def cv_threshold_otsu(values: np.ndarray) -> tuple[int, np.ndarray]:
    """Small NumPy Otsu implementation to keep the core helper dependency-light."""
    flat = np.asarray(values, dtype=np.uint8).reshape(-1)
    histogram = np.bincount(flat, minlength=256).astype(np.float64)
    total = float(histogram.sum())
    if total <= 0:
        return 0, histogram
    probability = histogram / total
    cumulative_weight = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * np.arange(256, dtype=np.float64))
    global_mean = cumulative_mean[-1]
    denominator = cumulative_weight * (1.0 - cumulative_weight)
    variance = np.zeros(256, dtype=np.float64)
    valid = denominator > 0
    variance[valid] = (
        global_mean * cumulative_weight[valid] - cumulative_mean[valid]
    ) ** 2 / denominator[valid]
    return int(np.argmax(variance)), histogram


def separate_nested_candidate_masks(
    candidates: Iterable[Any],
    image_np: np.ndarray,
    world_xyz: np.ndarray | None = None,
    padding_px: int = 0,
) -> list[Any]:
    """Remove independently proposed inner instances from enclosing masks.

    This uses only proposal geometry. Labels, task names and instructions are
    deliberately ignored.
    """
    candidates = list(candidates)
    ordered = sorted(candidates, key=lambda item: bbox_area(item.bbox), reverse=True)
    for outer in ordered:
        if outer.mask is None:
            continue
        outer_area = max(1.0, bbox_area(outer.bbox))
        original_mask = np.asarray(outer.mask, dtype=np.uint8)
        mask_bool = original_mask > 127
        mask = mask_bool.copy()
        exclusions = []
        for inner in ordered:
            if inner is outer or inner.mask is None:
                continue
            ratio = bbox_area(inner.bbox) / outer_area
            if ratio < 0.03 or ratio > 0.55:
                continue
            center_x, center_y = inner.center
            x0, y0, x1, y1 = outer.bbox
            ix0, iy0, ix1, iy1 = inner.bbox
            if not (x0 <= center_x <= x1 and y0 <= center_y <= y1):
                continue
            if not (ix0 >= x0 and iy0 >= y0 and ix1 <= x1 and iy1 <= y1):
                continue
            outer_depth = _candidate_median_depth(outer)
            inner_depth = _candidate_median_depth(inner)
            if (
                outer_depth is not None
                and inner_depth is not None
                and not inner_depth < outer_depth
            ):
                continue
            inner_mask = np.asarray(inner.mask, dtype=np.uint8) > 127
            if inner_mask.shape != mask.shape:
                continue
            if padding_px > 0:
                # Expand the actual silhouette, never its rectangular bbox.
                padded = inner_mask.copy()
                for _ in range(int(padding_px)):
                    neighbors = [padded]
                    neighbors.extend(
                        np.roll(padded, shift, axis=axis)
                        for axis in (0, 1)
                        for shift in (-1, 1)
                    )
                    padded = np.logical_or.reduce(neighbors)
                inner_mask = padded
            overlap_pixels = int(np.count_nonzero(mask & inner_mask))
            mask &= ~inner_mask
            exclusions.append(
                {
                    "source_id": inner.source_id,
                    "bbox": [float(value) for value in inner.bbox],
                    "area_ratio": float(ratio),
                    "overlap_pixels": overlap_pixels,
                }
            )
        if not exclusions:
            continue
        mask = retain_lowest_world_layer(mask, world_xyz)
        mask = mask.astype(np.uint8) * 255
        if np.count_nonzero(mask > 127) < 20:
            continue
        center, bbox = centroid_and_bbox(mask)
        if center is None or bbox is None:
            continue
        outer.mask = mask
        outer.center = (float(center[0]), float(center[1]))
        outer.bbox = [float(value) for value in bbox]
        outer.area = bbox_area(outer.bbox)
        outer.mean_rgb = masked_mean_rgb(image_np, mask)
        outer.metadata["nested_instance_exclusions"] = exclusions
        # The enclosing proposal now represents different visible geometry.
        # Invalidate any pre-cleaning observation so the depth validator records
        # this post-subtraction mask on its next pass.  This prevents an inner
        # instance from being reintroduced as a graspable raised surface.
        if hasattr(outer, "geometry_mask"):
            outer.geometry_mask = None
        outer.metadata["nested_original_mask_pixels"] = int(
            np.count_nonzero(original_mask > 127)
        )
        outer.metadata["nested_visible_mask_pixels"] = int(np.count_nonzero(mask > 127))
    return candidates


def _candidate_crop_box(
    image: Image.Image, bbox: Iterable[float], padding_fraction: float
) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = [float(value) for value in bbox]
    width = max(1.0, x1 - x0)
    height = max(1.0, y1 - y0)
    pad_x = width * float(padding_fraction)
    pad_y = height * float(padding_fraction)
    left = max(0, int(x0 - pad_x))
    top = max(0, int(y0 - pad_y))
    right = min(image.width, max(left + 1, int(x1 + pad_x + 0.999)))
    bottom = min(image.height, max(top + 1, int(y1 + pad_y + 0.999)))
    return left, top, right, bottom


def masked_candidate_crop(
    image: Image.Image,
    mask: np.ndarray,
    bbox: Iterable[float],
    *,
    padding_fraction: float = 0.12,
    long_side: int = 256,
    neutral_value: int = 127,
) -> Image.Image:
    """Keep original RGB only inside one candidate mask."""
    if long_side < 1:
        raise ValueError("candidate crop long side must be positive")
    image = image.convert("RGB")
    full_mask = np.asarray(mask)
    if full_mask.ndim > 2:
        full_mask = np.squeeze(full_mask)
    if full_mask.shape != (image.height, image.width):
        raise ValueError(
            f"candidate mask shape {full_mask.shape} does not match "
            f"image shape {(image.height, image.width)}"
        )
    crop_box = _candidate_crop_box(image, bbox, padding_fraction)
    left, top, right, bottom = crop_box
    crop = image.crop(crop_box)
    mask_crop = Image.fromarray(
        (full_mask[top:bottom, left:right] > 127).astype("uint8") * 255
    )
    scale = float(long_side) / max(crop.size)
    target_size = (
        max(1, int(round(crop.width * scale))),
        max(1, int(round(crop.height * scale))),
    )
    resampling = getattr(Image, "Resampling", Image)
    crop = crop.resize(target_size, resampling.LANCZOS)
    mask_crop = mask_crop.resize(target_size, resampling.NEAREST)
    pixels = np.asarray(crop, dtype=np.uint8).copy()
    pixels[np.asarray(mask_crop) == 0] = np.uint8(neutral_value)
    return Image.fromarray(pixels, mode="RGB")


def candidate_geometry(candidate: Any) -> dict[str, float | None]:
    stats = dict((candidate.metadata or {}).get("world_xyz_stats") or {})
    q05 = stats.get("q05_m")
    q95 = stats.get("q95_m")
    spans: list[float | None] = [None, None, None]
    if isinstance(q05, (list, tuple)) and isinstance(q95, (list, tuple)):
        if len(q05) >= 3 and len(q95) >= 3:
            try:
                spans = [
                    max(0.0, float(q95[index]) - float(q05[index]))
                    for index in range(3)
                ]
            except (TypeError, ValueError):
                pass
    return {
        "footprint_x_m": spans[0],
        "footprint_y_m": spans[1],
        "vertical_extent_m": spans[2],
        "bbox_width_px": max(0.0, float(candidate.bbox[2]) - float(candidate.bbox[0])),
        "bbox_height_px": max(0.0, float(candidate.bbox[3]) - float(candidate.bbox[1])),
    }


def build_candidate_sheet(
    image: Image.Image,
    candidates: Iterable[Any],
    *,
    crop_long_side: int = 256,
) -> tuple[Image.Image, list[dict[str, float | None]]]:
    rows = [
        masked_candidate_crop(
            image,
            candidate.mask,
            candidate.bbox,
            long_side=crop_long_side,
        )
        for candidate in candidates
    ]
    if not rows:
        raise ValueError("cannot build a candidate sheet without candidates")
    width = max(row.width for row in rows)
    gap = max(6, int(round(max(row.height for row in rows) * 0.03)))
    height = sum(row.height for row in rows) + gap * (len(rows) - 1)
    sheet = Image.new("RGB", (width, height), (127, 127, 127))
    cursor_y = 0
    for row in rows:
        sheet.paste(row, (0, cursor_y))
        cursor_y += row.height + gap
    return sheet, [candidate_geometry(candidate) for candidate in candidates]


def _selected_scene(image_np: np.ndarray, mask: np.ndarray) -> Image.Image:
    luminance = np.rint(
        image_np[:, :, 0] * 0.299
        + image_np[:, :, 1] * 0.587
        + image_np[:, :, 2] * 0.114
    ).astype(np.uint8)
    muted = np.repeat(luminance[:, :, None], 3, axis=2)
    muted = np.clip(muted.astype(np.float32) * 0.65 + 45.0, 0, 255).astype(np.uint8)
    selected = np.asarray(mask) > 127
    muted[selected] = image_np[selected]
    return Image.fromarray(muted, mode="RGB")


def build_context_candidate_sheet(
    image: Image.Image,
    candidates: Iterable[Any],
    *,
    output_side: int = 320,
    context_scale: float = 2.5,
    gap: int = 10,
) -> Image.Image:
    """Show every candidate at one common scene scale with muted context."""
    candidates = list(candidates)
    if not candidates:
        raise ValueError("cannot build a context sheet without candidates")
    if output_side < 1 or context_scale <= 0 or gap < 0:
        raise ValueError("invalid context sheet dimensions")
    image = image.convert("RGB")
    image_np = np.asarray(image, dtype=np.uint8)
    max_extent = max(
        max(
            float(candidate.bbox[2]) - float(candidate.bbox[0]),
            float(candidate.bbox[3]) - float(candidate.bbox[1]),
        )
        for candidate in candidates
    )
    crop_side = max(1, int(round(max_extent * float(context_scale))))
    sheet = Image.new(
        "RGB",
        (
            int(output_side),
            len(candidates) * int(output_side) + (len(candidates) - 1) * int(gap),
        ),
        (127, 127, 127),
    )
    resampling = getattr(Image, "Resampling", Image)
    for index, candidate in enumerate(candidates):
        center_x, center_y = candidate.center
        left = int(round(float(center_x) - crop_side / 2.0))
        top = int(round(float(center_y) - crop_side / 2.0))
        right = left + crop_side
        bottom = top + crop_side
        crop = np.full((crop_side, crop_side, 3), 127, dtype=np.uint8)
        mask_crop = np.zeros((crop_side, crop_side), dtype=np.uint8)
        src_x0, src_y0 = max(0, left), max(0, top)
        src_x1, src_y1 = min(image.width, right), min(image.height, bottom)
        dst_x0, dst_y0 = src_x0 - left, src_y0 - top
        dst_x1 = dst_x0 + (src_x1 - src_x0)
        dst_y1 = dst_y0 + (src_y1 - src_y0)
        crop[dst_y0:dst_y1, dst_x0:dst_x1] = image_np[src_y0:src_y1, src_x0:src_x1]
        candidate_mask = np.asarray(candidate.mask, dtype=np.uint8)
        mask_crop[dst_y0:dst_y1, dst_x0:dst_x1] = candidate_mask[
            src_y0:src_y1, src_x0:src_x1
        ]
        panel = _selected_scene(crop, mask_crop).resize(
            (int(output_side), int(output_side)), resampling.LANCZOS
        )
        sheet.paste(panel, (0, index * (int(output_side) + int(gap))))
    return sheet


def candidate_observations(candidates: Iterable[Any]) -> str:
    candidates = list(candidates)
    source_to_index = {
        str(candidate.source_id): index for index, candidate in enumerate(candidates)
    }
    contains: dict[int, list[int]] = {index: [] for index in range(len(candidates))}
    contained_by: dict[int, list[int]] = {index: [] for index in range(len(candidates))}
    for outer_index, candidate in enumerate(candidates):
        exclusions = (candidate.metadata or {}).get("nested_instance_exclusions", [])
        for exclusion in exclusions:
            inner_index = source_to_index.get(str(exclusion.get("source_id")))
            if inner_index is None:
                continue
            contains[outer_index].append(inner_index)
            contained_by[inner_index].append(outer_index)
    lines = []
    for index, candidate in enumerate(candidates):
        x0, y0, x1, y1 = [float(value) for value in candidate.bbox]
        outer_rows = [value + 1 for value in contains[index]]
        inner_rows = [value + 1 for value in contained_by[index]]
        lines.append(
            f"row {index + 1}: bbox_width_px={x1 - x0:.1f}, "
            f"bbox_height_px={y1 - y0:.1f}, "
            f"contains_rows={outer_rows or 'none'}, "
            f"contained_in_rows={inner_rows or 'none'}"
        )
    return "\n".join(lines)


def render_context_prompt(
    template: str, candidates: Iterable[Any], initial_inventory: Iterable[str]
) -> str:
    candidates = list(candidates)
    return (
        str(template)
        .replace("{candidate_count}", str(len(candidates)))
        .replace("{initial_inventory}", json.dumps(list(initial_inventory)))
        .replace("{candidate_geometry}", candidate_observations(candidates))
    )


def render_audit_prompt(
    template: str,
    candidates: Iterable[Any],
    isolated_labels: Iterable[str],
    context_labels: Iterable[str],
) -> str:
    candidates = list(candidates)
    return (
        str(template)
        .replace("{candidate_count}", str(len(candidates)))
        .replace("{captured_draft_labels}", json.dumps(list(isolated_labels)))
        .replace("{draft_labels}", json.dumps(list(context_labels)))
        .replace("{candidate_geometry}", candidate_observations(candidates))
    )


def _display_dimension(value: float | None) -> str:
    return "unknown" if value is None else f"{float(value):.6f}"


def render_refinement_prompt(
    template: str, geometry: list[dict[str, float | None]]
) -> str:
    lines = []
    for index, values in enumerate(geometry, start=1):
        lines.append(
            f"row {index}: "
            f"footprint_x={_display_dimension(values['footprint_x_m'])}, "
            f"footprint_y={_display_dimension(values['footprint_y_m'])}, "
            f"vertical_extent={_display_dimension(values['vertical_extent_m'])} meters"
        )
    return (
        str(template)
        .replace("{candidate_count}", str(len(geometry)))
        .replace("{candidate_geometry}", "\n".join(lines))
    )


def encode_png(image: Image.Image) -> str:
    payload = BytesIO()
    image.convert("RGB").save(payload, format="PNG")
    return base64.b64encode(payload.getvalue()).decode("ascii")


def validate_color_contract(
    labels: Iterable[str], parser: VisualReferenceParser
) -> None:
    """Reject colorless colored-object labels without repairing model output."""
    invalid = []
    for label in labels:
        reference = parser.parse_label(str(label))
        if reference.class_label in COLOR_REQUIRED_CLASSES and not reference.color:
            invalid.append(str(label))
    if invalid:
        raise ValueError(
            "candidate VLM omitted visible color for color-required labels: "
            + ", ".join(invalid)
        )


def validate_numbercard_contract(
    labels: Iterable[str], parser: VisualReferenceParser
) -> None:
    """Reject numbercard labels that discard their observable printed digit."""
    invalid = []
    for label in labels:
        reference = parser.parse_label(str(label))
        if reference.class_label != "numbercard":
            continue
        normalized = " ".join(str(label).lower().replace("_", " ").split())
        if re.search(r"\bnumbercard\s+\d+\b", normalized) is None:
            invalid.append(str(label))
    if invalid:
        raise ValueError(
            "candidate VLM omitted printed digit for numbercard labels: "
            + ", ".join(invalid)
        )


def validate_observable_contract(
    labels: Iterable[str], parser: VisualReferenceParser
) -> None:
    labels = list(labels)
    validate_color_contract(labels, parser)
    validate_numbercard_contract(labels, parser)


def _run_candidate_vlm(
    *,
    vlm_name: str,
    images: Image.Image | Iterable[Image.Image] | None,
    prompt: str,
    candidate_objects: Iterable[str],
    candidate_guidance: str,
    parser: VisualReferenceParser,
    expected_count: int,
) -> tuple[list[str], str, float]:
    if images is None:
        encoded_images = None
    elif isinstance(images, Image.Image):
        encoded_images = encode_png(images)
    else:
        encoded_images = [encode_png(image) for image in images]
    runner = VLM(
        vlm_name,
        encoded_images,
        candidate_objects=candidate_objects,
        candidate_guidance=candidate_guidance,
    )
    runner.prompt = prompt
    raw_output = runner.run()
    runner.raw_output = raw_output
    runner.raw_model_output = raw_output
    labels = runner.parse_vlm_output()
    if len(labels) != expected_count:
        raise ValueError(
            f"candidate VLM returned {len(labels)} labels for "
            f"{expected_count} candidates"
        )
    validate_observable_contract(labels, parser)
    return list(labels), raw_output, float(runner.last_inference_seconds)


def classify_candidate_batch(
    *,
    candidates: list[Any],
    image: Image.Image,
    vlm_name: str,
    candidate_objects: Iterable[str],
    candidate_guidance: str,
    prompt_template: str,
    parser: VisualReferenceParser,
    crop_long_side: int = 256,
) -> CandidateRefinementResult:
    """Let the VLM name every model-proposed region in one ordered response."""
    sheet, geometry = build_candidate_sheet(
        image,
        candidates,
        crop_long_side=crop_long_side,
    )
    prompt = render_refinement_prompt(prompt_template, geometry)
    labels, raw_output, seconds = _run_candidate_vlm(
        vlm_name=vlm_name,
        images=sheet,
        prompt=prompt,
        candidate_objects=candidate_objects,
        candidate_guidance=candidate_guidance,
        parser=parser,
        expected_count=len(candidates),
    )

    accepted = []
    for index, (label, candidate) in enumerate(
        zip(labels, candidates, strict=False), start=1
    ):
        rejected = str(label).strip().lower() in REJECTED_REGION_LABELS
        candidate.metadata["candidate_vlm_refinement"] = {
            "candidate_index": index,
            "label": label,
            "model": vlm_name,
            "seconds": seconds,
            "accepted": not rejected,
        }
        if not rejected:
            accepted.append((label, candidate))

    return CandidateRefinementResult(
        accepted=accepted,
        labels=list(labels),
        raw_output=raw_output,
        prompt=prompt,
        seconds=seconds,
        model_input=sheet,
        geometry=geometry,
        isolated_labels=list(labels),
        isolated_raw_output=raw_output,
        isolated_prompt=prompt,
        isolated_seconds=seconds,
    )


def classify_candidate_batch_with_context(
    *,
    candidates: list[Any],
    image: Image.Image,
    initial_inventory: Iterable[str],
    vlm_name: str,
    candidate_objects: Iterable[str],
    candidate_guidance: str,
    isolated_prompt_template: str,
    context_prompt_template: str,
    audit_prompt_template: str,
    parser: VisualReferenceParser,
    crop_long_side: int = 256,
) -> CandidateRefinementResult:
    """Classify one immutable candidate list through isolated/context/audit views."""
    isolated = classify_candidate_batch(
        candidates=candidates,
        image=image,
        vlm_name=vlm_name,
        candidate_objects=candidate_objects,
        candidate_guidance=candidate_guidance,
        prompt_template=isolated_prompt_template,
        parser=parser,
        crop_long_side=crop_long_side,
    )

    context_sheet = build_context_candidate_sheet(image, candidates)
    context_prompt = render_context_prompt(
        context_prompt_template, candidates, initial_inventory
    )
    context_labels, context_raw, context_seconds = _run_candidate_vlm(
        vlm_name=vlm_name,
        images=[image, context_sheet],
        prompt=context_prompt,
        candidate_objects=candidate_objects,
        candidate_guidance=candidate_guidance,
        parser=parser,
        expected_count=len(candidates),
    )

    audit_prompt = render_audit_prompt(
        audit_prompt_template,
        candidates,
        isolated.labels,
        context_labels,
    )
    audit_labels, audit_raw, audit_seconds = _run_candidate_vlm(
        vlm_name=vlm_name,
        images=None,
        prompt=audit_prompt,
        candidate_objects=candidate_objects,
        candidate_guidance=candidate_guidance,
        parser=parser,
        expected_count=len(candidates),
    )

    accepted = []
    for index, (label, candidate) in enumerate(
        zip(audit_labels, candidates, strict=False), start=1
    ):
        candidate.metadata["candidate_vlm_isolated"] = dict(
            candidate.metadata.get("candidate_vlm_refinement") or {}
        )
        candidate.metadata["candidate_vlm_context"] = {
            "candidate_index": index,
            "label": context_labels[index - 1],
            "model": vlm_name,
            "seconds": context_seconds,
        }
        rejected = str(label).strip().lower() in REJECTED_REGION_LABELS
        candidate.metadata["candidate_vlm_refinement"] = {
            "candidate_index": index,
            "label": label,
            "model": vlm_name,
            "seconds": audit_seconds,
            "accepted": not rejected,
            "source": "audit",
        }
        if not rejected:
            accepted.append((label, candidate))

    total_seconds = isolated.seconds + context_seconds + audit_seconds
    return CandidateRefinementResult(
        accepted=accepted,
        labels=list(audit_labels),
        raw_output=audit_raw,
        prompt=audit_prompt,
        seconds=total_seconds,
        model_input=isolated.model_input,
        geometry=isolated.geometry,
        isolated_labels=list(isolated.labels),
        isolated_raw_output=isolated.raw_output,
        isolated_prompt=isolated.prompt,
        isolated_seconds=isolated.seconds,
        context_labels=list(context_labels),
        context_raw_output=context_raw,
        context_prompt=context_prompt,
        context_seconds=context_seconds,
        context_model_input=context_sheet,
        audit_labels=list(audit_labels),
        audit_raw_output=audit_raw,
        audit_prompt=audit_prompt,
        audit_seconds=audit_seconds,
    )
