from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np

from src.perception_geometry import (
    bbox_iou,
    color_match_score,
    mask_iou,
    normalize_visual_text,
)
from src.perception_types import AssignedDetection, DetectionCandidate, VisualReference


SPATIAL_HINTS = {
    "left",
    "middle",
    "right",
    "center",
    "centre",
    "top",
    "upper",
    "bottom",
    "lower",
    "front",
    "back",
}

COLOR_HINTS = {
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "orange",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "pink",
    "cyan",
    "magenta",
}


class VisualReferenceParser:
    """Parse free-form VLM object strings into class, color, and position hints."""

    def __init__(self, object_classes: Iterable[str] | None = None):
        self.object_classes = self._normalize_object_classes(object_classes or [])

    @staticmethod
    def _normalize_object_classes(object_classes: Iterable[str]) -> list[str]:
        values = []
        seen = set()
        for item in object_classes:
            norm = normalize_visual_text(item)
            if not norm or norm in seen:
                continue
            values.append(norm)
            seen.add(norm)
        return sorted(values, key=lambda text: (len(text.split()), len(text)), reverse=True)

    def parse(self, entity) -> VisualReference:
        raw_name = str(getattr(entity, "name", "") or "").strip()
        norm_name = normalize_visual_text(raw_name)
        tokens = norm_name.split()

        spatial = None
        remaining_tokens = list(tokens)
        if remaining_tokens and remaining_tokens[0] in SPATIAL_HINTS:
            spatial = remaining_tokens.pop(0)
        else:
            for idx, token in enumerate(list(remaining_tokens)):
                if token in SPATIAL_HINTS:
                    spatial = token
                    del remaining_tokens[idx]
                    break
        if spatial == "centre":
            spatial = "center"

        remaining_text = " ".join(remaining_tokens).strip() or norm_name
        class_label = self._match_known_class(remaining_text)
        if class_label is None:
            class_tokens = [
                token
                for token in remaining_tokens
                if token not in COLOR_HINTS and token not in SPATIAL_HINTS
            ]
            class_label = " ".join(class_tokens).strip() or remaining_text or norm_name

        class_tokens = set(class_label.split())
        color = None
        for token in remaining_tokens:
            if token in COLOR_HINTS and token not in class_tokens:
                color = token
                break

        canonical_prompt = normalize_visual_text(
            f"{color} {class_label}" if color else class_label
        )
        prompt_variants = [canonical_prompt]
        if color and class_label and class_label != canonical_prompt:
            prompt_variants.append(class_label)
        prompt_variants = list(dict.fromkeys([p for p in prompt_variants if p]))

        return VisualReference(
            entity=entity,
            raw_name=raw_name,
            norm_name=norm_name,
            class_label=class_label,
            canonical_prompt=canonical_prompt,
            prompt_variants=prompt_variants,
            spatial=spatial,
            color=color,
        )

    def parse_label(self, label: str) -> VisualReference:
        pseudo = type("_PseudoEntity", (), {"name": label})()
        return self.parse(pseudo)

    def _match_known_class(self, remaining_text: str) -> str | None:
        padded = f" {remaining_text} "
        for candidate_class in self.object_classes:
            if f" {candidate_class} " in padded:
                return candidate_class
        return None


def dedupe_candidates(
    candidates: list[DetectionCandidate],
    *,
    mask_iou_threshold: float = 0.75,
    bbox_iou_threshold: float = 0.85,
) -> list[DetectionCandidate]:
    kept: list[DetectionCandidate] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        duplicate = False
        for existing in kept:
            if bbox_iou(candidate.bbox, existing.bbox) >= bbox_iou_threshold:
                duplicate = True
                break
            if mask_iou(candidate.mask, existing.mask) >= mask_iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)
    return kept


def candidate_overlaps_used(
    candidate: DetectionCandidate,
    used_candidates: Iterable[DetectionCandidate],
    *,
    bbox_iou_threshold: float = 0.85,
    mask_iou_threshold: float = 0.75,
) -> bool:
    for used in used_candidates:
        if bbox_iou(candidate.bbox, used.bbox) >= bbox_iou_threshold:
            return True
        if mask_iou(candidate.mask, used.mask) >= mask_iou_threshold:
            return True
    return False


class CandidateAssigner:
    """Global one-reference to one-candidate assignment helpers."""

    def assign_text_prompt_group(
        self,
        refs: list[VisualReference],
        candidates: list[DetectionCandidate],
        image_width: int,
        image_height: int,
    ) -> list[AssignedDetection]:
        if not refs or not candidates:
            return []
        if len(refs) > 1 and len(candidates) < len(refs):
            return []

        ranked_x, ranked_y = self._rank_maps(candidates)

        def pair_score(ref: VisualReference, candidate: DetectionCandidate) -> float:
            spatial = self.spatial_score(ref, candidate, ranked_x, ranked_y, image_width, image_height)
            color = color_match_score(candidate, ref.color)
            return 3.0 * spatial + 1.5 * color + 0.5 * float(candidate.score)

        return self._best_assignment(refs, candidates, pair_score, max_permutation_refs=6, max_permutation_candidates=8)

    def assign_reference_grounding(
        self,
        refs: list[VisualReference],
        candidates: list[DetectionCandidate],
        parser: VisualReferenceParser,
        image_width: int,
        image_height: int,
    ) -> list[AssignedDetection]:
        if not refs or not candidates:
            return []

        ranked_x, ranked_y = self._rank_maps(candidates)

        def pair_score(ref: VisualReference, candidate: DetectionCandidate) -> float:
            label_meta = candidate.label_meta
            if label_meta is None:
                label_meta = parser.parse_label(candidate.label)
                candidate.label_meta = label_meta

            exact = float(label_meta.norm_name == ref.norm_name)
            canonical = float(label_meta.canonical_prompt == ref.canonical_prompt)
            class_match = float(label_meta.class_label == ref.class_label)
            color_match = float(bool(ref.color) and label_meta.color == ref.color)

            # Color alone is not a semantic match: a red button must not satisfy a
            # red cube reference just because both are red.
            if not (exact or canonical or class_match):
                return float("-inf")

            spatial = self.spatial_score(ref, candidate, ranked_x, ranked_y, image_width, image_height)
            return (
                6.0 * exact
                + 4.0 * canonical
                + 3.0 * class_match
                + 1.5 * color_match
                + 1.0 * spatial
                + 0.5 * float(candidate.score)
            )

        return self._best_assignment(refs, candidates, pair_score, max_permutation_refs=7, max_permutation_candidates=10)

    @staticmethod
    def _rank_maps(candidates: list[DetectionCandidate]):
        sorted_x = sorted(candidates, key=lambda c: (c.center[0], c.center[1], -c.score))
        sorted_y = sorted(candidates, key=lambda c: (c.center[1], c.center[0], -c.score))
        ranked_x = {id(candidate): idx for idx, candidate in enumerate(sorted_x)}
        ranked_y = {id(candidate): idx for idx, candidate in enumerate(sorted_y)}
        return ranked_x, ranked_y

    @staticmethod
    def spatial_score(
        ref: VisualReference,
        candidate: DetectionCandidate,
        ranked_x: dict[int, int],
        ranked_y: dict[int, int],
        image_width: int,
        image_height: int,
    ) -> float:
        spatial = ref.spatial
        if not spatial:
            return 0.5
        cx, cy = candidate.center
        n_x = max(1, len(ranked_x) - 1)
        n_y = max(1, len(ranked_y) - 1)
        rank_x = ranked_x.get(id(candidate), 0)
        rank_y = ranked_y.get(id(candidate), 0)

        if spatial == "left":
            return 1.0 - (rank_x / n_x if n_x else 0.0)
        if spatial == "right":
            return rank_x / n_x if n_x else 0.0
        if spatial in {"middle", "center"}:
            if len(ranked_x) >= 3:
                middle_rank = (len(ranked_x) - 1) / 2.0
                return 1.0 - min(1.0, abs(rank_x - middle_rank) / max(1.0, middle_rank))
            return 1.0 - min(1.0, abs(cx - image_width / 2.0) / max(1.0, image_width / 2.0))
        if spatial in {"top", "upper", "front"}:
            return 1.0 - (rank_y / n_y if n_y else 0.0)
        if spatial in {"bottom", "lower", "back"}:
            return rank_y / n_y if n_y else 0.0
        return 0.5

    @staticmethod
    def _best_assignment(
        refs: list[VisualReference],
        candidates: list[DetectionCandidate],
        pair_score,
        *,
        max_permutation_refs: int,
        max_permutation_candidates: int,
    ) -> list[AssignedDetection]:
        max_refs = min(len(refs), len(candidates))
        if max_refs <= 0:
            return []

        best_assignment = None
        best_score = float("-inf")
        candidate_indices = list(range(len(candidates)))

        if len(refs) <= max_permutation_refs and len(candidates) <= max_permutation_candidates:
            for perm in itertools.permutations(candidate_indices, max_refs):
                total = 0.0
                valid = True
                for ref_idx in range(max_refs):
                    score = float(pair_score(refs[ref_idx], candidates[perm[ref_idx]]))
                    if not np.isfinite(score):
                        valid = False
                        break
                    total += score
                if valid and total > best_score:
                    best_score = total
                    best_assignment = list(perm)
        else:
            remaining = list(candidates)
            best_assignment = []
            for ref in refs[:max_refs]:
                scored = [
                    (float(pair_score(ref, candidate)), candidate)
                    for candidate in remaining
                ]
                scored = [(score, candidate) for score, candidate in scored if np.isfinite(score)]
                if not scored:
                    continue
                _score, chosen = max(scored, key=lambda item: item[0])
                best_assignment.append(candidates.index(chosen))
                remaining.remove(chosen)

        assignments: list[AssignedDetection] = []
        used_candidate_ids = set()
        for ref_idx, candidate_idx in enumerate(best_assignment or []):
            if ref_idx >= len(refs):
                break
            candidate = candidates[candidate_idx]
            if id(candidate) in used_candidate_ids:
                continue
            score = float(pair_score(refs[ref_idx], candidate))
            if not np.isfinite(score):
                continue
            used_candidate_ids.add(id(candidate))
            assignments.append(AssignedDetection(refs[ref_idx], candidate, score))
        return assignments
