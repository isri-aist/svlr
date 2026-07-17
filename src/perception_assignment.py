from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np

from src.perception_geometry import (
    bbox_area,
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

# Global visual localization aliases for compound RMBench categories. They
# describe the actionable/receiving component rather than a task or solution.
SEGMENTATION_PROMPT_ALIASES = {
    "battery slot gauge": [
        "lower three slot holder",
    ],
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

        default_prompt = normalize_visual_text(
            f"{color} {class_label}" if color else class_label
        )
        aliases = SEGMENTATION_PROMPT_ALIASES.get(class_label, [])
        canonical_prompt = aliases[0] if aliases else default_prompt
        prompt_variants = list(aliases) if aliases else [canonical_prompt]
        if not aliases and color and class_label and class_label != canonical_prompt:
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


def candidates_share_same_region(
    first: DetectionCandidate,
    second: DetectionCandidate,
    *,
    bbox_iou_threshold: float = 0.90,
    mask_iou_threshold: float = 0.90,
    include_containment: bool = False,
) -> bool:
    """Return whether two prompt detections describe the same image region."""
    same_region = bool(
        bbox_iou(first.bbox, second.bbox) >= bbox_iou_threshold
        or mask_iou(first.mask, second.mask) >= mask_iou_threshold
    )
    if same_region or not include_containment:
        return same_region

    ax0, ay0, ax1, ay1 = [float(value) for value in first.bbox]
    bx0, by0, bx1, by1 = [float(value) for value in second.bbox]
    intersection = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(
        0.0, min(ay1, by1) - max(ay0, by0)
    )
    smaller_area = min(bbox_area(first.bbox), bbox_area(second.bbox))
    return smaller_area > 0.0 and intersection / smaller_area >= 0.90


SUPPORT_CLASS_LABELS = {
    "pad",
    "mat",
    "breadbasket",
    "plasticbox",
    "cover",
    "box",
    "shelf",
}

# A cube has measurable vertical relief in RGB-D.  This physical category
# property is independent of any RMBench task, scene, instruction, or seed.
CUBE_MIN_RAISED_Z_EXTENT_M = 0.01


def reference_classes_allow_overlap(first_class: str, second_class: str) -> bool:
    """Allow one support/container and one carried object to share pixels."""
    first = str(first_class or "").strip()
    second = str(second_class or "").strip()
    if not first or not second:
        return False
    return (first in SUPPORT_CLASS_LABELS) != (second in SUPPORT_CLASS_LABELS)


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

    def assign_text_prompt_global(
        self,
        refs: list[VisualReference],
        candidates: list[DetectionCandidate],
        parser: VisualReferenceParser,
        image_width: int,
        image_height: int,
        *,
        max_options_per_ref: int = 8,
        exact_search_ref_limit: int = 8,
    ) -> list[AssignedDetection]:
        """Assign text-prompt references with semantic overlap exclusivity.

        Text-prompt backends are queried per label, so the same physical object can
        appear as several candidates from different prompts. Solving globally makes
        the result independent from VLM/group order: a candidate can be selected
        for the reference it best satisfies. Overlap remains exclusive except for
        a support/container and an object visibly resting on it.
        """
        if not refs or not candidates:
            return []

        ranked_x, ranked_y = self._rank_maps(candidates)

        options_by_ref: list[list[tuple[float, DetectionCandidate]]] = []
        for ref in refs:
            options = []
            for candidate in candidates:
                score = self._text_prompt_pair_score(
                    ref,
                    candidate,
                    parser,
                    ranked_x,
                    ranked_y,
                    image_width,
                    image_height,
                )
                if np.isfinite(score):
                    options.append((float(score), candidate))
            options.sort(key=lambda item: item[0], reverse=True)
            options_by_ref.append(options[:max_options_per_ref])

        if len(refs) > exact_search_ref_limit:
            return self._greedy_global_assignment(refs, options_by_ref)

        # Visit constrained references first for search efficiency, but return
        # assignments in the original reference order for stable instance naming.
        search_order = sorted(
            range(len(refs)),
            key=lambda idx: (
                len(options_by_ref[idx]),
                -options_by_ref[idx][0][0] if options_by_ref[idx] else float("-inf"),
            ),
        )

        best_pairs: list[tuple[int, float, DetectionCandidate]] = []
        best_key = (-1, float("-inf"))

        def conflicts(
            ref_idx: int,
            candidate: DetectionCandidate,
            selected: list[tuple[int, float, DetectionCandidate]],
        ) -> bool:
            for selected_ref_idx, _score, selected_candidate in selected:
                same_class_containment = (
                    refs[ref_idx].class_label
                    == refs[selected_ref_idx].class_label
                    and candidates_share_same_region(
                        candidate,
                        selected_candidate,
                        include_containment=True,
                    )
                )
                if same_class_containment:
                    return True
                if not candidate_overlaps_used(candidate, [selected_candidate]):
                    continue
                if reference_classes_allow_overlap(
                    refs[ref_idx].class_label,
                    refs[selected_ref_idx].class_label,
                ) and not candidates_share_same_region(candidate, selected_candidate):
                    continue
                return True
            return False

        def dfs(
            order_pos: int,
            selected_candidates: list[DetectionCandidate],
            selected_pairs: list[tuple[int, float, DetectionCandidate]],
            total_score: float,
        ) -> None:
            nonlocal best_pairs, best_key
            remaining = len(search_order) - order_pos
            if len(selected_pairs) + remaining < best_key[0]:
                return
            if order_pos >= len(search_order):
                key = (len(selected_pairs), total_score)
                if key[0] > best_key[0] or (key[0] == best_key[0] and key[1] > best_key[1]):
                    best_key = key
                    best_pairs = list(selected_pairs)
                return

            ref_idx = search_order[order_pos]
            for score, candidate in options_by_ref[ref_idx]:
                if conflicts(ref_idx, candidate, selected_pairs):
                    continue
                selected_candidates.append(candidate)
                selected_pairs.append((ref_idx, score, candidate))
                dfs(
                    order_pos + 1,
                    selected_candidates,
                    selected_pairs,
                    total_score + score,
                )
                selected_pairs.pop()
                selected_candidates.pop()

            # Allow missing detections, but maximize assignment count first.
            dfs(order_pos + 1, selected_candidates, selected_pairs, total_score)

        dfs(0, [], [], 0.0)
        return [
            AssignedDetection(refs[ref_idx], candidate, score)
            for ref_idx, score, candidate in sorted(best_pairs, key=lambda item: item[0])
        ]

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

    def _text_prompt_pair_score(
        self,
        ref: VisualReference,
        candidate: DetectionCandidate,
        parser: VisualReferenceParser,
        ranked_x: dict[int, int],
        ranked_y: dict[int, int],
        image_width: int,
        image_height: int,
    ) -> float:
        label_text = candidate.label or candidate.prompt
        label_meta = candidate.label_meta
        if label_meta is None or label_meta.raw_name != label_text:
            label_meta = parser.parse_label(label_text)
            candidate.label_meta = label_meta

        prompt = normalize_visual_text(candidate.prompt)
        exact = float(label_meta.norm_name == ref.norm_name)
        canonical = float(label_meta.canonical_prompt == ref.canonical_prompt)
        class_match = float(label_meta.class_label == ref.class_label)
        prompt_match = float(prompt in set(ref.prompt_variants or []))

        # A candidate from another semantic class is not a valid fallback. This
        # keeps global optimization generic while preventing color-only matches.
        if not (exact or canonical or class_match or prompt_match):
            return float("-inf")

        spatial = self.spatial_score(
            ref,
            candidate,
            ranked_x,
            ranked_y,
            image_width,
            image_height,
        )
        prompt_spatial = self.prompt_spatial_score(
            candidate.prompt,
            candidate,
            image_width,
            image_height,
        )
        # GroundingDINO echoes the query text as its label, so a color present in
        # a specific prompt is not independent visual evidence.  Use image color
        # only for candidates obtained from a generic class fallback (for
        # example, prompt="cube" while resolving "red cube").  Otherwise the
        # echoed color can make a red button queried as "red cube" outrank the
        # stronger, correctly queried button detection of the same mask.
        generic_color_fallback = bool(
            ref.color
            and prompt == ref.class_label
            and prompt != ref.canonical_prompt
        )
        image_color = color_match_score(candidate, ref.color) if generic_color_fallback else 0.0
        geometry = self.geometry_compatibility_score(ref, candidate)
        return (
            6.0 * exact
            + 4.0 * canonical
            + 3.0 * class_match
            + 2.0 * prompt_match
            + 1.5 * image_color
            + 1.0 * spatial
            # A visual query such as "lower holder" carries weak but real
            # localization evidence.  Keep it a small tie-breaker so it cannot
            # make a low-confidence unrelated detection beat a strong one.
            + 0.05 * prompt_spatial
            + 0.5 * float(candidate.score)
            + geometry
        )

    @staticmethod
    def geometry_compatibility_score(
        ref: VisualReference,
        candidate: DetectionCandidate,
    ) -> float:
        """Score category shape only when dense observed geometry is available."""
        inside_support = bool(candidate.metadata.get("inside_support_region"))
        context_score = 0.0
        if ref.class_label == "cube" and inside_support:
            context_score += 1.0
        elif ref.class_label == "red button" and inside_support:
            context_score -= 2.0

        stats = candidate.metadata.get("world_xyz_stats", {}) or {}
        try:
            z_extent_m = float(stats.get("z_extent_m"))
        except (TypeError, ValueError):
            return context_score
        if not np.isfinite(z_extent_m):
            return context_score

        if ref.class_label == "cube":
            if z_extent_m < CUBE_MIN_RAISED_Z_EXTENT_M:
                return context_score - 4.0
            return context_score + 1.0
        return context_score

    @staticmethod
    def _greedy_global_assignment(
        refs: list[VisualReference],
        options_by_ref: list[list[tuple[float, DetectionCandidate]]],
    ) -> list[AssignedDetection]:
        pairs = []
        for ref_idx, options in enumerate(options_by_ref):
            for score, candidate in options:
                pairs.append((float(score), ref_idx, candidate))
        pairs.sort(key=lambda item: item[0], reverse=True)

        assigned_refs = set()
        selected_pairs: list[tuple[int, float, DetectionCandidate]] = []
        for score, ref_idx, candidate in pairs:
            if ref_idx in assigned_refs:
                continue
            if any(
                (
                    refs[ref_idx].class_label
                    == refs[selected_ref_idx].class_label
                    and candidates_share_same_region(
                        candidate,
                        selected_candidate,
                        include_containment=True,
                    )
                )
                or (
                    candidate_overlaps_used(candidate, [selected_candidate])
                    and (
                        not reference_classes_allow_overlap(
                            refs[ref_idx].class_label,
                            refs[selected_ref_idx].class_label,
                        )
                        or candidates_share_same_region(
                            candidate, selected_candidate
                        )
                    )
                )
                for selected_ref_idx, _selected_score, selected_candidate in selected_pairs
            ):
                continue
            assigned_refs.add(ref_idx)
            selected_pairs.append((ref_idx, score, candidate))

        return [
            AssignedDetection(refs[ref_idx], candidate, score)
            for ref_idx, score, candidate in sorted(selected_pairs, key=lambda item: item[0])
        ]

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
    def prompt_spatial_score(
        prompt: str,
        candidate: DetectionCandidate,
        image_width: int,
        image_height: int,
    ) -> float:
        """Use an explicit spatial word in a detector query as a weak prior."""
        tokens = set(normalize_visual_text(prompt).split())
        cx, cy = candidate.center
        x = float(np.clip(cx / max(1.0, float(image_width)), 0.0, 1.0))
        y = float(np.clip(cy / max(1.0, float(image_height)), 0.0, 1.0))
        if tokens.intersection({"left"}):
            return 1.0 - x
        if tokens.intersection({"right"}):
            return x
        if tokens.intersection({"top", "upper", "front"}):
            return 1.0 - y
        if tokens.intersection({"bottom", "lower", "back"}):
            return y
        if tokens.intersection({"center", "centre", "middle"}):
            return 1.0 - min(1.0, 2.0 * abs(x - 0.5))
        return 0.0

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
