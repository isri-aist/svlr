#!/usr/bin/env python3
"""Classify saved contextual candidates alongside their full-scene capture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from replay_candidate_vlm import encode_image, parse_labels, request_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-run-dir", type=Path, required=True)
    parser.add_argument("--context-run-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--episode-glob", default="episode_*")
    parser.add_argument("--think", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    template = args.prompt_file.read_text(encoding="utf-8")

    summary_path = args.output_dir / "summary.jsonl"
    with summary_path.open("w", encoding="utf-8") as summary:
        for capture_episode in sorted(args.capture_run_dir.glob(args.episode_glob)):
            if not capture_episode.is_dir():
                continue
            context_episode = args.context_run_dir / capture_episode.name
            candidates = json.loads(
                (context_episode / "candidates.json").read_text(encoding="utf-8")
            )
            initial_inventory = json.loads(
                (capture_episode / "initial_vlm_parsed.json").read_text(encoding="utf-8")
            )
            geometry_lines = []
            contained_by: dict[int, list[int]] = {
                index: [] for index in range(len(candidates))
            }
            for outer_index, candidate in enumerate(candidates):
                for inner_index in candidate.get("excluded_inner_candidate_indices", []):
                    contained_by.setdefault(int(inner_index), []).append(outer_index)
            for index, candidate in enumerate(candidates, start=1):
                x0, y0, x1, y1 = [float(value) for value in candidate["bbox"]]
                contains = [
                    int(value) + 1
                    for value in candidate.get("excluded_inner_candidate_indices", [])
                ]
                inside = [value + 1 for value in contained_by.get(index - 1, [])]
                geometry_lines.append(
                    f"row {index}: bbox_width_px={x1 - x0:.1f}, "
                    f"bbox_height_px={y1 - y0:.1f}, "
                    f"contains_rows={contains or 'none'}, "
                    f"contained_in_rows={inside or 'none'}"
                )
            prompt = template.replace("{candidate_count}", str(len(candidates))).replace(
                "{initial_inventory}", json.dumps(initial_inventory)
            ).replace("{candidate_geometry}", "\n".join(geometry_lines))
            output_episode = args.output_dir / capture_episode.name
            output_episode.mkdir()
            (output_episode / "prompt.txt").write_text(prompt, encoding="utf-8")
            images = [
                encode_image(capture_episode / "vlm_input.png"),
                encode_image(context_episode / "context_candidate_sheet.png"),
            ]

            for repeat in range(args.repeats):
                raw, elapsed = request_labels(
                    url="http://127.0.0.1:11434/api/generate",
                    model=args.model,
                    prompt=prompt,
                    image_b64=images,
                    seed=args.seed,
                    timeout=args.timeout,
                    think=args.think,
                )
                labels = parse_labels(raw)
                record = {
                    "episode": capture_episode.name,
                    "repeat": repeat,
                    "model": args.model,
                    "initial_inventory": initial_inventory,
                    "candidate_count": len(candidates),
                    "labels": labels,
                    "valid": len(labels) == len(candidates),
                    "elapsed_seconds": elapsed,
                    "raw": raw,
                }
                (output_episode / f"repeat_{repeat:02d}.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                summary.write(json.dumps(record) + "\n")
                summary.flush()
                print(
                    f"{capture_episode.name} repeat={repeat} seconds={elapsed:.3f} "
                    f"labels={labels}"
                )
    print(f"Saved contextual classification to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
