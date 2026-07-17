#!/usr/bin/env python3
"""Replay a global visual inventory prompt on captured clean scene images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from replay_candidate_vlm import encode_image, parse_labels, request_labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=90.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    prompt = args.prompt_file.read_text(encoding="utf-8")
    summary_path = args.output_dir / "summary.jsonl"

    with summary_path.open("w", encoding="utf-8") as summary:
        for episode in sorted(args.run_dir.glob("episode_*")):
            if not episode.is_dir():
                continue
            output_episode = args.output_dir / episode.name
            output_episode.mkdir()
            (output_episode / "prompt.txt").write_text(prompt, encoding="utf-8")
            image_b64 = encode_image(episode / "vlm_input.png")
            for repeat in range(args.repeats):
                raw, elapsed = request_labels(
                    url="http://127.0.0.1:11434/api/generate",
                    model=args.model,
                    prompt=prompt,
                    image_b64=image_b64,
                    seed=args.seed,
                    timeout=args.timeout,
                )
                labels = parse_labels(raw)
                record = {
                    "episode": episode.name,
                    "repeat": repeat,
                    "model": args.model,
                    "labels": labels,
                    "elapsed_seconds": elapsed,
                    "raw": raw,
                }
                (output_episode / f"repeat_{repeat:02d}.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                summary.write(json.dumps(record) + "\n")
                summary.flush()
                print(
                    f"{episode.name} repeat={repeat} seconds={elapsed:.3f} "
                    f"labels={labels}"
                )
    print(f"Saved scene replay to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
