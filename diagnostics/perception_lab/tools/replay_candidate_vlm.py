#!/usr/bin/env python3
"""Replay candidate-sheet classification without starting SVLR or RMBench.

This laboratory tool intentionally does not import the production perception
pipeline.  It sends the already captured candidate sheets to Ollama and keeps
every raw response so prompt/model variants can be compared on identical
images.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434/api/generate")
    parser.add_argument("--timeout", type=float, default=90.0)
    return parser.parse_args()


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def parse_labels(raw: str) -> list[str]:
    payload = json.loads(raw)
    labels = payload.get("objects")
    if not isinstance(labels, list) or not all(isinstance(item, str) for item in labels):
        raise ValueError("response must contain a string list under 'objects'")
    return labels


def request_labels(
    *,
    url: str,
    model: str,
    prompt: str,
    image_b64: str | list[str],
    seed: int,
    timeout: float,
    think: bool = False,
) -> tuple[str, float]:
    schema = {
        "type": "object",
        "properties": {
            "objects": {"type": "array", "items": {"type": "string"}}
        },
        "required": ["objects"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64] if isinstance(image_b64, str) else list(image_b64),
        "stream": False,
        "keep_alive": 0,
        "think": bool(think),
        "format": schema,
        "options": {
            "temperature": 0.0,
            "seed": seed,
            "num_ctx": 8192,
            "num_predict": 256,
        },
    }
    started = time.perf_counter()
    response = requests.post(url, json=payload, timeout=(10.0, timeout))
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    data = response.json()
    raw = str(data.get("response") or data.get("thinking") or "").strip()
    return raw, elapsed


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be positive")

    template = args.prompt_file.read_text(encoding="utf-8")
    episodes = sorted(path for path in args.run_dir.glob("episode_*") if path.is_dir())
    if not episodes:
        raise FileNotFoundError(f"no episode_* directories under {args.run_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary_path = args.output_dir / "summary.jsonl"

    with summary_path.open("w", encoding="utf-8") as summary:
        for episode in episodes:
            sheet_path = episode / "candidate_vlm_input.png"
            captured_labels_path = episode / "candidate_vlm_parsed.json"
            if not sheet_path.exists() or not captured_labels_path.exists():
                raise FileNotFoundError(f"incomplete candidate capture: {episode}")

            captured_labels = json.loads(captured_labels_path.read_text(encoding="utf-8"))
            candidate_count = len(captured_labels)
            prompt = template.replace("{candidate_count}", str(candidate_count))
            image_b64 = encode_image(sheet_path)
            episode_output = args.output_dir / episode.name
            episode_output.mkdir()
            (episode_output / "prompt.txt").write_text(prompt, encoding="utf-8")

            for repeat in range(args.repeats):
                raw = ""
                labels: list[str] = []
                error = None
                elapsed = 0.0
                try:
                    raw, elapsed = request_labels(
                        url=args.ollama_url,
                        model=args.model,
                        prompt=prompt,
                        image_b64=image_b64,
                        seed=args.seed,
                        timeout=args.timeout,
                    )
                    labels = parse_labels(raw)
                    if len(labels) != candidate_count:
                        raise ValueError(
                            f"expected {candidate_count} labels, received {len(labels)}"
                        )
                except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
                    error = str(exc)

                record = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "episode": episode.name,
                    "repeat": repeat,
                    "model": args.model,
                    "generation_seed": args.seed,
                    "elapsed_seconds": elapsed,
                    "valid": error is None,
                    "labels": labels,
                    "raw": raw,
                    "error": error,
                }
                (episode_output / f"repeat_{repeat:02d}.json").write_text(
                    json.dumps(record, indent=2) + "\n", encoding="utf-8"
                )
                summary.write(json.dumps(record) + "\n")
                summary.flush()
                print(
                    f"{episode.name} repeat={repeat} valid={error is None} "
                    f"seconds={elapsed:.3f} labels={labels}"
                )

    print(f"Saved replay results to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
