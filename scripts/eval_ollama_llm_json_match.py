#!/usr/bin/env python3
"""Evaluate Ollama models against extracted llm_input/llm_output prompt pairs.

This script reads llm_input_###.txt and llm_output_###.txt pairs, runs each input
through each requested Ollama model, parses JSON from model output, and compares
the parsed JSON to the expected parsed JSON from llm_output.
"""

from __future__ import annotations

import argparse
import difflib
import glob
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


DEFAULT_MODELS = [
    # Small (~4-7B)
    "qwen3.5:4b",
    "deepseek-r1:7b",
    "gemma3:4b",
    # Medium (~9-14B)
    "qwen3.5:9b",
    "deepseek-r1:14b",
    "gemma3:12b",
    # Large (~26-32B)
    "qwen3.5:27b",
    "deepseek-r1:32b",
    "gemma3:27b",
    "qwen3.6:27b",
]


@dataclass(frozen=True)
class CasePair:
    case_id: str
    input_path: Path
    expected_path: Path


@dataclass
class EvalResult:
    model: str
    case_id: str
    status: str
    error: str | None
    elapsed_sec: float
    actual_raw_path: Path | None
    actual_json_path: Path | None
    expected_json_path: Path
    diff_path: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Ollama models with llm_input/llm_output pairs and compare "
            "JSON outputs by structure."
        )
    )
    parser.add_argument(
        "--input-dir",
        default="prompt_extract",
        help="Directory containing llm_input_###.txt and llm_output_###.txt files.",
    )
    parser.add_argument(
        "--output-dir",
        default="ollama_eval_results",
        help="Directory where evaluation artifacts and summary are written.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Ollama model names to evaluate.",
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:11434/api/chat",
        help="Ollama chat API endpoint.",
    )
    parser.add_argument(
        "--pull-endpoint",
        default="",
        help=(
            "Optional Ollama pull endpoint. Defaults to <host>/api/pull derived "
            "from --endpoint."
        ),
    )
    parser.add_argument(
        "--skip-pull",
        action="store_true",
        help="Skip pulling models before evaluation.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-request timeout in seconds.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature passed to Ollama options.",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=8192,
        help="Ollama context window size (options.num_ctx) applied uniformly to all models.",
    )
    parser.add_argument(
        "--num-predict",
        type=int,
        default=2048,
        help="Ollama max generation tokens (options.num_predict) applied uniformly to all models.",
    )
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--thinking",
        dest="thinking",
        action="store_true",
        help="Enable Ollama thinking mode during evaluation.",
    )
    thinking_group.add_argument(
        "--no-thinking",
        dest="thinking",
        action="store_false",
        help="Disable Ollama thinking mode during evaluation (default).",
    )
    parser.set_defaults(thinking=False)
    parser.add_argument(
        "--manifest",
        default="",
        help=(
            "Optional manifest TSV path produced by extract_vlm_llm_io.sh. "
            "If provided, llm file pairing is read from the manifest."
        ),
    )
    return parser.parse_args()


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def parse_json_from_text(text: str) -> Any:
    """Parse exact or embedded JSON from text.

    Tries direct JSON parse first. If that fails, scans for the first JSON object
    or array and decodes from there.
    """

    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        candidate = text[idx:].lstrip()
        try:
            value, end = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        trailing = candidate[end:].strip()
        if trailing:
            # Allow trailing markdown fences or comments only if no more JSON-like
            # content follows.
            if re.search(r"[\[{]", trailing):
                continue
        return value

    raise ValueError("No parseable JSON object/array found in text.")


def discover_pairs_from_glob(input_dir: Path) -> list[CasePair]:
    pairs: list[CasePair] = []
    for input_file in sorted(glob.glob(str(input_dir / "llm_input_*.txt"))):
        input_path = Path(input_file)
        case_id = input_path.stem.replace("llm_input_", "")
        expected_path = input_dir / f"llm_output_{case_id}.txt"
        if expected_path.exists():
            pairs.append(CasePair(case_id=case_id, input_path=input_path, expected_path=expected_path))
    return pairs


def discover_pairs_from_manifest(manifest_path: Path, input_dir: Path) -> list[CasePair]:
    lines = read_text(manifest_path).splitlines()
    if not lines:
        return []

    header = lines[0].split("\t")
    col_idx = {name: i for i, name in enumerate(header)}
    required = {"index", "llm_input", "llm_output"}
    if not required.issubset(col_idx):
        raise ValueError(f"Manifest missing required columns {sorted(required)}: {manifest_path}")

    pairs: list[CasePair] = []
    for row in lines[1:]:
        if not row.strip():
            continue
        cols = row.split("\t")
        case_id = cols[col_idx["index"]].strip().zfill(3)
        llm_input_rel = cols[col_idx["llm_input"]].strip()
        llm_output_rel = cols[col_idx["llm_output"]].strip()
        input_path = input_dir / llm_input_rel
        expected_path = input_dir / llm_output_rel
        if input_path.exists() and expected_path.exists():
            pairs.append(CasePair(case_id=case_id, input_path=input_path, expected_path=expected_path))
    return pairs


def call_ollama_chat(
    endpoint: str,
    model: str,
    prompt: str,
    timeout: float,
    temperature: float,
    num_ctx: int,
    num_predict: int,
    thinking: bool,
) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": thinking,
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        },
    }
    # Structured output and reasoning are usually mutually exclusive in Ollama.
    if not thinking:
        payload["format"] = "json"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")

    parsed = json.loads(body)
    message = parsed.get("message", {})
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError(f"Ollama response missing message.content string: {body[:500]}")
    return content


def default_pull_endpoint(chat_endpoint: str) -> str:
    if chat_endpoint.endswith("/api/chat"):
        return chat_endpoint[: -len("/api/chat")] + "/api/pull"
    return chat_endpoint.rstrip("/") + "/api/pull"


def pull_ollama_model(endpoint: str, model: str, timeout: float) -> None:
    payload = {
        "name": model,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")

    # Validate response is JSON and does not contain an explicit error.
    parsed = json.loads(body)
    if isinstance(parsed, dict) and parsed.get("error"):
        raise ValueError(f"Ollama pull error for model {model}: {parsed['error']}")


def summarize(results: Iterable[EvalResult]) -> tuple[int, int, int]:
    total = 0
    passed = 0
    failed = 0
    for r in results:
        total += 1
        if r.status == "PASS":
            passed += 1
        else:
            failed += 1
    return total, passed, failed


def main() -> int:
    args = parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists():
        print(f"Input directory not found: {input_dir}", file=sys.stderr)
        return 2

    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        if not manifest_path.exists():
            print(f"Manifest not found: {manifest_path}", file=sys.stderr)
            return 2
        pairs = discover_pairs_from_manifest(manifest_path, input_dir)
    else:
        pairs = discover_pairs_from_glob(input_dir)

    if not pairs:
        print(
            f"No llm_input/llm_output pairs found in {input_dir}. "
            "Expected files named llm_input_###.txt and llm_output_###.txt.",
            file=sys.stderr,
        )
        return 2

    if args.num_ctx <= 0:
        print("--num-ctx must be a positive integer.", file=sys.stderr)
        return 2
    if args.num_predict == 0 or args.num_predict < -1:
        print("--num-predict must be -1 (unlimited) or a positive integer.", file=sys.stderr)
        return 2

    pull_endpoint = args.pull_endpoint or default_pull_endpoint(args.endpoint)

    if not args.skip_pull:
        print("Pulling models before evaluation...")
        for model in args.models:
            print(f"  pulling: {model}")
            try:
                pull_ollama_model(
                    endpoint=pull_endpoint,
                    model=model,
                    timeout=args.timeout,
                )
            except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
                print(f"Failed to pull model '{model}': {exc}", file=sys.stderr)
                return 2

    summary_rows = [
        "model\tcase_id\tstatus\telapsed_sec\terror\tactual_raw\tactual_json\texpected_json\tdiff"
    ]
    results: list[EvalResult] = []

    for model in args.models:
        model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
        model_dir = output_dir / model_slug
        model_dir.mkdir(parents=True, exist_ok=True)

        print(f"Evaluating model: {model}")

        for pair in pairs:
            case_dir = model_dir / f"case_{pair.case_id}"
            case_dir.mkdir(parents=True, exist_ok=True)

            expected_json_path = case_dir / "expected.json"
            actual_raw_path = case_dir / "actual_raw.txt"
            actual_json_path = case_dir / "actual.json"
            diff_path = case_dir / "diff.txt"

            error_msg: str | None = None
            status = "FAIL"
            start = time.time()

            try:
                prompt_text = read_text(pair.input_path)
                expected_text = read_text(pair.expected_path)

                expected_json = parse_json_from_text(expected_text)
                write_text(expected_json_path, canonical_json(expected_json) + "\n")

                actual_raw = call_ollama_chat(
                    endpoint=args.endpoint,
                    model=model,
                    prompt=prompt_text,
                    timeout=args.timeout,
                    temperature=args.temperature,
                    num_ctx=args.num_ctx,
                    num_predict=args.num_predict,
                    thinking=args.thinking,
                )
                write_text(actual_raw_path, actual_raw)

                actual_json = parse_json_from_text(actual_raw)
                write_text(actual_json_path, canonical_json(actual_json) + "\n")

                if actual_json == expected_json:
                    status = "PASS"
                    if diff_path.exists():
                        diff_path.unlink()
                else:
                    status = "FAIL"
                    diff_lines = difflib.unified_diff(
                        canonical_json(expected_json).splitlines(),
                        canonical_json(actual_json).splitlines(),
                        fromfile="expected",
                        tofile="actual",
                        lineterm="",
                    )
                    write_text(diff_path, "\n".join(diff_lines) + "\n")
            except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
                error_msg = str(exc)
                status = "ERROR"

            elapsed = time.time() - start
            result = EvalResult(
                model=model,
                case_id=pair.case_id,
                status=status,
                error=error_msg,
                elapsed_sec=elapsed,
                actual_raw_path=actual_raw_path if actual_raw_path.exists() else None,
                actual_json_path=actual_json_path if actual_json_path.exists() else None,
                expected_json_path=expected_json_path,
                diff_path=diff_path if diff_path.exists() else None,
            )
            results.append(result)

            summary_rows.append(
                "\t".join(
                    [
                        result.model,
                        result.case_id,
                        result.status,
                        f"{result.elapsed_sec:.3f}",
                        (result.error or "").replace("\t", " ").replace("\n", " "),
                        str(result.actual_raw_path or ""),
                        str(result.actual_json_path or ""),
                        str(result.expected_json_path),
                        str(result.diff_path or ""),
                    ]
                )
            )

            if result.status == "PASS":
                print(f"  case {pair.case_id}: PASS ({elapsed:.2f}s)")
            else:
                print(f"  case {pair.case_id}: {result.status} ({elapsed:.2f}s)")
                if result.error:
                    print(f"    error: {result.error}")

    summary_path = output_dir / "summary.tsv"
    write_text(summary_path, "\n".join(summary_rows) + "\n")

    total, passed, failed = summarize(results)
    print("\nEvaluation complete")
    print(f"  total:  {total}")
    print(f"  pass:   {passed}")
    print(f"  fail:   {failed}")
    print(f"  report: {summary_path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
