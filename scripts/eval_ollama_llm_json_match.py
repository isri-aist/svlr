#!/usr/bin/env python3
"""Evaluate Ollama models against extracted llm_input/llm_output prompt pairs.

This script reads llm_input_###.txt and llm_output_###.txt pairs, runs each input
through each requested Ollama model, and compares the answer to the expected
llm_output.

How the two answers are compared is set by --match-mode. The default,
"deployment", sends both of them through the same path the robot takes -- the
resolver in src/action.py, on the scene reconstructed from the llm_input prompt
-- and compares the plans that come out, because that is what decides whether
the robot does the right thing. See scripts/llm_deployment_match.py.

A case whose answer is already on disk is scored again from that file instead of
being generated a second time, so changing how answers are scored costs no model
time. Pass --regenerate to force fresh generation.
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

# The repo root has to be importable for "deployment" mode, which runs the real
# src/action.py resolver. Inserted here so the script keeps working when it is
# launched as "python scripts/eval_ollama_llm_json_match.py".
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.llm_sentence_match import build_vocabulary, plans_match

# Imported lazily inside main(): "deployment" mode pulls in torch and the
# sentence-similarity model through src/action.py, which the lighter
# "sentence"/"exact" modes must not require.
DeploymentReplay = None
compare_answers = None


def load_deployment_matcher() -> None:
    """Import the deployment replay path, used by --match-mode deployment."""

    global DeploymentReplay, compare_answers
    if DeploymentReplay is not None:
        return
    try:
        from scripts.llm_deployment_match import (
            DeploymentReplay as _DeploymentReplay,
            compare_answers as _compare_answers,
        )
    except ImportError as exc:
        # Replaying the real resolver needs the project environment (torch,
        # opencv, sentence-transformers). Say so instead of surfacing a bare
        # ModuleNotFoundError from somewhere deep in src/.
        raise SystemExit(
            f"--match-mode deployment needs the project environment: {exc}\n"
            "Run it with the pixi environment's interpreter, for example\n"
            "  .pixi/envs/default/bin/python scripts/eval_ollama_llm_json_match.py ...\n"
            "  PYTHON=.pixi/envs/default/bin/python ./scripts/eval_ollama_llm_json_match_all.sh ...\n"
            "or pick a comparison that needs nothing extra: "
            "--match-mode sentence (or exact)."
        ) from exc

    DeploymentReplay = _DeploymentReplay
    compare_answers = _compare_answers


# Mirrors LLM._action_json_schema() in src/llm.py. Duplicated rather than
# imported because src/llm.py pulls in langchain and dotenv at module level and
# this script is deliberately stdlib-only; keep the two in step.
#
# This has to be the schema and not plain format="json": "json" only requires a
# valid JSON value, which a single {"action": ..., "parameters": [...]} object
# satisfies, so the model stops after one action. Pinning type=array is what
# makes it emit the whole plan.
ACTION_ARRAY_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "action": {"type": "string"},
            "parameters": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["action", "parameters"],
        "additionalProperties": False,
    },
}


DEFAULT_MODELS = [
    # Small (~4-7B)
    "qwen3.5:4b",
    "deepseek-r1:7b",
    "gemma4:e4b",
    # Medium (~9-14B)
    "qwen3.5:9b",
    "deepseek-r1:14b",
    "gemma4:12b",
    # Large (~26-32B)
    "qwen3.5:27b",
    "deepseek-r1:32b",
    "gemma4:26b",
    "qwen3.6:27b",
    "qwen3.8:27b",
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
    match: str
    error: str | None
    elapsed_sec: float
    actual_raw_path: Path | None
    actual_json_path: Path | None
    expected_json_path: Path
    diff_path: Path | None
    deployment_path: Path | None = None
    # "ollama" when this run generated the answer, "reused" when it was scored
    # from an answer an earlier run had already written.
    source: str = "ollama"
    done_reason: str = ""
    prompt_tokens: int = 0
    gen_tokens: int = 0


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
        "--summary-path",
        default="",
        help=(
            "Where to write the summary TSV. Defaults to <output-dir>/summary.tsv. "
            "Lets a caller that invokes this script once per (model, task) keep "
            "each run's summary instead of overwriting the previous one."
        ),
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print the resolved model list, one per line, and exit.",
    )
    parser.add_argument(
        "--response-format",
        choices=["schema", "json", "none"],
        default="schema",
        help=(
            "Ollama structured-output mode. 'schema' (default) sends the same "
            "action-array JSON schema SVLR uses in production, which is what "
            "makes a model emit the full action list; 'json' sends the loose "
            "format=json, under which a single action object is already a valid "
            "answer; 'none' sends no format constraint. Ignored with --thinking, "
            "since Ollama cannot combine a grammar with reasoning."
        ),
    )
    parser.add_argument(
        "--match-mode",
        choices=["deployment", "sentence", "exact"],
        default="deployment",
        help=(
            "How an answer is compared to the expected llm_output. "
            "'deployment' (default) replays both through the real "
            "src/action.py resolver on the scene rebuilt from the prompt and "
            "compares the resolved robot plans, which is what deployment "
            "executes; 'sentence' compares the answer JSON but accepts "
            "different wording for the same object (action_alias, spelled-out "
            "counts, plurals); 'exact' requires byte-identical JSON."
        ),
    )
    reuse_group = parser.add_mutually_exclusive_group()
    reuse_group.add_argument(
        "--reuse-existing",
        dest="reuse_existing",
        action="store_true",
        help=(
            "Score a case from the actual_raw.txt an earlier run wrote instead "
            "of asking the model again (default). Lets a whole evaluation be "
            "re-scored under a different --match-mode without touching Ollama."
        ),
    )
    reuse_group.add_argument(
        "--regenerate",
        dest="reuse_existing",
        action="store_false",
        help="Ask the model again even when an answer is already on disk.",
    )
    parser.set_defaults(reuse_existing=True)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate at most this many cases (0 = no limit).",
    )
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


# Current layout is ep###_llm_input_##.txt; bare llm_input_###.txt is the older
# flat naming and is still accepted.
LLM_INPUT_RE = re.compile(r"^(?:ep(\d+)_)?llm_input_(\d+)\.txt$")


def make_case_id(episode: int, seq: int) -> str:
    return f"{seq:03d}" if episode < 0 else f"ep{episode:03d}_{seq:02d}"


def discover_pairs_from_glob(input_dir: Path) -> list[CasePair]:
    found: list[tuple[int, int, Path, Path]] = []
    for input_file in glob.glob(str(input_dir / "*llm_input_*.txt")):
        input_path = Path(input_file)
        match = LLM_INPUT_RE.match(input_path.name)
        if not match:
            continue
        episode = int(match.group(1)) if match.group(1) is not None else -1
        seq = int(match.group(2))
        expected_path = input_path.with_name(
            input_path.name.replace("llm_input_", "llm_output_", 1)
        )
        if expected_path.exists():
            found.append((episode, seq, input_path, expected_path))

    return [
        CasePair(case_id=make_case_id(episode, seq), input_path=ip, expected_path=ep)
        for episode, seq, ip, ep in sorted(found)
    ]


def discover_pairs_from_manifest(manifest_path: Path, input_dir: Path) -> list[CasePair]:
    lines = read_text(manifest_path).splitlines()
    if not lines:
        return []

    header = lines[0].split("\t")
    col_idx = {name: i for i, name in enumerate(header)}

    if {"kind", "seq", "file"}.issubset(col_idx):
        # Current manifest: one row per block, keyed by episode + sequence.
        by_kind: dict[str, dict[tuple[int, int], Path]] = {"llm_input": {}, "llm_output": {}}
        for row in lines[1:]:
            if not row.strip():
                continue
            cols = row.split("\t")
            kind = cols[col_idx["kind"]].strip()
            if kind not in by_kind:
                continue
            raw_ep = cols[col_idx["eval_episode_id"]].strip() if "eval_episode_id" in col_idx else ""
            key = (int(raw_ep) if raw_ep else -1, int(cols[col_idx["seq"]].strip()))
            by_kind[kind][key] = input_dir / cols[col_idx["file"]].strip()

        pairs: list[CasePair] = []
        for key in sorted(by_kind["llm_input"]):
            input_path = by_kind["llm_input"][key]
            expected_path = by_kind["llm_output"].get(key)
            if expected_path is None or not input_path.exists() or not expected_path.exists():
                continue
            pairs.append(
                CasePair(
                    case_id=make_case_id(*key),
                    input_path=input_path,
                    expected_path=expected_path,
                )
            )
        return pairs

    required = {"index", "llm_input", "llm_output"}
    if not required.issubset(col_idx):
        raise ValueError(
            f"Manifest has neither the current (kind/seq/file) nor the legacy "
            f"{sorted(required)} columns: {manifest_path}"
        )

    pairs = []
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
    response_format: str = "schema",
) -> tuple[str, dict]:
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
    # Ollama applies the schema grammar from the first token, so a thinking model
    # can never open its reasoning channel. Structured output and reasoning are
    # mutually exclusive: constrain the output only when think=False, matching
    # what src/llm.py does in production.
    if not thinking and response_format != "none":
        payload["format"] = (
            ACTION_ARRAY_SCHEMA if response_format == "schema" else "json"
        )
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
    # done_reason == "length" means generation hit num_predict, so the answer --
    # or, for a reasoning model, the reasoning that precedes it -- was cut off
    # mid-stream. Without this the truncation is invisible and shows up only as
    # an unexplained parse failure.
    meta = {
        "done_reason": parsed.get("done_reason") or "",
        "prompt_tokens": parsed.get("prompt_eval_count") or 0,
        "gen_tokens": parsed.get("eval_count") or 0,
        "thinking": message.get("thinking") or "",
    }
    return content, meta


# Written next to every generated answer so a later re-score keeps the numbers
# that only the generating call could know: how long it took, how many tokens it
# used, and whether it was cut off at num_predict.
GENERATION_META_FILE = "meta.json"

EMPTY_META = {"done_reason": "", "prompt_tokens": 0, "gen_tokens": 0, "thinking": ""}


def write_generation_meta(case_dir: Path, meta: dict, elapsed_sec: float) -> None:
    write_text(
        case_dir / GENERATION_META_FILE,
        json.dumps(
            {
                "done_reason": meta.get("done_reason", ""),
                "prompt_tokens": meta.get("prompt_tokens", 0),
                "gen_tokens": meta.get("gen_tokens", 0),
                "elapsed_sec": round(float(elapsed_sec), 3),
            },
            indent=2,
        )
        + "\n",
    )


def load_existing_answer(case_dir: Path) -> tuple[str, dict, float] | None:
    """The answer an earlier run wrote for this case, or None.

    Results produced before meta.json existed are still reusable; their token
    counts and generation time simply come back as zero, which the summary's
    "source" column makes visible.
    """

    raw_path = case_dir / "actual_raw.txt"
    if not raw_path.exists():
        return None
    try:
        actual_raw = read_text(raw_path)
    except OSError:
        return None
    if not actual_raw.strip():
        return None

    meta = dict(EMPTY_META)
    elapsed = 0.0
    meta_path = case_dir / GENERATION_META_FILE
    if meta_path.exists():
        try:
            stored = json.loads(read_text(meta_path))
        except (OSError, json.JSONDecodeError):
            stored = {}
        if isinstance(stored, dict):
            meta["done_reason"] = str(stored.get("done_reason") or "")
            meta["prompt_tokens"] = int(stored.get("prompt_tokens") or 0)
            meta["gen_tokens"] = int(stored.get("gen_tokens") or 0)
            elapsed = float(stored.get("elapsed_sec") or 0.0)

    thinking_path = case_dir / "thinking.txt"
    if thinking_path.exists():
        try:
            meta["thinking"] = read_text(thinking_path)
        except OSError:
            pass
    return actual_raw, meta, elapsed


def case_directory(output_dir: Path, model: str, case_id: str) -> Path:
    model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    return output_dir / model_slug / f"case_{case_id}"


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


@dataclass
class Comparison:
    """How one answer scored against its expected llm_output."""

    # "exact", "sentence", "deployment", or "" when the answer does not match.
    kind: str
    reason: str = ""
    # Written next to the case when the deployment replay ran, so both resolved
    # plans and the resolver log can be inspected afterwards.
    report: str = ""


def compare_answers_by_mode(
    mode: str,
    *,
    actual_json: Any,
    expected_json: Any,
    prompt_text: str,
    expected_text: str,
    actual_text: str,
    replay,
) -> Comparison:
    """Compare one answer to its expectation under the requested match mode."""

    if actual_json == expected_json:
        return Comparison("exact", "identical JSON")
    if mode == "exact":
        return Comparison("", "JSON differs")

    if mode == "sentence":
        vocabulary = build_vocabulary(prompt_text)
        if plans_match(actual_json, expected_json, vocabulary):
            return Comparison("sentence", "same objects, different wording")
        return Comparison("", "different plan")

    # Deployment mode: both answers go through the real resolver. A failure to
    # rebuild the scene is raised, not swallowed -- silently falling back to a
    # weaker comparison would misreport what was measured.
    comparison = compare_answers(prompt_text, expected_text, actual_text, replay)
    return Comparison(
        "deployment" if comparison.matched else "",
        comparison.reason,
        comparison.report(),
    )


def diff_destination(
    match_kind: str,
    diff_path: Path,
    wording_diff_path: Path,
) -> Path | None:
    """Where this verdict's JSON diff belongs, or None when it has nothing to say.

    The file name has to agree with the verdict: a diff.txt sitting in a case
    directory reads as "this answer failed", so an answer that passed on the
    resolved plan gets wording_diff.txt instead, and an identical answer gets
    no diff at all.
    """

    if match_kind == "exact":
        return None
    return wording_diff_path if match_kind else diff_path


def summarize(results: Iterable[EvalResult]) -> tuple[int, int, int, int]:
    total = 0
    passed = 0
    failed = 0
    resolved = 0
    for r in results:
        total += 1
        if r.status == "PASS":
            passed += 1
            # Passed on the resolved plan rather than on the answer text.
            if r.match in ("sentence", "deployment"):
                resolved += 1
        else:
            failed += 1
    return total, passed, failed, resolved


def main() -> int:
    args = parse_args()

    if args.list_models:
        for model in args.models:
            print(model)
        return 0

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
            "Expected files named ep###_llm_input_##.txt and ep###_llm_output_##.txt.",
            file=sys.stderr,
        )
        return 2

    if args.limit < 0:
        print("--limit must be >= 0.", file=sys.stderr)
        return 2
    if args.limit:
        pairs = pairs[: args.limit]

    if args.num_ctx <= 0:
        print("--num-ctx must be a positive integer.", file=sys.stderr)
        return 2
    if args.num_predict == 0 or args.num_predict < -1:
        print("--num-predict must be -1 (unlimited) or a positive integer.", file=sys.stderr)
        return 2

    replay = None
    if args.match_mode == "deployment":
        # Fail before any model is pulled if the deployment path is unavailable.
        load_deployment_matcher()
        replay = DeploymentReplay()

    pull_endpoint = args.pull_endpoint or default_pull_endpoint(args.endpoint)

    # A model whose every answer is already on disk is never called, so pulling
    # it would download gigabytes for nothing.
    def needs_generation(model: str) -> bool:
        if not args.reuse_existing:
            return True
        return any(
            load_existing_answer(case_directory(output_dir, model, pair.case_id)) is None
            for pair in pairs
        )

    models_to_pull = [model for model in args.models if needs_generation(model)]
    if args.reuse_existing and len(models_to_pull) < len(args.models):
        skipped = len(args.models) - len(models_to_pull)
        print(f"Reusing answers already on disk for {skipped} of {len(args.models)} model(s).")

    if not args.skip_pull and models_to_pull:
        print("Pulling models before evaluation...")
        for model in models_to_pull:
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
        "model\tcase_id\tstatus\tmatch\tsource\telapsed_sec\tdone_reason\tprompt_tokens"
        "\tgen_tokens\terror\tactual_raw\tactual_json\texpected_json\tdiff\tdeployment"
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
            # diff.txt only ever exists for an answer that failed. One that
            # passed on the resolved plan while its JSON text differed gets
            # wording_diff.txt, so the file name never contradicts the verdict.
            diff_path = case_dir / "diff.txt"
            wording_diff_path = case_dir / "wording_diff.txt"
            thinking_path = case_dir / "thinking.txt"
            deployment_path = case_dir / "deployment.txt"

            error_msg: str | None = None
            status = "FAIL"
            match_kind = ""
            meta = dict(EMPTY_META)
            source = "ollama"
            reused_elapsed = 0.0
            start = time.time()

            try:
                prompt_text = read_text(pair.input_path)
                expected_text = read_text(pair.expected_path)

                expected_json = parse_json_from_text(expected_text)
                write_text(expected_json_path, canonical_json(expected_json) + "\n")

                existing = (
                    load_existing_answer(case_dir) if args.reuse_existing else None
                )
                if existing is not None:
                    actual_raw, meta, reused_elapsed = existing
                    source = "reused"
                else:
                    actual_raw, meta = call_ollama_chat(
                        endpoint=args.endpoint,
                        model=model,
                        prompt=prompt_text,
                        timeout=args.timeout,
                        temperature=args.temperature,
                        num_ctx=args.num_ctx,
                        num_predict=args.num_predict,
                        thinking=args.thinking,
                        response_format=args.response_format,
                    )
                    write_text(actual_raw_path, actual_raw)
                    # A reasoning model puts everything interesting here, and it
                    # is the only place a truncated run can be diagnosed later.
                    if meta["thinking"]:
                        write_text(thinking_path, meta["thinking"])
                    write_generation_meta(case_dir, meta, time.time() - start)

                if meta["done_reason"] == "length":
                    raise ValueError(
                        f"generation hit num_predict={args.num_predict} "
                        f"(done_reason=length, prompt={meta['prompt_tokens']} tok, "
                        f"generated={meta['gen_tokens']} tok, "
                        f"thinking={len(meta['thinking'])} chars): "
                        "raise --num-predict (and --num-ctx to cover it)"
                    )
                if not actual_raw.strip():
                    raise ValueError(
                        f"model returned empty content "
                        f"(done_reason={meta['done_reason']}, "
                        f"thinking={len(meta['thinking'])} chars)"
                    )

                actual_json = parse_json_from_text(actual_raw)
                write_text(actual_json_path, canonical_json(actual_json) + "\n")

                comparison = compare_answers_by_mode(
                    args.match_mode,
                    actual_json=actual_json,
                    expected_json=expected_json,
                    prompt_text=prompt_text,
                    expected_text=expected_text,
                    actual_text=actual_raw,
                    replay=replay,
                )
                match_kind = comparison.kind
                if comparison.report:
                    write_text(deployment_path, comparison.report)
                elif deployment_path.exists():
                    deployment_path.unlink()

                status = "PASS" if match_kind else "FAIL"
                written_diff_path = diff_destination(
                    match_kind, diff_path, wording_diff_path
                )

                # Clear whatever an earlier run left, so a re-score never leaves
                # a file behind that disagrees with this run's verdict.
                for stale_path in (diff_path, wording_diff_path):
                    if stale_path is not written_diff_path and stale_path.exists():
                        stale_path.unlink()

                if written_diff_path is not None:
                    diff_lines = difflib.unified_diff(
                        canonical_json(expected_json).splitlines(),
                        canonical_json(actual_json).splitlines(),
                        fromfile="expected",
                        tofile="actual",
                        lineterm="",
                    )
                    write_text(written_diff_path, "\n".join(diff_lines) + "\n")
            except (OSError, ValueError, urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError) as exc:
                error_msg = str(exc)
                status = "ERROR"

            # For a reused answer the interesting duration is the one the
            # generating run measured, not how long re-scoring took.
            elapsed = reused_elapsed if source == "reused" else time.time() - start
            result = EvalResult(
                model=model,
                case_id=pair.case_id,
                status=status,
                match=match_kind,
                error=error_msg,
                elapsed_sec=elapsed,
                actual_raw_path=actual_raw_path if actual_raw_path.exists() else None,
                actual_json_path=actual_json_path if actual_json_path.exists() else None,
                expected_json_path=expected_json_path,
                diff_path=next(
                    (path for path in (diff_path, wording_diff_path) if path.exists()),
                    None,
                ),
                deployment_path=deployment_path if deployment_path.exists() else None,
                source=source,
                done_reason=meta["done_reason"],
                prompt_tokens=meta["prompt_tokens"],
                gen_tokens=meta["gen_tokens"],
            )
            results.append(result)

            summary_rows.append(
                "\t".join(
                    [
                        result.model,
                        result.case_id,
                        result.status,
                        result.match,
                        result.source,
                        f"{result.elapsed_sec:.3f}",
                        result.done_reason,
                        str(result.prompt_tokens),
                        str(result.gen_tokens),
                        (result.error or "").replace("\t", " ").replace("\n", " "),
                        str(result.actual_raw_path or ""),
                        str(result.actual_json_path or ""),
                        str(result.expected_json_path),
                        str(result.diff_path or ""),
                        str(result.deployment_path or ""),
                    ]
                )
            )

            budget = ""
            if result.gen_tokens:
                budget = (f" [{result.prompt_tokens}+{result.gen_tokens} tok"
                          f"/{args.num_ctx} ctx, {result.done_reason}]")
            timing = "reused" if result.source == "reused" else f"{elapsed:.2f}s"
            if result.status == "PASS":
                note = f" ({result.match} match)" if result.match != "exact" else ""
                print(f"  case {pair.case_id}: PASS{note} ({timing}){budget}")
            else:
                print(f"  case {pair.case_id}: {result.status} ({timing}){budget}")
                if result.error:
                    print(f"    error: {result.error}")

    summary_path = Path(args.summary_path).resolve() if args.summary_path else output_dir / "summary.tsv"
    write_text(summary_path, "\n".join(summary_rows) + "\n")

    total, passed, failed, resolved = summarize(results)
    print("\nEvaluation complete")
    print(f"  total:  {total}")
    print(
        f"  pass:   {passed} ({passed - resolved} exact JSON, "
        f"{resolved} matched by {args.match_mode})"
    )
    print(f"  fail:   {failed}")
    reused = sum(1 for result in results if result.source == "reused")
    if reused:
        print(f"  reused: {reused} answer(s) scored from disk, {total - reused} generated")
    print(f"  report: {summary_path}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
