"""Unit tests for reusing an answer already on disk.

scripts/eval_ollama_llm_json_match.py scores a case from the actual_raw.txt an
earlier run wrote rather than asking the model again, so a finished evaluation
can be re-scored under a different --match-mode without touching Ollama.
"""

from __future__ import annotations

import json

import pytest

from scripts.eval_ollama_llm_json_match import (
    case_directory,
    load_existing_answer,
    write_generation_meta,
    write_text,
)


ANSWER = '[{"action": "pick_up", "parameters": ["red cube"]}]'


@pytest.fixture
def case_dir(tmp_path):
    directory = tmp_path / "case_ep000_01"
    directory.mkdir()
    return directory


def test_no_answer_on_disk_means_generate(case_dir):
    assert load_existing_answer(case_dir) is None


def test_an_empty_answer_is_not_reused(case_dir):
    # An earlier run that recorded nothing usable must be asked again, not
    # replayed into a confusing parse error.
    write_text(case_dir / "actual_raw.txt", "   \n")
    assert load_existing_answer(case_dir) is None


def test_a_recorded_answer_is_reused_with_its_generation_numbers(case_dir):
    write_text(case_dir / "actual_raw.txt", ANSWER)
    write_generation_meta(
        case_dir,
        {"done_reason": "stop", "prompt_tokens": 1200, "gen_tokens": 64},
        elapsed_sec=31.5,
    )

    actual_raw, meta, elapsed = load_existing_answer(case_dir)
    assert actual_raw == ANSWER
    assert meta["done_reason"] == "stop"
    assert meta["prompt_tokens"] == 1200
    assert meta["gen_tokens"] == 64
    # The duration that matters is the one the generating run measured.
    assert elapsed == pytest.approx(31.5)


def test_a_truncated_answer_keeps_its_done_reason(case_dir):
    """done_reason is the only record that generation hit num_predict.

    Without it a re-score would report an unexplained JSON parse failure
    instead of "raise --num-predict".
    """

    write_text(case_dir / "actual_raw.txt", '[{"action": "pick_up", "param')
    write_generation_meta(
        case_dir,
        {"done_reason": "length", "prompt_tokens": 1200, "gen_tokens": 2048},
        elapsed_sec=90.0,
    )
    _raw, meta, _elapsed = load_existing_answer(case_dir)
    assert meta["done_reason"] == "length"


def test_results_written_before_meta_json_existed_are_still_reusable(case_dir):
    """The 6k cases already on disk have no meta.json; they must still score."""

    write_text(case_dir / "actual_raw.txt", ANSWER)
    actual_raw, meta, elapsed = load_existing_answer(case_dir)
    assert actual_raw == ANSWER
    assert meta["done_reason"] == ""
    assert meta["prompt_tokens"] == 0
    assert meta["gen_tokens"] == 0
    assert elapsed == 0.0


def test_a_corrupt_meta_file_does_not_lose_the_answer(case_dir):
    write_text(case_dir / "actual_raw.txt", ANSWER)
    write_text(case_dir / "meta.json", "{not json")
    actual_raw, meta, elapsed = load_existing_answer(case_dir)
    assert actual_raw == ANSWER
    assert meta["done_reason"] == ""
    assert elapsed == 0.0


def test_reasoning_text_comes_back_with_the_answer(case_dir):
    write_text(case_dir / "actual_raw.txt", ANSWER)
    write_text(case_dir / "thinking.txt", "let me think about the red cube")
    _raw, meta, _elapsed = load_existing_answer(case_dir)
    assert "red cube" in meta["thinking"]


def test_meta_round_trips_as_readable_json(case_dir):
    write_generation_meta(
        case_dir, {"done_reason": "stop", "prompt_tokens": 10, "gen_tokens": 20}, 1.2345
    )
    stored = json.loads((case_dir / "meta.json").read_text())
    assert stored == {
        "done_reason": "stop",
        "prompt_tokens": 10,
        "gen_tokens": 20,
        "elapsed_sec": 1.234,
    }


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("qwen3.8:27b", "qwen3.8_27b/case_ep000_01"),
        ("deepseek-r1:32b", "deepseek-r1_32b/case_ep000_01"),
        ("gemma4:e4b", "gemma4_e4b/case_ep000_01"),
    ],
)
def test_case_directory_matches_the_layout_results_are_written_to(tmp_path, model, expected):
    # The pull-skipping check looks the answer up by path, so this has to agree
    # with where the evaluation loop writes it.
    assert case_directory(tmp_path, model, "ep000_01") == tmp_path / expected
