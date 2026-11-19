"""One-button run (VLM then LLM) and voice command from the Gradio interface.

``run_svlr`` is a generator: Gradio streams each yield, so the operator sees the
perception overlay before the LLM answers. Perception only runs when it has not
run yet, and nothing runs while the robot is busy.

``transcribe_voice`` fills the transcript box with the detected language and the
original text, and the command box with the English text.
"""

import sys
import types

import pytest

from main import SVLR, parser_args, voice_ptt_js

FRAME = object()
RECORDS = [{"label": "cup", "distance_valid": True}]
VLM_OUTPUT = "vlm raw output"
OBJECTS = [{"name": "cup"}]
LLM_OUTPUT = "llm raw output"
FINAL_COMMAND = "pick(cup)"


class _RobotController:
    def __init__(self, perception_has_run=False, idle=True):
        self.robot_is_idle = idle
        self.perception_pipeline_has_run = perception_has_run
        self.language_pipeline_has_run = False
        self.user_entered_prompt = False


def _svlr(perception_has_run=False, idle=True, vlm_succeeds=True):
    instance = SVLR.__new__(SVLR)
    instance.robot_controller = _RobotController(perception_has_run, idle)
    instance.vlm_output = ""
    instance.objects_found = []
    instance.llm_output = ""
    instance.perception_pipeline_is_running = False
    instance.vlm_calls = 0
    instance.llm_prompts = []

    def vlm_core():
        instance.vlm_calls += 1
        if not vlm_succeeds:
            return False
        instance.vlm_output = VLM_OUTPUT
        instance.objects_found = OBJECTS
        instance.robot_controller.perception_pipeline_has_run = True
        return True

    def llm(prompt):
        instance.llm_prompts.append(prompt)
        instance.llm_output = LLM_OUTPUT
        return LLM_OUTPUT, FINAL_COMMAND

    instance._process_vlm_core = vlm_core
    instance.process_llm_command = llm
    instance._current_perception_display_frame = lambda: FRAME
    instance._current_perception_debug_records = lambda: RECORDS
    return instance


def _run(instance, prompt):
    """Consume the generator, recording how many LLM calls preceded each yield."""
    outputs = []
    for output in instance.run_svlr(prompt):
        outputs.append((len(instance.llm_prompts), output))
    return outputs


def _has_vlm_fields(output):
    return (
        output[2] == VLM_OUTPUT
        and output[3] == OBJECTS
        and output[4] is FRAME
        and output[5] == RECORDS
    )


def test_empty_prompt_runs_nothing():
    instance = _svlr()

    outputs = _run(instance, "   ")

    assert len(outputs) <= 1
    assert instance.vlm_calls == 0
    assert instance.llm_prompts == []


def test_busy_robot_runs_nothing():
    instance = _svlr(idle=False)

    _run(instance, "pick the cup")

    assert instance.vlm_calls == 0
    assert instance.llm_prompts == []


def test_failed_perception_skips_the_llm():
    instance = _svlr(vlm_succeeds=False)

    _run(instance, "pick the cup")

    assert instance.vlm_calls == 1
    assert instance.llm_prompts == []


def test_first_run_streams_perception_before_the_llm():
    instance = _svlr()

    outputs = _run(instance, "pick the cup")

    assert instance.vlm_calls == 1
    assert instance.llm_prompts == ["pick the cup"]
    # The overlay reaches the UI while the LLM has not been asked yet.
    assert any(
        llm_calls == 0 and _has_vlm_fields(output) for llm_calls, output in outputs
    )
    last = outputs[-1][1]
    assert len(last) == 6
    assert last[0] == LLM_OUTPUT
    assert last[1] == FINAL_COMMAND
    assert _has_vlm_fields(last)


def test_perception_is_reused_once_it_has_run():
    instance = _svlr(perception_has_run=True)
    instance.vlm_output = VLM_OUTPUT
    instance.objects_found = OBJECTS

    outputs = _run(instance, "place the cup")

    assert instance.vlm_calls == 0
    assert instance.llm_prompts == ["place the cup"]
    last = outputs[-1][1]
    assert len(last) == 6
    assert last[0] == LLM_OUTPUT
    assert last[1] == FINAL_COMMAND
    assert _has_vlm_fields(last)


class _Transcriber:
    def __init__(self, transcript):
        self.transcript = transcript
        self.paths = []

    def transcribe(self, audio_path):
        self.paths.append(audio_path)
        return self.transcript


def _voice_svlr(transcript=None):
    instance = SVLR.__new__(SVLR)
    instance.speech_transcriber = _Transcriber(transcript)
    return instance


def test_voice_fills_the_transcript_and_the_english_command():
    transcript = types.SimpleNamespace(
        language="fr", original="prends la tasse", command="pick the cup"
    )
    instance = _voice_svlr(transcript)

    original_display, english_text = instance.transcribe_voice("/tmp/voice.wav")

    assert instance.speech_transcriber.paths == ["/tmp/voice.wav"]
    assert "fr" in original_display
    assert "prends la tasse" in original_display
    assert english_text == "pick the cup"


def test_voice_without_audio_does_not_transcribe():
    instance = _voice_svlr()

    result = instance.transcribe_voice(None)

    assert len(result) == 2
    assert result[1] == ""
    assert instance.speech_transcriber.paths == []


def test_voice_flags_default_to_off(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--simulation"])
    args = parser_args()

    assert args.enable_voice_command is False
    assert args.voice_language is None
    assert args.voice_model == "medium"
    assert args.voice_auto_run is False


def test_voice_flags_are_parsed(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "main.py",
            "--simulation",
            "--enable-voice-command",
            "--voice-language",
            "ja",
            "--voice-model",
            "small",
            "--voice-auto-run",
        ],
    )
    args = parser_args()

    assert args.enable_voice_command is True
    assert args.voice_language == "ja"
    assert args.voice_model == "small"
    assert args.voice_auto_run is True


def test_voice_auto_run_requires_voice_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--simulation", "--voice-auto-run"])

    with pytest.raises(SystemExit):
        parser_args()


@pytest.mark.parametrize("auto_run, literal", [(True, "true"), (False, "false")])
def test_voice_push_to_talk_js_carries_the_auto_run_flag(auto_run, literal):
    js = voice_ptt_js(auto_run)

    assert f"const AUTO_RUN = {literal};" in js
    assert "__" not in js
    assert "#voice-input button.record-button" in js
    assert "#voice-input button.stop-button" in js
    assert "#run-svlr-btn" in js
