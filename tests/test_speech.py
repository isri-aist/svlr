"""Voice command transcription with faster-whisper.

The first pass transcribes in the spoken language and is the LLM command by
default. With ``translate=True`` a second pass translates it to English for the
LLM; it is skipped when the speech is already English.
faster-whisper is replaced by a fake module, so no model is downloaded or run.
"""

import importlib
import sys
import types

import pytest


class _FakeWhisperModel:
    """Records its arguments; returns canned segments per task."""

    def __init__(self, model_size_or_path, device="auto", compute_type="default", **kw):
        self.model_size = model_size_or_path
        self.device = device
        self.compute_type = compute_type
        self.calls = []
        _FakeWhisperModel.instances.append(self)

    def transcribe(self, audio, task="transcribe", language=None, **kwargs):
        self.calls.append({"audio": audio, "task": task, "language": language})
        texts = _FakeWhisperModel.texts[task]
        segments = (types.SimpleNamespace(text=text) for text in texts)
        info = types.SimpleNamespace(
            language=language or _FakeWhisperModel.detected_language
        )
        return segments, info


@pytest.fixture
def speech(monkeypatch):
    """Import ``src.speech`` with faster-whisper replaced by the fake."""
    _FakeWhisperModel.instances = []
    _FakeWhisperModel.detected_language = "fr"
    _FakeWhisperModel.texts = {"transcribe": ["bonjour"], "translate": [" hello"]}
    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = _FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.delitem(sys.modules, "src.speech", raising=False)
    return importlib.import_module("src.speech")


def _model():
    assert len(_FakeWhisperModel.instances) == 1
    return _FakeWhisperModel.instances[0]


def test_model_is_created_lazily_and_once(speech):
    transcriber = speech.SpeechTranscriber()
    assert _FakeWhisperModel.instances == []

    transcriber.transcribe("a.wav")
    transcriber.transcribe("b.wav")

    assert len(_FakeWhisperModel.instances) == 1


def test_default_model_settings(speech):
    speech.SpeechTranscriber().transcribe("a.wav")

    model = _model()
    assert model.model_size == "medium"
    assert model.device == "cpu"
    assert model.compute_type == "int8"


def test_constructor_settings_reach_the_model(speech):
    transcriber = speech.SpeechTranscriber(
        model_size="small", device="cuda", compute_type="float16"
    )
    transcriber.transcribe("a.wav")

    model = _model()
    assert model.model_size == "small"
    assert model.device == "cuda"
    assert model.compute_type == "float16"


def test_by_default_the_transcript_is_the_command_without_translation(speech):
    transcript = speech.SpeechTranscriber().transcribe("a.wav")

    assert transcript == speech.Transcript(
        language="fr", original="bonjour", command="bonjour"
    )
    assert [call["task"] for call in _model().calls] == ["transcribe"]


def test_foreign_speech_is_transcribed_then_translated(speech):
    transcript = speech.SpeechTranscriber(translate=True).transcribe("a.wav")

    assert transcript == speech.Transcript(
        language="fr", original="bonjour", command="hello"
    )
    calls = _model().calls
    assert [call["task"] for call in calls] == ["transcribe", "translate"]
    # Auto-detect first, then translate from the detected language.
    assert calls[0]["language"] is None
    assert calls[1]["language"] == "fr"
    assert all(call["audio"] == "a.wav" for call in calls)


def test_english_speech_skips_the_translation(speech):
    _FakeWhisperModel.detected_language = "en"
    _FakeWhisperModel.texts["transcribe"] = [" pick the cup "]

    transcript = speech.SpeechTranscriber(translate=True).transcribe("a.wav")

    assert transcript.language == "en"
    assert transcript.original == "pick the cup"
    assert transcript.command == "pick the cup"
    assert [call["task"] for call in _model().calls] == ["transcribe"]


def test_forced_language_is_passed_to_both_passes(speech):
    transcript = speech.SpeechTranscriber(language="ja", translate=True).transcribe(
        "a.wav"
    )

    assert transcript.language == "ja"
    calls = _model().calls
    assert calls[0] == {"audio": "a.wav", "task": "transcribe", "language": "ja"}
    assert calls[1]["task"] == "translate"
    assert calls[1]["language"] == "ja"


def test_segments_are_joined_and_stripped(speech):
    _FakeWhisperModel.texts = {
        "transcribe": [" prends", " la tasse "],
        "translate": [" pick", " the cup "],
    }

    transcript = speech.SpeechTranscriber(translate=True).transcribe("a.wav")

    # Separator between segments is left to the implementation.
    assert transcript.original == transcript.original.strip()
    assert " ".join(transcript.original.split()) == "prends la tasse"
    assert transcript.command == transcript.command.strip()
    assert " ".join(transcript.command.split()) == "pick the cup"


def test_silent_audio_gives_an_empty_transcript(speech):
    _FakeWhisperModel.texts = {"transcribe": [], "translate": []}

    transcript = speech.SpeechTranscriber(translate=True).transcribe("silence.wav")

    assert transcript.original == ""
    assert transcript.command == ""
