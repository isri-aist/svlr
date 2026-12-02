"""MUTE button events, followed from the USB microphone's audio.

The microphone sends exact zeros while muted (red light) and noise while live
(green light). ``MuteToggleDetector`` turns 100 ms chunks into ``start``,
``transcribe`` (long enough to be speech) and ``run`` (a quick double press).
"""

import array
import wave

from src.mic_button import (
    CHUNK_FRAMES,
    CHUNK_S,
    MAX_TALK_S,
    RATE_HZ,
    TRIM_S,
    MicButtonListener,
    MuteToggleDetector,
    is_muted,
)

MUTED = bytes(CHUNK_FRAMES * 2)
LIVE = array.array("h", [3, -2] * (CHUNK_FRAMES // 2)).tobytes()


def _feed(detector, chunks):
    events = []
    for chunk in chunks:
        events.extend(detector.feed(chunk))
    return events


def _kinds(events):
    return [event.kind for event in events]


def _chunks_for(seconds):
    return round(seconds / CHUNK_S)


def test_only_exact_zeros_count_as_muted():
    assert is_muted(MUTED)
    assert not is_muted(LIVE)
    assert not is_muted(MUTED[:-2] + b"\x01\x00")


def test_talking_between_two_presses_transcribes_trimmed_audio():
    detector = MuteToggleDetector()
    live_chunks = _chunks_for(2.0)

    events = _feed(detector, [MUTED] + [LIVE] * live_chunks + [MUTED])

    assert _kinds(events) == ["start", "transcribe"]
    trimmed_frames = live_chunks * CHUNK_FRAMES - 2 * int(TRIM_S * RATE_HZ)
    assert len(events[1].audio) == trimmed_frames * 2


def test_quick_double_press_runs():
    detector = MuteToggleDetector()

    events = _feed(detector, [MUTED] + [LIVE] * _chunks_for(0.3) + [MUTED])

    assert _kinds(events) == ["start", "run"]


def test_live_microphone_at_startup_asks_to_mute_first():
    detector = MuteToggleDetector()

    assert _kinds(_feed(detector, [LIVE] * _chunks_for(2.0))) == ["needs_mute"]
    events = _feed(detector, [MUTED] + [LIVE] * _chunks_for(1.0) + [MUTED])

    assert _kinds(events) == ["ready", "start", "transcribe"]


def test_muted_microphone_at_startup_is_ready_silently():
    detector = MuteToggleDetector()

    assert _feed(detector, [MUTED] * 3) == []


def test_recording_is_capped_then_waits_for_mute():
    detector = MuteToggleDetector()

    events = _feed(detector, [MUTED] + [LIVE] * (_chunks_for(MAX_TALK_S) + 20))

    assert _kinds(events) == ["start", "transcribe", "needs_mute"]
    assert _kinds(_feed(detector, [MUTED])) == ["ready"]
    assert _kinds(_feed(detector, [LIVE])) == ["start"]


def test_transcribe_event_becomes_a_wav_file(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    detector = MuteToggleDetector()
    _, transcribe = _feed(detector, [MUTED] + [LIVE] * _chunks_for(1.0) + [MUTED])

    event = MicButtonListener._with_wav(transcribe)

    with wave.open(event.path) as wav:
        assert wav.getframerate() == RATE_HZ
        assert wav.getnchannels() == 1
        assert wav.getnframes() * 2 == len(transcribe.audio)
