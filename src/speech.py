"""Voice command transcription with faster-whisper.

The audio is first transcribed in the spoken language. That text is the
command given to the LLM, unless ``translate`` is set: then Whisper also
translates the audio to English (``task="translate"`` decodes English text
straight from the audio) and the English becomes the command. The translation
pass is skipped when the speech is already English.

The model runs on the CPU by default so it does not compete with the Ollama
VLM/LLM for VRAM. ``large-v3-turbo`` was not trained to translate; use
``medium`` or ``large-v3`` for non-English commands.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass
class Transcript:
    """What was said: its language, its text, and the command for the LLM.

    ``command`` is ``original`` translated to English when translation is on,
    otherwise ``original`` itself.
    """

    language: str
    original: str
    command: str


class SpeechTranscriber:
    def __init__(
        self,
        model_size: str = "medium",
        language: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        translate: bool = False,
    ):
        self.model_size = model_size
        self.language = language or None
        self.device = device
        self.compute_type = compute_type
        self.translate = bool(translate)
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        # Loaded on first use: the download and load take seconds, and Gradio
        # can call two handlers at once.
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                print(
                    f"[voice] loading faster-whisper {self.model_size!r} "
                    f"on {self.device} ({self.compute_type})"
                )
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            return self._model

    def _decode(self, audio_path: str, task: str, language: str | None):
        segments, info = self._get_model().transcribe(
            audio_path, task=task, language=language
        )
        # segments is a lazy generator: decoding happens while joining.
        text = "".join(segment.text for segment in segments).strip()
        return text, info.language

    def transcribe(self, audio_path: str) -> Transcript:
        original, language = self._decode(audio_path, "transcribe", self.language)
        language = self.language or language
        if not self.translate or language == "en" or not original:
            return Transcript(language=language, original=original, command=original)
        english, _ = self._decode(audio_path, "translate", language)
        return Transcript(language=language, original=original, command=english)
