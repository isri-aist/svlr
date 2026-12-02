"""Voice commands from the USB microphone's latching MUTE button.

The button itself is not read. The C-Media microphone (``0d8c:8b58``) sends
exact digital zeros while MUTE is on (red light) and never does while it is
live (green light): even a quiet room leaves some noise. So the light can be
followed from the audio alone, without root access to ``/dev/hidraw*``:

- red -> green: start recording;
- green -> red after ``MIN_TALK_S`` or more: ``transcribe`` the recording;
- green -> red sooner (a quick double press): ``run``, i.e. press Run SVLR.

Keep the microphone muted (red) when idle. Audio is captured through ALSA's
``libasound`` (already in the pixi environment) with ctypes, so no extra
package or ``arecord`` binary is needed.

Run ``python -m src.mic_button [device]`` to print the events while pressing
MUTE, without starting SVLR.
"""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass

RATE_HZ = 16000
SAMPLE_BYTES = 2  # S16_LE, mono
CHUNK_S = 0.1
CHUNK_FRAMES = int(RATE_HZ * CHUNK_S)
CHUNK_BYTES = CHUNK_FRAMES * SAMPLE_BYTES
MIN_TALK_S = 0.7
MAX_TALK_S = 30.0
TRIM_S = 0.15  # cut the button click at both ends
DEFAULT_DEVICE = "plughw:CARD=Device"


@dataclass(frozen=True)
class MicEvent:
    """``start``, ``transcribe`` (with ``audio`` or ``path``) or ``run``.

    ``needs_mute``: the microphone is live but not recording (after the
    ``MAX_TALK_S`` cap, or live at startup); ``ready`` once it is muted again.
    """

    kind: str
    audio: bytes = b""
    path: str = ""


def is_muted(chunk: bytes) -> bool:
    """True when every sample is zero: the microphone's MUTE is on."""
    return not chunk.strip(b"\x00")


class MuteToggleDetector:
    """Turns 100 ms S16_LE chunks into MUTE events. No I/O, so it is testable.

    It starts out waiting for the microphone to be muted, so a microphone that
    is already live when SVLR starts records nothing until it is muted once.
    The same wait follows the ``MAX_TALK_S`` cap. ``needs_mute`` and ``ready``
    tell the operator to mute first.
    """

    def __init__(self):
        self.state = "wait_muted"
        self._chunks: list[bytes] = []
        self._needs_mute_sent = False

    @property
    def listening(self) -> bool:
        return self.state == "live"

    def reset(self):
        self.state = "wait_muted"
        self._chunks = []
        self._needs_mute_sent = False

    def feed(self, chunk: bytes) -> list[MicEvent]:
        muted = is_muted(chunk)
        if self.state == "wait_muted":
            if muted:
                self.state = "muted"
                if self._needs_mute_sent:
                    self._needs_mute_sent = False
                    return [MicEvent("ready")]
                return []
            if not self._needs_mute_sent:
                self._needs_mute_sent = True
                return [MicEvent("needs_mute")]
            return []
        if self.state == "muted":
            if muted:
                return []
            self.state = "live"
            self._chunks = [chunk]
            return [MicEvent("start")]
        # live
        if not muted:
            self._chunks.append(chunk)
            if len(self._chunks) * CHUNK_S >= MAX_TALK_S:
                self.state = "wait_muted"
                self._needs_mute_sent = True
                return [
                    MicEvent("transcribe", audio=self._take_audio()),
                    MicEvent("needs_mute"),
                ]
            return []
        self.state = "muted"
        if len(self._chunks) * CHUNK_S >= MIN_TALK_S:
            return [MicEvent("transcribe", audio=self._take_audio())]
        self._chunks = []
        return [MicEvent("run")]

    def _take_audio(self) -> bytes:
        audio = b"".join(self._chunks)
        self._chunks = []
        trim = int(TRIM_S * RATE_HZ) * SAMPLE_BYTES
        return audio[trim:-trim]


def write_wav(audio: bytes, path: str):
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_BYTES)
        wav.setframerate(RATE_HZ)
        wav.writeframes(audio)


class AlsaCapture:
    """Minimal blocking ALSA capture (S16_LE, mono, ``RATE_HZ``) via ctypes."""

    _STREAM_CAPTURE = 1
    _FORMAT_S16_LE = 2
    _ACCESS_RW_INTERLEAVED = 3

    def __init__(self, device: str = DEFAULT_DEVICE):
        self.lib = self._load_libasound()
        self.pcm = ctypes.c_void_p()
        self._check(
            self.lib.snd_pcm_open(
                ctypes.byref(self.pcm), device.encode(), self._STREAM_CAPTURE, 0
            ),
            f"open {device}",
        )
        try:
            self._check(
                self.lib.snd_pcm_set_params(
                    self.pcm,
                    self._FORMAT_S16_LE,
                    self._ACCESS_RW_INTERLEAVED,
                    1,
                    RATE_HZ,
                    1,
                    500_000,
                ),
                f"configure {device}",
            )
            # set_params leaves a start threshold of one full buffer, more than
            # a chunk: without an explicit start, readi waits and fails (EIO).
            self._check(self.lib.snd_pcm_start(self.pcm), f"start {device}")
        except OSError:
            self.close()
            raise
        self._buffer = ctypes.create_string_buffer(CHUNK_BYTES)

    @staticmethod
    def _load_libasound():
        candidates = [
            os.path.join(sys.prefix, "lib", "libasound.so.2"),
            "libasound.so.2",
        ]
        for name in candidates:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        else:
            raise OSError("libasound.so.2 not found")
        lib.snd_pcm_open.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.snd_pcm_set_params.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        lib.snd_pcm_readi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        lib.snd_pcm_readi.restype = ctypes.c_long
        lib.snd_pcm_recover.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.snd_pcm_start.argtypes = [ctypes.c_void_p]
        lib.snd_pcm_close.argtypes = [ctypes.c_void_p]
        lib.snd_strerror.argtypes = [ctypes.c_int]
        lib.snd_strerror.restype = ctypes.c_char_p
        return lib

    def _check(self, code: int, what: str):
        if code < 0:
            message = self.lib.snd_strerror(code).decode(errors="replace")
            raise OSError(f"ALSA cannot {what}: {message}")

    def read(self) -> bytes:
        """Up to one chunk of audio; may be shorter, or empty after an overrun."""
        frames = self.lib.snd_pcm_readi(self.pcm, self._buffer, CHUNK_FRAMES)
        if frames < 0:
            self._check(self.lib.snd_pcm_recover(self.pcm, int(frames), 1), "recover")
            self._check(self.lib.snd_pcm_start(self.pcm), "restart")
            return b""
        return self._buffer.raw[: frames * SAMPLE_BYTES]

    def close(self):
        if self.pcm:
            self.lib.snd_pcm_close(self.pcm)
            self.pcm = ctypes.c_void_p()


class MicButtonListener(threading.Thread):
    """Captures the microphone and puts ``MicEvent``s on ``events``.

    ``transcribe`` events carry the path of a temporary WAV file; the consumer
    deletes it. Capture errors (microphone unplugged or busy) are logged and
    retried every ``RETRY_S``.
    """

    RETRY_S = 2.0

    def __init__(self, device: str = DEFAULT_DEVICE):
        super().__init__(name="mic-button", daemon=True)
        self.device = device
        self.events: queue.Queue[MicEvent] = queue.Queue()
        self.detector = MuteToggleDetector()
        self._stop_event = threading.Event()

    def stop(self):
        self._stop_event.set()

    def run(self):
        reported_error = None
        while not self._stop_event.is_set():
            try:
                capture = AlsaCapture(self.device)
            except OSError as error:
                if str(error) != reported_error:
                    print(f"[mic button] {error}; retrying every {self.RETRY_S:.0f} s")
                    reported_error = str(error)
                time.sleep(self.RETRY_S)
                continue
            reported_error = None
            print(
                f"[mic button] listening on {self.device}; keep MUTE on (red) when idle"
            )
            try:
                self._capture_loop(capture)
            except OSError as error:
                print(f"[mic button] {error}")
            finally:
                capture.close()
                self.detector.reset()

    def _capture_loop(self, capture: AlsaCapture):
        pending = bytearray()
        while not self._stop_event.is_set():
            pending += capture.read()
            while len(pending) >= CHUNK_BYTES:
                chunk = bytes(pending[:CHUNK_BYTES])
                del pending[:CHUNK_BYTES]
                for event in self.detector.feed(chunk):
                    self.events.put(self._with_wav(event))

    @staticmethod
    def _with_wav(event: MicEvent) -> MicEvent:
        if event.kind != "transcribe":
            return event
        fd, path = tempfile.mkstemp(prefix="svlr_mic_", suffix=".wav")
        os.close(fd)
        write_wav(event.audio, path)
        return MicEvent("transcribe", path=path)


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DEVICE
    listener = MicButtonListener(device)
    listener.start()
    print("Press MUTE (green), talk, press MUTE (red). Ctrl+C to quit.")
    try:
        while True:
            event = listener.events.get()
            if event.kind == "transcribe":
                with wave.open(event.path) as wav:
                    seconds = wav.getnframes() / wav.getframerate()
                print(f"transcribe: {seconds:.1f} s of audio in {event.path}")
            else:
                print(event.kind)
    except KeyboardInterrupt:
        listener.stop()


if __name__ == "__main__":
    main()
