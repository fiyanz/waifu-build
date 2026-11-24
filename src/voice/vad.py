"""VAD dan segmentasi ujaran: potong aliran audio per user menjadi ujaran utuh."""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Optional

from src.voice.audio import FRAME_MS, STT_FRAME_BYTES, STT_RATE

IsSpeech = Callable[[bytes], bool]


class WebRtcVad:
    """Pembungkus webrtcvad. Frame harus tepat 20 ms @ 16 kHz mono s16le (640 byte)."""

    def __init__(self, aggressiveness: int = 2):
        import webrtcvad

        self._vad = webrtcvad.Vad(aggressiveness)

    def __call__(self, frame: bytes) -> bool:
        return self._vad.is_speech(frame, STT_RATE)


class UtteranceSegmenter:
    """Mesin status per pembicara: idle -> berbicara -> ujaran selesai.

    Discord berhenti mengirim paket saat user diam, jadi akhir ujaran tidak bisa hanya
    ditentukan oleh frame hening: `poll()` menutup ujaran berdasarkan waktu dinding.
    """

    def __init__(
        self,
        is_speech: IsSpeech,
        *,
        silence_ms: int = 700,
        min_speech_ms: int = 300,
        max_utterance_ms: int = 15000,
        preroll_ms: int = 200,
        start_frames: int = 5,
        on_speech_start: Optional[Callable[[], None]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._is_speech = is_speech
        self._silence_frames = silence_ms // FRAME_MS
        self._silence_s = silence_ms / 1000
        self._min_speech_frames = min_speech_ms // FRAME_MS
        self._max_frames = max_utterance_ms // FRAME_MS
        self._start_frames = start_frames
        self._on_speech_start = on_speech_start
        self._clock = clock

        self._preroll: deque[bytes] = deque(maxlen=max(preroll_ms // FRAME_MS, 0))
        self._remainder = b""
        self._reset()

    def _reset(self) -> None:
        self._speaking = False
        self._candidate: list[bytes] = []  # frame bicara berturut-turut sebelum dianggap mulai
        self._frames: list[bytes] = []
        self._speech_frames = 0
        self._silence_run = 0
        self._last_frame_at = 0.0

    @property
    def speaking(self) -> bool:
        return self._speaking

    # ---- masukan ----------------------------------------------------------------
    def feed(self, pcm: bytes) -> list[bytes]:
        """Masukkan PCM 16 kHz mono (boleh panjang sembarang). Mengembalikan ujaran yang selesai."""
        data = self._remainder + pcm
        cut = len(data) - len(data) % STT_FRAME_BYTES
        self._remainder = data[cut:]
        done: list[bytes] = []
        for i in range(0, cut, STT_FRAME_BYTES):
            utterance = self._feed_frame(data[i : i + STT_FRAME_BYTES])
            if utterance is not None:
                done.append(utterance)
        return done

    def _feed_frame(self, frame: bytes) -> Optional[bytes]:
        self._last_frame_at = self._clock()
        speech = self._is_speech(frame)

        if not self._speaking:
            if speech:
                self._candidate.append(frame)
                if len(self._candidate) >= self._start_frames:
                    self._speaking = True
                    self._frames = [*self._preroll, *self._candidate]
                    self._speech_frames = len(self._candidate)
                    self._silence_run = 0
                    self._preroll.clear()
                    self._candidate = []
                    if self._on_speech_start:
                        self._on_speech_start()
            else:
                # Hening memutus rangkaian bicara: kandidat jadi pre-roll lagi.
                self._preroll.extend(self._candidate)
                self._candidate = []
                self._preroll.append(frame)
            return None

        self._frames.append(frame)
        if speech:
            self._speech_frames += 1
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self._silence_frames or len(self._frames) >= self._max_frames:
            return self._finish()
        return None

    # ---- waktu ------------------------------------------------------------------
    def poll(self) -> Optional[bytes]:
        """Panggil berkala. Menutup ujaran bila tidak ada paket baru selama `silence_ms`."""
        if self._speaking and self._clock() - self._last_frame_at >= self._silence_s:
            return self._finish()
        return None

    def _finish(self) -> Optional[bytes]:
        enough = self._speech_frames >= self._min_speech_frames
        trailing = min(self._silence_run, len(self._frames))
        frames = self._frames[: len(self._frames) - trailing] if trailing else self._frames
        self._reset()
        self._remainder = b""
        return b"".join(frames) if enough and frames else None
