"""Sink penerima: audio per user -> ujaran utuh, dikirim ke event loop."""

from __future__ import annotations

import asyncio
import threading
from typing import Awaitable, Callable, Optional

import discord
from discord.ext import voice_recv

from src.utils.logging_config import logger
from src.voice.audio import downmix_to_stt
from src.voice.vad import IsSpeech, UtteranceSegmenter

POLL_INTERVAL = 0.1

UtteranceHandler = Callable[[discord.abc.User, bytes], Awaitable[None]]
SpeechStartHandler = Callable[[discord.abc.User], None]


class UtteranceSink(voice_recv.AudioSink):
    """`write()` dipanggil dari thread pembaca voice-recv; hasilnya dipindah ke event loop dengan aman."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        vad_factory: Callable[[], IsSpeech],
        on_utterance: UtteranceHandler,
        on_speech_start: Optional[SpeechStartHandler] = None,
        *,
        silence_ms: int = 700,
    ):
        super().__init__()
        self._loop = loop
        self._vad_factory = vad_factory
        self._on_utterance = on_utterance
        self._on_speech_start = on_speech_start
        self._silence_ms = silence_ms

        self._lock = threading.Lock()  # segmenter disentuh thread pembaca DAN loop (poll)
        self._segmenters: dict[int, UtteranceSegmenter] = {}
        self._users: dict[int, discord.abc.User] = {}
        self._poller: Optional[asyncio.Task] = None

    def wants_opus(self) -> bool:
        return False  # kita butuh PCM hasil dekode

    # ---- thread pembaca ---------------------------------------------------------
    def write(self, user: Optional[discord.abc.User], data: voice_recv.VoiceData) -> None:
        if user is None or getattr(user, "bot", False) or not data.pcm:
            return
        pcm16 = downmix_to_stt(data.pcm)
        with self._lock:
            segmenter = self._segmenters.get(user.id)
            if segmenter is None:
                segmenter = self._segmenters[user.id] = UtteranceSegmenter(
                    self._vad_factory(),
                    silence_ms=self._silence_ms,
                    on_speech_start=lambda u=user: self._notify_speech_start(u),
                )
                self._users[user.id] = user
            utterances = segmenter.feed(pcm16)
        for utterance in utterances:
            self._emit(user, utterance)

    def _notify_speech_start(self, user: discord.abc.User) -> None:
        if self._on_speech_start is not None:
            self._loop.call_soon_threadsafe(self._on_speech_start, user)

    def _emit(self, user: discord.abc.User, utterance: bytes) -> None:
        asyncio.run_coroutine_threadsafe(self._safe_handle(user, utterance), self._loop)

    async def _safe_handle(self, user: discord.abc.User, utterance: bytes) -> None:
        try:
            await self._on_utterance(user, utterance)
        except Exception:
            logger.exception("Gagal memproses ujaran dari %s", getattr(user, "display_name", user))

    # ---- event loop -------------------------------------------------------------
    def start(self) -> None:
        """Mulai pemeriksa waktu: Discord berhenti mengirim paket saat user diam."""
        if self._poller is None:
            self._poller = self._loop.create_task(self._poll_loop())

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(POLL_INTERVAL)
            with self._lock:
                finished = [
                    (self._users[uid], utterance)
                    for uid, seg in self._segmenters.items()
                    if (utterance := seg.poll()) is not None
                ]
            for user, utterance in finished:
                self._emit(user, utterance)

    def cleanup(self) -> None:
        """Idempoten dan aman dipanggil dari `__del__` (loop mungkin sudah tertutup)."""
        poller, self._poller = self._poller, None
        if poller is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(poller.cancel)
            except RuntimeError:
                pass  # loop tertutup di antara pengecekan dan pemanggilan
        with self._lock:
            self._segmenters.clear()
            self._users.clear()
