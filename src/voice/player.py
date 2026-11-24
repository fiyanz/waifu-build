"""Sumber audio berantrean untuk discord.py: kalimat demi kalimat, dengan barge-in."""

from __future__ import annotations

import threading
from collections import deque
from typing import Optional

import discord

from src.voice.audio import DISCORD_FRAME_BYTES, FRAME_MS

SILENCE_FRAME = bytes(DISCORD_FRAME_BYTES)


class QueuedPCMSource(discord.AudioSource):
    """Dibaca oleh thread pemutar discord.py setiap 20 ms.

    - Ada data   -> kirim 1 frame.
    - Kosong     -> kirim hening selama `grace_ms` (menjembatani jeda antar kalimat), lalu `b""`
                    sehingga pemutar berhenti dan indikator "berbicara" Discord padam.
    - `cancel()` -> buang antrean dan hentikan pada pembacaan berikutnya (barge-in).
    """

    def __init__(self, grace_ms: int = 400):
        self._lock = threading.Lock()
        self._chunks: deque[bytes] = deque()
        self._current = b""
        self._grace_frames = grace_ms // FRAME_MS
        self._idle_frames = 0
        self._cancelled = False
        self._ended = False  # pemutar sudah menerima b"" -> sumber ini tidak akan dibaca lagi

    # ---- sisi producer (event loop) ---------------------------------------------
    def push(self, pcm: bytes) -> bool:
        """Tambah audio. False bila sumber sudah berakhir (pemanggil harus membuat sumber baru)."""
        if not pcm:
            return True
        with self._lock:
            if self._ended:
                return False
            self._cancelled = False
            self._idle_frames = 0
            self._chunks.append(pcm)
            return True

    def cancel(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._current = b""
            self._cancelled = True

    @property
    def has_audio(self) -> bool:
        with self._lock:
            return bool(self._current) or bool(self._chunks)

    # ---- sisi consumer (thread pemutar) ------------------------------------------
    def read(self) -> bytes:
        with self._lock:
            if self._cancelled:
                self._ended = True
                return b""
            # Sambung chunk sampai satu frame penuh, supaya batas kalimat tidak disisipi nol (klik).
            while len(self._current) < DISCORD_FRAME_BYTES and self._chunks:
                self._current += self._chunks.popleft()
            if self._current:
                frame, self._current = self._current[:DISCORD_FRAME_BYTES], self._current[DISCORD_FRAME_BYTES:]
                self._idle_frames = 0
                return frame.ljust(DISCORD_FRAME_BYTES, b"\x00")
            self._idle_frames += 1
            if self._idle_frames <= self._grace_frames:
                return SILENCE_FRAME
            self._ended = True
            return b""

    def is_opus(self) -> bool:
        return False

    def cleanup(self) -> None:
        self.cancel()


class SpeechPlayer:
    """Menjaga satu sumber berantrean dan memastikan VoiceClient memutarnya."""

    def __init__(self, voice_client: discord.VoiceClient, grace_ms: int = 400):
        self._vc = voice_client
        self._grace_ms = grace_ms
        self._source: Optional[QueuedPCMSource] = None

    @property
    def speaking(self) -> bool:
        return self._source is not None and self._vc.is_playing()

    def enqueue(self, pcm: bytes) -> None:
        if not pcm:
            return
        if self._source is not None and self._vc.is_playing() and self._source.push(pcm):
            return
        # Belum ada pemutar, pemutar sudah berhenti, atau sumber lama sudah berakhir: mulai yang baru.
        self._source = QueuedPCMSource(self._grace_ms)
        self._source.push(pcm)
        try:
            self._vc.play(self._source)
        except discord.ClientException:
            # Thread pemutar lama belum selesai berhenti; hentikan lalu putar ulang.
            self._vc.stop()
            self._vc.play(self._source)

    def stop(self) -> None:
        """Barge-in: hentikan suara seketika."""
        if self._source is not None:
            self._source.cancel()
        if self._vc.is_playing():
            self._vc.stop()
