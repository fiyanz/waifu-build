"""STT lokal dengan faster-whisper (CPU, int8)."""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.config import Settings
from src.utils.logging_config import logger
from src.voice.audio import STT_RATE, SAMPLE_WIDTH, pcm16_to_float32

ALLOWED_LANGUAGES = ("id", "en")
MIN_SAMPLES = STT_RATE // 4  # < 0,25 detik: abaikan

# Frasa yang sering "dikarang" Whisper dari keheningan/noise.
_HALLUCINATIONS = (
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "thanks for watching",
    "thank you for watching",
    "subtitles by",
    "amara.org",
    "subscribe",
)
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    duration: float


def is_hallucination(text: str) -> bool:
    """True bila teks kosong/hanya tanda baca atau frasa halusinasi Whisper yang dikenal."""
    normalized = _PUNCT.sub("", text).strip().lower()
    if not normalized:
        return True
    return any(phrase in normalized for phrase in _HALLUCINATIONS)


class WhisperSTT:
    def __init__(self, model_size: str, models_dir: Path, threads: int = 4, default_language: str = "id"):
        self._model_size = model_size
        self._download_root = str(models_dir / "whisper")
        self._threads = threads
        self._default_language = default_language
        self._model = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(
                self._model_size,
                device="cpu",
                compute_type="int8",
                cpu_threads=self._threads,
                download_root=self._download_root,
            )
        return self._model

    async def warm_up(self) -> None:
        """Muat model sekarang (bukan saat ujaran pertama) supaya respons pertama tidak lambat."""
        await asyncio.get_running_loop().run_in_executor(self._executor, self._load)

    def _transcribe_sync(self, pcm: bytes, language_hint: Optional[str]) -> Optional[Transcript]:
        samples = pcm16_to_float32(pcm)
        if len(samples) < MIN_SAMPLES:
            return None
        model = self._load()
        options = dict(
            beam_size=1,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=True,
            no_speech_threshold=0.6,
        )
        # Dengan `language_hint` deteksi dilewati (hemat ~satu pass encoder, hampir separuh waktu).
        hint = language_hint if language_hint in ALLOWED_LANGUAGES else None
        segments, info = model.transcribe(samples, language=hint, **options)
        language = hint or info.language
        if language not in ALLOWED_LANGUAGES:
            # Deteksi singkat sering salah (mis. Melayu); paksa ke bahasa bawaan.
            language = self._default_language
            segments, info = model.transcribe(samples, language=language, **options)

        text = " ".join(seg.text.strip() for seg in segments).strip()
        if is_hallucination(text):
            return None
        return Transcript(text=text, language=language, duration=len(samples) / STT_RATE)

    async def transcribe(self, pcm: bytes, language: Optional[str] = None) -> Optional[Transcript]:
        """PCM 16 kHz mono s16le -> Transcript, atau None bila tidak ada ucapan yang jelas.

        `language` ("id"/"en") melewati deteksi otomatis; None = deteksi (lebih lambat).
        """
        if len(pcm) < MIN_SAMPLES * SAMPLE_WIDTH:
            return None
        try:
            return await asyncio.get_running_loop().run_in_executor(
                self._executor, self._transcribe_sync, pcm, language
            )
        except Exception:
            logger.exception("STT gagal")
            return None

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def build_stt(settings: Settings) -> WhisperSTT:
    return WhisperSTT(
        settings.whisper_model, settings.models_dir, settings.stt_threads, settings.voice_default_language
    )
