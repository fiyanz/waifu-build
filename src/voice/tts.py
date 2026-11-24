"""TTS lokal: Kokoro (English) di CPU. Satu mesin, sintesis di thread tunggal, keluaran PCM format Discord."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import Settings
from src.utils.logging_config import logger
from src.voice.audio import clean_for_speech, to_discord_pcm


class TTSEngine(Protocol):
    """Engine sinkron: dijalankan di thread executor oleh TTSRouter."""

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Kembalikan (sampel mono, sample_rate)."""
        ...


class KokoroEngine:
    def __init__(self, model_path: Path, voices_path: Path, voice: str, threads: int = 4, speed: float = 1.0):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self._kokoro = Kokoro.from_session(session, str(voices_path))
        self._voice = voice
        self._speed = speed

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        samples, rate = self._kokoro.create(text, voice=self._voice, speed=self._speed, lang="en-us")
        return samples, rate


class TTSRouter:
    """Bungkus engine: bersihkan teks untuk ucapan, sintesis di thread tunggal, keluarkan PCM Discord."""

    def __init__(self, engine: TTSEngine):
        self._engine = engine
        # Satu thread: membatasi beban CPU dan menghindari sesi onnx dipakai paralel.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    async def synthesize(self, text: str) -> bytes:
        """Teks -> PCM 48 kHz stereo s16le. Teks kosong setelah dibersihkan menghasilkan b''."""
        text = clean_for_speech(text)
        if not text:
            return b""

        def work() -> bytes:
            samples, rate = self._engine.synthesize(text)
            return to_discord_pcm(samples, rate)

        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def build_tts_router(settings: Settings) -> TTSRouter:
    """Muat Kokoro. Gagal (FileNotFoundError) bila file modelnya belum diunduh."""
    base = settings.models_dir / "kokoro"
    model, voices = base / "kokoro-v1.0.int8.onnx", base / "voices-v1.0.bin"
    if not (model.is_file() and voices.is_file()):
        raise FileNotFoundError(
            f"Model Kokoro tidak ada di {base}. Jalankan: uv run python scripts/download_models.py"
        )
    engine = KokoroEngine(model, voices, settings.kokoro_voice, settings.kokoro_threads, settings.kokoro_speed)
    logger.info("TTS siap (Kokoro, suara %s)", settings.kokoro_voice)
    return TTSRouter(engine)
