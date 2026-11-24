"""TTS lokal: Kokoro (English) + Piper (Indonesia/English) di balik satu router per bahasa."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Mapping, Optional, Protocol

import numpy as np

from src.config import Settings
from src.utils.logging_config import logger
from src.voice.audio import Language, clean_for_speech, detect_language, to_discord_pcm


class TTSEngine(Protocol):
    """Engine sinkron: dijalankan di thread executor oleh TTSRouter."""

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Kembalikan (sampel mono, sample_rate)."""
        ...


class PiperEngine:
    def __init__(
        self,
        model_path: Path,
        *,
        pitch: float = 1.0,
        speed: float = 1.0,
        noise_scale: Optional[float] = None,
        noise_w: Optional[float] = None,
    ):
        from piper import PiperVoice, SynthesisConfig

        if pitch <= 0 or speed <= 0:
            raise ValueError("pitch dan speed harus > 0")
        self._voice = PiperVoice.load(model_path)
        self._pitch = pitch
        # Pitch dinaikkan dengan memutar sampel pada sample rate lebih tinggi (nada naik, durasi turun);
        # length_scale dinaikkan setara agar tempo bicara tetap.
        self._syn = SynthesisConfig(
            length_scale=(pitch / speed),
            noise_scale=noise_scale,
            noise_w_scale=noise_w,
        )

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        parts = [chunk.audio_int16_array for chunk in self._voice.synthesize(text, self._syn)]
        audio = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)
        return audio, int(self._voice.config.sample_rate * self._pitch)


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
    """Pilih engine menurut bahasa, sintesis di thread tunggal, keluarkan PCM format Discord."""

    def __init__(self, engines: Mapping[Language, TTSEngine], default: Language = "id"):
        if not engines:
            raise ValueError("TTSRouter butuh minimal satu engine")
        self._engines = dict(engines)
        self._default = default if default in self._engines else next(iter(self._engines))
        # Satu thread: membatasi beban CPU dan menghindari sesi onnx dipakai paralel.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

    @property
    def languages(self) -> list[str]:
        return sorted(self._engines)

    def resolve_language(self, text: str, language: Optional[Language] = None) -> Language:
        lang = language or detect_language(text, self._default)
        return lang if lang in self._engines else self._default

    async def synthesize(self, text: str, language: Optional[Language] = None) -> bytes:
        """Teks -> PCM 48 kHz stereo s16le. Teks kosong setelah dibersihkan menghasilkan b''."""
        text = clean_for_speech(text)
        if not text:
            return b""
        engine = self._engines[self.resolve_language(text, language)]

        def work() -> bytes:
            samples, rate = engine.synthesize(text)
            return to_discord_pcm(samples, rate)

        return await asyncio.get_running_loop().run_in_executor(self._executor, work)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def _piper_path(settings: Settings, voice: str) -> Path:
    return settings.models_dir / "piper" / f"{voice}.onnx"


def _piper(path: Path, settings: Settings) -> PiperEngine:
    return PiperEngine(
        path,
        pitch=settings.piper_pitch,
        speed=settings.piper_speed,
        noise_scale=settings.piper_noise_scale,
        noise_w=settings.piper_noise_w,
    )


def build_tts_router(settings: Settings) -> TTSRouter:
    """Muat engine yang file modelnya tersedia. Gagal bila tidak ada satu pun."""
    engines: dict[Language, TTSEngine] = {}

    id_path = _piper_path(settings, settings.piper_voice_id)
    if id_path.is_file():
        engines["id"] = _piper(id_path, settings)
    else:
        logger.warning("Model Piper Indonesia tidak ditemukan: %s", id_path)

    if settings.tts_en_engine == "kokoro":
        base = settings.models_dir / "kokoro"
        model, voices = base / "kokoro-v1.0.int8.onnx", base / "voices-v1.0.bin"
        if model.is_file() and voices.is_file():
            engines["en"] = KokoroEngine(
                model, voices, settings.kokoro_voice, settings.kokoro_threads, settings.kokoro_speed
            )
        else:
            logger.warning("Model Kokoro tidak ditemukan di %s", base)
    else:
        en_path = _piper_path(settings, settings.piper_voice_en)
        if en_path.is_file():
            engines["en"] = _piper(en_path, settings)
        else:
            logger.warning("Model Piper English tidak ditemukan: %s", en_path)

    if not engines:
        raise FileNotFoundError(
            f"Tidak ada model TTS di {settings.models_dir}. Jalankan: uv run python scripts/download_models.py"
        )
    logger.info("TTS siap untuk bahasa: %s", ", ".join(sorted(engines)))
    return TTSRouter(engines, default=settings.voice_default_language)  # type: ignore[arg-type]
