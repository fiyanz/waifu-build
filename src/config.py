"""Konfigurasi tunggal bot. Semua pembacaan environment variable ada di sini."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import discord
from dotenv import load_dotenv

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass(frozen=True)
class Settings:
    # Discord
    discord_token: str
    prefix: str = "!"
    owner_id: Optional[int] = None
    debug: bool = False
    keywords: tuple[str, ...] = ()
    trusted_user_ids: frozenset[int] = frozenset()  # allow-list untuk tool aksi (selain owner)

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_model: str = ""
    openrouter_summary_model: Optional[str] = None
    # Model "penalaran" berpikir dulu sebelum menjawab (lambat, dan bisa menghabiskan MAX_TOKENS sehingga
    # jawaban kosong). "" = bawaan model; "minimal"/"low" = berpikir sesedikit mungkin. Diabaikan model yang tak mendukung.
    openrouter_reasoning_effort: str = ""
    openrouter_base_url: str = DEFAULT_BASE_URL

    # Agent
    persona: str = "kurisu"
    personas_dir: Path = Path("personas")
    temperature: float = 0.7
    max_tokens: int = 500
    chat_cooldown_seconds: float = 3.0
    # Setelah bot membalas seseorang, pesan lanjutan orang itu di channel yang sama dijawab tanpa mention. 0 = mati.
    conversation_window_seconds: float = 120.0
    history_max_messages: int = 20
    history_context_messages: int = 10

    # Penyimpanan
    data_dir: Path = Path("data")

    # Voice
    models_dir: Path = Path("models")
    stt_language: str = "auto"  # "auto" (deteksi) | "id" | "en" (paksa; paling andal untuk satu bahasa)
    voice_default_language: str = "en"  # "id" | "en": bahasa bila deteksi ambigu
    tts_en_engine: str = "kokoro"  # "kokoro" (natural, lebih berat) | "piper" (cepat)
    kokoro_voice: str = "af_heart"
    kokoro_threads: int = 4  # 16 thread (bawaan) justru lebih lambat di CPU hybrid
    piper_voice_id: str = "id_ID-news_tts-medium"
    piper_voice_en: str = "en_US-lessac-medium"
    # Penala "kehidupan" suara Piper. pitch > 1 = lebih tinggi (tempo tetap); speed > 1 = lebih cepat;
    # noise_scale/noise_w = variasi nada dan ritme (lebih tinggi = lebih ekspresif, terlalu tinggi = bergetar).
    piper_pitch: float = 1.0
    piper_speed: float = 1.0
    piper_noise_scale: float = 0.667
    piper_noise_w: float = 0.8
    kokoro_speed: float = 1.0
    whisper_model: str = "base"  # small ~3x lebih lambat di CPU ini (RTF 0,7-0,9)
    stt_threads: int = 4
    voice_silence_ms: int = 700  # jeda hening yang menandai ujaran selesai

    def is_trusted(self, user_id: int) -> bool:
        """Owner atau anggota allow-list. Hanya merekalah yang boleh memicu tool aksi Discord."""
        return user_id == self.owner_id or user_id in self.trusted_user_ids

    def redacted(self) -> dict:
        """Representasi aman untuk log (tanpa rahasia)."""
        data = {k: getattr(self, k) for k in self.__dataclass_fields__}
        data["discord_token"] = "[REDACTED]"
        data["openrouter_api_key"] = "[REDACTED]"
        return data


def parse_keywords(raw: str) -> tuple[str, ...]:
    """Pisahkan KEYWORDS dengan koma, buang spasi dan entri kosong."""
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_int(name: str, raw: Optional[str]) -> Optional[int]:
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} harus berupa angka, bukan {raw!r}") from None


def _parse_id_list(name: str, raw: Optional[str]) -> frozenset[int]:
    ids: set[int] = set()
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            ids.add(int(part))
        except ValueError:
            raise ValueError(f"{name} harus berisi angka dipisah koma, bukan {part!r}") from None
    return frozenset(ids)


def _parse_float(name: str, raw: Optional[str], default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        raise ValueError(f"{name} harus berupa angka, bukan {raw!r}") from None


def _choice(name: str, raw: Optional[str], allowed: tuple[str, ...], default: str) -> str:
    value = (raw or "").strip().lower()
    if not value:
        return default
    if value not in allowed:
        raise ValueError(f"{name} harus salah satu dari {', '.join(allowed)}, bukan {raw!r}")
    return value


def _parse_bool(raw: Optional[str]) -> bool:
    return (raw or "").strip().lower() in ("true", "1", "yes")


def load_settings(env: Optional[Mapping[str, str]] = None) -> Settings:
    """Baca Settings dari environment (atau mapping `env` untuk tes)."""
    if env is None:
        load_dotenv()
        env = os.environ

    required = {
        "DISCORD_BOT_TOKEN": env.get("DISCORD_BOT_TOKEN", "").strip(),
        "OPENROUTER_API_KEY": env.get("OPENROUTER_API_KEY", "").strip(),
        "OPENROUTER_MODEL": env.get("OPENROUTER_MODEL", "").strip(),
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(
            "Environment variable wajib belum diisi: " + ", ".join(missing)
        )

    summary_model = env.get("OPENROUTER_SUMMARY_MODEL", "").strip() or None

    return Settings(
        discord_token=required["DISCORD_BOT_TOKEN"],
        prefix=env.get("BOT_PREFIX", "!") or "!",
        owner_id=_parse_int("OWNER_ID", env.get("OWNER_ID")),
        debug=_parse_bool(env.get("DEBUG")),
        keywords=parse_keywords(env.get("KEYWORDS", "")),
        trusted_user_ids=_parse_id_list("TRUSTED_USER_IDS", env.get("TRUSTED_USER_IDS")),
        openrouter_api_key=required["OPENROUTER_API_KEY"],
        openrouter_model=required["OPENROUTER_MODEL"],
        openrouter_summary_model=summary_model,
        openrouter_reasoning_effort=_choice(
            "OPENROUTER_REASONING_EFFORT",
            env.get("OPENROUTER_REASONING_EFFORT"),
            ("", "none", "minimal", "low", "medium", "high"),
            "",
        ),
        openrouter_base_url=env.get("OPENROUTER_BASE_URL", "").strip() or DEFAULT_BASE_URL,
        persona=env.get("PERSONA", "").strip() or "kurisu",
        personas_dir=Path(env.get("PERSONAS_DIR", "personas")),
        temperature=_parse_float("TEMPERATURE", env.get("TEMPERATURE"), 0.7),
        max_tokens=_parse_int("MAX_TOKENS", env.get("MAX_TOKENS")) or 500,
        chat_cooldown_seconds=_parse_float(
            "CHAT_COOLDOWN_SECONDS", env.get("CHAT_COOLDOWN_SECONDS"), 3.0
        ),
        conversation_window_seconds=_parse_float(
            "CONVERSATION_WINDOW_SECONDS", env.get("CONVERSATION_WINDOW_SECONDS"), 120.0
        ),
        data_dir=Path(env.get("DATA_DIR", "data")),
        models_dir=Path(env.get("MODELS_DIR", "models")),
        stt_language=_choice("STT_LANGUAGE", env.get("STT_LANGUAGE"), ("auto", "id", "en"), "auto"),
        voice_default_language=_choice("VOICE_DEFAULT_LANGUAGE", env.get("VOICE_DEFAULT_LANGUAGE"), ("id", "en"), "en"),
        tts_en_engine=_choice("TTS_EN_ENGINE", env.get("TTS_EN_ENGINE"), ("kokoro", "piper"), "kokoro"),
        kokoro_voice=env.get("KOKORO_VOICE", "").strip() or "af_heart",
        kokoro_threads=_parse_int("KOKORO_THREADS", env.get("KOKORO_THREADS")) or 4,
        piper_voice_id=env.get("PIPER_VOICE_ID", "").strip() or "id_ID-news_tts-medium",
        piper_voice_en=env.get("PIPER_VOICE_EN", "").strip() or "en_US-lessac-medium",
        piper_pitch=_parse_float("PIPER_PITCH", env.get("PIPER_PITCH"), 1.0),
        piper_speed=_parse_float("PIPER_SPEED", env.get("PIPER_SPEED"), 1.0),
        piper_noise_scale=_parse_float("PIPER_NOISE_SCALE", env.get("PIPER_NOISE_SCALE"), 0.667),
        piper_noise_w=_parse_float("PIPER_NOISE_W", env.get("PIPER_NOISE_W"), 0.8),
        kokoro_speed=_parse_float("KOKORO_SPEED", env.get("KOKORO_SPEED"), 1.0),
        whisper_model=env.get("WHISPER_MODEL", "").strip() or "base",
        stt_threads=_parse_int("STT_THREADS", env.get("STT_THREADS")) or 4,
        voice_silence_ms=_parse_int("VOICE_SILENCE_MS", env.get("VOICE_SILENCE_MS")) or 700,
    )


def create_intents() -> discord.Intents:
    """Intents yang dibutuhkan: pesan + isi pesan (privileged) + voice states."""
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = False
    return intents
