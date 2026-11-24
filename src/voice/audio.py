"""Helper audio dan teks-untuk-ucapan yang murni (tanpa I/O), mudah diuji."""

from __future__ import annotations

import re
import numpy as np

# Format PCM Discord: 48 kHz, 16-bit little-endian, stereo.
DISCORD_RATE = 48000
DISCORD_CHANNELS = 2
SAMPLE_WIDTH = 2
FRAME_MS = 20
DISCORD_FRAME_BYTES = DISCORD_RATE * FRAME_MS // 1000 * DISCORD_CHANNELS * SAMPLE_WIDTH  # 3840

# Format untuk STT/VAD: 16 kHz mono.
STT_RATE = 16000
STT_FRAME_SAMPLES = STT_RATE * FRAME_MS // 1000  # 320
STT_FRAME_BYTES = STT_FRAME_SAMPLES * SAMPLE_WIDTH  # 640

def to_discord_pcm(samples: np.ndarray, rate: int) -> bytes:
    """Ubah audio mono (float32 -1..1 atau int16) pada `rate` menjadi PCM 48 kHz stereo s16le."""
    import av

    mono = np.asarray(samples)
    if mono.dtype != np.int16:
        mono = (np.clip(mono, -1.0, 1.0) * 32767).astype(np.int16)
    if mono.size == 0:
        return b""

    frame = av.AudioFrame.from_ndarray(mono.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="s16", layout="stereo", rate=DISCORD_RATE)

    out: list[bytes] = []
    for f in [*resampler.resample(frame), *resampler.resample(None)]:
        out.append(f.to_ndarray().tobytes())
    return b"".join(out)


def downmix_to_stt(pcm: bytes) -> bytes:
    """48 kHz stereo s16le -> 16 kHz mono s16le (rata-rata kanal, lalu rata-rata per 3 sampel)."""
    stereo = np.frombuffer(pcm, dtype=np.int16)
    usable = len(stereo) - len(stereo) % (DISCORD_CHANNELS * 3)
    if usable <= 0:
        return b""
    mono = stereo[:usable].reshape(-1, DISCORD_CHANNELS).astype(np.int32).mean(axis=1)
    decimated = mono.reshape(-1, 3).mean(axis=1)
    return decimated.astype(np.int16).tobytes()


def pcm16_to_float32(pcm: bytes) -> np.ndarray:
    """s16le mono -> float32 -1..1 (format masukan faster-whisper)."""
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def rms(pcm: bytes) -> float:
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    return float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0


# ---- teks untuk ucapan --------------------------------------------------------

_URL = re.compile(r"https?://\S+")
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_BOLD = re.compile(r"(\*\*|__)(.+?)\1", re.DOTALL)  # **tebal** / __tebal__ -> isi dipertahankan
_ACTION = re.compile(r"\*[^*\n]{1,80}\*")  # *tersenyum* -> dibuang (deskripsi aksi)
_MD_CHARS = re.compile(r"[*_`~#>|]")
_EMOJI = re.compile(
    "["
    "\U0001f300-\U0001faff"  # simbol, emoji, pictograf
    "\U00002600-\U000027bf"  # simbol misc, dingbats
    "\U0001f000-\U0001f2ff"
    "‍️"
    "]+",
    flags=re.UNICODE,
)
_DISCORD_EMOJI = re.compile(r"<a?:\w+:\d+>")
_MENTION = re.compile(r"<[@#][!&]?\d+>")
_SPACES = re.compile(r"[ \t]+")


def clean_for_speech(text: str) -> str:
    """Buang markdown, emoji, URL, mention, dan deskripsi aksi supaya TTS tidak membacakannya."""
    text = _CODE_BLOCK.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _DISCORD_EMOJI.sub(" ", text)
    text = _BOLD.sub(r"\2", text)  # harus sebelum _ACTION, kalau tidak **x** ikut terbuang
    text = _ACTION.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    text = _MD_CHARS.sub("", text)
    text = _SPACES.sub(" ", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()
