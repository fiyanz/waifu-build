"""Hasilkan WAV contoh suara Kokoro (English) dengan beberapa suara/kecepatan agar bisa dipilih.

    uv run python scripts/tts_samples.py
    uv run python scripts/tts_samples.py "another sentence"

Hasil di spikes/out/tts/. Dengarkan lalu salin KOKORO_VOICE / KOKORO_SPEED terbaik ke .env.
"""

import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.voice.tts import KokoroEngine  # noqa: E402

MODELS = Path("models")
OUT = Path("spikes/out/tts")
EN_TEXT = "Huh? Don't call me Christina! ...I-it's not like I care or anything. Hmph."
KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sky", "af_kore", "af_nova", "af_jessica"]


def save(path: Path, samples: np.ndarray, rate: int) -> None:
    if samples.dtype != np.int16:
        samples = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    print(f"  {path}  ({len(samples) / rate:.1f}s)")


def main() -> None:
    text = sys.argv[1] if len(sys.argv) > 1 else EN_TEXT
    OUT.mkdir(parents=True, exist_ok=True)
    base = MODELS / "kokoro"
    for voice in KOKORO_VOICES:
        for speed in (1.0, 1.1):
            engine = KokoroEngine(base / "kokoro-v1.0.int8.onnx", base / "voices-v1.0.bin", voice, speed=speed)
            save(OUT / f"en_{voice}_x{speed}.wav", *engine.synthesize(text))


if __name__ == "__main__":
    main()
