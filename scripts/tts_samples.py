"""Hasilkan WAV contoh dengan berbagai setelan suara agar bisa didengarkan dan dipilih.

    uv run python scripts/tts_samples.py
    uv run python scripts/tts_samples.py "kalimat lain" "another sentence"

Hasil di spikes/out/tts/. Dengarkan lalu salin setelan terbaik ke .env.
"""

import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src.voice.tts import KokoroEngine, PiperEngine  # noqa: E402

MODELS = Path("models")
OUT = Path("spikes/out/tts")
ID_TEXT = "Hah? Jangan panggil aku Christina! ...B-bukan berarti aku peduli, ya. Hmph."
EN_TEXT = "Huh? Don't call me Christina! ...I-it's not like I care or anything. Hmph."

PIPER_VARIANTS = {
    "piper_default": dict(),
    "piper_ekspresif": dict(noise_scale=0.9, noise_w=1.0),
    "piper_imut": dict(pitch=1.1, noise_scale=0.9, noise_w=1.0),
    "piper_imut_cepat": dict(pitch=1.12, speed=1.1, noise_scale=1.0, noise_w=1.1),
    "piper_tinggi": dict(pitch=1.2, noise_scale=0.9, noise_w=1.0),
}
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
    id_text = sys.argv[1] if len(sys.argv) > 1 else ID_TEXT
    en_text = sys.argv[2] if len(sys.argv) > 2 else EN_TEXT
    OUT.mkdir(parents=True, exist_ok=True)

    piper_model = MODELS / "piper" / "id_ID-news_tts-medium.onnx"
    print("Indonesia (Piper):")
    for name, kwargs in PIPER_VARIANTS.items():
        save(OUT / f"id_{name}.wav", *PiperEngine(piper_model, **kwargs).synthesize(id_text))

    base = MODELS / "kokoro"
    print("English (Kokoro):")
    for voice in KOKORO_VOICES:
        for speed in (1.0, 1.1):
            engine = KokoroEngine(base / "kokoro-v1.0.int8.onnx", base / "voices-v1.0.bin", voice, speed=speed)
            save(OUT / f"en_{voice}_x{speed}.wav", *engine.synthesize(en_text))


if __name__ == "__main__":
    main()
