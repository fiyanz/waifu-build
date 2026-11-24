"""Unduh model suara ke folder models/ (idempoten: file yang sudah ada dilewati).

    uv run python scripts/download_models.py            # semua
    uv run python scripts/download_models.py kokoro whisper

Model:
  kokoro   TTS English (Kokoro v1.0 int8, ~90MB)        lisensi Apache-2.0
  whisper  STT faster-whisper (ukuran dari WHISPER_MODEL, bawaan "base")
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))

KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"

FILES = {
    "kokoro": [
        (f"{KOKORO_BASE}/kokoro-v1.0.int8.onnx", MODELS_DIR / "kokoro" / "kokoro-v1.0.int8.onnx"),
        (f"{KOKORO_BASE}/voices-v1.0.bin", MODELS_DIR / "kokoro" / "voices-v1.0.bin"),
    ],
}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  lewati (sudah ada): {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  unduh {url}")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and sys.stdout.isatty():
                print(f"\r    {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)  # atomik: file setengah jadi tidak pernah dianggap lengkap


def download_whisper() -> None:
    from faster_whisper import WhisperModel

    size = os.getenv("WHISPER_MODEL", "base")
    print(f"  faster-whisper '{size}' -> {MODELS_DIR / 'whisper'}")
    WhisperModel(size, device="cpu", compute_type="int8", download_root=str(MODELS_DIR / "whisper"))


def main(targets: list[str]) -> int:
    targets = targets or ["kokoro", "whisper"]
    unknown = [t for t in targets if t not in ("kokoro", "whisper")]
    if unknown:
        print(f"Target tidak dikenal: {unknown}")
        return 2
    for target in targets:
        print(f"[{target}]")
        if target == "whisper":
            download_whisper()
        else:
            for url, dest in FILES[target]:
                download(url, dest)
    print("Selesai.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
