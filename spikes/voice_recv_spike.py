"""Spike Fase 0: bisakah bot MENERIMA audio voice yang bisa dipahami (DAVE aktif)?

Skrip ini sengaja berdiri sendiri dan tidak dipakai bot utama. Hasilnya menentukan
go/no-go untuk Fase 4 (voice masuk).

Cara pakai (satu orang harus bicara di voice channel selama perekaman):

    export DISCORD_BOT_TOKEN=...        # atau isi di .env
    export SPIKE_CHANNEL_ID=123456789   # ID voice channel uji
    uv run python spikes/voice_recv_spike.py              # pakai shim DAVE proyek (bawaan)
    SPIKE_CLIENT=plain uv run python spikes/voice_recv_spike.py   # pembanding: tanpa shim DAVE

Hasil: WAV per pembicara di spikes/out/. Dengarkan filenya:
  - suara jelas        -> GO (shim DAVE bekerja)
  - desis/noise/kosong -> NO-GO

Skrip juga mencetak statistik dekripsi (decrypted/passthrough/dropped). Bila `dropped` besar dan
`decrypted` nol, sesi DAVE tidak pernah siap. Bila `plain` jernih tapi shim tidak, shim yang bermasalah.
"""

import asyncio
import os
import sys
import wave
from collections import defaultdict
from importlib import metadata
from pathlib import Path

# Dijalankan sebagai skrip, sys.path[0] adalah spikes/; tambahkan root proyek agar `src` bisa diimpor.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import discord  # noqa: E402
import numpy as np  # noqa: E402
from discord.ext import voice_recv  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

from src.voice.dave import DaveVoiceRecvClient  # noqa: E402

load_dotenv()

TOKEN = os.environ["DISCORD_BOT_TOKEN"]
CHANNEL_ID = int(os.environ["SPIKE_CHANNEL_ID"])
RECORD_SECONDS = int(os.getenv("SPIKE_SECONDS", "15"))
CLIENT_CLS = voice_recv.VoiceRecvClient if os.getenv("SPIKE_CLIENT") == "plain" else DaveVoiceRecvClient
OUT_DIR = Path(__file__).parent / "out"

# Discord mengirim PCM 48 kHz, 16-bit, stereo.
SAMPLE_RATE, CHANNELS, SAMPLE_WIDTH = 48000, 2, 2

pcm_by_user: dict[str, bytearray] = defaultdict(bytearray)


def on_voice(user: discord.User | discord.Member | None, data: voice_recv.VoiceData) -> None:
    name = getattr(user, "display_name", None) or "unknown"
    if data.pcm:
        pcm_by_user[name].extend(data.pcm)


def report_versions() -> None:
    for pkg in ("discord.py", "discord-ext-voice-recv", "davey", "PyNaCl"):
        try:
            print(f"  {pkg}: {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            print(f"  {pkg}: TIDAK TERPASANG")


def save_and_report() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    if not pcm_by_user:
        print("NO-GO: tidak ada audio yang diterima sama sekali.")
        return
    for name, pcm in pcm_by_user.items():
        path = OUT_DIR / f"{name}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(CHANNELS)
            wav.setsampwidth(SAMPLE_WIDTH)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(bytes(pcm))
        seconds = len(pcm) / (SAMPLE_RATE * CHANNELS * SAMPLE_WIDTH)
        rms = int(np.sqrt(np.mean(np.frombuffer(bytes(pcm), dtype=np.int16).astype(np.float64) ** 2)))
        print(f"  {name}: {seconds:.1f}s audio, RMS={rms} -> {path}")
    print("Dengarkan file WAV di atas untuk memutuskan GO / NO-GO.")


async def main() -> None:
    print("Versi paket:")
    report_versions()

    client = discord.Client(intents=discord.Intents.default())
    done = asyncio.Event()

    @client.event
    async def on_ready() -> None:
        try:
            channel = client.get_channel(CHANNEL_ID) or await client.fetch_channel(CHANNEL_ID)
            vc = await channel.connect(cls=CLIENT_CLS)
            vc.listen(voice_recv.BasicSink(on_voice))
            print(f"Merekam {RECORD_SECONDS} detik di #{channel.name}. Silakan bicara...")
            await asyncio.sleep(RECORD_SECONDS)
            stats = getattr(vc, "dave_decryptor", None)
            if stats is not None:
                print(f"DAVE: decrypted={stats.decrypted} passthrough={stats.passthrough} dropped={stats.dropped}")
            vc.stop_listening()
            await vc.disconnect()
        except Exception as exc:  # spike: tampilkan apa adanya
            print(f"GAGAL: {type(exc).__name__}: {exc}")
        finally:
            done.set()

    async with client:
        task = asyncio.create_task(client.start(TOKEN))
        await done.wait()
        await client.close()
        await asyncio.gather(task, return_exceptions=True)

    save_and_report()


if __name__ == "__main__":
    asyncio.run(main())
