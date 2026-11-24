"""Integrasi dengan MODEL SUNGGUHAN. Dilewati otomatis bila model belum diunduh.

Menjalankan rantai penerimaan penuh tanpa Discord:
suara (TTS) -> frame 20 ms 48 kHz stereo -> UtteranceSink (downmix + WebRTC VAD asli + segmenter) -> Whisper.
"""

import asyncio
import re
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from src.config import load_settings
from src.voice.audio import DISCORD_FRAME_BYTES
from src.voice.receiver import UtteranceSink
from src.voice.stt import build_stt
from src.voice.tts import build_tts_router
from src.voice.vad import WebRtcVad

MODELS = Path("models")
HAVE_MODELS = (MODELS / "piper" / "id_ID-news_tts-medium.onnx").is_file() and any(
    (MODELS / "whisper").glob("models--*base*")
)

def similarity(a: str, b: str) -> float:
    """Kemiripan teks 0..1 setelah dinormalkan. ASR tidak deterministik (Piper memakai derau acak, dan
    nama diri seperti 'Kurisu' di luar kosakata Whisper), jadi tes tidak boleh menuntut kecocokan persis."""
    norm = lambda t: re.sub(r"[^\w\s]", "", t.lower()).split()
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


MIN_SIMILARITY = 0.7  # noise/rantai rusak menghasilkan teks yang jauh di bawah ini

pytestmark = pytest.mark.skipif(not HAVE_MODELS, reason="model belum diunduh (scripts/download_models.py)")


@pytest.fixture(scope="module")
def settings():
    env = {"DISCORD_BOT_TOKEN": "x", "OPENROUTER_API_KEY": "x", "OPENROUTER_MODEL": "x", "WHISPER_MODEL": "base"}
    return load_settings(env)


@pytest.fixture(scope="module")
def engines(settings):
    tts = build_tts_router(settings)
    stt = build_stt(settings)
    yield tts, stt
    tts.close()
    stt.close()


async def test_tts_to_stt_roundtrip_indonesian(engines):
    tts, stt = engines
    reference = "Halo, aku Kurisu. Hari ini kita membahas teori relativitas."
    pcm = await tts.synthesize(reference, "id")
    assert len(pcm) > 48000 * 4  # > 1 detik audio

    from src.voice.audio import downmix_to_stt
    transcript = await stt.transcribe(downmix_to_stt(pcm), "id")
    assert transcript is not None and transcript.language == "id"
    assert similarity(reference, transcript.text) >= MIN_SIMILARITY, transcript.text


async def test_full_receive_chain_from_discord_frames(engines):
    """Frame 20 ms 48 kHz stereo -> sink (VAD asli) -> ujaran utuh -> Whisper."""
    tts, stt = engines
    reference = "Kenapa kamu selalu terlambat? Aku sudah menunggu satu jam."
    speech = await tts.synthesize(reference, "id")
    frames = [speech[i : i + DISCORD_FRAME_BYTES] for i in range(0, len(speech), DISCORD_FRAME_BYTES)]
    frames = [f.ljust(DISCORD_FRAME_BYTES, b"\x00") for f in frames]

    got: list[bytes] = []

    async def on_utterance(user, pcm):
        got.append(pcm)

    sink = UtteranceSink(asyncio.get_running_loop(), lambda: WebRtcVad(2), on_utterance, silence_ms=500)
    sink.start()
    user = NS(id=1, display_name="Fian", bot=False)

    def feed():
        for f in frames:
            sink.write(user, NS(pcm=f))

    await asyncio.get_running_loop().run_in_executor(None, feed)
    for _ in range(60):  # tunggu poller menutup ujaran setelah paket berhenti
        if got:
            break
        await asyncio.sleep(0.1)
    sink.cleanup()

    assert len(got) >= 1, "VAD/segmenter tidak menghasilkan ujaran dari suara jernih"
    transcript = await stt.transcribe(b"".join(got), "id")
    assert transcript is not None
    assert similarity(reference, transcript.text) >= MIN_SIMILARITY, transcript.text
