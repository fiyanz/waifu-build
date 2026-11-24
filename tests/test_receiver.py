import asyncio
import threading
from types import SimpleNamespace as NS

import numpy as np

from src.voice.audio import DISCORD_FRAME_BYTES
from src.voice.receiver import UtteranceSink

SPEECH = (np.ones(DISCORD_FRAME_BYTES // 2, dtype=np.int16) * 1000).tobytes()
SILENCE = bytes(DISCORD_FRAME_BYTES)


def user(uid=1, bot=False):
    return NS(id=uid, display_name=f"u{uid}", bot=bot)


def vad_factory():
    return lambda frame: frame[:2] != b"\x00\x00"


class Collector:
    def __init__(self):
        self.utterances = []
        self.starts = []
        self.start_threads = []

    async def on_utterance(self, u, pcm):
        self.utterances.append((u.id, pcm))

    def on_start(self, u):
        self.starts.append(u.id)
        self.start_threads.append(threading.current_thread())


async def make_sink(collector, **kw):
    sink = UtteranceSink(
        asyncio.get_running_loop(), vad_factory, collector.on_utterance, collector.on_start,
        silence_ms=kw.pop("silence_ms", 100), **kw,
    )
    sink.start()
    return sink


async def feed_from_thread(sink, u, frames):
    """Meniru thread pembaca voice-recv yang memanggil write()."""
    def run():
        for f in frames:
            sink.write(u, NS(pcm=f))
    await asyncio.get_running_loop().run_in_executor(None, run)


async def wait_for(predicate, timeout=2.0):
    end = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < end, "timeout menunggu kondisi"
        await asyncio.sleep(0.01)


async def test_utterance_emitted_after_packets_stop():
    """Discord berhenti mengirim paket saat hening; poller harus menutup ujaran."""
    c = Collector()
    sink = await make_sink(c)
    await feed_from_thread(sink, user(7), [SPEECH] * 15)  # lalu tidak ada paket lagi
    await wait_for(lambda: c.utterances)
    uid, pcm = c.utterances[0]
    assert uid == 7 and len(pcm) >= 15 * 640 - 5 * 640  # 16 kHz mono, 20 ms = 640 byte
    sink.cleanup()


async def test_speech_start_callback_runs_on_event_loop_thread():
    c = Collector()
    sink = await make_sink(c)
    await feed_from_thread(sink, user(), [SPEECH] * 20)
    await wait_for(lambda: c.starts)
    assert c.start_threads[0] is threading.main_thread()  # bukan thread pembaca
    sink.cleanup()


async def test_users_are_segmented_independently():
    c = Collector()
    sink = await make_sink(c)
    await asyncio.gather(
        feed_from_thread(sink, user(1), [SPEECH] * 20),
        feed_from_thread(sink, user(2), [SPEECH] * 20),
    )
    await wait_for(lambda: len(c.utterances) == 2)
    assert {uid for uid, _ in c.utterances} == {1, 2}
    sink.cleanup()


async def test_ignores_bots_unknown_users_and_empty_audio():
    c = Collector()
    sink = await make_sink(c)
    await feed_from_thread(sink, user(bot=True), [SPEECH] * 20)
    await feed_from_thread(sink, None, [SPEECH] * 20)
    await feed_from_thread(sink, user(3), [b""] * 12)
    await asyncio.sleep(0.4)
    assert c.utterances == [] and c.starts == []
    sink.cleanup()


async def test_handler_exception_does_not_kill_poller():
    calls = []

    async def flaky(u, pcm):
        calls.append(u.id)
        if len(calls) == 1:
            raise RuntimeError("boom")

    sink = UtteranceSink(asyncio.get_running_loop(), vad_factory, flaky, None, silence_ms=100)
    sink.start()
    await feed_from_thread(sink, user(1), [SPEECH] * 20)
    await wait_for(lambda: len(calls) == 1)
    await feed_from_thread(sink, user(1), [SPEECH] * 20)
    await wait_for(lambda: len(calls) == 2)
    sink.cleanup()


async def test_wants_pcm_not_opus():
    sink = await make_sink(Collector())
    assert sink.wants_opus() is False
    sink.cleanup()


def test_cleanup_is_safe_after_loop_closed():
    """AudioSink.__del__ memanggil cleanup(); jangan melempar saat loop sudah tertutup."""
    loop = asyncio.new_event_loop()
    sink = UtteranceSink(loop, vad_factory, Collector().on_utterance)
    sink._poller = loop.create_task(asyncio.sleep(10))
    loop.run_until_complete(asyncio.sleep(0))
    loop.close()
    sink.cleanup()
    sink.cleanup()  # idempoten
