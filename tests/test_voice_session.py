import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import discord
import numpy as np
import pytest

from src.agent.types import Turn
from src.config import Settings
from src.llm.types import LLMError
from src.voice.dave import DaveVoiceRecvClient
from src.voice.session import VoiceManager, VoiceSession
from src.voice.stt import Transcript

PCM = b"\x01\x02" * 2000  # PCM palsu 48k


def user(uid=1, name="Fian"):
    return NS(id=uid, display_name=name, bot=False)


class FakeSTT:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def transcribe(self, pcm, language=None):
        self.calls.append(language)
        item = self.results.pop(0) if len(self.results) > 1 else self.results[0]
        return item


class FakeTTS:
    def __init__(self):
        self.spoken = []

    async def synthesize(self, text, language=None):
        self.spoken.append(text)
        return PCM if text.strip() else b""


class FakeAgent:
    def __init__(self, deltas=("Halo ", "semua, apa kabar? ", "Aku baik-baik saja."), error=None, gate=None,
                 gate_at=0):
        self.deltas = deltas
        self.error = error
        self.gate = gate
        self.gate_at = gate_at  # tahan aliran mulai dari potongan ke-N sampai gate di-set
        self.turns = []
        self.persona = NS(error_reply="maaf error", name="Kurisu")

    async def respond_stream(self, turn):
        self.turns.append(turn)
        if self.error:
            raise self.error
        for i, d in enumerate(self.deltas):
            if self.gate is not None and i >= self.gate_at:
                await self.gate.wait()
            yield d


def make_session(stt=None, agent=None, tts=None, **settings_kw):
    vc = MagicMock(spec=DaveVoiceRecvClient)
    vc.is_playing.return_value = False
    vc.is_connected.return_value = True
    vc.disconnect = AsyncMock()
    channel = NS(id=500, name="voice", guild=NS(id=9))
    settings = Settings(discord_token="t", owner_id=1, **settings_kw)
    session = VoiceSession(
        voice_client=vc, channel=channel, agent=agent or FakeAgent(), tts=tts or FakeTTS(),
        stt=stt or FakeSTT([Transcript("halo kurisu", "id", 1.0)]), settings=settings,
        vad_factory=lambda: (lambda frame: True),
    )
    return session, vc


async def test_utterance_flows_through_stt_agent_tts_player():
    agent, tts = FakeAgent(), FakeTTS()
    session, vc = make_session(agent=agent, tts=tts)

    await session._handle(user(), PCM)

    turn = agent.turns[0]
    assert (turn.mode, turn.text, turn.author_name, turn.channel_id, turn.guild_id) == ("voice", "halo kurisu", "Fian", 500, 9)
    assert turn.is_trusted is True  # id 1 == owner_id
    assert tts.spoken == ["Halo semua, apa kabar?", "Aku baik-baik saja."]
    assert vc.play.called
    assert session.last_latency is not None


async def test_no_transcript_means_no_response():
    agent = FakeAgent()
    session, vc = make_session(stt=FakeSTT([None]), agent=agent)
    await session._handle(user(), PCM)
    assert agent.turns == [] and not vc.play.called


async def test_llm_error_speaks_in_character_error():
    tts = FakeTTS()
    session, _ = make_session(agent=FakeAgent(error=LLMError("x")), tts=tts)
    await session._handle(user(), PCM)
    assert tts.spoken == ["maaf error"]


async def test_unexpected_error_does_not_crash_session():
    tts = FakeTTS()
    session, _ = make_session(agent=FakeAgent(error=RuntimeError("boom")), tts=tts)
    await session._handle(user(), PCM)  # tidak melempar
    assert tts.spoken == []


async def test_language_hint_is_sticky_and_redetected_periodically():
    stt = FakeSTT([Transcript("x", "en", 1.0)])
    session, _ = make_session(stt=stt, stt_language="auto")
    for _ in range(6):
        await session._handle(user(), PCM)
    # ujaran 1: tanpa hint; 2-4: 'en'; ujaran 5: deteksi ulang (count=4); 6: 'en'
    assert stt.calls == [None, "en", "en", "en", None, "en"]


async def test_language_hint_is_per_user():
    stt = FakeSTT([Transcript("x", "en", 1.0)])
    session, _ = make_session(stt=stt, stt_language="auto")
    await session._handle(user(1), PCM)
    await session._handle(user(2), PCM)
    assert stt.calls == [None, None]


async def test_barge_in_while_speaking_stops_audio_and_cancels_response():
    gate = asyncio.Event()
    agent = FakeAgent(gate=gate, gate_at=2)  # kalimat pertama terucap, sisanya tertahan
    session, vc = make_session(agent=agent)
    vc.play.side_effect = lambda *_a, **_k: setattr(vc.is_playing, "return_value", True)

    handle = asyncio.create_task(session._handle(user(), PCM))
    await asyncio.sleep(0.05)
    assert vc.play.called and session.busy  # bot sedang berbicara

    session._on_speech_start(user(2, "Teman"))  # orang lain mulai bicara
    await asyncio.wait_for(handle, timeout=2)  # worker tidak ikut mati

    assert session.interruptions == 1
    assert session._response.cancelled()
    vc.stop.assert_called()  # suara dihentikan seketika
    assert vc.play.call_args.args[0].read() == b""  # sumber audio dikosongkan


async def test_speech_start_while_still_thinking_does_not_cancel_response():
    """Selama menunggu LLM, noise/kalimat tambahan tidak boleh membatalkan respons (bug: tak pernah menjawab)."""
    gate = asyncio.Event()
    session, vc = make_session(agent=FakeAgent(gate=gate, gate_at=0))

    handle = asyncio.create_task(session._handle(user(), PCM))
    await asyncio.sleep(0.05)
    assert session.busy and not vc.play.called  # masih "berpikir"

    session._on_speech_start(user(2))
    await asyncio.sleep(0.05)
    assert session.interruptions == 0 and not session._response.done()

    gate.set()
    await asyncio.wait_for(handle, timeout=2)
    assert vc.play.called  # jawabannya tetap keluar


async def test_new_utterance_supersedes_pending_response():
    gate = asyncio.Event()
    agent = FakeAgent(gate=gate, gate_at=0)
    session, _ = make_session(agent=agent)
    await session.start()
    try:
        await session._on_utterance(user(), PCM)
        await asyncio.sleep(0.05)
        first = session._response
        assert first is not None and not first.done()

        await session._on_utterance(user(), PCM)  # ujaran lengkap baru, saat jawaban pertama belum keluar
        await asyncio.sleep(0.1)
        assert first.cancelled()  # diganti
        assert session._response is not first and len(agent.turns) == 2
    finally:
        await session.close()


async def test_low_confidence_language_is_not_made_sticky():
    stt = FakeSTT([Transcript("halo", "en", 1.0, confident=False)])
    session, _ = make_session(stt=stt, stt_language="auto")
    for _ in range(3):
        await session._handle(user(), PCM)
    assert stt.calls == [None, None, None]  # selalu deteksi ulang, tidak dikunci ke 'en'


async def test_forced_stt_language_is_always_the_hint():
    stt = FakeSTT([Transcript("halo", "id", 1.0)])
    session, _ = make_session(stt=stt, stt_language="id")
    for _ in range(3):
        await session._handle(user(), PCM)
    assert stt.calls == ["id", "id", "id"]


async def test_speech_start_when_idle_is_not_an_interruption():
    session, vc = make_session()
    session._on_speech_start(user())
    assert session.interruptions == 0
    vc.stop.assert_not_called()


async def test_worker_survives_cancelled_response_and_handles_next():
    gate = asyncio.Event()
    agent = FakeAgent(gate=gate)
    session, _ = make_session(agent=agent)
    await session.start()
    try:
        await session._on_utterance(user(), PCM)
        await asyncio.sleep(0.05)
        session._on_speech_start(user(2))  # barge-in
        await asyncio.sleep(0.05)

        gate.set()  # ujaran berikutnya boleh lancar
        await session._on_utterance(user(), PCM)
        await asyncio.sleep(0.2)
        assert len(agent.turns) == 2
    finally:
        await session.close()


async def test_queue_overflow_drops_instead_of_blocking():
    session, _ = make_session()
    for _ in range(10):
        await asyncio.wait_for(session._on_utterance(user(), PCM), timeout=1)
    assert session._queue.qsize() == 4


async def test_say_speaks_sentences_and_caps_length():
    tts = FakeTTS()
    session, _ = make_session(tts=tts)
    await session.say("Satu kalimat. Dua kalimat! " + "x" * 2000)
    assert tts.spoken[:2] == ["Satu kalimat.", "Dua kalimat!"]
    assert sum(len(s) for s in tts.spoken) <= 600


async def test_close_disconnects_and_stops_listening():
    session, vc = make_session()
    await session.start()
    await session.close()
    vc.stop_listening.assert_called_once()
    vc.disconnect.assert_awaited_once()


class TestManager:
    def _manager(self):
        return VoiceManager(FakeAgent(), FakeTTS(), FakeSTT([None]), Settings(discord_token="t"))

    def _channel(self, cid=500, gid=9):
        vc = MagicMock(spec=DaveVoiceRecvClient)
        vc.is_playing.return_value = False
        vc.is_connected.return_value = True
        vc.disconnect = AsyncMock()
        ch = MagicMock()
        ch.id, ch.guild = cid, NS(id=gid)
        ch.connect = AsyncMock(return_value=vc)
        return ch, vc

    async def test_join_creates_one_session_per_guild(self, monkeypatch):
        monkeypatch.setattr("src.voice.session.WebRtcVad", lambda *_: (lambda f: False))
        m = self._manager()
        ch, vc = self._channel()
        s1 = await m.join(ch)
        s2 = await m.join(ch)
        assert s1 is s2 and m.get(9) is s1
        assert ch.connect.await_count == 1
        await m.close_all()

    async def test_switching_channel_leaves_old_session(self, monkeypatch):
        monkeypatch.setattr("src.voice.session.WebRtcVad", lambda *_: (lambda f: False))
        m = self._manager()
        ch1, vc1 = self._channel(500)
        ch2, vc2 = self._channel(600)
        await m.join(ch1)
        await m.join(ch2)
        vc1.disconnect.assert_awaited_once()
        assert m.get(9).channel.id == 600
        await m.close_all()

    async def test_leave_unknown_guild(self):
        assert await self._manager().leave(123) is False

    async def test_get_none_guild(self):
        assert self._manager().get(None) is None


async def test_default_stt_language_is_english_without_detection():
    stt = FakeSTT([Transcript("hi", "en", 1.0)])
    session, _ = make_session(stt=stt)  # stt_language bawaan
    for _ in range(3):
        await session._handle(user(), PCM)
    assert stt.calls == ["en", "en", "en"]
