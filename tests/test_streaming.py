import asyncio
import json
from contextlib import aclosing

import pytest

from src.agent.loop import Agent
from src.agent.tools import build_default_registry
from src.agent.types import Turn
from src.llm.types import LLMError, LLMResult, ToolCall
from src.memory.history import ConversationHistory
from src.memory.store import MemoryStore
from src.utils.text import SentenceChunker

from .conftest import FakeProvider


@pytest.fixture
async def store():
    s = await MemoryStore(":memory:").open()
    yield s
    await s.close()


def turn(text="halo", mode="voice", channel_id=1):
    return Turn(channel_id=channel_id, author_id=1, author_name="Fian", text=text, mode=mode)


async def collect(agent, t):
    async with aclosing(agent.respond_stream(t)) as stream:
        return [d async for d in stream]


class TestSentenceChunker:
    def feed_all(self, deltas, **kw):
        c = SentenceChunker(**kw)
        out = []
        for d in deltas:
            out += c.feed(d)
        return out + c.flush()

    def test_splits_streamed_tokens_into_sentences(self):
        deltas = ["Halo ", "semua, ", "apa kabar? ", "Aku ", "baik-baik ", "saja."]
        assert self.feed_all(deltas) == ["Halo semua, apa kabar?", "Aku baik-baik saja."]

    def test_short_fragments_merge_with_next(self):
        assert self.feed_all(["Hm. ", "Itu menarik sekali, bukan?"]) == ["Hm. Itu menarik sekali, bukan?"]

    def test_decimal_not_split(self):
        out = self.feed_all(["Nilainya 3", ".", "5 persen dari total ", "keseluruhan itu."])
        assert out == ["Nilainya 3.5 persen dari total keseluruhan itu."]

    def test_sentence_waits_for_boundary_before_emitting(self):
        c = SentenceChunker(min_chars=5)
        assert c.feed("Halo dunia.") == []  # belum tahu apakah titik final
        assert c.feed(" Lanjut") == ["Halo dunia."]
        assert c.flush() == ["Lanjut"]

    def test_newline_is_boundary(self):
        assert self.feed_all(["baris pertama\nbaris kedua yang panjang"]) == [
            "baris pertama", "baris kedua yang panjang"]

    def test_flush_returns_remainder_once(self):
        c = SentenceChunker()
        c.feed("tanpa titik")
        assert c.flush() == ["tanpa titik"] and c.flush() == []

    def test_no_text_lost(self):
        text = "Satu kalimat panjang di sini. Dua kalimat lagi ada di sini! Tiga? Ya, tiga kalimat."
        deltas = [text[i:i + 7] for i in range(0, len(text), 7)]
        assert " ".join(self.feed_all(deltas)) == text


class TestRespondStream:
    async def test_streams_deltas_and_persists_full_reply(self, persona, store):
        agent = Agent(FakeProvider(["Halo dunia yang indah"]), persona, ConversationHistory(), store=store)
        deltas = await collect(agent, turn("hai"))
        assert "".join(deltas).strip() == "Halo dunia yang indah"
        assert len(deltas) > 1  # benar-benar bertahap

        saved = await store.recent_messages(1, 10)
        assert [m.content for m in saved] == ["hai", "Halo dunia yang indah"]
        assert [m.is_bot for m in saved] == [False, True]

    async def test_uses_voice_mode_prompt(self, persona, store):
        provider = FakeProvider(["ok"])
        await collect(Agent(provider, persona, ConversationHistory(), store=store), turn(mode="voice"))
        assert "BERBICARA" in provider.calls[0]["messages"][0]["content"]

    async def test_interrupted_stream_saves_partial_with_marker(self, persona, store):
        agent = Agent(FakeProvider(["satu dua tiga empat lima enam"]), persona, ConversationHistory(), store=store)
        async with aclosing(agent.respond_stream(turn("cerita"))) as stream:
            async for _ in stream:
                break  # barge-in setelah potongan pertama
        saved = await store.recent_messages(1, 10)
        assert saved[-1].is_bot and saved[-1].content.endswith("[terpotong]")
        assert saved[0].content == "cerita"

    async def test_lock_released_after_interrupt(self, persona, store):
        agent = Agent(FakeProvider(["a b c d"]), persona, ConversationHistory(), store=store)
        async with aclosing(agent.respond_stream(turn())) as stream:
            async for _ in stream:
                break
        # Giliran berikutnya di channel yang sama tidak boleh menggantung.
        await asyncio.wait_for(collect(agent, turn("lagi")), timeout=2)

    async def test_cancellation_midway_saves_partial(self, persona, store):
        started = asyncio.Event()

        class Slow(FakeProvider):
            async def stream(self, messages, **kw):
                from src.llm.types import StreamChunk
                yield StreamChunk(text="Sebentar ")
                started.set()
                await asyncio.sleep(10)
                yield StreamChunk(result=LLMResult(content="Sebentar "))

        agent = Agent(Slow(), persona, ConversationHistory(), store=store)

        async def consume():
            async with aclosing(agent.respond_stream(turn("tanya"))) as stream:
                async for _ in stream:
                    pass

        task = asyncio.create_task(consume())
        await started.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert (await store.recent_messages(1, 10))[-1].content.endswith("[terpotong]")

    async def test_empty_stream_is_error_and_stores_nothing(self, persona, store):
        agent = Agent(FakeProvider([LLMResult(content="")]), persona, ConversationHistory(), store=store)
        with pytest.raises(LLMError):
            await collect(agent, turn())
        assert await store.recent_messages(1, 10) == []

    async def test_tool_call_then_answer_streams_both(self, persona, store):
        call = ToolCall("c1", "remember", json.dumps({"fact": "suka teh"}))
        provider = FakeProvider([LLMResult(content="Sebentar ya.", tool_calls=(call,)), "Sudah kucatat."])
        agent = Agent(provider, persona, ConversationHistory(), store=store, tools=build_default_registry())

        text = "".join(await collect(agent, turn("aku suka teh")))
        assert text == "Sebentar  ya. Sudah kucatat." or text.split() == ["Sebentar", "ya.", "Sudah", "kucatat."]
        assert [f.fact for f in await store.list_facts(1)] == ["suka teh"]
        assert any(m["role"] == "tool" for m in provider.calls[1]["messages"])
