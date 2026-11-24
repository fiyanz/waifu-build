import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.loop import Agent, Turn
from src.cogs.chat import ChatCog
from src.config import Settings
from src.llm.types import LLMError, LLMResult, StreamChunk
from src.memory.history import ConversationHistory

from .conftest import FakeProvider


def make_turn(text="halo", channel_id=1, author="Fian", mode="text"):
    return Turn(channel_id=channel_id, author_id=7, author_name=author, text=text, mode=mode)


class TestAgent:
    async def test_builds_role_tagged_messages(self, persona):
        provider = FakeProvider(["hmph"])
        agent = Agent(provider, persona, ConversationHistory())
        assert await agent.respond(make_turn("apa kabar")) == "hmph"

        messages = provider.calls[0]["messages"]
        assert messages[0]["role"] == "system" and "Kurisu" in messages[0]["content"]
        assert messages[-1] == {"role": "user", "content": "Fian: apa kabar"}

    async def test_current_message_not_duplicated_on_next_turn(self, persona):
        provider = FakeProvider(["satu", "dua"])
        agent = Agent(provider, persona, ConversationHistory())
        await agent.respond(make_turn("pertama"))
        await agent.respond(make_turn("kedua"))

        second = provider.calls[1]["messages"][1:]
        assert [m["content"] for m in second] == ["Fian: pertama", "satu", "Fian: kedua"]

    async def test_failure_leaves_history_untouched(self, persona):
        history = ConversationHistory()
        agent = Agent(FakeProvider([LLMError("boom")]), persona, history)
        with pytest.raises(LLMError):
            await agent.respond(make_turn())
        assert history.chat_messages(1) == []

    async def test_empty_reply_is_error(self, persona):
        agent = Agent(FakeProvider([LLMResult(content="   ")]), persona, ConversationHistory())
        with pytest.raises(LLMError):
            await agent.respond(make_turn())

    async def test_empty_reply_is_retried_once(self, persona):
        provider = FakeProvider([LLMResult(content="", finish_reason="length"), LLMResult(content="halo")])
        agent = Agent(provider, persona, ConversationHistory())
        assert await agent.respond(make_turn()) == "halo"
        assert len(provider.calls) == 2

    async def test_empty_reply_retried_only_once(self, persona):
        provider = FakeProvider([LLMResult(content="")])
        agent = Agent(provider, persona, ConversationHistory())
        with pytest.raises(LLMError):
            await agent.respond(make_turn())
        assert len(provider.calls) == 2

    async def test_empty_stream_is_retried_once(self, persona):
        class EmptyThenText(FakeProvider):
            async def stream(self, messages, **kw):
                self.calls.append({})
                if len(self.calls) == 1:
                    yield StreamChunk(result=LLMResult(content="", finish_reason="length"))
                else:
                    yield StreamChunk(text="halo ")
                    yield StreamChunk(result=LLMResult(content="halo "))

        provider = EmptyThenText()
        agent = Agent(provider, persona, ConversationHistory())
        parts = [d async for d in agent.respond_stream(make_turn())]
        assert "".join(parts).strip() == "halo"
        assert len(provider.calls) == 2

    async def test_voice_mode_uses_voice_rules(self, persona):
        provider = FakeProvider(["ok"])
        await Agent(provider, persona, ConversationHistory()).respond(make_turn(mode="voice"))
        assert "BERBICARA" in provider.calls[0]["messages"][0]["content"]

    async def test_same_channel_requests_are_serialized(self, persona):
        active = peak = 0

        class SlowProvider(FakeProvider):
            async def complete(self, messages, **kw):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.01)
                active -= 1
                return LLMResult(content="ok")

        agent = Agent(SlowProvider(), persona, ConversationHistory())
        await asyncio.gather(*(agent.respond(make_turn(f"m{i}")) for i in range(4)))
        assert peak == 1


def make_cog(persona, provider=None, **overrides):
    settings = Settings(discord_token="t", keywords=("kurisu",), chat_cooldown_seconds=5.0, **overrides)
    bot = MagicMock()
    bot.user = NS(id=999)
    agent = Agent(provider or FakeProvider(["balasan"]), persona, ConversationHistory())
    return ChatCog(bot, agent, settings), bot


def make_message(content="hai kurisu", author_id=1, is_bot=False, mentions=(), reply_to_author_id=None):
    channel = MagicMock()
    channel.id = 42
    channel.send = AsyncMock()
    channel.typing.return_value.__aenter__ = AsyncMock()
    channel.typing.return_value.__aexit__ = AsyncMock(return_value=False)
    return NS(
        author=NS(id=author_id, bot=is_bot, display_name="Fian"),
        content=content,
        clean_content=content,
        mentions=list(mentions),
        reference=None if reply_to_author_id is None else NS(resolved=NS(author=NS(id=reply_to_author_id))),
        guild=None,
        channel=channel,
        reply=AsyncMock(),
    )


class TestChatCog:
    def test_responds_to_keyword(self, persona):
        cog, _ = make_cog(persona)
        assert cog.should_respond(make_message("hai kurisu"))

    def test_responds_to_mention(self, persona):
        cog, bot = make_cog(persona)
        assert cog.should_respond(make_message("halo", mentions=[bot.user]))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"content": "obrolan biasa"},
            {"content": "hai kurisu", "is_bot": True},
            {"content": "!ping kurisu"},
            {"content": "   "},
        ],
    )
    def test_ignores(self, persona, kwargs):
        cog, _ = make_cog(persona)
        assert not cog.should_respond(make_message(**kwargs))

    async def test_replies_with_agent_output(self, persona):
        cog, _ = make_cog(persona)
        msg = make_message()
        await cog.on_message(msg)
        msg.reply.assert_awaited_once()
        assert msg.reply.await_args.args[0] == "balasan"

    async def test_cooldown_blocks_second_message(self, persona):
        cog, _ = make_cog(persona)
        first, second = make_message(), make_message()
        await cog.on_message(first)
        await cog.on_message(second)
        first.reply.assert_awaited_once()
        second.reply.assert_not_awaited()

    async def test_llm_error_sends_in_character_message_not_exception(self, persona):
        cog, _ = make_cog(persona, provider=FakeProvider([LLMError("secret internal detail")]))
        msg = make_message()
        await cog.on_message(msg)
        sent = msg.reply.await_args.args[0]
        assert sent == "error in character"
        assert "secret" not in sent

    async def test_long_reply_is_split(self, persona):
        long_reply = " ".join(["kata"] * 1200)
        cog, _ = make_cog(persona, provider=FakeProvider([long_reply]))
        msg = make_message()
        await cog.on_message(msg)
        msg.reply.assert_awaited_once()
        assert msg.channel.send.await_count >= 1
        assert len(msg.reply.await_args.args[0]) <= 2000


class TestConversationFollowUp:
    @staticmethod
    def _cog(persona, window=120.0):
        cog, bot = make_cog(persona, conversation_window_seconds=window)
        cog.now = 1000.0
        cog._clock = lambda: cog.now
        cog._on_cooldown = lambda user_id: False
        return cog, bot

    async def _start(self, cog, author_id=1):
        await cog.on_message(make_message("hai kurisu", author_id=author_id))

    async def test_follow_up_without_mention_gets_reply(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog)
        cog.now += 30
        follow = make_message("terus gimana?")
        assert cog.should_respond(follow)
        await cog.on_message(follow)
        follow.reply.assert_awaited_once()

    async def test_no_follow_up_before_bot_replied(self, persona):
        cog, _ = self._cog(persona)
        assert not cog.should_respond(make_message("obrolan biasa"))

    async def test_window_expires(self, persona):
        cog, _ = self._cog(persona, window=60)
        await self._start(cog)
        cog.now += 61
        assert not cog.should_respond(make_message("masih di sini?"))

    async def test_window_is_extended_by_each_reply(self, persona):
        cog, _ = self._cog(persona, window=60)
        await self._start(cog)
        cog.now += 50
        await cog.on_message(make_message("satu"))
        cog.now += 50  # 100s sejak awal, tapi 50s sejak balasan terakhir
        assert cog.should_respond(make_message("dua"))

    async def test_other_users_are_not_pulled_in(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog, author_id=1)
        assert not cog.should_respond(make_message("aku ikut ya", author_id=2))

    async def test_other_channel_is_not_followed(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog)
        other = make_message("halo")
        other.channel.id = 77
        assert not cog.should_respond(other)

    async def test_mentioning_someone_else_is_not_for_bot(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog)
        assert not cog.should_respond(make_message("woi budi", mentions=[NS(id=555)]))

    async def test_reply_to_someone_else_is_not_for_bot(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog)
        assert not cog.should_respond(make_message("setuju", reply_to_author_id=555))

    def test_reply_to_bot_message_always_counts(self, persona):
        cog, bot = self._cog(persona)
        assert cog.should_respond(make_message("kok gitu?", reply_to_author_id=bot.user.id))

    async def test_window_zero_disables_follow_up(self, persona):
        cog, _ = self._cog(persona, window=0)
        await self._start(cog)
        assert not cog.should_respond(make_message("terus?"))

    async def test_commands_never_follow_up(self, persona):
        cog, _ = self._cog(persona)
        await self._start(cog)
        assert not cog.should_respond(make_message("!ping"))


class TestSharedContext:
    """Teks (channel mana pun) dan voice di server yang sama berbagi satu konteks."""

    @staticmethod
    def _turn(channel_id, text, mode="text", guild_id=500, author="Fian"):
        return Turn(channel_id=channel_id, author_id=1, author_name=author, text=text, mode=mode, guild_id=guild_id)

    async def test_text_and_voice_share_history_in_same_guild(self, persona):
        provider = FakeProvider(["jawab teks", "jawab voice"])
        agent = Agent(provider, persona, ConversationHistory())
        await agent.respond(self._turn(10, "aku suka kopi"))
        await agent.respond(self._turn(99, "tadi bahas apa?", mode="voice"))  # voice channel berbeda
        sent = [m["content"] for m in provider.calls[1]["messages"]]
        assert any("aku suka kopi" in c for c in sent)

    async def test_different_text_channels_in_same_guild_share_context(self, persona):
        provider = FakeProvider(["a", "b"])
        agent = Agent(provider, persona, ConversationHistory())
        await agent.respond(self._turn(10, "rahasia proyek"))
        await agent.respond(self._turn(11, "lanjut"))
        assert any("rahasia proyek" in m["content"] for m in provider.calls[1]["messages"])

    async def test_other_guild_is_isolated(self, persona):
        provider = FakeProvider(["a", "b"])
        agent = Agent(provider, persona, ConversationHistory())
        await agent.respond(self._turn(10, "rahasia proyek", guild_id=500))
        await agent.respond(self._turn(20, "halo", guild_id=600))
        assert not any("rahasia proyek" in m["content"] for m in provider.calls[1]["messages"])

    async def test_dm_channels_stay_separate(self, persona):
        provider = FakeProvider(["a", "b"])
        agent = Agent(provider, persona, ConversationHistory())
        await agent.respond(self._turn(10, "rahasia dm", guild_id=None))
        await agent.respond(self._turn(11, "halo", guild_id=None))
        assert not any("rahasia dm" in m["content"] for m in provider.calls[1]["messages"])

    def test_context_id_does_not_replace_channel_id(self):
        turn = self._turn(10, "x")
        assert turn.channel_id == 10 and turn.context_id == 500


class TestJoinRequest:
    @staticmethod
    def _cog(persona, join_reply="Oke, aku di **Lounge**."):
        cog, bot = make_cog(persona, conversation_window_seconds=120.0)
        join = AsyncMock(return_value=join_reply)
        cog._voice_join = join
        return cog, join

    @staticmethod
    def _msg(text="kurisu join vc dong"):
        msg = make_message(text)
        msg.guild = NS(id=1, name="Lab")
        return msg

    async def test_join_request_joins_without_llm_and_replies(self, persona):
        provider = FakeProvider(["TIDAK DIPAKAI"])
        cog, join = self._cog(persona)
        cog.agent = Agent(provider, persona, ConversationHistory())
        msg = self._msg()
        await cog.on_message(msg)
        join.assert_awaited_once_with(msg.author)
        assert msg.reply.await_args.args[0] == "Oke, aku di **Lounge**."
        assert provider.calls == []  # LLM tidak dipanggil

    async def test_normal_message_still_goes_to_llm(self, persona):
        cog, join = self._cog(persona)
        msg = self._msg("kurisu halo")
        await cog.on_message(msg)
        join.assert_not_awaited()
        assert msg.reply.await_args.args[0] == "balasan"

    async def test_join_not_used_in_dm(self, persona):
        cog, join = self._cog(persona)
        msg = self._msg()
        msg.guild = None
        await cog.on_message(msg)
        join.assert_not_awaited()

    async def test_not_addressed_to_bot_does_nothing(self, persona):
        cog, join = self._cog(persona)
        msg = self._msg("join vc dong")  # tanpa mention/kata kunci
        await cog.on_message(msg)
        join.assert_not_awaited()
        msg.reply.assert_not_awaited()
