import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.loop import Agent, Turn
from src.cogs.chat import ChatCog
from src.config import Settings
from src.llm.types import LLMError, LLMResult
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


def make_message(content="hai kurisu", author_id=1, is_bot=False, mentions=()):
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
