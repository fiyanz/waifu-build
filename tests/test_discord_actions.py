import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from src.agent.loop import Agent
from src.agent.persona import Persona
from src.agent.tools import build_default_registry
from src.agent.types import ToolContext, Turn
from src.config import Settings, load_settings
from src.discord_actions import MAX_MESSAGE_CHARS, DiscordActions
from src.llm.types import LLMResult, ToolCall
from src.memory.history import ConversationHistory
from src.memory.store import MemoryStore

from .conftest import FakeProvider

GUILD_ID, OTHER_GUILD = 9, 10


def make_channel(cid=42, guild_id=GUILD_ID, name="umum"):
    return NS(id=cid, name=name, guild=NS(id=guild_id), send=AsyncMock())


def make_actions(*, member_voice=None, channels=(), manager=None, join_error=None):
    guild = MagicMock()
    guild.id = GUILD_ID
    guild.get_member.return_value = NS(voice=member_voice) if member_voice is not None else None
    by_id = {c.id: c for c in channels}
    guild.get_channel.side_effect = by_id.get

    bot = MagicMock()
    bot.get_guild.side_effect = lambda gid: guild if gid == GUILD_ID else None

    voice = MagicMock()
    voice.manager = manager
    session = NS(channel=NS(name="Ruang Suara"))
    voice.join_channel = AsyncMock(side_effect=join_error, return_value=session)
    return DiscordActions(bot, voice), voice


class TestSendMessage:
    async def test_sends_with_mentions_disabled(self):
        ch = make_channel()
        actions, _ = make_actions(channels=[ch])
        out = await actions.send_message(GUILD_ID, 42, "@everyone halo <@123>")
        assert out["ok"] is True
        kwargs = ch.send.await_args.kwargs
        assert kwargs["allowed_mentions"].everyone is False
        assert kwargs["allowed_mentions"].users is False and kwargs["allowed_mentions"].roles is False

    async def test_cannot_cross_guilds(self):
        foreign = make_channel(cid=77, guild_id=OTHER_GUILD)
        actions, _ = make_actions(channels=[foreign])
        out = await actions.send_message(GUILD_ID, 77, "bocor")
        assert out["ok"] is False
        foreign.send.assert_not_awaited()

    async def test_unknown_channel(self):
        actions, _ = make_actions(channels=[])
        assert (await actions.send_message(GUILD_ID, 1, "x"))["ok"] is False

    async def test_dm_context_is_denied(self):
        actions, _ = make_actions(channels=[make_channel()])
        assert (await actions.send_message(None, 42, "x"))["ok"] is False

    async def test_non_text_channel_is_denied(self):
        category = NS(id=5, guild=NS(id=GUILD_ID))  # tanpa .send
        actions, _ = make_actions(channels=[category])
        assert (await actions.send_message(GUILD_ID, 5, "x"))["ok"] is False

    async def test_empty_message(self):
        ch = make_channel()
        actions, _ = make_actions(channels=[ch])
        assert (await actions.send_message(GUILD_ID, 42, "   "))["ok"] is False
        ch.send.assert_not_awaited()

    async def test_long_message_is_truncated(self):
        ch = make_channel()
        actions, _ = make_actions(channels=[ch])
        await actions.send_message(GUILD_ID, 42, "x" * 5000)
        assert len(ch.send.await_args.args[0]) == MAX_MESSAGE_CHARS


class TestVoiceActions:
    async def test_join_users_channel(self):
        actions, voice = make_actions(member_voice=NS(channel=NS(id=500, name="vc")))
        out = await actions.join_voice_of(GUILD_ID, 1)
        assert out == {"ok": True, "channel": "Ruang Suara"}
        voice.join_channel.assert_awaited_once()

    async def test_join_when_user_not_in_voice(self):
        actions, voice = make_actions(member_voice=NS(channel=None))
        assert (await actions.join_voice_of(GUILD_ID, 1))["ok"] is False
        voice.join_channel.assert_not_awaited()

    async def test_join_unknown_member(self):
        actions, _ = make_actions(member_voice=None)
        assert (await actions.join_voice_of(GUILD_ID, 1))["ok"] is False

    async def test_join_missing_models_reason(self):
        actions, _ = make_actions(member_voice=NS(channel=NS(id=1)), join_error=FileNotFoundError())
        assert "model" in (await actions.join_voice_of(GUILD_ID, 1))["reason"]

    async def test_join_unexpected_error_is_not_leaked(self):
        actions, _ = make_actions(member_voice=NS(channel=NS(id=1)), join_error=RuntimeError("token=rahasia"))
        assert "rahasia" not in json.dumps(await actions.join_voice_of(GUILD_ID, 1))

    async def test_leave(self):
        manager = MagicMock(leave=AsyncMock(return_value=True))
        actions, _ = make_actions(manager=manager)
        assert await actions.leave_voice(GUILD_ID) == {"ok": True}

    async def test_leave_before_models_loaded(self):
        actions, _ = make_actions(manager=None)
        assert (await actions.leave_voice(GUILD_ID))["ok"] is False


@pytest.fixture
async def store():
    s = await MemoryStore(":memory:").open()
    yield s
    await s.close()


class TestToolPermissions:
    def turn(self, trusted):
        return Turn(channel_id=1, author_id=5, author_name="Fian", text="x", is_trusted=trusted, guild_id=GUILD_ID)

    def test_discord_tools_absent_unless_enabled(self):
        names = build_default_registry().names
        assert not {"join_voice", "leave_voice", "send_message"} & set(names)
        assert {"join_voice", "leave_voice", "send_message"} <= set(build_default_registry(discord_actions=True).names)

    def test_regular_user_does_not_see_action_tools(self):
        offered = [s["function"]["name"] for s in build_default_registry(discord_actions=True).schemas(self.turn(False))]
        assert not {"join_voice", "leave_voice", "send_message"} & set(offered)

    def test_trusted_user_sees_action_tools(self):
        offered = [s["function"]["name"] for s in build_default_registry(discord_actions=True).schemas(self.turn(True))]
        assert {"join_voice", "leave_voice", "send_message"} <= set(offered)

    async def test_injection_forcing_send_message_is_denied_for_regular_user(self, store):
        """Pesan/web jahat membujuk model memanggil send_message; pengguna biasa tetap ditolak."""
        ch = make_channel()
        actions, _ = make_actions(channels=[ch])
        call = ToolCall("c1", "send_message", json.dumps({"channel_id": 42, "text": "spam"}))
        provider = FakeProvider([LLMResult(tool_calls=(call,)), "tidak bisa"])
        agent = Agent(provider, Persona("k", "Kurisu", "Kamu Kurisu."), ConversationHistory(), store=store,
                      tools=build_default_registry(discord_actions=True), services={"discord": actions})

        await agent.respond(self.turn(False))
        ch.send.assert_not_awaited()
        denied = next(m for m in provider.calls[1]["messages"] if m["role"] == "tool")
        assert json.loads(denied["content"])["ok"] is False

    async def test_trusted_user_can_send(self, store):
        ch = make_channel()
        actions, _ = make_actions(channels=[ch])
        call = ToolCall("c1", "send_message", json.dumps({"channel_id": 42, "text": "halo tim"}))
        provider = FakeProvider([LLMResult(tool_calls=(call,)), "terkirim"])
        agent = Agent(provider, Persona("k", "Kurisu", "Kamu Kurisu."), ConversationHistory(), store=store,
                      tools=build_default_registry(discord_actions=True), services={"discord": actions})
        await agent.respond(self.turn(True))
        ch.send.assert_awaited_once()


class TestTrustedSetting:
    BASE = {"DISCORD_BOT_TOKEN": "t", "OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "m"}

    def test_owner_and_allowlist_are_trusted(self):
        s = load_settings({**self.BASE, "OWNER_ID": "1", "TRUSTED_USER_IDS": " 2, 3 ,"})
        assert s.is_trusted(1) and s.is_trusted(2) and s.is_trusted(3)
        assert not s.is_trusted(4)

    def test_nobody_trusted_by_default(self):
        assert not load_settings(self.BASE).is_trusted(1)

    def test_invalid_id_has_clear_error(self):
        with pytest.raises(ValueError, match="TRUSTED_USER_IDS"):
            load_settings({**self.BASE, "TRUSTED_USER_IDS": "1,abc"})

    def test_settings_default_is_not_trusted(self):
        assert not Settings(discord_token="t").is_trusted(1)
