import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent.loop import Agent
from src.cogs.chat import ChatCog
from src.cogs.reminders import RemindersCog
from src.cogs.voice import MODELS_HINT, VoiceCog
from src.config import Settings
from src.memory.history import ConversationHistory
from src.memory.store import Reminder

from .conftest import FakeProvider

OWNER = 111


def make_voice_cog(persona):
    settings = Settings(discord_token="t", owner_id=OWNER)
    bot = MagicMock()
    agent = Agent(FakeProvider(["ok"]), persona, ConversationHistory())
    return VoiceCog(bot, agent, settings), bot


def make_ctx(author_id=OWNER, voice_channel=None, guild_id=9):
    ctx = MagicMock()
    ctx.author = NS(id=author_id, voice=NS(channel=voice_channel) if voice_channel else None)
    ctx.guild = NS(id=guild_id)
    ctx.reply = AsyncMock()
    ctx.typing.return_value.__aenter__ = AsyncMock()
    ctx.typing.return_value.__aexit__ = AsyncMock(return_value=False)
    return ctx


def reply_text(ctx) -> str:
    return ctx.reply.await_args.args[0]


class TestVoiceCog:
    async def test_join_requires_author_in_voice(self, persona):
        cog, _ = make_voice_cog(persona)
        ctx = make_ctx(voice_channel=None)
        await cog.join.callback(cog, ctx)
        assert "voice channel dulu" in reply_text(ctx)

    async def test_join_missing_models_gives_actionable_message(self, persona, monkeypatch):
        cog, _ = make_voice_cog(persona)
        monkeypatch.setattr("src.cogs.voice.build_tts_router", MagicMock(side_effect=FileNotFoundError("x")))
        ctx = make_ctx(voice_channel=NS(id=1, name="vc"))
        await cog.join.callback(cog, ctx)
        assert MODELS_HINT in reply_text(ctx)

    async def test_join_unexpected_error_is_not_leaked(self, persona, monkeypatch):
        cog, _ = make_voice_cog(persona)
        monkeypatch.setattr("src.cogs.voice.build_tts_router", MagicMock(side_effect=RuntimeError("rahasia internal")))
        ctx = make_ctx(voice_channel=NS(id=1, name="vc"))
        await cog.join.callback(cog, ctx)
        assert "rahasia" not in reply_text(ctx)

    async def test_models_load_once_even_with_concurrent_joins(self, persona, monkeypatch):
        cog, _ = make_voice_cog(persona)
        build = MagicMock(return_value=MagicMock())
        stt = MagicMock(warm_up=AsyncMock())
        monkeypatch.setattr("src.cogs.voice.build_tts_router", build)
        monkeypatch.setattr("src.cogs.voice.build_stt", lambda s: stt)
        m1, m2 = await asyncio.gather(cog._ensure_manager(), cog._ensure_manager())
        assert m1 is m2 and build.call_count == 1

    async def test_leave_without_session(self, persona):
        cog, _ = make_voice_cog(persona)
        ctx = make_ctx()
        await cog.leave.callback(cog, ctx)
        assert "nggak lagi di voice" in reply_text(ctx)

    async def test_say_is_owner_only(self, persona):
        cog, _ = make_voice_cog(persona)
        ctx = make_ctx(author_id=OWNER + 1)
        await cog.say.callback(cog, ctx, text="halo")
        assert "pemilik" in reply_text(ctx)

    async def test_say_speaks_for_owner(self, persona):
        cog, _ = make_voice_cog(persona)
        session = MagicMock(say=AsyncMock())
        cog._manager = MagicMock(get=MagicMock(return_value=session))
        await cog.say.callback(cog, make_ctx(), text="halo dunia")
        session.say.assert_awaited_once_with("halo dunia")

    async def test_session_for_before_any_join(self, persona):
        cog, _ = make_voice_cog(persona)
        assert cog.session_for(9) is None

    async def test_auto_leave_when_last_human_leaves(self, persona):
        cog, _ = make_voice_cog(persona)
        channel = NS(id=500, members=[NS(bot=True)])  # tinggal bot
        cog._manager = MagicMock(
            get=MagicMock(return_value=NS(channel=channel)), leave=AsyncMock(return_value=True)
        )
        member = NS(bot=False, guild=NS(id=9))
        await cog.on_voice_state_update(member, NS(channel=channel), NS(channel=None))
        cog._manager.leave.assert_awaited_once_with(9)

    async def test_no_auto_leave_while_humans_remain(self, persona):
        cog, _ = make_voice_cog(persona)
        channel = NS(id=500, members=[NS(bot=True), NS(bot=False)])
        cog._manager = MagicMock(get=MagicMock(return_value=NS(channel=channel)), leave=AsyncMock())
        await cog.on_voice_state_update(NS(bot=False, guild=NS(id=9)), NS(channel=channel), NS(channel=None))
        cog._manager.leave.assert_not_awaited()


def chat_message(voice_channel_id=None, content="hai kurisu"):
    channel = MagicMock()
    channel.id = 42
    channel.send = AsyncMock()
    channel.typing.return_value.__aenter__ = AsyncMock()
    channel.typing.return_value.__aexit__ = AsyncMock(return_value=False)
    voice = NS(channel=NS(id=voice_channel_id)) if voice_channel_id else None
    return NS(
        author=NS(id=1, bot=False, display_name="Fian", voice=voice), content=content, clean_content=content,
        mentions=[], guild=NS(id=9), channel=channel, reply=AsyncMock(),
    )


class TestChatVoiceIntegration:
    def _cog(self, persona, session, provider=None):
        settings = Settings(discord_token="t", keywords=("kurisu",), chat_cooldown_seconds=0)
        bot = MagicMock()
        bot.user = NS(id=999)
        agent = Agent(provider or FakeProvider(["balasan"]), persona, ConversationHistory())
        return ChatCog(bot, agent, settings, voice_lookup=lambda gid: session), agent

    async def test_user_in_bots_voice_channel_hears_reply_in_voice_mode(self, persona):
        session = NS(channel=NS(id=500), speak_reply=AsyncMock())
        provider = FakeProvider(["balasan"])
        cog, _ = self._cog(persona, session, provider)
        await cog.on_message(chat_message(voice_channel_id=500))
        await asyncio.gather(*cog._speech_tasks)

        session.speak_reply.assert_awaited_once_with("balasan")
        assert "BERBICARA" in provider.calls[0]["messages"][0]["content"]  # prompt mode suara

    async def test_user_in_other_voice_channel_gets_text_only(self, persona):
        session = NS(channel=NS(id=500), speak_reply=AsyncMock())
        provider = FakeProvider(["balasan"])
        cog, _ = self._cog(persona, session, provider)
        await cog.on_message(chat_message(voice_channel_id=777))
        assert not cog._speech_tasks
        session.speak_reply.assert_not_awaited()
        assert "BERBICARA" not in provider.calls[0]["messages"][0]["content"]

    async def test_user_not_in_voice_gets_text_only(self, persona):
        session = NS(channel=NS(id=500), speak_reply=AsyncMock())
        cog, _ = self._cog(persona, session)
        await cog.on_message(chat_message(voice_channel_id=None))
        session.speak_reply.assert_not_awaited()

    async def test_error_reply_is_not_spoken(self, persona):
        from src.llm.types import LLMError
        session = NS(channel=NS(id=500), speak_reply=AsyncMock())
        cog, _ = self._cog(persona, session, FakeProvider([LLMError("x")]))
        await cog.on_message(chat_message(voice_channel_id=500))
        assert not cog._speech_tasks

    async def test_text_still_posted_when_speaking(self, persona):
        session = NS(channel=NS(id=500), speak_reply=AsyncMock())
        cog, _ = self._cog(persona, session)
        msg = chat_message(voice_channel_id=500)
        await cog.on_message(msg)
        msg.reply.assert_awaited_once()


class TestReminderVoice:
    def _reminder(self, mode, text="minum obat"):
        return Reminder(id=1, user_id=1, channel_id=42, guild_id=9, mode=mode, text=text, due_at=0)

    def _cog(self, session):
        bot = MagicMock()
        bot.get_channel.return_value = NS(send=AsyncMock())
        return RemindersCog(bot, MagicMock(), voice_lookup=lambda gid: session), bot

    async def test_voice_reminder_is_spoken_with_matching_language(self):
        session = NS(say=AsyncMock())
        cog, _ = self._cog(session)
        await cog.deliver(self._reminder("voice"))
        session.say.assert_awaited_once_with("Pengingat: minum obat")

    async def test_english_reminder_prefix(self):
        session = NS(say=AsyncMock())
        cog, _ = self._cog(session)
        await cog.deliver(self._reminder("voice", "take the medicine with water"))
        assert session.say.await_args.args[0].startswith("Reminder:")

    async def test_text_reminder_is_not_spoken(self):
        session = NS(say=AsyncMock())
        cog, _ = self._cog(session)
        await cog.deliver(self._reminder("text"))
        session.say.assert_not_awaited()

    async def test_reminder_only_pings_its_owner(self):
        cog, bot = self._cog(None)
        await cog.deliver(self._reminder("text", "@everyone halo"))
        mentions = bot.get_channel.return_value.send.await_args.kwargs["allowed_mentions"]
        assert mentions.everyone is False and [u.id for u in mentions.users] == [1]


class TestJoinMember:
    async def test_member_not_in_voice(self, persona):
        cog, _ = make_voice_cog(persona)
        reply = await cog.join_member(NS(id=1, voice=None))
        assert "Masuk voice channel dulu" in reply

    async def test_already_in_same_channel(self, persona):
        cog, _ = make_voice_cog(persona)
        channel = NS(id=7, name="Lounge", guild=NS(id=9))
        cog._manager = NS(get=lambda gid: NS(channel=channel))
        reply = await cog.join_member(NS(id=1, voice=NS(channel=channel)))
        assert "sudah di **Lounge**" in reply
