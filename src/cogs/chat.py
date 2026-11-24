"""Cog chat: membalas mention dan kata kunci di channel teks."""

from __future__ import annotations

import asyncio
import time
from typing import Callable, Optional

import discord
from discord.ext import commands

from src.agent.loop import Agent, Turn
from src.config import Settings
from src.llm.types import LLMError
from src.utils.logging_config import logger
from src.utils.text import contains_keyword, split_message
from src.voice.session import VoiceSession


class ChatCog(commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        agent: Agent,
        settings: Settings,
        voice_lookup: Optional[Callable[[Optional[int]], Optional[VoiceSession]]] = None,
    ):
        self.bot = bot
        self.agent = agent
        self.settings = settings
        self._voice_lookup = voice_lookup
        self._last_reply_at: dict[int, float] = {}
        self._speech_tasks: set[asyncio.Task] = set()

    def _voice_session_for(self, message: discord.Message) -> Optional[VoiceSession]:
        """Sesi voice aktif bila penulis pesan sedang berada di voice channel yang sama dengan bot."""
        if self._voice_lookup is None or message.guild is None:
            return None
        session = self._voice_lookup(message.guild.id)
        voice = getattr(message.author, "voice", None)
        if session is None or voice is None or voice.channel is None:
            return None
        return session if voice.channel.id == session.channel.id else None

    def should_respond(self, message: discord.Message) -> bool:
        if message.author.bot or not message.content.strip():
            return False
        if message.content.startswith(self.settings.prefix):
            return False  # command, diurus oleh Bot.process_commands
        if self.bot.user is not None and self.bot.user in message.mentions:
            return True
        return contains_keyword(message.content, self.settings.keywords)

    def _on_cooldown(self, user_id: int) -> bool:
        now = time.monotonic()
        last = self._last_reply_at.get(user_id)
        if last is not None and now - last < self.settings.chat_cooldown_seconds:
            return True
        self._last_reply_at[user_id] = now
        return False

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if not self.should_respond(message) or self._on_cooldown(message.author.id):
            return

        voice_session = self._voice_session_for(message)
        turn = Turn(
            channel_id=message.channel.id,
            author_id=message.author.id,
            author_name=message.author.display_name,
            text=message.clean_content,
            # Jawaban yang akan diucapkan harus singkat dan tanpa markdown.
            mode="voice" if voice_session else "text",
            is_trusted=self.settings.is_trusted(message.author.id),
            guild_id=message.guild.id if message.guild else None,
        )
        logger.info("Trigger dari %s di channel %s", turn.author_name, turn.channel_id)

        try:
            async with message.channel.typing():
                reply = await self.agent.respond(turn)
        except LLMError:
            logger.exception("Gagal membuat balasan")
            reply = self.agent.persona.error_reply
        except Exception:
            logger.exception("Error tak terduga saat membuat balasan")
            reply = self.agent.persona.error_reply

        first, *rest = split_message(reply) or [self.agent.persona.error_reply]
        await message.reply(first, mention_author=False)
        for chunk in rest:
            await message.channel.send(chunk)

        if voice_session is not None and reply != self.agent.persona.error_reply:
            task = asyncio.create_task(voice_session.speak_reply(reply))
            self._speech_tasks.add(task)
            task.add_done_callback(self._speech_tasks.discard)
