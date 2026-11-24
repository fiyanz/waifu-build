"""Cog chat: membalas mention, kata kunci, reply ke bot, dan lanjutan percakapan yang sedang berjalan."""

from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable, Optional

import discord
from discord.ext import commands

from src.agent.loop import Agent, Turn
from src.config import Settings
from src.llm.types import LLMError
from src.utils.logging_config import logger, preview, where, who
from src.utils.text import contains_keyword, is_join_request, split_message
from src.voice.session import VoiceSession


class ChatCog(commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        agent: Agent,
        settings: Settings,
        voice_lookup: Optional[Callable[[Optional[int]], Optional[VoiceSession]]] = None,
        voice_join: Optional[Callable[[discord.Member], Awaitable[str]]] = None,
    ):
        self.bot = bot
        self.agent = agent
        self.settings = settings
        self._voice_lookup = voice_lookup
        self._voice_join = voice_join
        self._last_reply_at: dict[int, float] = {}
        # (channel_id, user_id) -> waktu bot terakhir membalas orang itu di channel itu
        self._conversations: dict[tuple[int, int], float] = {}
        self._clock: Callable[[], float] = time.monotonic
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

    def trigger_reason(self, message: discord.Message) -> Optional[str]:
        """Alasan bot menjawab pesan ini ("mention", "keyword", "reply", "lanjutan"), atau None."""
        if message.author.bot or not message.content.strip():
            return None
        if message.content.startswith(self.settings.prefix):
            return None  # command, diurus oleh Bot.process_commands
        if self.bot.user is not None and self.bot.user in message.mentions:
            return "mention"
        if contains_keyword(message.content, self.settings.keywords):
            return "keyword"
        if self._reply_target_is_bot(message):
            return "reply"
        return "lanjutan" if self._is_follow_up(message) else None

    def should_respond(self, message: discord.Message) -> bool:
        return self.trigger_reason(message) is not None

    def _reply_target_is_bot(self, message: discord.Message) -> Optional[bool]:
        """True/False bila pesan ini me-reply pesan lain (True jika milik bot); None bila bukan reply."""
        ref = getattr(message, "reference", None)
        if ref is None:
            return None
        resolved = getattr(ref, "resolved", None)
        author = getattr(resolved, "author", None)
        if author is None:
            return None  # pesan asal sudah dihapus / tak termuat: anggap bukan penentu
        return self.bot.user is not None and author.id == self.bot.user.id

    def _is_follow_up(self, message: discord.Message) -> bool:
        """Lanjutan percakapan: reply ke pesan bot, atau pesan biasa dari orang yang baru dibalas bot."""
        target_is_bot = self._reply_target_is_bot(message)
        if target_is_bot is not None:
            return target_is_bot  # reply ke bot = ya; reply ke orang lain = jelas bukan untuk bot

        window = self.settings.conversation_window_seconds
        if window <= 0:
            return False
        last = self._conversations.get((message.channel.id, message.author.id))
        if last is None or self._clock() - last > window:
            return False
        # Menyebut orang lain berarti bicara dengan mereka, bukan dengan bot.
        bot_id = self.bot.user.id if self.bot.user is not None else None
        return not any(m.id != bot_id for m in message.mentions)

    def _mark_conversation(self, channel_id: int, user_id: int) -> None:
        now = self._clock()
        window = self.settings.conversation_window_seconds
        if window <= 0:
            return
        if len(self._conversations) > 500:  # buang entri kedaluwarsa agar tidak tumbuh tanpa batas
            self._conversations = {k: t for k, t in self._conversations.items() if now - t <= window}
        self._conversations[(channel_id, user_id)] = now

    def _on_cooldown(self, user_id: int) -> bool:
        now = time.monotonic()
        last = self._last_reply_at.get(user_id)
        if last is not None and now - last < self.settings.chat_cooldown_seconds:
            return True
        self._last_reply_at[user_id] = now
        return False

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        reason = self.trigger_reason(message)
        if reason is None:
            return
        if self._on_cooldown(message.author.id):
            logger.info(
                "Dilewati (cooldown) | %s | %s", who(message.author), where(message.guild, message.channel)
            )
            return

        if self._voice_join is not None and message.guild is not None and is_join_request(message.clean_content):
            # Perintah jelas: langsung dikerjakan, tanpa LLM (cepat, dan tetap jalan di model yang lemah memanggil tool).
            logger.info("Pesan diterima [join] | %s | %s", who(message.author), where(message.guild, message.channel))
            async with message.channel.typing():
                reply = await self._voice_join(message.author)
            self._mark_conversation(message.channel.id, message.author.id)
            await message.reply(reply, mention_author=False)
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
        place = where(message.guild, message.channel)
        logger.info("Pesan diterima [%s] | %s | %s | mode=%s", reason, who(message.author), place, turn.mode)
        logger.debug("Isi pesan dari %s: %s", turn.author_name, preview(turn.text))
        started = time.monotonic()

        try:
            async with message.channel.typing():
                reply = await self.agent.respond(turn)
        except LLMError:
            logger.exception("Gagal membuat balasan")
            reply = self.agent.persona.error_reply
        except Exception:
            logger.exception("Error tak terduga saat membuat balasan")
            reply = self.agent.persona.error_reply

        failed = reply == self.agent.persona.error_reply
        logger.info(
            "Balasan %s | %s | %s | %d karakter, %.1f dtk",
            "GAGAL (pesan error)" if failed else "terkirim",
            who(message.author),
            place,
            len(reply),
            time.monotonic() - started,
        )
        logger.debug("Isi balasan: %s", preview(reply))
        self._mark_conversation(message.channel.id, message.author.id)
        first, *rest = split_message(reply) or [self.agent.persona.error_reply]
        await message.reply(first, mention_author=False)
        for chunk in rest:
            await message.channel.send(chunk)

        if voice_session is not None and reply != self.agent.persona.error_reply:
            task = asyncio.create_task(voice_session.speak_reply(reply))
            self._speech_tasks.add(task)
            task.add_done_callback(self._speech_tasks.discard)
