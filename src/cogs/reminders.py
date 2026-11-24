"""Cog pengirim reminder ke Discord."""

from __future__ import annotations

from typing import Callable, Optional

import discord
from discord.ext import commands

from src.agent.reminders import ReminderScheduler
from src.memory.store import MemoryStore, Reminder
from src.utils.logging_config import logger
from src.voice.audio import detect_language
from src.voice.session import VoiceSession


class RemindersCog(commands.Cog):
    def __init__(
        self,
        bot: commands.Bot,
        store: MemoryStore,
        interval: float = 5.0,
        voice_lookup: Optional[Callable[[Optional[int]], Optional[VoiceSession]]] = None,
    ):
        self.bot = bot
        self._voice_lookup = voice_lookup
        self.scheduler = ReminderScheduler(store, self.deliver, interval)

    async def cog_load(self) -> None:
        self.scheduler.start()

    async def cog_unload(self) -> None:
        await self.scheduler.stop()

    async def deliver(self, reminder: Reminder) -> None:
        channel = self.bot.get_channel(reminder.channel_id) or await self.bot.fetch_channel(reminder.channel_id)
        # Hanya user pemilik reminder yang boleh di-ping, apa pun isi teksnya. everyone/roles WAJIB
        # dimatikan eksplisit: defaultnya True bila hanya `users` yang diberikan.
        await channel.send(
            f"⏰ <@{reminder.user_id}> pengingat: {reminder.text}",
            allowed_mentions=discord.AllowedMentions(
                everyone=False, roles=False, replied_user=False, users=[discord.Object(id=reminder.user_id)]
            ),
        )
        logger.info(
            "Reminder %s terkirim | user=%s | server=%s channel=%s | mode=%s",
            reminder.id, reminder.user_id, reminder.guild_id, reminder.channel_id, reminder.mode,
        )

        if reminder.mode == "voice" and self._voice_lookup is not None:
            session = self._voice_lookup(reminder.guild_id)
            if session is not None:
                prefix = "Pengingat" if detect_language(reminder.text) == "id" else "Reminder"
                await session.say(f"{prefix}: {reminder.text}")
