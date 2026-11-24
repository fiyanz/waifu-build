"""Aksi Discord yang boleh dipicu agent. Semua validasi keamanan ada di sini, bukan di tool."""

from __future__ import annotations

from typing import Any, Optional

import discord
from discord.ext import commands

from src.cogs.voice import VoiceCog
from src.utils.logging_config import logger, where

MAX_MESSAGE_CHARS = 1900


class DiscordActions:
    """Hasil dikembalikan sebagai dict agar bisa diteruskan ke model sebagai data tool."""

    def __init__(self, bot: commands.Bot, voice: VoiceCog):
        self._bot = bot
        self._voice = voice

    def _guild(self, guild_id: Optional[int]) -> Optional[discord.Guild]:
        return self._bot.get_guild(guild_id) if guild_id is not None else None

    async def join_voice_of(self, guild_id: Optional[int], user_id: int) -> dict[str, Any]:
        guild = self._guild(guild_id)
        if guild is None:
            return {"ok": False, "reason": "hanya bisa dipakai di dalam server"}
        member = guild.get_member(user_id)
        voice = getattr(member, "voice", None)
        if voice is None or voice.channel is None:
            return {"ok": False, "reason": "pengguna tidak terdeteksi sedang di voice channel"}
        try:
            session = await self._voice.join_channel(voice.channel)
        except FileNotFoundError:
            return {"ok": False, "reason": "model suara belum diunduh"}
        except Exception:
            logger.exception("join_voice gagal")
            return {"ok": False, "reason": "gagal masuk voice channel"}
        return {"ok": True, "channel": session.channel.name}

    async def leave_voice(self, guild_id: Optional[int]) -> dict[str, Any]:
        if guild_id is None or self._voice.manager is None:
            return {"ok": False, "reason": "tidak sedang di voice channel"}
        return {"ok": await self._voice.manager.leave(guild_id)}

    async def send_message(self, guild_id: Optional[int], channel_id: int, text: str) -> dict[str, Any]:
        guild = self._guild(guild_id)
        if guild is None:
            return {"ok": False, "reason": "hanya bisa dipakai di dalam server"}
        channel = guild.get_channel(channel_id)
        # Hanya channel teks di server YANG SAMA dengan percakapan; tidak bisa menyeberang server.
        if channel is None or not hasattr(channel, "send") or channel.guild.id != guild.id:
            return {"ok": False, "reason": "channel tidak ditemukan di server ini"}
        text = text.strip()[:MAX_MESSAGE_CHARS]
        if not text:
            return {"ok": False, "reason": "pesan kosong"}
        await channel.send(text, allowed_mentions=discord.AllowedMentions.none())
        logger.info("Agent mengirim pesan | %s | %d karakter", where(guild, channel), len(text))
        return {"ok": True, "channel": getattr(channel, "name", str(channel_id))}
