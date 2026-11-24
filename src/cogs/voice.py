"""Cog voice: !join, !leave, !say. Model suara dimuat malas saat pertama kali dibutuhkan."""

from __future__ import annotations

import asyncio
from typing import Optional

import discord
from discord.ext import commands

from src.agent.loop import Agent
from src.config import Settings
from src.utils.logging_config import logger, where, who
from src.voice.session import VoiceManager, VoiceSession
from src.voice.stt import build_stt
from src.voice.tts import build_tts_router

MODELS_HINT = "uv run python scripts/download_models.py"


class VoiceCog(commands.Cog):
    def __init__(self, bot: commands.Bot, agent: Agent, settings: Settings):
        self.bot = bot
        self.agent = agent
        self.settings = settings
        self._manager: Optional[VoiceManager] = None
        self._load_lock = asyncio.Lock()

    # ---- akses untuk cog lain ---------------------------------------------------
    @property
    def manager(self) -> Optional[VoiceManager]:
        return self._manager

    async def join_channel(self, channel) -> VoiceSession:
        """Muat model (sekali) lalu masuk ke `channel`. Dipakai perintah !join dan tool agent."""
        manager = await self._ensure_manager()
        return await manager.join(channel)

    def session_for(self, guild_id: Optional[int]) -> Optional[VoiceSession]:
        return self._manager.get(guild_id) if self._manager else None

    async def _ensure_manager(self) -> VoiceManager:
        async with self._load_lock:
            if self._manager is None:
                loop = asyncio.get_running_loop()
                logger.info("Memuat model suara (TTS + STT)...")
                tts = await loop.run_in_executor(None, build_tts_router, self.settings)
                stt = build_stt(self.settings)
                await stt.warm_up()
                self._manager = VoiceManager(self.agent, tts, stt, self.settings)
                logger.info("Model suara siap")
        return self._manager

    async def cog_unload(self) -> None:
        if self._manager is not None:
            await self._manager.close_all()
            self._manager.tts.close()
            self._manager.stt.close()

    # ---- perintah ---------------------------------------------------------------
    async def join_member(self, member: discord.Member) -> str:
        """Masuk ke voice channel tempat `member` berada. Mengembalikan teks balasan untuk pengguna.

        Dipakai bersama oleh `!join` dan permintaan bahasa alami ("kurisu join vc").
        """
        voice = getattr(member, "voice", None)
        if voice is None or voice.channel is None:
            return "Masuk voice channel dulu, baru panggil aku."
        guild = getattr(voice.channel, "guild", None)
        existing = self.session_for(getattr(guild, "id", None))
        if existing is not None and existing.channel.id == voice.channel.id:
            return f"Aku sudah di **{existing.channel.name}**."
        logger.info("Permintaan join oleh %s | %s", who(member), where(guild, voice.channel))
        try:
            session = await self.join_channel(voice.channel)
        except FileNotFoundError:
            logger.exception("Model suara belum diunduh")
            return f"Model suaranya belum diunduh. Jalankan `{MODELS_HINT}` dulu."
        except Exception:
            logger.exception("Gagal join voice")
            return "Hmph, aku nggak bisa masuk ke channel itu."
        return f"Oke, aku di **{session.channel.name}**."

    @commands.command(name="join")
    @commands.guild_only()
    async def join(self, ctx: commands.Context) -> None:
        async with ctx.typing():
            reply = await self.join_member(ctx.author)
        await ctx.reply(reply, mention_author=False)

    @commands.command(name="leave")
    @commands.guild_only()
    async def leave(self, ctx: commands.Context) -> None:
        if self._manager and await self._manager.leave(ctx.guild.id):
            logger.info("!leave oleh %s | server=%s(%s)", who(ctx.author), ctx.guild.name, ctx.guild.id)
            await ctx.reply("Ya sudah, aku keluar.", mention_author=False)
        else:
            await ctx.reply("Aku kan nggak lagi di voice channel.", mention_author=False)

    @commands.command(name="say")
    @commands.guild_only()
    async def say(self, ctx: commands.Context, *, text: str) -> None:
        # Hanya pemilik: kalau terbuka, siapa pun bisa membuat bot mengucapkan kalimat apa saja.
        if ctx.author.id != self.settings.owner_id:
            await ctx.reply("Itu cuma boleh dipakai pemilik bot.", mention_author=False)
            return
        session = self.session_for(ctx.guild.id)
        if session is None:
            await ctx.reply("Aku belum di voice channel. Pakai `!join` dulu.", mention_author=False)
            return
        logger.info("!say oleh %s | %s", who(ctx.author), where(ctx.guild, session.channel))
        await session.say(text)

    # ---- otomatis ---------------------------------------------------------------
    @commands.Cog.listener()
    async def on_voice_state_update(
        self, member: discord.Member, before: discord.VoiceState, after: discord.VoiceState
    ) -> None:
        """Keluar sendiri bila semua manusia sudah pergi dari channel bot."""
        session = self.session_for(member.guild.id)
        if session is None or member.bot:
            return
        channel = session.channel
        if before.channel is not None and before.channel.id == channel.id:
            if not any(not m.bot for m in channel.members):
                logger.info("Voice channel kosong, keluar otomatis | %s", where(member.guild, channel))
                await self._manager.leave(member.guild.id)
