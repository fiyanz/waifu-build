"""Cog voice: !join, !leave, !say. Model suara dimuat malas saat pertama kali dibutuhkan."""

from __future__ import annotations

import asyncio
from typing import Optional

import discord
from discord.ext import commands

from src.agent.loop import Agent
from src.config import Settings
from src.utils.logging_config import logger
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
    @commands.command(name="join")
    @commands.guild_only()
    async def join(self, ctx: commands.Context) -> None:
        voice = getattr(ctx.author, "voice", None)
        if voice is None or voice.channel is None:
            await ctx.reply("Masuk ke voice channel dulu, baru panggil aku.", mention_author=False)
            return
        try:
            async with ctx.typing():
                session = await self.join_channel(voice.channel)
        except FileNotFoundError:
            logger.exception("Model suara belum diunduh")
            await ctx.reply(f"Model suara belum diunduh. Jalankan `{MODELS_HINT}` lalu coba lagi.", mention_author=False)
            return
        except Exception:
            logger.exception("Gagal join voice")
            await ctx.reply("Aku gagal masuk ke voice channel itu.", mention_author=False)
            return
        await ctx.reply(f"Aku masuk ke **{session.channel.name}**. Silakan bicara.", mention_author=False)

    @commands.command(name="leave")
    @commands.guild_only()
    async def leave(self, ctx: commands.Context) -> None:
        if self._manager and await self._manager.leave(ctx.guild.id):
            await ctx.reply("Aku keluar dari voice channel.", mention_author=False)
        else:
            await ctx.reply("Aku sedang tidak di voice channel mana pun.", mention_author=False)

    @commands.command(name="say")
    @commands.guild_only()
    async def say(self, ctx: commands.Context, *, text: str) -> None:
        # Hanya pemilik: kalau terbuka, siapa pun bisa membuat bot mengucapkan kalimat apa saja.
        if ctx.author.id != self.settings.owner_id:
            await ctx.reply("Perintah ini hanya untuk pemilik bot.", mention_author=False)
            return
        session = self.session_for(ctx.guild.id)
        if session is None:
            await ctx.reply("Aku belum ada di voice channel. Pakai `join` dulu.", mention_author=False)
            return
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
                logger.info("Voice channel kosong, keluar otomatis")
                await self._manager.leave(member.guild.id)
