"""Sesi voice per guild: mendengar -> STT -> agent -> TTS -> berbicara, dengan barge-in."""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from typing import Callable, Optional

import discord

from src.agent.loop import Agent
from src.agent.types import Turn
from src.config import Settings
from src.llm.types import LLMError
from src.utils.logging_config import logger, preview, where, who
from src.utils.text import SentenceChunker, split_sentences
from src.voice.dave import DaveVoiceRecvClient
from src.voice.player import SpeechPlayer
from src.voice.receiver import UtteranceSink
from src.voice.stt import WhisperSTT
from src.voice.tts import TTSRouter
from src.voice.vad import IsSpeech, WebRtcVad

MAX_SPOKEN_REPLY_CHARS = 600
QUEUE_SIZE = 4
REDETECT_EVERY = 4  # deteksi bahasa ulang tiap N ujaran per user


class VoiceSession:
    def __init__(
        self,
        *,
        voice_client: discord.VoiceClient,
        channel: discord.abc.Connectable,
        agent: Agent,
        tts: TTSRouter,
        stt: WhisperSTT,
        settings: Settings,
        vad_factory: Optional[Callable[[], IsSpeech]] = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.vc = voice_client
        self.channel = channel
        self.agent = agent
        self.tts = tts
        self.stt = stt
        self.settings = settings
        self._vad_factory = vad_factory or (lambda: WebRtcVad(2))
        self._clock = clock

        self.player = SpeechPlayer(voice_client)
        self._queue: asyncio.Queue[tuple[discord.abc.User, bytes]] = asyncio.Queue(maxsize=QUEUE_SIZE)
        self._worker: Optional[asyncio.Task] = None
        self._response: Optional[asyncio.Task] = None
        self._sink: Optional[UtteranceSink] = None
        self._lang: dict[int, tuple[str, int]] = {}  # user_id -> (bahasa terakhir, jumlah ujaran)
        self.interruptions = 0
        self.last_latency: Optional[float] = None  # akhir ujaran -> suara pertama (detik)

    # ---- siklus hidup ------------------------------------------------------------
    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._sink = UtteranceSink(
            loop,
            self._vad_factory,
            self._on_utterance,
            self._on_speech_start,
            silence_ms=self.settings.voice_silence_ms,
        )
        self.vc.listen(self._sink)
        self._sink.start()
        self._worker = asyncio.create_task(self._work())
        logger.info("Sesi voice dimulai | %s", where(getattr(self.channel, "guild", None), self.channel))

    async def close(self) -> None:
        self.interrupt()
        for task in (self._worker, self._response):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(t for t in (self._worker, self._response) if t), return_exceptions=True)
        try:
            self.vc.stop_listening()
        except Exception:
            logger.debug("stop_listening gagal (diabaikan)", exc_info=True)
        if self.vc.is_connected():
            await self.vc.disconnect()
        logger.info("Sesi voice ditutup | %s", where(getattr(self.channel, "guild", None), self.channel))

    # ---- barge-in ----------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.player.speaking or (self._response is not None and not self._response.done())

    def _on_speech_start(self, user: discord.abc.User) -> None:
        # Hanya memotong suara yang SEDANG diputar. Selama bot masih "berpikir" (menunggu LLM), suara
        # baru tidak membatalkan apa pun: noise atau Anda yang menambahkan kalimat justru membuat
        # respons tak pernah keluar. Ujaran lengkap berikutnya akan menggantikan respons lama (_begin).
        if self.player.speaking:
            logger.info("Barge-in oleh %s", who(user))
            self.interruptions += 1
            self.interrupt()

    def interrupt(self) -> None:
        """Hentikan suara dan batalkan respons yang sedang dibuat."""
        self.player.stop()
        if self._response is not None and not self._response.done():
            self._response.cancel()

    # ---- masukan -----------------------------------------------------------------
    async def _on_utterance(self, user: discord.abc.User, pcm: bytes) -> None:
        try:
            self._queue.put_nowait((user, pcm))
        except asyncio.QueueFull:
            logger.warning("Antrean ujaran penuh, ujaran dari %s dibuang", getattr(user, "display_name", user))

    def _language_hint(self, user_id: int) -> Optional[str]:
        if self.settings.stt_language != "auto":
            return self.settings.stt_language
        lang, count = self._lang.get(user_id, ("", 0))
        return None if not lang or count % REDETECT_EVERY == 0 else lang

    async def _work(self) -> None:
        while True:
            user, pcm = await self._queue.get()
            try:
                await self._begin(user, pcm)  # tidak menunggu respons selesai agar ujaran baru tetap bisa diproses
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Gagal menangani ujaran")

    async def _handle(self, user: discord.abc.User, pcm: bytes) -> None:
        """Proses satu ujaran sampai responsnya selesai."""
        response = await self._begin(user, pcm)
        if response is not None:
            await asyncio.wait({response})  # barge-in membatalkan respons tanpa mematikan pemanggil

    async def _begin(self, user: discord.abc.User, pcm: bytes) -> Optional["asyncio.Task[None]"]:
        """Transkripsi ujaran lalu mulai responsnya (tanpa menunggu). None bila tidak ada ucapan."""
        heard_at = self._clock()
        transcript = await self.stt.transcribe(pcm, self._language_hint(user.id))
        stt_seconds = self._clock() - heard_at
        if transcript is None:
            return None
        _, count = self._lang.get(user.id, ("", 0))
        # Bahasa yang ragu tidak dikunci: ujaran berikutnya dideteksi ulang, bukan dipaksa salah bahasa.
        if transcript.confident:
            self._lang[user.id] = (transcript.language, count + 1)
        logger.info(
            "Ujaran voice | %s | %s | bahasa=%s, %.1f dtk audio, STT %.1f dtk",
            who(user),
            where(getattr(self.channel, "guild", None), self.channel),
            transcript.language,
            transcript.duration,
            stt_seconds,
        )
        logger.debug("Isi ujaran dari %s: %s", user.display_name, preview(transcript.text))

        guild = getattr(self.channel, "guild", None)
        turn = Turn(
            channel_id=self.channel.id,
            author_id=user.id,
            author_name=user.display_name,
            text=transcript.text,
            mode="voice",
            is_trusted=self.settings.is_trusted(user.id),
            guild_id=guild.id if guild else None,
        )
        if self._response is not None and not self._response.done():
            logger.info("Respons sebelumnya diganti oleh ujaran baru dari %s", who(user))
            self.interrupt()
        self._response = asyncio.create_task(self._respond(turn, heard_at, stt_seconds))
        return self._response

    # ---- keluaran ----------------------------------------------------------------
    async def _respond(self, turn: Turn, heard_at: float, stt_seconds: float = 0.0) -> None:
        chunker = SentenceChunker()
        timing = {"stt": stt_seconds, "llm_start": self._clock(), "first_token": None}
        try:
            async with aclosing(self.agent.respond_stream(turn)) as stream:
                async for delta in stream:
                    if timing["first_token"] is None:
                        timing["first_token"] = self._clock()
                    for sentence in chunker.feed(delta):
                        await self._speak_sentence(sentence, heard_at, timing)
                for sentence in chunker.flush():
                    await self._speak_sentence(sentence, heard_at, timing)
        except asyncio.CancelledError:
            logger.info("Respons dibatalkan (barge-in)")
            raise
        except LLMError:
            logger.exception("LLM gagal di voice")
            await self._speak_sentence(self.agent.persona.error_reply, heard_at, timing)
        except Exception:
            logger.exception("Respons voice gagal")

    async def _speak_sentence(
        self, sentence: str, heard_at: Optional[float] = None, timing: Optional[dict] = None
    ) -> None:
        tts_started = self._clock()
        pcm = await self.tts.synthesize(sentence)
        if not pcm:
            return
        if heard_at is not None and not self.player.speaking:
            # Kalimat pertama sebuah respons: ukur dari akhir ujaran sampai audio masuk antrean.
            now = self._clock()
            self.last_latency = now - heard_at
            logger.info("Latensi akhir ujaran -> suara pertama: %.2f dtk", self.last_latency)
            if timing is not None:
                first = timing["first_token"]
                logger.info(
                    "Rincian latensi | STT %.1f dtk | LLM token pertama %s | sisa LLM sampai kalimat lengkap %.1f dtk | TTS %.1f dtk",
                    timing["stt"],
                    f"{first - timing['llm_start']:.1f} dtk" if first is not None else "-",
                    max(0.0, tts_started - (first if first is not None else timing["llm_start"])),
                    now - tts_started,
                )
        self.player.enqueue(pcm)

    async def say(self, text: str) -> None:
        """Ucapkan teks apa adanya (tanpa melewati agent)."""
        for sentence in split_sentences(text[:MAX_SPOKEN_REPLY_CHARS]):
            await self._speak_sentence(sentence)

    async def speak_reply(self, text: str) -> None:
        """Ucapkan balasan chat teks (dipotong agar tidak membacakan esai)."""
        await self.say(text)


class VoiceManager:
    """Satu sesi per guild."""

    def __init__(self, agent: Agent, tts: TTSRouter, stt: WhisperSTT, settings: Settings):
        self.agent = agent
        self.tts = tts
        self.stt = stt
        self.settings = settings
        self._sessions: dict[int, VoiceSession] = {}

    def get(self, guild_id: Optional[int]) -> Optional[VoiceSession]:
        return self._sessions.get(guild_id) if guild_id is not None else None

    async def join(self, channel: discord.VoiceChannel | discord.StageChannel) -> VoiceSession:
        guild_id = channel.guild.id
        existing = self._sessions.get(guild_id)
        if existing is not None:
            if existing.channel.id == channel.id:
                return existing
            await self.leave(guild_id)

        vc = await channel.connect(cls=DaveVoiceRecvClient)
        session = VoiceSession(
            voice_client=vc, channel=channel, agent=self.agent, tts=self.tts, stt=self.stt, settings=self.settings
        )
        await session.start()
        self._sessions[guild_id] = session
        return session

    async def leave(self, guild_id: int) -> bool:
        session = self._sessions.pop(guild_id, None)
        if session is None:
            return False
        await session.close()
        return True

    async def close_all(self) -> None:
        for guild_id in list(self._sessions):
            await self.leave(guild_id)

