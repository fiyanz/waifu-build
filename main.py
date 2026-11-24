import asyncio
from typing import Tuple

import discord
from discord.ext import commands

from src.agent.loop import Agent
from src.agent.persona import load_persona
from src.agent.tools import build_default_registry
from src.cogs.chat import ChatCog
from src.cogs.reminders import RemindersCog
from src.cogs.voice import VoiceCog
from src.config import Settings, create_intents, load_settings
from src.discord_actions import DiscordActions
from src.llm.openrouter import OpenRouterProvider
from src.memory.history import ConversationHistory
from src.memory.store import MemoryStore
from src.utils.logging_config import logger, setup_logging


async def create_bot(settings: Settings) -> Tuple[commands.Bot, Agent, MemoryStore]:
    """Rakit bot beserta semua dependensinya."""
    bot = commands.Bot(
        command_prefix=settings.prefix,
        intents=create_intents(),
        help_command=None,
        # Cegah keluaran model memicu @everyone/@role/@user.
        allowed_mentions=discord.AllowedMentions.none(),
    )

    persona = load_persona(settings.persona, settings.personas_dir)
    store = await MemoryStore(settings.data_dir / "waifu.db").open()
    provider = OpenRouterProvider(
        api_key=settings.openrouter_api_key,
        model=settings.openrouter_model,
        base_url=settings.openrouter_base_url,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        reasoning_effort=settings.openrouter_reasoning_effort,
    )
    history = ConversationHistory(
        max_messages=settings.history_max_messages,
        max_context=settings.history_context_messages,
    )
    services: dict = {}
    agent = Agent(
        provider,
        persona,
        history,
        store=store,
        tools=build_default_registry(discord_actions=True),
        summary_model=settings.openrouter_summary_model,
        history_load_limit=settings.history_max_messages,
        services=services,
    )

    @bot.event
    async def on_ready():
        logger.info("Login sebagai %s (ID: %s), persona: %s", bot.user, bot.user.id, persona.name)

    await bot.load_extension("src.cogs.general")
    voice_cog = VoiceCog(bot, agent, settings)
    services["discord"] = DiscordActions(bot, voice_cog)
    await bot.add_cog(voice_cog)
    await bot.add_cog(ChatCog(bot, agent, settings, voice_lookup=voice_cog.session_for, voice_join=voice_cog.join_member))
    await bot.add_cog(RemindersCog(bot, store, voice_lookup=voice_cog.session_for))
    return bot, agent, store


async def main():
    settings = load_settings()
    setup_logging(settings.debug)
    logger.debug("Settings: %s", settings.redacted())

    bot, agent, store = await create_bot(settings)
    try:
        async with bot:
            await bot.start(settings.discord_token)
    finally:
        await agent.aclose()
        await store.close()


if __name__ == "__main__":
    asyncio.run(main())
