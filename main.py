import discord
import asyncio

from discord.ext import commands

from src.services.history_service import ConversationHistory
from src.services.gemini_service import create_waifu_service
from src.utils.config import load_config, create_intents, BotConfig
from src.utils.waifu_responder import auto_respond
from src.utils.logging_config import logger

async def create_bot(config: BotConfig) -> commands.Bot:
    """
    Pure function: Create and configure a Discord bot instance.
    """
    intents = create_intents(config)
    bot = commands.Bot(
        command_prefix=config.prefix, 
        intents=intents,
        help_command=None
    )

    history_service = ConversationHistory()
    waifu_service = create_waifu_service(history_service)

    auto_respond_message = await auto_respond(
        keyword=config.keywords,
        ai_response=waifu_service["waifu_with_context"]
    )

    @bot.event
    async def on_ready():
        logger.info(f'Logged in as {bot.user} (ID: {bot.user.id})')
        logger.info('------')
    
    @bot.event
    async def on_message(message: discord.Message):

        if message.author.bot:
            return  # Ignore messages from bots

        logger.debug(f"Pesan diterima dari {message.author}: {message.content}")
        # print(f"Waifu Response: {waifu_response()}")
        await auto_respond_message(bot, message)
        await bot.process_commands(message)
    return bot

async def load_command(bot: commands.Bot) -> None:
    """
    Load commands into the bot instance.
    """
    try:
        await bot.load_extension("src.commands.general")
        logger.info("Berhasil memuat cog general.")
    
    except Exception as e:
        logger.error(f"Gagal memuat cog general: {e}")

async def main():
    config = load_config()
    bot = await create_bot(config)

    await load_command(bot)

    await bot.start(config.token)

if __name__ == "__main__":
    asyncio.run(main())