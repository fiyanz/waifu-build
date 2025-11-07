import discord
import asyncio

from src.services.gemini_service import waifu_response
from src.utils.config import load_config, create_intents, BotConfig
from discord.ext import commands


def create_bot(config: BotConfig) -> commands.Bot:
    """
    Pure function: Create and configure a Discord bot instance.
    """
    intents = create_intents(config)
    bot = commands.Bot(
        command_prefix=config.prefix, 
        intents=intents
    )

    @bot.event
    async def on_ready():
        print(f'Logged in as {bot.user} (ID: {bot.user.id})')
        print('------')

    return bot

async def load_command(bot: commands.Bot) -> None:
    """
    Load commands into the bot instance.
    """
    try:
        
        await bot.load_extension("src.commands.general")
        print("✅ Berhasil memuat cog general.")
    
    except Exception as e:
        print(f"❌ Gagal memuat cog general: {e}")


async def main():
    config = load_config()
    bot = create_bot(config)

    await load_command(bot)

    await bot.start(config.token)

if __name__ == "__main__":
    asyncio.run(main())