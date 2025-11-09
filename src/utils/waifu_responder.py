import discord
from typing import List
import asyncio
from src.utils.logging_config import logger

def check_waifu_keywords(bot, message: discord.Message, keywords: List[str]) -> bool:
    """Check if the message contains any of the waifu keywords."""
    content_lower = message.content.lower()
    if any(keyword.lower() in content_lower for keyword in keywords):
        return True
    if bot.user in message.mentions:
        return True
    return False


async def auto_respond(keyword: List[str], ai_response=None):
    """Generate an automatic on_message handler.

    Accepts either:
    - (keywords: List[str], ai_response: callable)  OR
    - (config_object) where config may expose attributes like `waifu_keywords` or `keywords`
      and optionally `ai_response`. If no ai_response provided, falls back to
      src.services.gemini_service.waifu_response.

    Returns an async handler with signature (bot, message).
    """
    if ai_response is None and not isinstance(keyword, (list, tuple)):
        cfg = keyword
        keywords = getattr(cfg, "waifu_keywords", None) or getattr(cfg, "keywords", None) or []
        ai_response = getattr(cfg, "ai_response", None)
    else:
        keywords = keyword  

    if ai_response is None:
        try:
            from src.services.gemini_service import waifu_response
            ai_response = waifu_response
            print("Using default waifu_response from gemini_service.")
        except Exception:
            async def _noop(_):
                return None
            ai_response = _noop

    if keywords is None:
        keywords = []

    async def on_message(bot, message: discord.Message):
        if message.author.bot:
            return  

        # Panggil checker yang sudah diperbaiki
        if check_waifu_keywords(bot, message, keywords):
            response = None
            logger.info(f"Trigger terdeteksi dari {message.author}, memanggil AI service...")
            
            try:
                # Tampilkan status "Bot is typing..."
                async with message.channel.typing():
                    # waifu_with_context kamu butuh objek 'message', bukan 'message.content'
                    response = await ai_response(message)
                            
            except Exception as e:
                print(f"Error fatal saat memanggil AI service: {e}")
                response = "Maaf, logikaku sedikit korslet. Ada error internal."

            if response:
                await message.channel.send(response)
                            
        # agar command lain (misal /help) tetap berfungsi
        try:
            await bot.process_commands(message)
        except Exception as e:
            logger.error(f"Error saat bot.process_commands: {e}")

    return on_message