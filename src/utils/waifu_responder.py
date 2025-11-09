import discord
from typing import List
import asyncio

def check_waifu_keywords(message: discord.Message, keywords: List[str]) -> bool:
    """Check if the message contains any of the waifu keywords."""
    content_lower = message.content.lower()
    for keyword in keywords:
        if keyword.lower() in content_lower:
            return True

    if message.mentions:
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

        if check_waifu_keywords(message, keywords):
            response = None
            try:
                if asyncio.iscoroutinefunction(ai_response):
                    try:
                        response = await ai_response(message.content)
                    except TypeError:
                        response = await ai_response(message)
                else:
                    try:
                        response = ai_response(message.content)
                    except TypeError:
                        response = ai_response(message)
            except Exception:
                response = None

            if response:
                await message.channel.send(response)

        try:
            await bot.process_commands(message)
        except Exception:
            pass

    return on_message