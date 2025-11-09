import os
from dataclasses import dataclass
from typing import NamedTuple, Optional
from dotenv import load_dotenv

load_dotenv()

class BotConfig(NamedTuple):
    token: str
    prefix: str
    intents: dict
    owner_id: int
    debug: bool
    keywords: Optional[list[str]] = None


def load_config() -> BotConfig:
    token = os.getenv("DISCORD_BOT_TOKEN")
    if not token:
        raise ValueError("DISCORD_BOT_TOKEN is not set in environment variables")
    
    prefix = os.getenv("BOT_PREFIX", "!")
    owner_id = int(os.getenv("OWNER_ID"))
    debug = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")
    keywords_env = os.getenv("KEYWORDS", "")
    keywords = keywords_env.split(",") if keywords_env else []
    intents = {
        "guilds": True,
        "messages": True,
        "message_content": True,
        "members": False,
    }

    return BotConfig(
        token=token,
        prefix=prefix,
        intents=intents,
        owner_id=owner_id,
        debug=debug,
        keywords=keywords
    )


def create_intents( config: BotConfig) -> dict:
    from discord import Intents

    intents = Intents.default()
    intents.messages = config.intents.get("messages", True)
    intents.guilds = config.intents.get("guilds", True)
    intents.message_content = config.intents.get("message_content", True)
    intents.members = config.intents.get("members", False)
    
    return intents


def config_to_dict(config: BotConfig) -> dict:
    return {
        "token": "[REDACTED]",
        "prefix": config.prefix,
        "intents": config.intents,
        "owner_id": config.owner_id,
        "debug": config.debug,
    }