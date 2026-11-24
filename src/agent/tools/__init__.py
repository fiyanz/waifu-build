from src.agent.tools import discord_tools, memory_tools, reminder_tools, web_tools
from src.agent.tools.registry import RateLimiter, Tool, ToolRegistry


def build_default_registry(limiter: RateLimiter | None = None, *, discord_actions: bool = False) -> ToolRegistry:
    """Registry bawaan: memori, reminder, cari web. `discord_actions=True` menambah tool aksi Discord."""
    registry = ToolRegistry(limiter)
    memory_tools.register(registry)
    reminder_tools.register(registry)
    web_tools.register(registry)
    if discord_actions:
        discord_tools.register(registry)
    return registry


__all__ = ["RateLimiter", "Tool", "ToolRegistry", "build_default_registry"]
