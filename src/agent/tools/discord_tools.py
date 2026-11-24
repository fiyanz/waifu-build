"""Tool aksi Discord. Semuanya `trusted_only`: hanya owner/allow-list yang bisa memicunya."""

from __future__ import annotations

from src.agent.tools.registry import ToolRegistry
from src.agent.types import ToolContext

SERVICE_KEY = "discord"


def register(registry: ToolRegistry) -> None:
    @registry.tool(
        "join_voice",
        "Masuk ke voice channel tempat lawan bicara sedang berada, lalu mulai mendengarkan.",
        trusted_only=True,
    )
    async def join_voice(ctx: ToolContext):
        return await ctx.services[SERVICE_KEY].join_voice_of(ctx.turn.guild_id, ctx.turn.author_id)

    @registry.tool("leave_voice", "Keluar dari voice channel di server ini.", trusted_only=True)
    async def leave_voice(ctx: ToolContext):
        return await ctx.services[SERVICE_KEY].leave_voice(ctx.turn.guild_id)

    @registry.tool(
        "send_message",
        "Kirim pesan teks ke channel lain di server ini (bukan server lain). Mention dinonaktifkan.",
        {
            "type": "object",
            "properties": {
                "channel_id": {"type": "integer", "description": "ID channel teks tujuan."},
                "text": {"type": "string", "description": "Isi pesan."},
            },
            "required": ["channel_id", "text"],
        },
        trusted_only=True,
    )
    async def send_message(ctx: ToolContext, channel_id: int, text: str):
        return await ctx.services[SERVICE_KEY].send_message(ctx.turn.guild_id, channel_id, text)
