"""Tool reminder: set_reminder / list_reminders / cancel_reminder."""

from __future__ import annotations

import time

from src.agent.tools.registry import ToolRegistry
from src.agent.types import ToolContext

MIN_MINUTES = 0.5
MAX_MINUTES = 60 * 24 * 30  # 30 hari
MAX_TEXT_CHARS = 300


def register(registry: ToolRegistry) -> None:
    @registry.tool(
        "set_reminder",
        "Buat pengingat untuk lawan bicara. Konversi waktu relatif ke menit "
        "(mis. 'satu jam lagi' = 60). Pengingat dikirim ke channel ini saat waktunya tiba.",
        {
            "type": "object",
            "properties": {
                "minutes_from_now": {"type": "number", "description": "Berapa menit dari sekarang."},
                "text": {"type": "string", "description": "Isi pengingat, singkat."},
            },
            "required": ["minutes_from_now", "text"],
        },
    )
    async def set_reminder(ctx: ToolContext, minutes_from_now: float, text: str):
        text = text.strip()[:MAX_TEXT_CHARS]
        if not text:
            return {"created": False, "reason": "isi pengingat kosong"}
        if not MIN_MINUTES <= minutes_from_now <= MAX_MINUTES:
            return {"created": False, "reason": f"waktu harus antara {MIN_MINUTES} menit dan 30 hari"}
        due_at = time.time() + minutes_from_now * 60
        reminder_id = await ctx.store.add_reminder(
            ctx.turn.author_id,
            ctx.turn.channel_id,
            text,
            due_at,
            guild_id=ctx.turn.guild_id,
            mode=ctx.turn.mode,
        )
        if reminder_id is None:
            return {"created": False, "reason": "terlalu banyak pengingat tertunda"}
        return {"created": True, "id": reminder_id, "due_in_minutes": minutes_from_now}

    @registry.tool("list_reminders", "Tampilkan pengingat tertunda milik lawan bicara.")
    async def list_reminders(ctx: ToolContext):
        now = time.time()
        return [
            {"id": r.id, "text": r.text, "in_minutes": round(max(r.due_at - now, 0) / 60, 1)}
            for r in await ctx.store.list_reminders(ctx.turn.author_id)
        ]

    @registry.tool(
        "cancel_reminder",
        "Batalkan satu pengingat berdasarkan id dari `list_reminders`.",
        {
            "type": "object",
            "properties": {"reminder_id": {"type": "integer"}},
            "required": ["reminder_id"],
        },
    )
    async def cancel_reminder(ctx: ToolContext, reminder_id: int):
        return {"cancelled": await ctx.store.cancel_reminder(ctx.turn.author_id, reminder_id)}
