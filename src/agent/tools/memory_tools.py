"""Tool memori jangka panjang: remember / recall / forget (selalu terbatas ke user pemanggil)."""

from __future__ import annotations

from src.agent.tools.registry import ToolRegistry
from src.agent.types import ToolContext

MAX_FACT_CHARS = 300


def register(registry: ToolRegistry) -> None:
    @registry.tool(
        "remember",
        "Simpan satu fakta singkat tentang lawan bicara (preferensi, nama panggilan, hal penting) "
        "untuk diingat di percakapan berikutnya. Jangan simpan rahasia seperti kata sandi atau token.",
        {
            "type": "object",
            "properties": {"fact": {"type": "string", "description": "Fakta singkat, satu kalimat."}},
            "required": ["fact"],
        },
    )
    async def remember(ctx: ToolContext, fact: str):
        fact = fact.strip()[:MAX_FACT_CHARS]
        fact_id = await ctx.store.add_fact(ctx.turn.author_id, fact)
        if fact_id is None:
            return {"saved": False, "reason": "kosong, sudah ada, atau kuota fakta penuh"}
        return {"saved": True, "id": fact_id}

    @registry.tool(
        "recall",
        "Cari fakta yang pernah disimpan tentang lawan bicara. Tanpa query: tampilkan yang terbaru.",
        {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Kata kunci pencarian (opsional)."}},
        },
    )
    async def recall(ctx: ToolContext, query: str = ""):
        query = query.strip()
        facts = (
            await ctx.store.search_facts(ctx.turn.author_id, query)
            if query
            else await ctx.store.list_facts(ctx.turn.author_id, limit=10)
        )
        return [{"id": f.id, "fact": f.fact} for f in facts]

    @registry.tool(
        "forget",
        "Hapus satu fakta yang tersimpan tentang lawan bicara, berdasarkan id dari `recall`.",
        {
            "type": "object",
            "properties": {"fact_id": {"type": "integer"}},
            "required": ["fact_id"],
        },
    )
    async def forget(ctx: ToolContext, fact_id: int):
        return {"deleted": await ctx.store.delete_fact(ctx.turn.author_id, fact_id)}
