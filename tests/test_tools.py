import asyncio
import json

import pytest

from src.agent.tools import RateLimiter, ToolRegistry, build_default_registry
from src.agent.tools.registry import MAX_OUTPUT_CHARS, validate_arguments
from src.agent.types import ToolContext, Turn
from src.llm.types import Citation, LLMResult, ToolCall
from src.memory.store import MemoryStore

from .conftest import FakeProvider


def make_turn(author_id=1, is_trusted=False):
    return Turn(channel_id=10, author_id=author_id, author_name=f"u{author_id}", text="x", is_trusted=is_trusted)


@pytest.fixture
async def store():
    s = await MemoryStore(":memory:").open()
    yield s
    await s.close()


def ctx_for(store, provider=None, **turn_kw):
    return ToolContext(turn=make_turn(**turn_kw), store=store, provider=provider or FakeProvider())


def call(name, **args):
    return ToolCall(id="c1", name=name, arguments=json.dumps(args))


def parse(output: str) -> dict:
    return json.loads(output)


class TestValidation:
    SCHEMA = {
        "type": "object",
        "properties": {"q": {"type": "string"}, "n": {"type": "integer"}, "f": {"type": "number"}},
        "required": ["q"],
    }

    def test_ok(self):
        assert validate_arguments(self.SCHEMA, {"q": "x", "n": 3, "f": 1.5}) is None

    @pytest.mark.parametrize(
        "args",
        [{}, {"q": 1}, {"q": "x", "n": "3"}, {"q": "x", "n": True}, {"q": "x", "extra": 1}, "bukan objek"],
    )
    def test_rejects(self, args):
        assert validate_arguments(self.SCHEMA, args) is not None


class TestRegistry:
    async def test_unknown_tool(self, store):
        out = parse(await ToolRegistry().execute(call("nope"), ctx_for(store)))
        assert out["ok"] is False

    async def test_invalid_json_arguments(self, store):
        registry = build_default_registry()
        out = parse(await registry.execute(ToolCall("c", "remember", "{bukan json"), ctx_for(store)))
        assert out["ok"] is False and "JSON" in out["error"]

    async def test_missing_required_argument(self, store):
        out = parse(await build_default_registry().execute(call("remember"), ctx_for(store)))
        assert out["ok"] is False

    async def test_duplicate_registration_rejected(self):
        registry = build_default_registry()
        with pytest.raises(ValueError):
            build_default_registry_dup = registry.tool("remember", "dup")
            build_default_registry_dup(lambda ctx: None)

    async def test_handler_exception_is_contained(self, store):
        registry = ToolRegistry()

        @registry.tool("boom", "meledak")
        async def boom(ctx):
            raise RuntimeError("rahasia internal")

        out = await registry.execute(call("boom"), ctx_for(store))
        assert parse(out)["ok"] is False
        assert "rahasia" not in out

    async def test_timeout(self, store):
        registry = ToolRegistry()

        @registry.tool("slow", "lambat", timeout=0.05)
        async def slow(ctx):
            await asyncio.sleep(1)

        assert "batas waktu" in parse(await registry.execute(call("slow"), ctx_for(store)))["error"]

    async def test_output_truncated(self, store):
        registry = ToolRegistry()

        @registry.tool("big", "besar")
        async def big(ctx):
            return "x" * (MAX_OUTPUT_CHARS * 3)

        out = await registry.execute(call("big"), ctx_for(store))
        assert len(out) <= MAX_OUTPUT_CHARS + 100
        assert parse(out)["truncated"] is True

    async def test_rate_limit_per_user(self, store):
        now = [0.0]
        registry = ToolRegistry(RateLimiter(max_calls=2, window=60, clock=lambda: now[0]))

        @registry.tool("ping", "ping")
        async def ping(ctx):
            return "pong"

        assert parse(await registry.execute(call("ping"), ctx_for(store, author_id=1)))["ok"]
        assert parse(await registry.execute(call("ping"), ctx_for(store, author_id=1)))["ok"]
        assert not parse(await registry.execute(call("ping"), ctx_for(store, author_id=1)))["ok"]
        assert parse(await registry.execute(call("ping"), ctx_for(store, author_id=2)))["ok"]  # user lain
        now[0] = 61  # jendela bergeser
        assert parse(await registry.execute(call("ping"), ctx_for(store, author_id=1)))["ok"]

    async def test_owner_only_hidden_and_denied(self, store):
        registry = ToolRegistry()

        @registry.tool("admin", "khusus owner", trusted_only=True)
        async def admin(ctx):
            return "dijalankan"

        assert registry.schemas(make_turn(is_trusted=False)) == []
        assert [s["function"]["name"] for s in registry.schemas(make_turn(is_trusted=True))] == ["admin"]

        denied = parse(await registry.execute(call("admin"), ctx_for(store, is_trusted=False)))
        assert denied["ok"] is False and "izin" in denied["error"]
        assert parse(await registry.execute(call("admin"), ctx_for(store, is_trusted=True)))["ok"]

    def test_default_tool_names(self):
        assert build_default_registry().names == [
            "cancel_reminder", "forget", "list_reminders", "recall", "remember", "set_reminder", "web_search",
        ]


class TestMemoryTools:
    async def test_remember_recall_forget_cycle(self, store):
        registry = build_default_registry()
        ctx = ctx_for(store)
        saved = parse(await registry.execute(call("remember", fact="suka kopi"), ctx))
        assert saved["data"]["saved"] is True

        found = parse(await registry.execute(call("recall", query="kopi"), ctx))["data"]
        assert [f["fact"] for f in found] == ["suka kopi"]

        await registry.execute(call("forget", fact_id=found[0]["id"]), ctx)
        assert parse(await registry.execute(call("recall"), ctx))["data"] == []

    async def test_users_cannot_see_or_delete_each_others_facts(self, store):
        registry = build_default_registry()
        await registry.execute(call("remember", fact="rahasia A"), ctx_for(store, author_id=1))
        fid = (await store.list_facts(1))[0].id

        assert parse(await registry.execute(call("recall"), ctx_for(store, author_id=2)))["data"] == []
        deleted = parse(await registry.execute(call("forget", fact_id=fid), ctx_for(store, author_id=2)))
        assert deleted["data"]["deleted"] is False
        assert len(await store.list_facts(1)) == 1

    async def test_fact_is_length_capped(self, store):
        await build_default_registry().execute(call("remember", fact="x" * 5000), ctx_for(store))
        assert len((await store.list_facts(1))[0].fact) == 300


class TestReminderTools:
    async def test_set_list_cancel(self, store):
        registry = build_default_registry()
        ctx = ctx_for(store)
        made = parse(await registry.execute(call("set_reminder", minutes_from_now=10, text="minum"), ctx))
        assert made["data"]["created"] is True

        listed = parse(await registry.execute(call("list_reminders"), ctx))["data"]
        assert listed[0]["text"] == "minum" and 9 <= listed[0]["in_minutes"] <= 10

        cancelled = parse(await registry.execute(call("cancel_reminder", reminder_id=listed[0]["id"]), ctx))
        assert cancelled["data"]["cancelled"] is True

    @pytest.mark.parametrize("minutes", [0, 0.1, -5, 60 * 24 * 31])
    async def test_rejects_out_of_range_time(self, store, minutes):
        out = parse(await build_default_registry().execute(
            call("set_reminder", minutes_from_now=minutes, text="x"), ctx_for(store)))
        assert out["data"]["created"] is False

    async def test_cancel_other_users_reminder_fails(self, store):
        registry = build_default_registry()
        await registry.execute(call("set_reminder", minutes_from_now=5, text="x"), ctx_for(store, author_id=1))
        rid = (await store.list_reminders(1))[0].id
        out = parse(await registry.execute(call("cancel_reminder", reminder_id=rid), ctx_for(store, author_id=2)))
        assert out["data"]["cancelled"] is False


class TestWebTool:
    async def test_uses_web_plugin_and_returns_sources(self, store):
        provider = FakeProvider([LLMResult(
            content="Cerah di Jakarta.",
            citations=(Citation("https://a.id", "A"), Citation("https://a.id", "A dup"), Citation("https://b.id", "B")),
        )])
        out = parse(await build_default_registry().execute(
            call("web_search", query="cuaca jakarta"), ctx_for(store, provider)))

        assert provider.calls[0]["extra_body"] == {"plugins": [{"id": "web", "max_results": 5}]}
        assert provider.calls[0]["tools"] is None
        assert out["data"]["answer"] == "Cerah di Jakarta."
        assert [s["url"] for s in out["data"]["sources"]] == ["https://a.id", "https://b.id"]

    async def test_empty_query(self, store):
        provider = FakeProvider()
        out = parse(await build_default_registry().execute(call("web_search", query="  "), ctx_for(store, provider)))
        assert out["data"] == {"answer": "", "sources": []}
        assert provider.calls == []
