"""Registry tool: skema untuk model, validasi argumen, izin, rate limit, timeout."""

from __future__ import annotations

import asyncio
import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from src.agent.types import ToolContext, Turn
from src.llm.types import ToolCall
from src.utils.logging_config import logger

Handler = Callable[..., Awaitable[Any]]

MAX_OUTPUT_CHARS = 4000
DEFAULT_TIMEOUT = 20.0

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema objek: {"type":"object","properties":{...},"required":[...]}
    handler: Handler
    trusted_only: bool = False
    timeout: float = DEFAULT_TIMEOUT

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": self.parameters},
        }


class RateLimiter:
    """Batas panggilan tool per user dalam jendela waktu geser."""

    def __init__(self, max_calls: int = 20, window: float = 60.0, clock: Callable[[], float] = time.monotonic):
        self._max = max_calls
        self._window = window
        self._clock = clock
        self._calls: dict[int, deque[float]] = defaultdict(deque)

    def allow(self, user_id: int) -> bool:
        now = self._clock()
        calls = self._calls[user_id]
        while calls and now - calls[0] > self._window:
            calls.popleft()
        if len(calls) >= self._max:
            return False
        calls.append(now)
        return True


def _error(message: str) -> str:
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False)


def validate_arguments(schema: dict[str, Any], args: Any) -> Optional[str]:
    """Validasi minimal terhadap JSON Schema objek. Mengembalikan pesan error atau None."""
    if not isinstance(args, dict):
        return "argumen harus berupa objek JSON"
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            return f"argumen wajib hilang: {name}"
    for name, value in args.items():
        if name not in props:
            return f"argumen tidak dikenal: {name}"
        expected = _JSON_TYPES.get(props[name].get("type", ""))
        if expected is None:
            continue
        if isinstance(value, bool) and props[name]["type"] != "boolean":
            return f"argumen {name} bertipe salah"
        if not isinstance(value, expected):
            return f"argumen {name} harus bertipe {props[name]['type']}"
    return None


class ToolRegistry:
    def __init__(self, limiter: Optional[RateLimiter] = None):
        self._tools: dict[str, Tool] = {}
        self._limiter = limiter or RateLimiter()

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"Tool sudah terdaftar: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def tool(
        self,
        name: str,
        description: str,
        parameters: Optional[dict[str, Any]] = None,
        *,
        trusted_only: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> Callable[[Handler], Handler]:
        """Dekorator: `@registry.tool("nama", "deskripsi", {...schema...})`."""
        schema = parameters or {"type": "object", "properties": {}}

        def decorator(handler: Handler) -> Handler:
            self.register(Tool(name, description, schema, handler, trusted_only, timeout))
            return handler

        return decorator

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self, turn: Turn) -> list[dict[str, Any]]:
        """Skema yang ditawarkan ke model. Tool owner-only disembunyikan dari non-owner."""
        return [t.schema() for t in self._tools.values() if turn.is_trusted or not t.trusted_only]

    async def execute(self, call: ToolCall, ctx: ToolContext) -> str:
        """Jalankan tool. Selalu mengembalikan string JSON; tidak pernah melempar."""
        tool = self._tools.get(call.name)
        if tool is None:
            return _error(f"tool tidak dikenal: {call.name}")
        if tool.trusted_only and not ctx.turn.is_trusted:
            logger.warning("Izin ditolak: %s mencoba memakai %s", ctx.turn.author_id, tool.name)
            return _error("izin ditolak: tool ini hanya untuk pengguna tepercaya")
        if not self._limiter.allow(ctx.turn.author_id):
            return _error("terlalu banyak pemanggilan tool, coba lagi sebentar")

        try:
            args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError:
            return _error("argumen bukan JSON yang valid")
        problem = validate_arguments(tool.parameters, args)
        if problem:
            return _error(problem)

        try:
            data = await asyncio.wait_for(tool.handler(ctx, **args), timeout=tool.timeout)
        except asyncio.TimeoutError:
            logger.warning("Tool %s timeout", tool.name)
            return _error("tool melewati batas waktu")
        except Exception:
            logger.exception("Tool %s gagal", tool.name)
            return _error("tool gagal dijalankan")

        output = json.dumps({"ok": True, "data": data}, ensure_ascii=False, default=str)
        if len(output) > MAX_OUTPUT_CHARS:
            output = json.dumps(
                {"ok": True, "truncated": True, "data": output[: MAX_OUTPUT_CHARS - 100]}, ensure_ascii=False
            )
        return output
