"""Клиент MCP: агент получает инструменты только по протоколу.

Сервер поднимается как отдельный процесс (`python -m promtech.mcp_server`), поэтому
на защите можно показать «второй процесс» — сервер инструментов — как отдельный контур.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import ROOT


@dataclass(frozen=True)
class ToolSpec:
    """Описание инструмента в том виде, как его отдаёт MCP-сервер."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolPlane:
    """Обёртка над MCP-сессией: список инструментов и вызов по имени."""

    def __init__(self, session: ClientSession, tools: list[Any]) -> None:
        self.session = session
        self._specs = [
            ToolSpec(
                name=t.name,
                description=(t.description or "").strip(),
                input_schema=getattr(t, "inputSchema", None) or {"type": "object", "properties": {}},
            )
            for t in tools
        ]

    def specs(self) -> list[ToolSpec]:
        return list(self._specs)

    def tool_names(self) -> list[str]:
        return [s.name for s in self._specs]

    async def call(self, name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        """Вызывает инструмент. Возвращает (успех, результат-как-JSON-или-строка)."""
        if name not in self.tool_names():
            return False, {"error": f"инструмент «{name}» не зарегистрирован в MCP-сервере"}
        result = await self.session.call_tool(name, arguments or {})
        payload = _payload(result)
        if getattr(result, "isError", False):
            return False, payload
        if isinstance(payload, dict) and payload.get("created") is False:
            # инструмент отказал (например, нет подтверждения) — это не успешная запись
            return False, payload
        return True, payload


def _payload(result: Any) -> Any:
    """Достаёт содержимое ответа MCP: JSON, если он там есть, иначе текст."""
    parts = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    if not parts:
        structured = getattr(result, "structuredContent", None)
        return structured if structured is not None else {}
    raw = "\n".join(parts)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw


def _server_params() -> StdioServerParameters:
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return StdioServerParameters(command=sys.executable, args=["-m", "promtech.mcp_server"], env=env, cwd=str(ROOT))


@asynccontextmanager
async def open_tool_plane() -> AsyncIterator[ToolPlane]:
    """Поднимает MCP-сервер инструментов и отдаёт подключённую «плоскость инструментов»."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            yield ToolPlane(session, list(listed.tools))
