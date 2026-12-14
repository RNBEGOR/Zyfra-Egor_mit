"""Тесты MCP-контура (модуль 6, занятие 12 — «тестирование и ограничения интеграции»).

Проверяем не «работает ли Python», а свойства контура:

1. сервер поднимается отдельным процессом и отдаёт ожидаемый список инструментов;
2. инструменты чтения отвечают «найдено/не найдено» вместо исключений;
3. **ограничение**: запись в учёт без подтверждения человека отклоняется инструментом;
4. запись с подтверждением проходит и попадает в журнал;
5. неизвестный код не даёт создать заявку (нельзя выдумать единицу оборудования);
6. фильтр по типу документа действительно сужает выдачу.

Запуск: python -m pytest -q
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture()
def outbox(tmp_path, monkeypatch):
    """Свой журнал заявок для каждого теста; сервер получает путь через переменную окружения."""
    box = tmp_path / "outbox"
    box.mkdir()
    monkeypatch.setenv("PROMTECH_M06_OUTBOX", str(box))
    return box


def _params() -> StdioServerParameters:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return StdioServerParameters(command=sys.executable, args=[str(BASE / "server.py")], env=env, cwd=str(BASE))


async def _with_session(callback):
    async with stdio_client(_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            return await callback(session)


def call(name: str, arguments: dict):
    """Вызов инструмента по протоколу; возвращает (isError, payload)."""

    async def _inner(session: ClientSession):
        result = await session.call_tool(name, arguments)
        text = "\n".join(getattr(item, "text", "") for item in getattr(result, "content", []) or [])
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = {"raw": text}
        return bool(getattr(result, "isError", False)), payload

    return asyncio.run(_with_session(_inner))


def test_tools_list(outbox):
    async def _inner(session: ClientSession):
        listed = await session.list_tools()
        return [tool.name for tool in listed.tools]

    names = asyncio.run(_with_session(_inner))
    assert set(names) == {"get_equipment_status", "check_registry", "search_corpus", "create_ticket", "list_tickets"}
    assert len(names) == 5


def test_status_found_and_missing(outbox):
    is_error, found = call("get_equipment_status", {"equipment_id": "НМ-205"})
    assert not is_error and found["found"] is True
    assert found["status"] == "в работе"

    is_error, missing = call("get_equipment_status", {"equipment_id": "PUMP-99"})
    assert not is_error, "«не найдено» — это результат, а не ошибка протокола"
    assert missing["found"] is False
    assert "нет записи" in missing["message"]


def test_registry_rejects_unknown_code(outbox):
    is_error, payload = call("check_registry", {"equipment_id": "PUMP-99"})
    assert not is_error and payload["found"] is False


def test_ticket_requires_human_confirmation(outbox):
    """Главное ограничение контура: без подтверждения запись не выполняется."""
    is_error, payload = call("create_ticket", {"equipment_id": "НМ-205", "title": "Проверка"})
    assert payload["created"] is False
    assert payload["needs"] == "confirmed_by_human=True"
    assert not (outbox / "tickets.jsonl").exists(), "в учёт не должно быть записи"


def test_ticket_created_with_confirmation(outbox):
    is_error, payload = call(
        "create_ticket",
        {
            "equipment_id": "НМ-205",
            "title": "Внеплановая проверка насоса НМ-205",
            "summary": "Расхождение карточки и учёта",
            "priority": "высокий",
            "confirmed_by_human": True,
        },
    )
    assert payload["created"] is True
    assert payload["ticket"]["ticket_id"].startswith("ЗАВ-")
    assert payload["ticket"]["confirmed_by_human"] is True
    assert "НМ-205" in (outbox / "tickets.jsonl").read_text(encoding="utf-8")

    listed = call("list_tickets", {"limit": 5})[1]
    assert listed["count"] == 1


def test_ticket_refuses_unknown_code(outbox):
    """Даже с подтверждением нельзя завести заявку на несуществующую единицу."""
    is_error, payload = call(
        "create_ticket",
        {"equipment_id": "PUMP-99", "title": "Что-то", "confirmed_by_human": True},
    )
    assert payload["created"] is False
    assert "реестре" in payload["error"]


def test_search_and_doc_type_filter(outbox):
    is_error, payload = call("search_corpus", {"query": "срок устранения критичных неисправностей", "top_k": 3})
    assert payload["found"] is True
    doc_ids = [hit["doc_id"] for hit in payload["results"]]
    assert any(doc_id.startswith("REGL") for doc_id in doc_ids)

    filtered = call("search_corpus", {"query": "срок устранения критичных неисправностей", "top_k": 3, "doc_type": "журнал инцидентов"})[1]
    assert all(hit["type"] == "журнал инцидентов" for hit in filtered["results"])


def test_empty_query_gives_honest_answer(outbox):
    is_error, payload = call("search_corpus", {"query": "какая зарплата у мастера смены", "top_k": 3})
    assert not is_error
    assert "results" in payload  # пусто или найдено — оба варианта допустимы, но без исключения
