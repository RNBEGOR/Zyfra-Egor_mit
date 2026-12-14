"""MCP-сервер инструментов предприятия (модуль 6).

Запуск (клиент поднимает его сам по stdio):

    python server.py

Почему сервером, а не функциями в агенте: агент не должен уметь читать файлы предприятия.
Он видит только описание инструментов и их результаты — то есть доступ к данным и системам
отделён от принятия решений. На таком контуре источник данных можно заменить на реальный
(учёт ТОиР, MES, SCADA), не меняя агента.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

import tools

mcp = FastMCP("promtech-tools", log_level="WARNING")


@mcp.tool()
def get_equipment_status(equipment_id: str) -> dict[str, Any]:
    """Оперативный статус единицы оборудования из системы учёта."""
    status = tools.status_of(equipment_id)
    if status is None:
        return {"found": False, "equipment_id": equipment_id,
                "message": f"в системе учёта нет записи по коду «{equipment_id}»"}
    return {"found": True, "source": "data/equipment_status.json", **status}


@mcp.tool()
def check_registry(equipment_id: str) -> dict[str, Any]:
    """Проверить код оборудования по реестру НСИ (существует ли такая единица)."""
    item = tools.registry_lookup(equipment_id)
    if item is None:
        return {"found": False, "equipment_id": equipment_id,
                "message": f"в реестре НСИ нет единицы с кодом «{equipment_id}»"}
    return {"found": True, "source": "data/equipment_registry.json", **item}


@mcp.tool()
def search_corpus(query: str, top_k: int = 3, doc_type: str = "") -> dict[str, Any]:
    """Поиск по корпусу документов: регламенты, карточки оборудования, инциденты.

    Возвращает фрагменты с идентификаторами документов — это ссылки на источники.
    doc_type сужает поиск: «регламент», «карточка оборудования», «журнал инцидентов».
    """
    hits = tools.search_corpus(query, top_k=top_k, doc_type=doc_type)
    return {"found": bool(hits), "query": query, "results": hits,
            "message": "" if hits else "подходящих фрагментов в корпусе нет"}


@mcp.tool()
def create_ticket(equipment_id: str, title: str, summary: str = "",
                  priority: str = "обычный", confirmed_by_human: bool = False) -> dict[str, Any]:
    """Создать заявку в учёте. Запись в систему.

    Без `confirmed_by_human=True` инструмент отказывает — подтверждение человека обязательно.
    """
    try:
        ticket = tools.create_ticket(equipment_id, title, summary, priority, confirmed_by_human)
    except tools.ConfirmationRequired as exc:
        return {"created": False, "error": str(exc), "needs": "confirmed_by_human=True"}
    except ValueError as exc:
        return {"created": False, "error": str(exc)}
    return {"created": True, "ticket": ticket}


@mcp.tool()
def list_tickets(limit: int = 10) -> dict[str, Any]:
    """Последние заявки из журнала учёта."""
    items = tools.list_tickets(limit)
    return {"count": len(items), "tickets": items}


if __name__ == "__main__":
    mcp.run()
