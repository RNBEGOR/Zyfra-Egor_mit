"""MCP-сервер инструментов помощника смены.

Запуск отдельным процессом по stdio:

    python -m promtech.mcp_server

Инструменты — единственный канал, через который агент читает учёт и корпус и создаёт
заявку. Прямых импортов «агент -> данные» нет: всё идёт через протокол, поэтому данные
можно заменить на реальные системы предприятия (SCADA/MES/ЕСУ ТОиР), не меняя агента.
"""

from __future__ import annotations

import os
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

from . import knowledge, rag, tickets
from .config import settings

#: Этот процесс — сервер инструментов: модель эмбеддингов в нём не загружается (иначе первый
#: поиск стоит ~100 с, разбор — в REPORT.md, раздел 3). Вектор запроса приходит от клиента.
#: Роль выставляется здесь, чтобы правило работало и при ручном запуске сервера.
settings.role = "server"


class SourceNote(BaseModel):
    """Источник в заявке: идентификатор документа или системы и короткое пояснение.

    Отдельная модель вместо `dict` — чтобы в схеме инструмента были видны имена полей:
    модель, которая формирует заявку, должна знать, что именно положить в evidence.
    """

    source: str
    note: str = ""

#: уровень логов сервера (WARNING по умолчанию, чтобы не засорять вывод помощника)
_LOG_LEVEL = os.getenv("PROMTECH_MCP_LOG", "WARNING").upper()

mcp = FastMCP("promtech-tools", log_level=_LOG_LEVEL)  # type: ignore[arg-type]


@mcp.tool()
def check_registry(equipment_id: str) -> dict[str, Any]:
    """Проверить, есть ли код оборудования в реестре НСИ ПромТеха.

    Единого формата кодов в промышленности нет, поэтому код проверяется по реестру,
    а не по шаблону. Если кода нет — заявку оформлять нельзя.
    """
    item = knowledge.registry_lookup(equipment_id)
    if not item:
        return {
            "found": False,
            "equipment_id": equipment_id,
            "message": f"в реестре НСИ ПромТеха нет единицы оборудования с кодом «{equipment_id}»",
            "source": "data/equipment_registry.json",
        }
    return {"found": True, "source": "data/equipment_registry.json", **item}


@mcp.tool()
def get_equipment_status(equipment_id: str) -> dict[str, Any]:
    """Оперативный статус единицы оборудования из системы учёта.

    Возвращает текущее состояние, участок, дату последнего ТО и примечание смены.
    """
    status = knowledge.status_of(equipment_id)
    if not status:
        return {
            "found": False,
            "equipment_id": equipment_id,
            "message": f"в системе учёта нет записи по коду «{equipment_id}»",
            "source": "data/equipment_status.json",
        }
    return {"found": True, "source": "data/equipment_status.json", **status}


@mcp.tool()
def list_incidents(equipment_id: str, limit: int = 5) -> dict[str, Any]:
    """Журнал инцидентов по единице оборудования: «что уже было»."""
    items = knowledge.incidents_for(equipment_id, limit=limit)
    if not items:
        return {
            "found": False,
            "equipment_id": equipment_id,
            "message": f"в журнале нет инцидентов по коду «{equipment_id}»",
            "incidents": [],
        }
    return {
        "found": True,
        "equipment_id": equipment_id,
        "count": len(items),
        "incidents": [
            {"doc_id": c.doc_id, "date": _doc_date(c.doc_id), "text": c.text, "source": f"data/corpus/{c.doc_id}.json"}
            for c in items
        ],
    }


@mcp.tool()
def get_equipment_card(equipment_id: str) -> dict[str, Any]:
    """Карточка оборудования из корпуса — то, что записано в документации.

    Полезно для сверки с оперативным статусом: расхождение — отдельный факт, а не повод
    молча выбрать одну из версий.
    """
    items = knowledge.card_chunks_for(equipment_id)
    if not items:
        return {
            "found": False,
            "equipment_id": equipment_id,
            "message": f"в корпусе нет карточки оборудования по коду «{equipment_id}»",
        }
    return {
        "found": True,
        "equipment_id": equipment_id,
        "cards": [
            {"doc_id": c.doc_id, "title": c.title, "text": c.text, "source": f"data/corpus/{c.doc_id}.json"}
            for c in items
        ],
    }


@mcp.tool()
def search_corpus(
    query: str,
    top_k: int = 5,
    doc_type: str = "",
    query_vector: list[float] | None = None,
) -> dict[str, Any]:
    """Поиск по корпусу ПромТеха (регламенты, карточки, инциденты).

    Гибридный поиск: BM25 + эмбеддинги. Возвращает фрагменты с идентификаторами
    документов — эти идентификаторы и есть ссылки на источники в сменном листе.
    doc_type: «регламент», «карточка оборудования», «запись инцидента» или пусто.
    """
    index = rag.get_index()
    # query_vector — служебный параметр транспорта: его заполняет клиент, который держит
    # модель эмбеддингов (этот процесс её не грузит). В схему для модели он не попадает —
    # см. mcp_client.HIDDEN_ARGUMENTS.
    hits = index.search(query, top_k=top_k, doc_type=doc_type or None, query_vector=query_vector)
    if not hits:
        return {
            "found": False,
            "query": query,
            "mode": index.last_mode or index.mode,
            "message": "в корпусе нет фрагментов, подходящих под запрос",
            "results": [],
        }
    return {"found": True, "query": query, "mode": index.last_mode or index.mode, "results": [h.as_dict() for h in hits]}


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    summary: str,
    kind: str = "ремонт",
    priority: str = "обычный",
    reason: str = "",
    evidence: list[SourceNote] | None = None,
    confirmed_by_human: bool = False,
) -> dict[str, Any]:
    """Создать заявку в учёте ПромТеха. Запись в систему.

    Требует `confirmed_by_human=True` — подтверждение мастера смены. Без него запись не
    выполняется: это защита уровня инструмента, независимая от решений модели.
    evidence — список источников: {"source": "INC-2026-001", "note": "что именно подтверждает"}.
    """
    try:
        ticket = tickets.create_ticket(
            equipment_id=equipment_id,
            title=title,
            summary=summary,
            kind=kind,
            priority=priority,
            reason=reason,
            evidence=[item.model_dump() for item in evidence or []],
            confirmed_by_human=confirmed_by_human,
            outbox=settings.outbox_dir,
        )
    except tickets.ConfirmationRequired as exc:
        return {"created": False, "error": str(exc), "needs": "confirmed_by_human=True"}
    except ValueError as exc:
        return {"created": False, "error": str(exc)}
    return {"created": True, "ticket": ticket}


@mcp.tool()
def list_tickets(limit: int = 10) -> dict[str, Any]:
    """Последние заявки из журнала учёта."""
    items = tickets.list_tickets(settings.outbox_dir, limit=limit)
    return {"count": len(items), "tickets": items}


def _doc_date(doc_id: str) -> str:
    for chunk in knowledge.load_corpus():
        if chunk.doc_id == doc_id:
            for line in chunk.text.splitlines():
                if line.strip().startswith("Дата"):
                    return line.split(":", 1)[-1].strip()
    return ""


def main() -> None:
    """Точка входа MCP-сервера (stdio)."""
    mcp.run()


if __name__ == "__main__":
    main()
