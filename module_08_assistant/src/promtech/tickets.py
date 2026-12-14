"""Заявки — единственная точка записи в «систему учёта».

Две защиты, продублированные независимо от модели:

1. Инструмент `create_ticket` вызывается **только** через MCP-сервер.
2. Функция `create_ticket` отказывается писать, если не передан флаг
   `confirmed_by_human=True`. Даже если модель решит «просто создать заявку»,
   без подтверждения человека записи не будет.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import settings


class ConfirmationRequired(RuntimeError):
    """Попытка записать заявку без подтверждения человека."""


def journal_path(outbox: Path | None = None) -> Path:
    return Path(outbox or settings.outbox_dir) / "tickets" / "tickets.jsonl"


def _read_journal(outbox: Path | None = None) -> list[dict[str, Any]]:
    path = journal_path(outbox)
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return items


def next_ticket_id(outbox: Path | None = None, year: int | None = None) -> str:
    year = year or datetime.now().year
    prefix = f"ЗАВ-{year}-"
    numbers = [int(t["ticket_id"].rsplit("-", 1)[-1]) for t in _read_journal(outbox) if str(t.get("ticket_id", "")).startswith(prefix) and t["ticket_id"].rsplit("-", 1)[-1].isdigit()]
    return f"{prefix}{(max(numbers) + 1 if numbers else 1):04d}"


def create_ticket(
    *,
    equipment_id: str,
    title: str,
    summary: str,
    kind: str = "ремонт",
    priority: str = "обычный",
    reason: str = "",
    evidence: list[dict[str, Any]] | None = None,
    confirmed_by_human: bool = False,
    confirmation_channel: str = "cli",
    outbox: Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Создаёт заявку в журнале учёта. Без подтверждения человека — исключение."""
    if not confirmed_by_human:
        raise ConfirmationRequired("запись в учёт требует подтверждения человека")
    if not equipment_id.strip():
        raise ValueError("нельзя создать заявку без кода оборудования")

    now = now or datetime.now()
    ticket = {
        "ticket_id": next_ticket_id(outbox, now.year),
        "created_at": now.isoformat(timespec="seconds"),
        "equipment_id": equipment_id.strip(),
        "kind": kind,
        "priority": priority,
        "title": title.strip(),
        "summary": summary.strip(),
        "reason": reason.strip(),
        "evidence": evidence or [],
        "requested_by": "мастер смены",
        "created_by": "Помощник смены ПромТеха (агент)",
        "confirmation": {
            "required": True,
            "confirmed_by_human": True,
            "channel": confirmation_channel,
            "confirmed_at": now.isoformat(timespec="seconds"),
        },
        "status": "создана",
    }

    path = journal_path(outbox)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    return {**ticket, "journal": os.path.relpath(path, path.parents[1])}


def list_tickets(outbox: Path | None = None, limit: int = 10) -> list[dict[str, Any]]:
    return _read_journal(outbox)[-max(1, limit) :]
