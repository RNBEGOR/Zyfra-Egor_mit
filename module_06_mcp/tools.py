"""Слой данных за MCP-инструментами (модуль 6).

Идея модуля: инструменты предприятия должны быть доступны агенту **как сервис**, а не как
файлы, которые агент читает сам. Здесь лежат три источника учебного предприятия ПромТех:

* реестр НСИ (какие коды оборудования вообще существуют);
* оперативные статусы — имитация системы учёта;
* корпус документов с поиском (лексический BM25, без внешних зависимостей).

Запись в учёт (`create_ticket`) сознательно требует подтверждения человека: ограничение
продублировано в самом инструменте, а не только в промпте агента.
"""

from __future__ import annotations

import json
import math
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.getenv("PROMTECH_M06_DATA", str(BASE_DIR / "data")))
OUTBOX = Path(os.getenv("PROMTECH_M06_OUTBOX", str(BASE_DIR / "outbox")))

_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)


class ConfirmationRequired(RuntimeError):
    """Запись в учёт без подтверждения человека."""


def normalize(value: str) -> str:
    return (value or "").strip().replace("_", "-").casefold()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
#  Источники данных
# --------------------------------------------------------------------------- #
def registry_lookup(equipment_id: str) -> dict[str, Any] | None:
    """Есть ли такой код в реестре НСИ."""
    doc = _read(DATA_DIR / "equipment_registry.json")
    for item in doc.get("equipment", []):
        if normalize(item["id"]) == normalize(equipment_id):
            return item
    return None


def status_of(equipment_id: str) -> dict[str, Any] | None:
    """Оперативный статус из системы учёта."""
    doc = _read(DATA_DIR / "equipment_status.json")
    for item in doc.get("equipment", []):
        if normalize(item.get("id", "")) == normalize(equipment_id):
            return {**item, "updated_at": doc.get("updated_at")}
    return None


def _corpus() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    for path in sorted((DATA_DIR / "corpus").glob("*.json")):
        doc = _read(path)
        for rec in doc.get("records") or []:
            text = (rec.get("text") or "").strip()
            if text:
                chunks.append(
                    {
                        "doc_id": doc["doc_id"],
                        "type": doc.get("type", ""),
                        "section": rec.get("section") or "",
                        "text": text,
                    }
                )
    return chunks


def search_corpus(query: str, top_k: int = 3, doc_type: str = "") -> list[dict[str, Any]]:
    """Лексический поиск по корпусу: BM25 по словам, с фильтром по типу документа."""
    chunks = [c for c in _corpus() if not doc_type or c["type"] == doc_type]
    if not chunks:
        return []

    def tokens(text: str) -> list[str]:
        return [t.casefold()[:6] for t in _TOKEN_RE.findall(text)]

    docs = [tokens(c["text"]) for c in chunks]
    df: dict[str, int] = {}
    for doc in docs:
        for token in set(doc):
            df[token] = df.get(token, 0) + 1
    avg = sum(len(d) for d in docs) / max(1, len(docs))
    query_tokens = tokens(query)

    scored: list[tuple[float, dict[str, Any]]] = []
    for chunk, doc in zip(chunks, docs):
        score = 0.0
        for token in query_tokens:
            freq = doc.count(token)
            if not freq:
                continue
            idf = math.log(1 + (len(docs) - df.get(token, 0) + 0.5) / (df.get(token, 0) + 0.5))
            score += idf * freq * 2.5 / (freq + 1.5 * (1 - 0.75 + 0.75 * len(doc) / avg))
        if score > 0:
            scored.append((score, chunk))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [{"score": round(score, 4), **chunk} for score, chunk in scored[: max(1, top_k)]]


# --------------------------------------------------------------------------- #
#  Запись в учёт
# --------------------------------------------------------------------------- #
def _journal() -> Path:
    return OUTBOX / "tickets.jsonl"


def create_ticket(
    equipment_id: str,
    title: str,
    summary: str = "",
    priority: str = "обычный",
    confirmed_by_human: bool = False,
) -> dict[str, Any]:
    """Создаёт заявку. Без подтверждения человека — отказ (ограничение контура)."""
    if not confirmed_by_human:
        raise ConfirmationRequired("запись в учёт требует подтверждения человека (confirmed_by_human=True)")
    if not normalize(equipment_id):
        raise ValueError("нельзя создать заявку без кода оборудования")
    if registry_lookup(equipment_id) is None:
        raise ValueError(f"кода «{equipment_id}» нет в реестре НСИ")

    existing = 0
    if _journal().exists():
        existing = len([line for line in _journal().read_text(encoding="utf-8").splitlines() if line.strip()])
    ticket = {
        "ticket_id": f"ЗАВ-{datetime.now().year}-{existing + 1:04d}",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "equipment_id": equipment_id,
        "title": title,
        "summary": summary,
        "priority": priority,
        "confirmed_by_human": True,
        "status": "создана",
    }
    _journal().parent.mkdir(parents=True, exist_ok=True)
    with _journal().open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    return ticket


def list_tickets(limit: int = 10) -> list[dict[str, Any]]:
    if not _journal().exists():
        return []
    lines = [line for line in _journal().read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines[-max(1, limit) :]]
