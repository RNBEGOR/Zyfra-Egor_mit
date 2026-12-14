"""Учебные данные ПромТеха: корпус (для RAG), реестр НСИ и оперативные статусы.

Корпус — это документы предприятия: регламенты, карточки оборудования, записи об
инцидентах (папка data/corpus). Реестр НСИ (data/equipment_registry.json) отвечает на
вопрос «существует ли такой код», а оперативные статусы (data/equipment_status.json) —
это имитация системы учёта: что с единицей оборудования прямо сейчас.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import settings


@dataclass(frozen=True)
class Chunk:
    """Кусок документа — единица поиска для RAG."""

    doc_id: str
    doc_type: str
    title: str
    section: str
    text: str
    equipment: tuple[str, ...] = ()

    @property
    def source(self) -> str:
        """Ссылка на источник в том виде, как она попадает в сменный лист."""
        return f"{self.doc_id}" + (f" / {self.section}" if self.section and self.section != self.title else "")


def normalize_code(value: str) -> str:
    """Приводит код оборудования к единому виду для сравнения."""
    return (value or "").strip().replace("_", "-").casefold()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def load_corpus(data_dir: str | None = None) -> tuple[Chunk, ...]:
    """Читает весь корпус в плоский список чанков (чанк = запись документа)."""
    root = Path(data_dir) if data_dir else settings.data_dir
    chunks: list[Chunk] = []
    for path in sorted((root / "corpus").glob("*.json")):
        doc = _read_json(path)
        equipment = tuple(doc.get("equipment") or ())
        for rec in doc.get("records") or []:
            text = (rec.get("text") or "").strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    doc_id=str(doc.get("doc_id") or path.stem),
                    doc_type=str(doc.get("type") or ""),
                    title=str(doc.get("title") or ""),
                    section=str(rec.get("section") or ""),
                    text=text,
                    equipment=equipment,
                )
            )
    return tuple(chunks)


@lru_cache(maxsize=8)
def _registry(data_dir: str | None = None) -> dict[str, dict[str, str]]:
    root = Path(data_dir) if data_dir else settings.data_dir
    doc = _read_json(root / "equipment_registry.json")
    out: dict[str, dict[str, str]] = {}
    for item in doc.get("equipment", []):
        out[normalize_code(item["id"])] = {"id": item["id"], "name": item.get("name", "")}
    return out


@lru_cache(maxsize=8)
def _status_board(data_dir: str | None = None) -> dict[str, Any]:
    root = Path(data_dir) if data_dir else settings.data_dir
    return _read_json(root / "equipment_status.json")


def registry_lookup(code: str) -> dict[str, str] | None:
    """Ищет код оборудования в реестре НСИ. None — такого кода в реестре нет."""
    return _registry().get(normalize_code(code))


def registry_items() -> list[dict[str, str]]:
    return sorted(_registry().values(), key=lambda x: x["id"])


def find_codes(text: str) -> list[str]:
    """Находит в свободном тексте коды оборудования, которые есть в реестре."""
    low = (text or "").casefold()
    found: list[str] = []
    for norm, item in _registry().items():
        if norm and norm in low and item["id"] not in found:
            found.append(item["id"])
    return found


def status_snapshot() -> dict[str, Any]:
    board = _status_board()
    return {"updated_at": board.get("updated_at"), "source": "data/equipment_status.json"}


def status_of(code: str) -> dict[str, Any] | None:
    """Оперативный статус единицы оборудования из системы учёта."""
    board = _status_board()
    norm = normalize_code(code)
    for item in board.get("equipment", []):
        if normalize_code(item.get("id", "")) == norm:
            return {**item, "updated_at": board.get("updated_at")}
    return None


def incidents_for(code: str, limit: int = 5) -> list[Chunk]:
    """Записи об инцидентах по единице оборудования («что уже было по журналу»)."""
    norm = normalize_code(code)
    out = [
        c
        for c in load_corpus()
        if "инцидент" in c.doc_type.casefold() and norm in [normalize_code(e) for e in c.equipment]
    ]
    return out[: max(1, limit)]


def card_chunks_for(code: str) -> list[Chunk]:
    """Карточка оборудования из корпуса (для сверки с оперативным статусом)."""
    norm = normalize_code(code)
    return [c for c in load_corpus() if c.doc_type == "карточка оборудования" and norm in [normalize_code(e) for e in c.equipment]]


def corpus_stats() -> dict[str, Any]:
    chunks = load_corpus()
    docs = sorted({c.doc_id for c in chunks})
    return {"documents": len(docs), "chunks": len(chunks), "doc_ids": docs}
