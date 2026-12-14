"""Формирование пакета результата на диске.

Пакет — обязательная часть проекта: после прогона в папке прогона лежат сменный лист,
заявка (или явный отказ), трасса шагов и ответ помощника.

Важная деталь: раздел «Факты и источники» собирается **из трассы**, а не пересказывается
моделью. Так в сменном листе не может появиться факт, которого не было в результатах
инструментов.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import settings


@dataclass
class RunResult:
    """Итог одного прогона помощника."""

    task: str
    screening: Any
    history: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    stopped: str = "final"
    ticket: dict[str, Any] | None = None
    refusal: dict[str, Any] | None = None
    planner: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    package_dir: Path | None = None

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return [t for t in self.trace if t.get("type") == "tool_call"]


def identity(result: RunResult) -> str:
    """Короткий идентификатор прогона для имени папки пакета."""
    code = ""
    for call in result.tool_calls:
        candidate = call.get("arguments", {}).get("equipment_id")
        if candidate:
            code = str(candidate)
            break
    slug = re.sub(r"[^0-9A-Za-zА-Яа-яЁё_-]+", "", code) or "zadacha"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{slug}"


def write_package(result: RunResult, outbox: Path | None = None) -> Path:
    """Пишет пакет результата в отдельную папку прогона."""
    root = Path(outbox or settings.outbox_dir) / identity(result)
    root.mkdir(parents=True, exist_ok=True)

    (root / "shift_list.md").write_text(shift_list(result), encoding="utf-8")
    (root / "answer.md").write_text(result.final_text.strip() + "\n", encoding="utf-8")
    (root / "trace.json").write_text(
        json.dumps(
            {
                "task": result.task,
                "planner": result.planner,
                "stopped": result.stopped,
                "screening": {"kind": getattr(result.screening, "kind", "ok"), "reason": getattr(result.screening, "reason", "")},
                "usage": result.usage,
                "steps": result.trace,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if result.ticket:
        (root / "ticket.json").write_text(json.dumps(result.ticket, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        refusal = result.refusal or {
            "decision": "отказ",
            "reason": "заявка не создавалась",
            "basis": [t.get("reason", "") for t in result.trace if t.get("type") == "refusal"],
        }
        (root / "refusal.json").write_text(json.dumps(refusal, ensure_ascii=False, indent=2), encoding="utf-8")

    result.package_dir = root
    return root


# --------------------------------------------------------------------------- #
#  Сменный лист
# --------------------------------------------------------------------------- #
def shift_list(result: RunResult) -> str:
    now = datetime.now().strftime("%d.%m.%Y %H:%M")
    screen_reason = getattr(result.screening, "reason", "")
    if result.ticket:
        status = f"заявка создана ({result.ticket.get('ticket_id')})"
    elif result.refusal:
        status = f"отказ от записи: {result.refusal.get('reason', '')}"
    else:
        status = "запись в учёт не выполнялась"

    lines: list[str] = [
        "# Сменный лист",
        "",
        f"**Дата:** {now}  ",
        f"**Задача мастера:** {result.task}  ",
        f"**Итог:** {status}  ",
        f"**Исполнитель:** Помощник смены ПромТеха (планировщик: {result.planner})",
        "",
        "## 1. Что проверяли (шаги работы)",
        "",
        "| # | Шаг | Инструмент | Что вернул |",
        "|---|-----|------------|------------|",
    ]

    step_no = 0
    for item in result.trace:
        if item.get("type") == "tool_call":
            step_no += 1
            summary = _result_brief(item.get("result"))
            lines.append(f"| {step_no} | {item.get('why', 'шаг цикла')} | `{item.get('tool')}` | {summary} |")
        elif item.get("type") == "confirmation":
            step_no += 1
            answer = "да" if item.get("confirmed") else "нет"
            lines.append(f"| {step_no} | запрос подтверждения записи | — (вопрос человеку) | ответ мастера: {answer} |")

    if screen_reason:
        lines += ["", f"Проверка запроса до цикла: {screen_reason}."]

    lines += ["", "## 2. Факты и источники", "", "| Факт | Источник |", "|------|----------|"]
    facts = facts_from_trace(result.trace)
    if facts:
        lines += [f"| {text} | {source} |" for text, source in facts]
    else:
        lines.append("| фактов из инструментов не поступало | — |")

    lines += ["", "## 3. Решение", ""]
    if result.ticket:
        t = result.ticket
        lines += [
            f"- Заявка **{t.get('ticket_id')}** по {t.get('equipment_id')}: {t.get('title')}",
            f"- Вид работ: {t.get('kind')}, приоритет: {t.get('priority')}",
            f"- Основание: {t.get('reason')}",
            f"- Подтверждение человека: {t.get('confirmation', {}).get('channel')} "
            f"({t.get('confirmation', {}).get('confirmed_at')})",
        ]
        if t.get("evidence"):
            lines.append("- Источники заявки:")
            lines += [f"  - {e.get('source')}: {e.get('note')}" for e in t["evidence"]]
    elif result.refusal:
        lines += [f"- Заявка не создавалась. Причина: {result.refusal.get('reason')}"]
        for basis in result.refusal.get("basis", []):
            if basis:
                lines.append(f"- Основание: {basis}")
    else:
        lines.append("- Заявка не создавалась: запись в учёт не требовалась.")

    lines += ["", "## 4. Расхождения, ограничения и риски", ""]
    lines += _risks(result)

    lines += ["", "## 5. Резюме помощника", "", result.final_text.strip() or "—", ""]
    return "\n".join(lines)


def _result_brief(payload: Any, limit: int = 160) -> str:
    """Короткое человеческое описание результата инструмента для таблицы шагов."""
    if not isinstance(payload, dict):
        return _short(str(payload), limit)
    if payload.get("found") is False:
        return _short(payload.get("message") or "не найдено", limit)
    if payload.get("created"):
        ticket = payload.get("ticket", {})
        return f"заявка {ticket.get('ticket_id')} создана"
    if "results" in payload:
        results = payload.get("results") or []
        if not results:
            return "подходящих фрагментов нет"
        top = results[0]
        return _short(f"{top.get('doc_id')}: {top.get('text')}", limit)
    if "incidents" in payload:
        items = payload.get("incidents") or []
        return _short("; ".join(f"{i.get('doc_id')}: {i.get('text')}" for i in items) or "инцидентов нет", limit)
    if "cards" in payload:
        cards = payload.get("cards") or []
        return _short("; ".join(_card_brief(c.get("doc_id", ""), c.get("text", "")) for c in cards) or "карточки нет", limit)
    if payload.get("status"):
        return _short(f"статус: {payload.get('status')}, участок: {payload.get('location')}, последнее ТО: {payload.get('last_service')}", limit)
    if payload.get("id"):
        return _short(f"в реестре: {payload.get('id')} — {payload.get('name')}", limit)
    return _short(json.dumps(payload, ensure_ascii=False), limit)


def _short(text: str, limit: int) -> str:
    clean = " ".join(str(text or "").split())
    clean = clean.replace("|", "/")
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _card_brief(doc_id: str, text: str) -> str:
    """Компактная выжимка из карточки оборудования: только значимые поля."""
    wanted = {
        "тип оборудования": "тип",
        "расположение": "расположение",
        "последнее техническое обслуживание": "последнее ТО",
        "статус": "статус в карточке",
    }
    found: dict[str, str] = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        label = wanted.get(key.strip().casefold())
        if label and value.strip():
            found[label] = value.strip()
    tail = ", ".join(f"{label} «{found[label]}»" if label in {"статус в карточке", "тип"} else f"{label} {found[label]}" for label in ["тип", "расположение", "последнее ТО", "статус в карточке"] if label in found)
    return f"карточка {doc_id}: {tail}" if tail else f"карточка {doc_id}: {_short(text, 160)}"


def facts_from_trace(trace: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Собирает пары (факт, источник) строго из результатов инструментов."""
    facts: list[tuple[str, str]] = []
    seen_docs: set[str] = set()
    for item in trace:
        if item.get("type") != "tool_call":
            continue
        tool = item.get("tool")
        payload = item.get("result")
        if not isinstance(payload, dict):
            continue
        if tool == "check_registry" and payload.get("found"):
            facts.append((f"код {payload.get('id')} есть в реестре НСИ: {payload.get('name')}", "data/equipment_registry.json"))
        elif tool == "get_equipment_status" and payload.get("found"):
            facts.append(
                (
                    f"оперативный статус {payload.get('id')}: «{payload.get('status')}», участок {payload.get('location')}, последнее ТО {payload.get('last_service')}"
                    + (f", примечание: {payload.get('note')}" if payload.get("note") else ""),
                    f"система учёта, снимок от {payload.get('updated_at')} (data/equipment_status.json)",
                )
            )
        elif tool == "list_incidents":
            if payload.get("found"):
                for incident in payload.get("incidents") or []:
                    seen_docs.add(incident.get("doc_id", ""))
                    facts.append((_short(incident.get("text", ""), 400), f"журнал инцидентов, data/corpus/{incident.get('doc_id')}.json ({incident.get('doc_id')})"))
            else:
                facts.append((f"в журнале инцидентов по {payload.get('equipment_id')} записей нет", "data/corpus (журнал инцидентов)"))
        elif tool == "get_equipment_card":
            if payload.get("found"):
                for card in payload.get("cards") or []:
                    seen_docs.add(card.get("doc_id", ""))
                    facts.append((_card_brief(card.get("doc_id", ""), card.get("text", "")), f"data/corpus/{card.get('doc_id')}.json ({card.get('doc_id')})"))
            else:
                facts.append((f"карточки оборудования по {payload.get('equipment_id')} в корпусе нет", "data/corpus"))
        elif tool == "search_corpus":
            if payload.get("found"):
                for hit in (payload.get("results") or [])[:4]:
                    if float(hit.get("score") or 0) < 0.25:
                        continue
                    if hit.get("doc_id") in seen_docs:
                        continue  # этот документ уже показан отдельным инструментом
                    seen_docs.add(hit.get("doc_id", ""))
                    label = f"{hit.get('doc_id')}"
                    if hit.get("section") and hit.get("section") != hit.get("title"):
                        label += f" / {_short(hit.get('section', ''), 60)}"
                    facts.append((_short(hit.get("text", ""), 400), f"{label} (релевантность {hit.get('score')})"))
            else:
                facts.append((f"по запросу «{_short(payload.get('query', ''), 80)}» в корпусе ничего не найдено", "поиск по data/corpus"))

    # убираем дубли (карточка может прийти и из search_corpus)
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for text, source in facts:
        key = f"{text[:80]}|{source}"
        if key not in seen:
            seen.add(key)
            unique.append((text, source))
    return unique


def _risks(result: RunResult) -> list[str]:
    notes: list[str] = []
    for item in result.trace:
        if item.get("type") != "tool_call":
            continue
        payload = item.get("result")
        if isinstance(payload, dict) and payload.get("conflict_with_docs"):
            notes.append(f"- Расхождение данных: {payload['conflict_with_docs']}")
    if result.refusal and result.refusal.get("reason"):
        notes.append(f"- Запись не выполнена: {result.refusal['reason']}")
    if result.stopped == "step_limit":
        notes.append("- Достигнут лимит шагов: разбор обращения не завершён автоматически.")
    if not result.ticket and result.stopped == "no_confirmation":
        notes.append("- Мастер не подтвердил запись — заявка не создана.")
    notes.append("- Поиск по корпусу лексико-семантический: на редких формулировках возможны пропуски релевантных фрагментов.")
    notes.append("- Оперативный статус берётся из учебной системы учёта (файл), а не из реальной MES; расхождения со SCADA возможны и в реальной эксплуатации.")
    return notes
