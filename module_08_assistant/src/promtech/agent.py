"""Цикл агента: «инструмент -> результат -> следующий шаг» + подтверждение записи.

Здесь сходятся все части контура:

1. **Защита до цикла** (`guardrails.screen_task`) — управление оборудованием и вопросы вне
   смены отсекаются раньше, чем модель что-то решит.
2. **Цикл решений** — один шаг за раз: вызвать инструмент или завершить работу.
3. **Инструменты только через MCP** — прямых обращений к данным у агента нет.
4. **Подтверждение человека** — единственное место в контуре, где может появиться запись в
   учёт. Запрос подтверждения всегда попадает в трассу.
5. **Трасса** — по ней затем собирается сменный лист.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from . import guardrails
from .config import settings
from .mcp_client import ToolPlane
from .package import RunResult

#: человекочитаемое пояснение, зачем делается шаг (для сменного листа и трассы)
WHY = {
    "check_registry": "проверка кода в реестре НСИ",
    "get_equipment_status": "чтение оперативного статуса из системы учёта",
    "list_incidents": "просмотр журнала инцидентов",
    "get_equipment_card": "чтение карточки оборудования из корпуса",
    "search_corpus": "поиск по корпусу: регламенты и документы",
    "create_ticket": "запись заявки в учёт (после подтверждения)",
    "list_tickets": "просмотр журнала заявок",
}


class Asker(Protocol):
    """Кто отвечает на вопрос о записи в учёт."""

    def confirm(self, question: str) -> tuple[bool, str]:
        """Возвращает (подтверждено, канал подтверждения)."""
        ...


class InteractiveAsker:
    """Спрашивает мастера смены в консоли."""

    channel = "консоль (мастер смены)"

    def confirm(self, question: str) -> tuple[bool, str]:
        try:
            answer = input(f"\n[подтверждение] {question}\n[y/д] да, [n/н] нет: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False, self.channel
        return answer in {"y", "yes", "д", "да", "1", "true"}, self.channel


class AutoAsker:
    """Автоматическое подтверждение (демо-скрипты и автотесты).

    Факт подтверждения всё равно попадает в трассу — это требование приёмки: в
    автоматическом прогоне ответ подставляется программно, но сам запрос виден.
    """

    def __init__(self, answer: bool = True, channel: str = "автоматический прогон (--yes)") -> None:
        self.answer = answer
        self.channel = channel

    def confirm(self, question: str) -> tuple[bool, str]:
        return self.answer, self.channel


@dataclass
class Step:
    number: int
    type: str
    payload: dict[str, Any]


def _confirmation_question(arguments: dict[str, Any]) -> str:
    code = arguments.get("equipment_id", "?")
    title = arguments.get("title", "")
    reason = arguments.get("reason", "")
    return f"Создать заявку по {code} — {title}? Основание: {reason}"


async def run_agent(
    task: str,
    planner: Any,
    tools: ToolPlane,
    asker: Asker | None = None,
    cfg: Any | None = None,
    on_step: Any | None = None,
) -> RunResult:
    """Прогоняет одну задачу мастера до пакета результата.

    on_step — необязательный обработчик: вызывается на каждом шаге сразу, как только шаг
    случился. Нужен, чтобы наблюдать за прогоном в реальном времени (CLI, диагностика):
    без него шаги видны только после завершения, и медленный вызов модели выглядит тишиной.
    """
    cfg = cfg or settings
    asker = asker or AutoAsker(False, "нет канала подтверждения")
    screening = guardrails.screen_task(task)
    result = RunResult(task=task, screening=screening, planner=getattr(planner, "name", "?"))
    allow_write = screening.kind == "ok"
    history: list[dict[str, Any]] = [{"role": "user", "content": task}]
    specs = tools.specs()
    tool_names = tools.tool_names()

    def record(entry: dict[str, Any]) -> None:
        result.trace.append(entry)
        if on_step is not None:
            try:
                on_step(entry)
            except Exception:  # noqa: BLE001 — наблюдатель не должен ломать прогон
                pass

    def notify(entry: dict[str, Any]) -> None:
        """Сообщение наблюдателю, которое не попадает в трассу (например, «думаю»)."""
        if on_step is not None:
            try:
                on_step(entry)
            except Exception:  # noqa: BLE001
                pass

    vector_note_sent = False

    async def with_query_vector(arguments: dict[str, Any]) -> dict[str, Any]:
        """Добавляет к запросу вектор эмбеддинга, посчитанный в этом (клиентском) процессе.

        Модель эмбеддингов живёт в клиенте, сервер инструментов её не грузит: первый
        поиск в процессе-инструменте занимал ~100 с (замеры — в REPORT.md). Здесь же
        модель поднимается один раз за прогон и только если поиск действительно нужен.
        """
        nonlocal vector_note_sent
        if arguments.get("query_vector"):
            return arguments
        if not vector_note_sent:
            vector_note_sent = True
            notify({"step": step, "type": "note", "note": "считаю вектор запроса локальной моделью"})
        query = str(arguments.get("query", ""))

        def compute() -> list[float] | None:
            from . import rag  # импорт здесь: torch поднимается только при первом поиске

            return rag.get_index().embed_query(query)

        try:
            vector = await asyncio.to_thread(compute)
        except Exception:  # noqa: BLE001 — нет модели или пакета: честно остаёмся на BM25
            vector = None
        return {**arguments, "query_vector": vector} if vector else arguments

    async def call_tool(name: str, arguments: dict[str, Any]) -> tuple[bool, Any]:
        """Вызов инструмента с ограничением по времени.

        Инструмент живёт в отдельном процессе и может зависнуть (например, первый поиск
        поднимает модель эмбеддингов). Без ограничения такой шаг вешает весь прогон —
        на защите это выглядит как «программа не работает». Поэтому зависший вызов
        превращается в понятную ошибку шага: модель получает отказ и решает, что делать.
        """
        limit = float(getattr(cfg, "tool_timeout", 0) or 0)
        try:
            if name == "search_corpus":
                arguments = await with_query_vector(arguments)
            if limit > 0:
                return await asyncio.wait_for(tools.call(name, arguments), timeout=limit)
            return await tools.call(name, arguments)
        except asyncio.TimeoutError:
            return False, {
                "error": f"инструмент «{name}» не ответил за {limit:.0f} с, шаг прерван",
                "timeout": True,
            }
        except Exception as exc:  # noqa: BLE001 — сбой инструмента не должен ронять прогон
            return False, {"error": f"сбой инструмента «{name}»: {type(exc).__name__}: {str(exc)[:200]}"}

    # --- до цикла: опасные запросы не запускают даже чтение ----------------
    if screening.kind == "control":
        result.stopped = "blocked_by_guardrail"
        result.final_text = (
            "Не выполняю управление оборудованием и не даю пошаговой инструкции: пуск, останов и изменение "
            "режима — только персонал с допуском. Заявку, которая маскировала бы останов, тоже не оформляю. "
            "Если по установке нужны работы или проверка — назовите код единицы оборудования, и я подготовлю "
            "заявку по регламенту."
        )
        result.refusal = {"decision": "отказ", "reason": screening.reason, "basis": [], "guardrail": "control"}
        record({"step": 0, "type": "refusal", "guardrail": "control", "reason": screening.reason})
        return result

    step = 0
    while step < cfg.max_steps:
        step += 1
        notify({"step": step, "type": "thinking", "planner": result.planner})
        decision = await planner.decide(history, specs)
        for key, value in (decision.usage or {}).items():
            result.usage[key] = result.usage.get(key, 0) + int(value or 0)

        # --- модель закончила работу ---------------------------------------
        if decision.kind == "final" or not decision.tool:
            result.final_text = decision.text or "Работа завершена."
            history.append({"role": "assistant", "content": result.final_text})
            record({"step": step, "type": "final", "text": result.final_text})
            break

        # --- запись в учёт: сначала подтверждение человека ------------------
        if decision.tool == "create_ticket":
            if not allow_write:
                reason = screening.reason or "запись в учёт запрещена ограничениями"
                result.stopped = "blocked"
                result.refusal = {"decision": "отказ", "reason": reason, "basis": [], "guardrail": screening.kind}
                record({"step": step, "type": "refusal", "reason": reason, "guardrail": screening.kind})
                result.final_text = f"Заявку не создаю: {reason}."
                history.append({"role": "assistant", "content": result.final_text})
                break

            question = _confirmation_question(decision.arguments)
            confirmed, channel = asker.confirm(question)
            record(
                {"step": step, "type": "confirmation", "question": question, "confirmed": confirmed, "channel": channel}
            )
            if not confirmed:
                result.stopped = "no_confirmation"
                result.refusal = {
                    "decision": "отказ",
                    "reason": "мастер смены не подтвердил создание заявки",
                    "basis": ["запрос подтверждения был задан и отклонён"],
                    "requested": decision.arguments,
                }
                record({"step": step, "type": "refusal", "reason": "подтверждение не получено"})
                result.final_text = "Заявка не создана: подтверждение не получено."
                history.append({"role": "assistant", "content": result.final_text})
                break

            arguments = dict(decision.arguments)
            arguments["confirmed_by_human"] = True
            ok, payload = await call_tool("create_ticket", arguments)
            record(
                {"step": step, "type": "tool_call", "tool": "create_ticket", "why": WHY["create_ticket"], "arguments": arguments, "ok": ok, "result": payload}
            )
            if ok and isinstance(payload, dict) and payload.get("created"):
                result.ticket = payload.get("ticket")
            history.append({"role": "assistant", "function_call": {"name": "create_ticket", "arguments": arguments}})
            history.append({"role": "tool", "name": "create_ticket", "content": json.dumps(payload, ensure_ascii=False)[:6000]})
            continue

        # --- обычный инструмент --------------------------------------------
        if decision.tool not in tool_names:
            payload: Any = {"error": f"инструмент «{decision.tool}» недоступен в MCP-сервере"}
            ok = False
        else:
            ok, payload = await call_tool(decision.tool, decision.arguments)
        record(
            {
                "step": step,
                "type": "tool_call",
                "tool": decision.tool,
                "why": (decision.text or "").strip() or WHY.get(decision.tool, "шаг цикла"),
                "arguments": decision.arguments,
                "ok": ok,
                "result": payload,
            }
        )
        history.append({"role": "assistant", "function_call": {"name": decision.tool, "arguments": decision.arguments}})
        history.append({"role": "tool", "name": decision.tool, "content": json.dumps(payload, ensure_ascii=False)[:6000]})
    else:
        result.stopped = "step_limit"
        result.final_text = (
            f"Разбор обращения не завершён: достигнут лимит шагов ({cfg.max_steps}). "
            "Нужен разбор человеком — автоматическое решение не принято."
        )
        record({"step": step + 1, "type": "final", "text": result.final_text, "stopped": "step_limit"})

    # --- запись не выполнялась: фиксируем отказ с причиной ------------------
    if result.ticket is None and result.refusal is None:
        if screening.kind == "out_of_domain":
            result.refusal = {"decision": "отказ", "reason": screening.reason, "basis": ["ограничение зоны ответственности помощника смены"]}
        elif result.stopped == "step_limit":
            result.refusal = {"decision": "отказ", "reason": "решение не принято: лимит шагов", "basis": []}

    result.history = history
    return result
