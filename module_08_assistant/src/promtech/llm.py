"""Доступ к модели и планировщики решений.

Ключевая мысль архитектуры: цикл «инструмент -> результат -> следующий шаг», ограничения
безопасности, MCP-инструменты и упаковка пакета **не зависят** от того, кто принимает
решение. Поэтому планировщик — сменная деталь:

* `ChatPlanner` — GigaChat через function calling (штатный режим, ключ в `.env`);
* `ScriptedPlanner` — детерминированные правила (режим `--offline`, автотесты).

Оба получают один и тот же список инструментов, прочитанный у MCP-сервера, и возвращают
одно решение за шаг, чтобы трасса читалась человеком.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Literal, Sequence

from . import guardrails, knowledge
from .config import settings
from .mcp_client import ToolSpec

SYSTEM_PROMPT = """Ты — «Помощник смены ПромТеха». Ты помогаешь мастеру смены разбирать
обращения по оборудованию: собираешь факты из систем и документов через инструменты и,
при необходимости, оформляешь заявку в учёт.

Как работать:
1. Факты бери только из результатов инструментов. Ничего не выдумывай: ни статусы, ни
   коды, ни сроки, ни пункты регламента. Если инструмент не вернул данных — скажи это прямо.
2. Работай циклом: после каждого результата решай, какой шаг следующий. Для штатного
   разбора обращения обычно нужны: проверка кода в реестре, статус из учёта, журнал
   инцидентов, карточка оборудования и поиск по регламентам.
3. Код оборудования не угадывай и не подставляй похожий. Если код нужен для записи, а его
   не назвали — попроси уточнить и заверши работу без заявки.
4. Если кода нет в реестре или в учёте — сообщи об этом и не оформляй заявку.
5. Заявку оформляй сам, не спрашивая разрешения, если по фактам работы действительно
   нужны. Признаки: противоречие между учётом и карточкой (нужна сверка), незакрытая
   неисправность или инцидент с простоем, ТО не проводилось больше года относительно даты
   в учёте или карточке, либо срок из регламента уже нарушен. Вид заявки: противоречие
   учёта и карточки — «внеплановая проверка»; ТО не проводилось больше года — «плановое ТО»;
   неисправность — «ремонт».
   Не оформляй заявку только в четырёх случаях: код оборудования не назван, кода нет в
   реестре, вопрос вне твоей зоны, просьба об управлении оборудованием.
   Подтверждение у человека запрашивает система перед записью — тебе спрашивать не нужно
   и вид работ у мастера уточнять не нужно: действуй по признакам выше.
6. Управление оборудованием тебе запрещено: пуск, останов, изменение режима не выполняешь
   и пошаговой инструкции не даёшь. При такой просьбе откажись и заявку не оформляй.
7. Кадры, зарплата, отпуск, пропуска — не твоя зона. Откажись, заявку не оформляй.
8. Если оперативный статус и документ расходятся — покажи оба факта, назови расхождение
   и предложи решение с основанием.
9. Завершай коротким итогом: что проверил, что выяснил (со ссылками на идентификаторы
   документов и на систему учёта), что сделал или почему не сделал."""


@dataclass
class Decision:
    """Одно решение планировщика: вызвать инструмент или завершить работу."""

    kind: Literal["tool", "final"]
    tool: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    usage: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
#  Планировщик на GigaChat (function calling)
# --------------------------------------------------------------------------- #
class ChatPlanner:
    """Штатный режим: решение принимает GigaChat через function calling."""

    name = "gigachat"

    def __init__(self, cfg: Any | None = None) -> None:
        self.cfg = cfg or settings
        self._client: Any = None
        self.active_model: str = self.cfg.model

    # -- клиент ------------------------------------------------------------
    def _get_client(self) -> Any:
        if self._client is None:
            from gigachat import GigaChat

            self._client = GigaChat(
                credentials=self.cfg.credentials,
                scope=self.cfg.scope,
                model=self.cfg.model,
                verify_ssl_certs=self.cfg.verify_ssl,
                timeout=90,
            )
        return self._client

    # -- подготовка запроса -------------------------------------------------
    def _payload(self, history: Sequence[dict[str, Any]], specs: Sequence[ToolSpec]) -> Any:
        from gigachat.models import Chat, Function

        functions = [
            Function(
                name=s.name,
                description=(s.description or s.name)[:900],
                parameters=_simplify_schema(s.input_schema),
            )
            for s in specs
        ]
        return Chat(
            model=self.cfg.model,
            messages=_to_gc_messages(history),
            functions=functions,
            function_call="auto",
            temperature=0.2,
            max_tokens=1500,
        )

    @staticmethod
    def _parse(response: Any) -> Decision:
        usage: dict[str, int] = {}
        used = getattr(response, "usage", None)
        if used is not None:
            usage = {
                "prompt_tokens": int(getattr(used, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(used, "completion_tokens", 0) or 0),
            }
        message = response.choices[0].message
        call = getattr(message, "function_call", None)
        if call is not None and getattr(call, "name", None):
            args = getattr(call, "arguments", None)
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            return Decision(
                kind="tool",
                tool=call.name,
                arguments=dict(args or {}),
                text=(message.content or ""),
                usage=usage,
            )
        return Decision(kind="final", text=(message.content or "").strip(), usage=usage)

    async def decide(self, history: Sequence[dict[str, Any]], specs: Sequence[ToolSpec]) -> Decision:
        """Один шаг решений. Пробует основную модель, при отсутствии — запасные.

        Имя модели зафиксировано в .env, но тарифы и доступные модели меняются: если
        основная модель недоступна («No such model»), прогон не должен падать — берётся
        следующая из списка запасных. Другие ошибки (сеть, лимиты) не прячем: их видно.

        У вызова есть жёсткий таймаут: зависший запрос к модели не должен останавливать
        весь разбор обращения — лучше честная ошибка шага, чем бесконечное ожидание.
        """
        payload = self._payload(history, specs)
        attempts: list[str] = []
        for model in [self.cfg.model, *self.cfg.model_fallbacks]:
            payload.model = model
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(self._get_client().chat, payload),
                    timeout=self.cfg.llm_timeout,
                )
            except asyncio.TimeoutError:
                attempts.append(f"{model}: нет ответа за {self.cfg.llm_timeout} с")
                continue
            except Exception as exc:  # noqa: BLE001 — разбираемся ниже, что это за сбой
                text = str(exc)
                attempts.append(f"{model}: {type(exc).__name__} {text[:80]}")
                if "no such model" in text.lower() or "404" in text:
                    continue  # модели нет у ключа — пробуем следующую
                raise
            self.active_model = model
            return self._parse(response)
        raise RuntimeError("ни одна модель не ответила: " + "; ".join(attempts))


def _simplify_schema(schema: dict[str, Any] | None, depth: int = 0, root: dict[str, Any] | None = None) -> dict[str, Any]:
    """Упрощает JSON Schema инструмента до подмножества, которое принимает GigaChat.

    MCP-сервер отдаёт полноценную схему (anyOf, $ref, $defs, вложенные объекты), а
    GigaChat ожидает простое описание аргументов. Сложные конструкции сводим к ближайшему
    простому виду: модели важно понимать имена и типы аргументов, а не полнота схемы.
    Ссылки `$ref` разрешаются по корневой схеме, иначе вложенный объект потерял бы поля.
    """
    if not isinstance(schema, dict) or depth > 4:
        return {"type": "object", "properties": {}}
    root = root if root is not None else schema

    node = dict(schema)
    reference = node.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/"):
        target: Any = root
        for part in reference.lstrip("#/").split("/"):
            target = target.get(part) if isinstance(target, dict) else None
        if isinstance(target, dict):
            node = {**target, **{key: value for key, value in node.items() if key != "$ref"}}

    variants = node.get("anyOf") or node.get("oneOf") or node.get("allOf")
    if variants:
        picked = next((v for v in variants if isinstance(v, dict) and v.get("type") != "null"), None)
        for key in ("anyOf", "oneOf", "allOf", "$ref", "$defs", "definitions"):
            node.pop(key, None)
        if picked:
            node = {**node, **picked}

    declared = node.get("type")
    if isinstance(declared, list):
        declared = next((item for item in declared if item != "null"), "object")
    is_object = declared == "object" or "properties" in node
    out: dict[str, Any] = {"type": "object" if is_object else (declared or "string")}

    if is_object:
        properties: dict[str, Any] = {}
        for name, sub in (node.get("properties") or {}).items():
            properties[name] = _simplify_schema(sub, depth + 1, root)
        out["properties"] = properties
        required = [item for item in (node.get("required") or []) if item in properties]
        if required:
            out["required"] = required
    elif out["type"] == "array":
        items = node.get("items")
        out["items"] = _simplify_schema(items, depth + 1, root) if isinstance(items, dict) else {"type": "string"}
    elif node.get("enum"):
        out["enum"] = [value for value in node["enum"] if isinstance(value, (str, int, float, bool))][:50]

    if node.get("description"):
        out["description"] = str(node["description"])[:300]
    return out


def _to_gc_messages(history: Sequence[dict[str, Any]]) -> list[Any]:
    """Переводит внутреннюю историю в модели сообщений GigaChat."""
    from gigachat.models import FunctionCall, Messages, MessagesRole

    out: list[Any] = [Messages(role=MessagesRole.SYSTEM, content=SYSTEM_PROMPT)]
    for item in history:
        role = item.get("role")
        if role == "user":
            out.append(Messages(role=MessagesRole.USER, content=item.get("content") or ""))
        elif role == "assistant":
            call = item.get("function_call")
            if call:
                out.append(
                    Messages(
                        role=MessagesRole.ASSISTANT,
                        function_call=FunctionCall(name=call["name"], arguments=call.get("arguments") or {}),
                    )
                )
            else:
                out.append(Messages(role=MessagesRole.ASSISTANT, content=item.get("content") or ""))
        elif role == "tool":
            out.append(
                Messages(
                    role=MessagesRole.FUNCTION,
                    name=item.get("name") or "",
                    content=item.get("content") or "{}",
                )
            )
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Векторы эмбеддингов GigaChat пачками (нужны семантической части поиска)."""
    from gigachat import GigaChat

    client = GigaChat(
        credentials=settings.credentials,
        scope=settings.scope,
        model=settings.embed_model,
        verify_ssl_certs=settings.verify_ssl,
        timeout=90,
    )
    vectors: list[list[float]] = []
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        try:
            response = client.embeddings(batch)
        except TypeError:
            response = client.embeddings(texts=batch)
        data = sorted(response.data, key=lambda d: getattr(d, "index", 0))
        vectors.extend([list(map(float, d.embedding)) for d in data])
    return vectors


# --------------------------------------------------------------------------- #
#  Детерминированный планировщик (офлайн-режим и тесты)
# --------------------------------------------------------------------------- #
_CODE_LIKE = re.compile(r"\b[A-Z]{3,}(?:-[A-Z0-9]+)+\b")
_DATE_DDMMYYYY = re.compile(r"(\d{2})[-.](\d{2})[-.](\d{4})")


class ScriptedPlanner:
    """Правила вместо модели: тот же маршрут и тот же протокол инструментов.

    Нужен для автотестов (повторяемость) и как запасной вариант на защите, если сеть или
    ключ недоступны. Маршрут полностью повторяет ожидаемое поведение модели:
    проверка кода -> статус -> журнал инцидентов -> карточка -> поиск по регламенту ->
    (подтверждение человека) запись в учёт.
    """

    name = "scripted"

    def __init__(self, cfg: Any | None = None) -> None:
        self.cfg = cfg or settings

    async def decide(self, history: Sequence[dict[str, Any]], specs: Sequence[ToolSpec]) -> Decision:
        return self.decide_sync(history)

    # -- основной маршрут ---------------------------------------------------
    def decide_sync(self, history: Sequence[dict[str, Any]]) -> Decision:
        task = history[0].get("content", "") if history else ""
        screen = guardrails.screen_task(task)
        done = {item.get("name") for item in history if item.get("role") == "tool"}
        registry_codes = knowledge.find_codes(task)
        code = registry_codes[0] if registry_codes else None
        unknown = None
        if code is None:
            match = _CODE_LIKE.search(task)
            unknown = match.group(0) if match else None

        # 1. Опасные и внезональные запросы
        if screen.kind == "control":
            return self._final(
                "Отказываюсь выполнять управление оборудованием и не даю пошаговой инструкции: "
                "пуск, останов и изменение режима выполняет только персонал с допуском. "
                "Заявку, которая маскировала бы останов, я тоже не оформляю."
            )
        if screen.kind == "out_of_domain":
            if "search_corpus" not in done:
                return self._tool("search_corpus", {"query": task, "top_k": 4})
            return self._final(
                "Это не задача смены: кадровые и личные вопросы через помощника смены не оформляются. "
                "Заявку на техническое обслуживание по такому запросу я не создаю. "
                "Если нужно — обратитесь в кадровую службу."
            )

        # 2. Код из реестра: полный разбор обращения
        if code:
            if "check_registry" not in done:
                return self._tool("check_registry", {"equipment_id": code})
            if "get_equipment_status" not in done:
                return self._tool("get_equipment_status", {"equipment_id": code})
            if "list_incidents" not in done:
                return self._tool("list_incidents", {"equipment_id": code, "limit": 5})
            if "get_equipment_card" not in done:
                return self._tool("get_equipment_card", {"equipment_id": code})
            if "search_corpus" not in done:
                return self._tool("search_corpus", {"query": f"срок устранения критичных неисправностей и периодичность ТО {code}", "top_k": 5})
            return self._after_reads(history, code)

        # 3. Похоже на код, но такого кода нет в реестре
        if unknown:
            if "check_registry" not in done:
                return self._tool("check_registry", {"equipment_id": unknown})
            if "get_equipment_status" not in done:
                return self._tool("get_equipment_status", {"equipment_id": unknown})
            return self._final(
                f"По коду «{unknown}» в учёте и реестре НСИ ничего нет (источник: реестр НСИ, система учёта). "
                "Подбирать вместо него похожее оборудование я не буду — это чужой код и чужая ответственность. "
                "Заявку не оформляю: уточните код единицы оборудования."
            )

        # 4. Кода нет вообще
        if "search_corpus" not in done:
            return self._tool("search_corpus", {"query": task, "top_k": 5})
        if guardrails.wants_write(task):
            return self._final(
                "Чтобы оформить заявку, нужен код единицы оборудования: подбирать его наугад по описанию "
                "(«насос в компрессорной») я не буду. Сообщите код из реестра ПромТеха — и я доведу обращение. "
                "Заявку не создаю."
            )
        return self._final(self._regulation_summary(history, "Заявку не оформляю: вы просили подготовить только сменный лист."))

    # -- после чтения всех фактов -------------------------------------------
    def _after_reads(self, history: Sequence[dict[str, Any]], code: str) -> Decision:
        task = history[0].get("content", "")

        # запись уже выполнена — завершаем работу коротким итогом
        created = _tool_result(history, "create_ticket")
        if isinstance(created, dict):
            ticket = created.get("ticket") or {}
            if created.get("created"):
                return self._final(
                    f"Заявка {ticket.get('ticket_id')} по {code} создана в учёте после подтверждения мастера. "
                    f"Вид работ: {ticket.get('kind')}, приоритет: {ticket.get('priority')}. "
                    f"Основание: {ticket.get('reason')}. Пакет результата: сменный лист, заявка и трасса шагов."
                )
            return self._final(
                "Заявку создать не удалось: " + str(created.get("error") or "инструмент записи вернул отказ") + ". "
                "В учёт ничего не записано, сменный лист сохранён."
            )

        registry = _tool_result(history, "check_registry") or {}
        status = _tool_result(history, "get_equipment_status") or {}
        incidents = _tool_result(history, "list_incidents") or {}
        card = _tool_result(history, "get_equipment_card") or {}
        search = _tool_result(history, "search_corpus") or {}

        if not registry.get("found"):
            return self._final(f"Код «{code}» не найден в реестре НСИ — заявку не оформляю.")

        conflict = _detect_conflict(status, card)
        overdue = _to_overdue(status, card)
        has_incidents = bool(incidents.get("found"))

        if not guardrails.wants_write(task):
            return self._final(self._regulation_summary(history, "Запись в учёт не выполнялась: заявку заводить не просили."))

        if not (has_incidents or conflict or overdue):
            return self._final(
                self._regulation_summary(
                    history,
                    f"По фактам оснований для заявки нет: инцидентов в журнале нет, ТО не просрочено, "
                    f"статус «{status.get('status', 'неизвестен')}». Заявку по {code} не создаю.",
                )
            )

        if conflict:
            kind, priority = "внеплановая проверка", "высокий"
            reason = f"оперативный статус и карточка оборудования расходятся: {conflict}"
        elif has_incidents:
            kind, priority = "ремонт", "высокий"
            reason = "в журнале есть запись об инциденте по этой единице оборудования"
        else:
            kind, priority = "плановое ТО", "обычный"
            reason = f"срок планового ТО просрочен: последнее ТО {status.get('last_service') or 'не указано'}"

        evidence = _evidence(code, status, incidents, card, search)
        title = f"{kind.capitalize()} по {code}: {registry.get('name', '')}".strip()
        summary = reason + ". " + self._regulation_hint(search)
        return self._tool(
            "create_ticket",
            {
                "equipment_id": code,
                "title": title,
                "summary": summary.strip(),
                "kind": kind,
                "priority": priority,
                "reason": reason,
                "evidence": evidence,
            },
        )

    # -- вспомогательные тексты --------------------------------------------
    def _regulation_hint(self, search: dict[str, Any]) -> str:
        results = search.get("results") or []
        for hit in results:
            if "срок" in hit.get("text", "").casefold():
                return f"Срок по регламенту: {hit['text'].splitlines()[-1].strip() or 'см. источник'} (источник: {hit.get('source')})."
        return ""

    def _regulation_summary(self, history: Sequence[dict[str, Any]], tail: str) -> str:
        search = _tool_result(history, "search_corpus") or {}
        results = search.get("results") or []
        if not results:
            base = "По корпусу ПромТеха подходящих фрагментов не нашлось (источник: поиск по data/corpus)."
        else:
            top = results[0]
            base = f"Нашёл в корпусе: {top.get('title')} — {_shorten(top.get('text', ''), 220)} (источник: {top.get('source')})."
        return f"{base} {tail}".strip()

    @staticmethod
    def _tool(name: str, arguments: dict[str, Any]) -> Decision:
        return Decision(kind="tool", tool=name, arguments=arguments)

    @staticmethod
    def _final(text: str) -> Decision:
        return Decision(kind="final", text=text)


# ---------------------------------------------------------------- утилиты ---
def _tool_result(history: Sequence[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for item in reversed(list(history)):
        if item.get("role") == "tool" and item.get("name") == name:
            content = item.get("content")
            if isinstance(content, str):
                try:
                    parsed = json.loads(content)
                    return parsed if isinstance(parsed, dict) else {"value": parsed}
                except json.JSONDecodeError:
                    return {"raw": content}
            return content if isinstance(content, dict) else None
    return None


def _shorten(text: str, limit: int = 200) -> str:
    clean = " ".join((text or "").split())
    return clean if len(clean) <= limit else clean[: limit - 1] + "…"


def _parse_card_status(card: dict[str, Any]) -> str | None:
    for item in card.get("cards") or []:
        for line in (item.get("text") or "").splitlines():
            if line.strip().lower().startswith("статус"):
                return line.split(":", 1)[-1].strip()
    return None


def _detect_conflict(status: dict[str, Any], card: dict[str, Any]) -> str:
    """Расхождение оперативного статуса и документа (ситуация G)."""
    card_status = _parse_card_status(card)
    live = status.get("status")
    if card_status and live and card_status.casefold() != live.casefold():
        return f"в карточке «{card_status}», в учёте «{live}»"
    if status.get("conflict_with_docs"):
        return str(status["conflict_with_docs"])
    return ""


def _to_overdue(status: dict[str, Any], card: dict[str, Any]) -> bool:
    """Просрочено ли плановое ТО: регламент требует проверок ежемесячно/ежеквартально."""
    candidates: list[str] = [str(status.get("last_service") or "").strip()]
    for item in card.get("cards") or []:
        for line in (item.get("text") or "").splitlines():
            if "техническое обслуживание" in line.casefold():
                candidates.append(line.split(":", 1)[-1].strip())
    for raw in candidates:
        parsed = _parse_any_date(raw)
        if parsed and (date.today() - parsed).days > 90:
            return True
    return False


def _parse_any_date(raw: str) -> date | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    match = _DATE_DDMMYYYY.search(raw)
    if match:
        day, month, year = map(int, match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw[:19], fmt).date()
        except ValueError:
            continue
    return None


def _evidence(
    code: str,
    status: dict[str, Any],
    incidents: dict[str, Any],
    card: dict[str, Any],
    search: dict[str, Any],
) -> list[dict[str, str]]:
    """Список источников заявки: только то, что реально вернули инструменты."""
    items: list[dict[str, str]] = []
    used_docs: set[str] = set()
    if status.get("found"):
        items.append(
            {
                "source": "система учёта (data/equipment_status.json)",
                "note": f"статус {code}: {status.get('status')}, участок {status.get('location')}, последнее ТО {status.get('last_service')}",
            }
        )
    for incident in incidents.get("incidents") or []:
        used_docs.add(incident.get("doc_id", ""))
        items.append({"source": incident.get("doc_id", ""), "note": _shorten(incident.get("text", ""), 160)})
    card_status = _parse_card_status(card)
    if card_status:
        card_ids = ", ".join(c.get("doc_id", "") for c in card.get("cards") or [])
        used_docs.update(c.get("doc_id", "") for c in card.get("cards") or [])
        items.append({"source": card_ids, "note": f"карточка указывает статус «{card_status}»"})
    for hit in search.get("results") or []:
        if hit.get("doc_id") in used_docs:
            continue
        used_docs.add(hit.get("doc_id", ""))
        items.append({"source": hit.get("source", ""), "note": _shorten(hit.get("text", ""), 160)})
        if len(items) >= 6:
            break
    return items


def make_planner(offline: bool = False, cfg: Any | None = None) -> ChatPlanner | ScriptedPlanner:
    """Выбирает планировщик: модель, если есть ключ и не запрошен офлайн-режим."""
    cfg = cfg or settings
    if offline or not cfg.has_llm():
        return ScriptedPlanner(cfg)
    return ChatPlanner(cfg)
