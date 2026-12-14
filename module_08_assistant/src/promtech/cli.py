"""Точка входа помощника смены ПромТеха.

Примеры:

    python -m promtech "По насосу НМ-205 разберись: что уже было по журналу, какой статус
        сейчас, какой срок устранения критичных неисправностей насосов по регламенту.
        Если работы нужны - заведи заявку. Положи сменный лист."

    python -m promtech --list-tools          # показать инструменты MCP-сервера
    python -m promtech --offline "..."       # без модели, на правилах (демо/отладка)
    python -m promtech ... --yes             # автоподтверждение записи (скрипт, автотест)
    python -m promtech                       # интерактивный режим

Ключ доступа к модели читается из .env (GIGACHAT_CREDENTIALS). Если ключа нет, помощник
сам переходит в офлайн-режим и сообщает об этом.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any

from .agent import AutoAsker, InteractiveAsker, run_agent
from .config import ROOT, settings
from .llm import make_planner
from .mcp_client import open_tool_plane
from .package import write_package


def _force_utf8() -> None:
    """Windows-консоль по умолчанию не в UTF-8 — иначе русский текст превращается в мусор."""
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="promtech",
        description="Помощник смены ПромТеха: разбор обращения мастера смены с пакетом результата.",
    )
    parser.add_argument("task", nargs="?", help="задача мастера смены своими словами")
    parser.add_argument("--offline", action="store_true", help="решать правилами, без обращения к модели")
    parser.add_argument("--yes", action="store_true", help="автоматически подтверждать запись в учёт (для скриптов)")
    parser.add_argument("--no", action="store_true", help="автоматически отклонять запись в учёт (проверка ветки отказа)")
    parser.add_argument("--outbox", type=Path, default=None, help="куда складывать пакет результата")
    parser.add_argument("--tag", default=None, help="имя папки пакета вместо отметки времени (для демонстрационных прогонов)")
    parser.add_argument("--max-steps", type=int, default=None, help="лимит шагов цикла")
    parser.add_argument("--list-tools", action="store_true", help="показать инструменты MCP-сервера и выйти")
    parser.add_argument("--models", action="store_true", help="показать доступные модели GigaChat и выйти (нужен ключ)")
    parser.add_argument("--rag-mode", action="store_true", help="показать, какой поисковый контур собрался (BM25/эмбеддинги)")
    parser.add_argument("--quiet", action="store_true", help="не печатать шаги цикла")
    return parser


async def _run_task(task: str, args: argparse.Namespace, tools: Any, planner: Any, asker: Any) -> int:
    cfg = settings
    if args.max_steps:
        cfg.max_steps = args.max_steps
    print(f"\n=== Задача мастера ===\n{task}\n")
    print(f"Планировщик: {planner.name}"
          + (f" ({getattr(planner, 'active_model', '')})" if getattr(planner, "active_model", "") else "")
          + f"; лимит шагов: {cfg.max_steps}", flush=True)

    started = time.time()

    def on_step(entry: dict[str, Any]) -> None:
        """Живой вывод шага: видно, на чём прогон находится прямо сейчас."""
        kind = entry.get("type")
        if kind == "thinking":
            print(f"  {entry['step']}. … запрос к модели ({time.time() - started:.0f} с)", flush=True)
        elif kind == "tool_call":
            marker = "ok" if entry.get("ok") else "ошибка"
            code = entry.get("arguments", {}).get("equipment_id") or entry.get("arguments", {}).get("query") or ""
            print(f"  {entry['step']}. {entry['tool']}({str(code)[:60]}) [{marker}]", flush=True)
        elif kind == "confirmation":
            print(f"  {entry['step']}. подтверждение записи: {'да' if entry['confirmed'] else 'нет'} ({entry['channel']})", flush=True)
        elif kind == "refusal":
            print(f"  {entry['step']}. отказ: {entry.get('reason')}", flush=True)
        elif kind == "note":
            print(f"  {entry['step']}. {entry.get('note')} ({time.time() - started:.0f} с)", flush=True)
        elif kind == "final":
            print(f"  {entry['step']}. итог помощника получен", flush=True)

    result = await run_agent(task, planner, tools, asker, cfg=cfg, on_step=None if args.quiet else on_step)
    print(f"\nПрогон занял {time.time() - started:.1f} с, шагов в трассе: {len(result.trace)}", flush=True)

    path = write_package(result, args.outbox)
    if getattr(args, "tag", None):
        import shutil

        target = path.parent / args.tag
        if target.exists():
            shutil.rmtree(target)
        path.rename(target)
        path = target
        result.package_dir = target
    print("\n=== Результат ===")
    print(result.final_text.strip())
    print(f"\nЗаявка: {result.ticket.get('ticket_id') if result.ticket else 'не создавалась'}")
    if result.usage:
        print(f"Токены: {result.usage}")
    print(f"Пакет результата: {path}")
    for name in ("shift_list.md", "ticket.json", "refusal.json", "trace.json"):
        if (path / name).exists():
            print(f"  - {path / name}")
    return 0


def _print_models() -> int:
    """Показывает имена моделей, доступных этому ключу."""
    if not settings.has_llm():
        print("Нет ключа GIGACHAT_CREDENTIALS в .env — список моделей недоступен.")
        return 2
    from gigachat import GigaChat

    client = GigaChat(credentials=settings.credentials, scope=settings.scope, verify_ssl_certs=settings.verify_ssl, timeout=60)
    try:
        models = client.get_models()
    except Exception as exc:  # noqa: BLE001 — сеть/ключ/тариф
        print(f"Не удалось получить список моделей: {type(exc).__name__}: {str(exc)[:200]}")
        return 2
    print("Доступные модели:")
    for model in models.data:
        mark = " <- выбрана" if getattr(model, "id_", "") == settings.model else ""
        print(f"  - {getattr(model, 'id_', '?')}{mark}")
    print(f"\nВ .env сейчас: PROMTECH_MODEL={settings.model}")
    return 0


def _print_rag_mode() -> int:
    """Показывает, какой поисковый контур собрался: BM25, эмбеддинги и чем именно."""
    from . import knowledge, rag

    index = rag.get_index()
    stats = knowledge.corpus_stats()
    print(f"Поисковый контур: {index.mode}")
    print(f"  чанков в корпусе: {stats['chunks']}, документов: {stats['documents']}")
    print(f"  PROMTECH_EMBED_BACKEND={settings.embed_backend}, PROMTECH_USE_EMBEDDINGS={int(settings.use_embeddings)}")
    if index.embedder_note:
        print(f"  пояснение: {index.embedder_note}")
    probe = index.search("срок устранения критичных неисправностей насосного оборудования", top_k=3)
    print("\nПроверочный запрос «срок устранения критичных неисправностей насосного оборудования»:")
    for hit in probe:
        print(f"  {hit.score:.3f}  {hit.chunk.doc_id} / {hit.chunk.section[:50]}")
    return 0


async def _main(args: argparse.Namespace) -> int:
    if args.models:
        return _print_models()
    if args.rag_mode:
        return _print_rag_mode()

    offline = args.offline or not settings.has_llm()
    if offline and not args.offline:
        print("Ключ GIGACHAT_CREDENTIALS не найден в .env — работаю в офлайн-режиме (правила вместо модели).")
    planner = make_planner(offline=offline)
    asker = AutoAsker(True) if args.yes else (AutoAsker(False) if args.no else InteractiveAsker())

    async with open_tool_plane() as tools:
        if args.list_tools:
            print("Инструменты MCP-сервера:")
            for spec in tools.specs():
                first_line = (spec.description or "").strip().splitlines()[0] if spec.description else ""
                print(f"  - {spec.name}: {first_line}")
            return 0

        if args.task:
            return await _run_task(args.task, args, tools, planner, asker)

        print("Интерактивный режим. Введите задачу мастера смены (пустая строка или 'выход' — завершить).")
        while True:
            try:
                task = input("\nЗадача мастера> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not task or task.lower() in {"выход", "exit", "quit"}:
                return 0
            await _run_task(task, args, tools, planner, asker)


def main(argv: list[str] | None = None) -> int:
    _force_utf8()
    args = build_parser().parse_args(argv)
    if args.outbox:
        settings.outbox_dir = Path(args.outbox)
    try:
        return asyncio.run(_main(args))
    except FileNotFoundError as exc:
        print(f"Не хватает файла: {exc}. Запускайте команды из папки {ROOT}.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
