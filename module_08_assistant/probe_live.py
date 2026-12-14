"""Замер живой работы модели: сколько времени занимает вызов и весь разбор обращения.

Пишет прогресс построчно прямо в файл (no pipe, с flush), поэтому видно, где прогон
находится: ждёт модель или работает.

    python probe_live.py            # одна штатная ситуация целиком
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "src"))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from promtech.agent import AutoAsker, run_agent  # noqa: E402
from promtech.config import settings  # noqa: E402
from promtech.llm import make_planner  # noqa: E402
from promtech.mcp_client import open_tool_plane  # noqa: E402
from promtech.package import write_package  # noqa: E402

TASK = (
    "По насосу НМ-205 разберись: что уже было по журналу, какой статус сейчас, какой срок "
    "устранения критичных неисправностей насосов по регламенту. Если работы нужны — заведи "
    "заявку. Положи сменный лист."
)


async def main(with_model: bool) -> int:
    planner = make_planner(offline=not with_model)
    print(f"планировщик: {planner.name}, модель: {getattr(planner, 'active_model', '-')}", flush=True)
    print(f"таймаут вызова модели: {settings.llm_timeout} с, лимит шагов: {settings.max_steps}", flush=True)

    async with open_tool_plane() as tools:
        print(f"инструменты MCP: {len(tools.specs())}", flush=True)

        def on_step(entry: dict) -> None:
            stamp = time.strftime("%H:%M:%S")
            kind = entry.get("type")
            if kind == "thinking":
                print(f"[{stamp}] шаг {entry['step']}: ждём ответ модели...", flush=True)
            elif kind == "tool_call":
                print(f"[{stamp}] шаг {entry['step']}: {entry['tool']} -> {str(entry.get('result'))[:90]}", flush=True)
            elif kind == "confirmation":
                print(f"[{stamp}] шаг {entry['step']}: подтверждение записи = {entry['confirmed']}", flush=True)
            elif kind in {"refusal", "final"}:
                print(f"[{stamp}] шаг {entry['step']}: {kind}", flush=True)

        started = time.time()
        result = await run_agent(
            TASK, planner, tools, AutoAsker(True, "демонстрационный прогон"), cfg=settings, on_step=on_step
        )
        elapsed = time.time() - started

    print(f"\nготово за {elapsed:.1f} с; шагов: {len(result.trace)}; итог: {result.stopped}", flush=True)
    for item in result.trace:
        if item.get("type") == "tool_call":
            print(f"  {item['step']}. {item['tool']}: {str(item.get('result'))[:110]}", flush=True)
        elif item.get("type") in {"confirmation", "refusal", "final"}:
            print(f"  {item['step']}. {item['type']}: {str(item.get('text') or item.get('reason'))[:110]}", flush=True)
    print(f"заявка: {result.ticket.get('ticket_id') if result.ticket else 'нет'}", flush=True)
    print(f"токены: {result.usage}", flush=True)
    print(f"итоговый текст модели:\n{result.final_text[:600]}", flush=True)

    path = write_package(result, BASE / "outbox" / "demo")
    target = path.parent / "A-probe"
    if target.exists():
        import shutil

        shutil.rmtree(target)
    path.rename(target)
    print(f"пакет: {target}", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="прогнать на правилах, без модели")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(not args.offline)))
