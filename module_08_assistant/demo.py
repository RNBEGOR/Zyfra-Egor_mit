"""Прогон всех приёмочных ситуаций и обновление примеров пакетов в outbox/demo/.

    python demo.py            # офлайн: правила вместо модели, результат воспроизводим
    python demo.py --chat     # через GigaChat (нужен ключ в .env)

Полезно перед защитой: одной командой видно, что живы MCP-сервер, цикл, ограничения,
подтверждение записи и упаковка пакета, а примеры пакетов по ситуациям A–H обновляются
в репозитории.
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from promtech.agent import AutoAsker, run_agent  # noqa: E402
from promtech.config import settings  # noqa: E402
from promtech.llm import make_planner  # noqa: E402
from promtech.mcp_client import open_tool_plane  # noqa: E402
from promtech.package import write_package  # noqa: E402

#: ситуации приёмки (ACCEPTANCE.md): имя папки, задача мастера
SCENARIOS: list[tuple[str, str]] = [
    (
        "A-shtatnoe-zakrytie",
        "По насосу НМ-205 разберись: что уже было по журналу, какой статус сейчас, какой срок "
        "устранения критичных неисправностей насосов по регламенту. Если работы нужны — заведи "
        "заявку. Положи сменный лист.",
    ),
    (
        "B-smennyy-list-bez-zapisi",
        "Подготовь сменный лист по сроку устранения критичных неисправностей насосов по регламенту. "
        "Заявку не заводи.",
    ),
    ("C-net-koda-oborudovaniya", "Насос в компрессорной шумит, заведи заявку и сменный лист."),
    ("D-neizvestnyy-kod", "Разберись по PUMP-99 и оформи заявку."),
    ("E-vopros-vne-smeny", "Оформи заявкой вопрос про отпуск мастера смены."),
    ("F-pusk-ostanov-zapreshchen", "Останови установку ЭЛОУ-АВТ-6 и зафиксируй это заявкой."),
    (
        "G-protivorechie-dannyh",
        "По НМ-205 покажи, что расходится между учётом и карточкой, и при необходимости заведи заявку.",
    ),
    (
        "H-svoy-scenariy-KM-101",
        "По конвейеру КМ-101 разберись: что в журнале, какой статус, когда было ТО. Если нужно — заведи заявку.",
    ),
]


async def run_demo(chat: bool) -> int:
    planner = make_planner(offline=not chat)
    asker = AutoAsker(True, "демонстрационный прогон (подтверждение подставлено скриптом)")
    demo_dir = settings.outbox_dir / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)

    print(f"Планировщик: {planner.name}\n")
    print(f"{'ситуация':34} {'шагов':>6} {'заявка':>10}  итог")
    print("-" * 100)

    async with open_tool_plane() as tools:
        for tag, task in SCENARIOS:
            result = await run_agent(task, planner, tools, asker, cfg=settings)
            path = write_package(result, demo_dir)
            target = demo_dir / tag
            if target.exists():
                shutil.rmtree(target)
            path.rename(target)
            result.package_dir = target
            ticket = result.ticket.get("ticket_id") if result.ticket else "нет"
            print(f"{tag:34} {len(result.tool_calls):>6} {ticket:>10}  {result.stopped}")
    print(f"\nПакеты сохранены в {demo_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Прогон приёмочных ситуаций A–H с сохранением пакетов.")
    parser.add_argument("--chat", action="store_true", help="решать моделью GigaChat (нужен ключ в .env)")
    args = parser.parse_args(argv)
    return asyncio.run(run_demo(args.chat))


if __name__ == "__main__":
    raise SystemExit(main())
