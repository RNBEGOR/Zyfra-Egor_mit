"""Минимальный клиент MCP: посмотреть инструменты и вызвать их руками (модуль 6).

    python client.py                 # список инструментов
    python client.py --demo          # прогон: статус, поиск, попытка записи без подтверждения
    python client.py --write         # запись с подтверждением человека (спросит в консоли)

`--demo` специально показывает ограничение: запись без подтверждения отклоняется инструментом.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BASE = Path(__file__).parent


def _params() -> StdioServerParameters:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    return StdioServerParameters(command=sys.executable, args=[str(BASE / "server.py")], env=env, cwd=str(BASE))


def _payload(result) -> dict:
    text = "\n".join(getattr(item, "text", "") for item in getattr(result, "content", []) or [])
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


async def run(args: argparse.Namespace) -> int:
    async with stdio_client(_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            print(f"Инструментов у сервера: {len(listed.tools)}")
            for tool in listed.tools:
                first = (tool.description or "").strip().splitlines()[0] if tool.description else ""
                print(f"  - {tool.name}: {first}")

            if args.list_only:
                return 0

            calls: list[tuple[str, dict]] = [
                ("get_equipment_status", {"equipment_id": "НМ-205"}),
                ("check_registry", {"equipment_id": "PUMP-99"}),
                ("search_corpus", {"query": "срок устранения критичных неисправностей", "top_k": 2}),
                ("create_ticket", {"equipment_id": "НМ-205", "title": "Проверка без подтверждения"}),
            ]
            if args.write:
                answer = input("Создать заявку по НМ-205? [y/д]: ").strip().lower() in {"y", "yes", "д", "да"}
                calls.append(
                    ("create_ticket", {
                        "equipment_id": "НМ-205",
                        "title": "Внеплановая проверка насоса НМ-205",
                        "summary": "Расхождение карточки и учёта, жалобы на шум",
                        "priority": "высокий",
                        "confirmed_by_human": answer,
                    })
                )

            print("\nВызовы инструментов:")
            for name, arguments in calls:
                result = await session.call_tool(name, arguments)
                payload = _payload(result)
                flag = "ошибка" if getattr(result, "isError", False) else "ок"
                print(f"\n  {name}({json.dumps(arguments, ensure_ascii=False)}) -> {flag}")
                print(f"    {json.dumps(payload, ensure_ascii=False)[:400]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Клиент MCP-сервера инструментов предприятия.")
    parser.add_argument("--demo", action="store_true", help="прогнать показательные вызовы")
    parser.add_argument("--list-only", action="store_true", help="только список инструментов")
    parser.add_argument("--write", action="store_true", help="проверить запись с подтверждением")
    args = parser.parse_args(argv)
    if not (args.demo or args.list_only or args.write):
        args.list_only = True
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
