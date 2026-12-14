"""Сохраняет полный вывод vector_store.py в data/quality_report.txt (UTF-8, без искажений).

Нужен как артефакт задания: в отчёт нужно положить не «вроде находит», а распечатку замера.
Запуск из папки module_03:  python save_report.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BASE = Path(__file__).parent
sys.stdout.reconfigure(encoding="utf-8")

env = dict(**__import__("os").environ)
env["PYTHONIOENCODING"] = "utf-8"
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

result = subprocess.run(
    [sys.executable, "vector_store.py", "--embedded"],
    cwd=str(BASE),
    env=env,
    capture_output=True,
)

target = BASE / "data" / "quality_report.txt"
target.write_bytes(result.stdout + b"\n" + result.stderr)
print(f"вывод замера сохранён: {target} ({target.stat().st_size} байт)")
print("фрагменты, которые не нашлись (строки с крестиком):")
for line in result.stdout.decode("utf-8", errors="replace").splitlines():
    if line.strip().startswith("X ") or " X " in line:
        print("  " + line.strip())
