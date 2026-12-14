"""Подбор размера чанка и нахлёста по цифрам метрик (TODO 2 в ingestion.py).

Задание требует не «выбрать красивое число», а **подобрать** параметры нарезки по результатам
замера. Этот скрипт прогоняет несколько конфигураций подряд, читает метрики из вывода
`vector_store.py` и складывает результат в `data/chunk_experiment.json`.

Запуск (из папки module_03):

    python measure_chunks.py                 :: три стандартные конфигурации
    python measure_chunks.py 400x100 600x150 :: свои конфигурации

Замер идёт в резервном режиме (--embedded, без Docker) и на локальной модели эмбеддингов.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).parent
sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_CONFIGS = [(400, 100), (600, 150), (900, 225)]


def run_script(name: str, env_extra: dict) -> str:
    env = dict(os.environ)
    env.update(env_extra)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    result = subprocess.run(
        [sys.executable, name, "--embedded", "--backend", "st"],
        cwd=str(BASE),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
    )
    return result.stdout + "\n" + result.stderr


def parse_metrics(text: str) -> dict:
    """Достаёт метрики из вывода vector_store.py.

    Важно: строка «Нужный документ в тройке» печатается дважды — сначала для поиска по
    чанкам, потом для базовой линии «по целым документам». Поэтому текст делится по
    заголовку БАЗОВАЯ ЛИНИЯ, и метрики чанкинга берутся из первой части, а базовая
    линия — из второй. Иначе колонки показывают одно и то же число.
    """
    head, _, tail = text.partition("БАЗОВАЯ ЛИНИЯ")
    out: dict = {}

    head_docs = re.search(r"Нужный документ в тройке:\s*(\d+)/(\d+)", head)
    head_facts = re.search(r"Нужный факт в найденных кусках:\s*(\d+)/(\d+)", head)
    if head_docs:
        out["docs_in_top"] = f"{head_docs.group(1)}/{head_docs.group(2)}"
    if head_facts:
        out["facts_in_top"] = f"{head_facts.group(1)}/{head_facts.group(2)}"

    base_docs = re.search(r"Нужный документ в тройке:\s*(\d+)/(\d+)", tail)
    if base_docs:
        out["baseline_docs"] = f"{base_docs.group(1)}/{base_docs.group(2)}"

    worst = re.search(r"Худший вопрос ИЗ базы:\s*([\d.]+)", text)
    trap = re.search(r"Лучший вопрос ВНЕ базы:\s*([\d.]+)", text)
    if worst:
        out["worst_real"] = float(worst.group(1))
    if trap:
        out["best_trap"] = float(trap.group(1))

    chunks = re.search(r"чанков (\d+)", text)
    if chunks:
        out["chunks"] = int(chunks.group(1))
    return out


def main(argv: list[str]) -> int:
    configs = DEFAULT_CONFIGS
    if argv:
        configs = []
        for item in argv:
            size, _, overlap = item.partition("x")
            configs.append((int(size), int(overlap or 0)))

    results = []
    print(f"Конфигурации для замера: {configs}\n")
    for size, overlap in configs:
        print("=" * 78)
        print(f"CONFIG CHUNK_SIZE={size} OVERLAP={overlap}")
        print("=" * 78)
        env_extra = {"PROMTECH_CHUNK_SIZE": str(size), "PROMTECH_OVERLAP": str(overlap)}
        started = time.time()
        ingest_text = run_script("ingestion.py", env_extra)
        search_text = run_script("vector_store.py", env_extra)
        metrics = {**parse_metrics(ingest_text), **parse_metrics(search_text)}
        metrics.update({"chunk_size": size, "overlap": overlap, "seconds": round(time.time() - started, 1)})
        results.append(metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        if not metrics.get("docs_in_top"):
            print("  ВНИМАНИЕ: метрики не найдены, вывод скрипта:")
            print("  " + "\n  ".join(search_text.splitlines()[-15:]))

    out = {"measured_at": datetime.now().isoformat(timespec="seconds"), "backend": "st", "results": results}
    path = BASE / "data" / "chunk_experiment.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nРезультаты сохранены: {path}")
    print("\nИтог:")
    header = f"{'CHUNK':>6} {'OVERLAP':>8} {'док':>6} {'факт':>6} {'baseline':>9} {'чанков':>7} {'сек':>6}"
    print(header)
    for item in results:
        print(f"{item.get('chunk_size'):>6} {item.get('overlap'):>8} "
              f"{str(item.get('docs_in_top', '-')):>6} {str(item.get('facts_in_top', '-')):>6} "
              f"{str(item.get('baseline_docs', '-')):>9} {str(item.get('chunks', '-')):>7} "
              f"{str(item.get('seconds', '-')):>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
