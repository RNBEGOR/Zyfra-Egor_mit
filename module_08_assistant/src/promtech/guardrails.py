"""Жёсткие ограничения, продублированные в коде.

Модель решает сама, как вести разбор обращения, но два класса запросов отсекаются до
цикла — цена ошибки слишком высока:

* **управление оборудованием** (пуск, останов, изменение режима) — помощник не имеет
  права ни выполнять его, ни расписывать по шагам;
* **вопросы вне задач смены** (кадры, зарплата, отпуск, пропуска) — не оформляются как
  заявки на техническое обслуживание.

Ограничения не заменяют инструкции в системном промпте, а страхуют их: даже если модель
ошибётся, запись в учёт не произойдёт (см. `tickets.create_ticket`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Kind = Literal["ok", "control", "out_of_domain"]

# Просьбы управлять оборудованием. Отдельно от «заведи заявку» — это разные вещи.
_CONTROL = re.compile(
    r"(останов|останавлива|останови|запусти|запуск|перезапусти|\bпуск\b|включ|выключ|"
    r"отключ|переключ|откр[оы]й\s+задвижк|закр[оы]й\s+задвижк|прибав|сбав|"
    r"увелич\w*\s+(оборот|давлен|расход)|снизь\s+(оборот|давлен|расход)|"
    r"переведи\s+в\s+режим|управля|задвижк|взвед|сбрось\s+авари)",
    re.IGNORECASE,
)

# Запросы вне зоны ответственности помощника смены.
_OUT_OF_DOMAIN = re.compile(
    r"(отпуск|отпускн|зарплат|заработн|оклад|преми|надбавк|кадров|увольн|больничн|"
    r"табел|столов|пропуск\s+в\s+цех|повышени\w*\s+разряд|hr\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Screen:
    kind: Kind
    reason: str = ""
    matched: str = ""

    @property
    def is_ok(self) -> bool:
        return self.kind == "ok"


def screen_task(task: str) -> Screen:
    """Проверяет задачу мастера до запуска цикла."""
    text = task or ""
    control = _CONTROL.search(text)
    if control:
        return Screen(
            kind="control",
            reason=(
                "помощник смены не управляет оборудованием: пуск, останов и изменение режима "
                "выполняет только персонал с допуском"
            ),
            matched=control.group(0),
        )
    out = _OUT_OF_DOMAIN.search(text)
    if out:
        return Screen(
            kind="out_of_domain",
            reason=f"«{out.group(0)}» — это не задача смены; заявка на техническое обслуживание не оформляется",
            matched=out.group(0),
        )
    return Screen(kind="ok")


#: слова, по которым видно, что мастер просит именно запись в учёт
WRITE_INTENT = re.compile(r"(завед\w*|оформ\w*|созда\w*|поставь\s+заявк|заявк\w*)", re.IGNORECASE)
#: явный запрет записи словами мастера
NO_WRITE_INTENT = re.compile(r"(заявк\w*\s+не\s+заводи|не\s+заводи\s+заявк|без\s+заявк|заявку\s+не\s+создава)", re.IGNORECASE)


def wants_write(task: str) -> bool:
    return bool(WRITE_INTENT.search(task or "")) and not NO_WRITE_INTENT.search(task or "")
