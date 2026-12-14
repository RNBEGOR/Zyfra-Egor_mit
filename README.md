# Zyfra-Egor_mit — курс «ИИ в ПромТехе» (СПбГУТ)

Репозиторий студента: Митенёв Е. А. Здесь лежат работы по модулям курса и финальный проект.
Для каждого раздела есть свой README с порядком запуска.

| Папка | Что это | Запуск |
|-------|---------|--------|
| [`module_03_rag/`](module_03_rag/) | Модуль 3: корпус → чанки → эмбеддинги → индекс Qdrant, поиск и **оценка качества** (две метрики на контрольных вопросах) | `python ingestion.py --embedded` → `python vector_store.py --embedded` |
| [`module_06_mcp/`](module_06_mcp/) | Модуль 6: инструменты предприятия за **MCP** (сервер по stdio) + клиент и тесты | `python server.py` · `python -m pytest -q` |
| [`module_08_assistant/`](module_08_assistant/) | **Финальный проект:** помощник смены ПромТеха — MCP-инструменты, RAG, цикл «инструмент → результат → следующий шаг», подтверждение записи, пакет результата на диске | `pip install -r requirements.txt` → `python demo.py` |
| [`tools/`](tools/) | Сканер секретов (`scan_secrets.py`), проверка перед коммитом | `python tools/scan_secrets.py` |

Финальный проект — основной документ по нему: [`module_08_assistant/README.md`](module_08_assistant/README.md),
записка — [`module_08_assistant/REPORT.md`](module_08_assistant/REPORT.md),
подготовка к защите — [`module_08_assistant/DEFENSE_NOTES.md`](module_08_assistant/DEFENSE_NOTES.md).

## Быстрый старт финального проекта

```bat
cd module_08_assistant
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env             :: вписать GIGACHAT_CREDENTIALS
python demo.py                     :: все приёмочные ситуации A–H, пакеты в outbox/demo/
promtech "По насосу НМ-205 разберись: что было по журналу, какой статус, какой срок по регламенту. Если работы нужны - заведи заявку. Положи сменный лист."
```

## Секреты

Ключ доступа к модели живёт **только** в локальном `.env` (в git не попадает). Это обеспечено
четырьмя уровнями: `.gitignore`, шаблон `.env.example`, pre-commit хук со сканером секретов и
проверка в автотестах. Подробности и порядок действий при утечке — [`SECURITY.md`](SECURITY.md).

После клонирования репозитория включите хук:

```bat
git config core.hooksPath .githooks
```

## Состояние работ

* **Модуль 3** — сделаны все TODO задания (нарезка на чанки, фильтр по типу документа, порог
  уверенности, свои запросы, парсинг PDF), метрики качества и выводы — в
  [`module_03_rag/REFLECTION.md`](module_03_rag/REFLECTION.md).
* **Модуль 6** — свой тонкий MCP-сервер с инструментами предприятия и тестами; подробности —
  [`module_06_mcp/README.md`](module_06_mcp/README.md).
* **Модуль 8 (финал)** — работающая система: 11 автотестов приёмки, 8 примеров пакетов в
  `module_08_assistant/outbox/demo/`.
