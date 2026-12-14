"""Поисковый контур RAG по учебному корпусу ПромТеха.

Устройство (сознательный гибрид, см. записку, раздел 3):

1. **Лексическая часть — BM25.** Считается всегда, работает без сети и без ключа.
   Хорошо ловит точные термины: коды оборудования, номера форм, «0,5 мм».
2. **Семантическая часть — эмбеддинги GigaChat** (`EmbeddingsGigaR`). Включается,
   когда есть ключ и `PROMTECH_USE_EMBEDDINGS=1`. Векторы кэшируются в
   `data/.index/embeddings.json`, чтобы не платить за них на каждом запуске.

Итоговый балл чанка = 0.45 * BM25_норм + 0.55 * косинус (или только BM25 в офлайне).
Ниже порога `MIN_SCORE` результат считается «по корпусу ничего подходящего нет» — это
позволяет честно отвечать на вопросы вне зоны ответственности помощника.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .config import settings
from .knowledge import Chunk, load_corpus

MIN_SCORE = 0.12
_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
_ENDINGS = (
    "иями", "ями", "ами", "ов", "ев", "ей", "ой", "ый", "ий", "ая", "яя", "ые", "ие",
    "ого", "его", "ому", "ему", "ых", "их", "ать", "ять", "ить", "еть", "ется", "ются",
    "ают", "яют", "ится", "а", "я", "ы", "и", "е", "у", "ю", "о",
)


def _stem(token: str) -> str:
    """Очень лёгкий стеммер: срезает частые русские окончания у длинных слов."""
    if len(token) <= 5:
        return token
    for end in _ENDINGS:
        if token.endswith(end) and len(token) - len(end) >= 4:
            return token[: -len(end)]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t.casefold()) for t in _TOKEN_RE.findall(text or "")]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    lexical: float
    semantic: float | None

    def as_dict(self) -> dict:
        return {
            "doc_id": self.chunk.doc_id,
            "doc_type": self.chunk.doc_type,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "source": self.chunk.source,
            "score": round(self.score, 4),
            "text": self.chunk.text,
        }


class BM25:
    """Классический BM25 без внешних зависимостей."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = [list(d) for d in docs]
        self.n = len(self.docs) or 1
        self.avg_len = sum(len(d) for d in self.docs) / self.n
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for doc in self.docs:
            counts: dict[str, int] = {}
            for token in doc:
                counts[token] = counts.get(token, 0) + 1
            self.tf.append(counts)
            for token in counts:
                df[token] = df.get(token, 0) + 1
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: Sequence[str]) -> list[float]:
        out = []
        for i in range(len(self.docs)):
            score = 0.0
            length = len(self.docs[i]) or 1
            for token in query:
                freq = self.tf[i].get(token)
                if not freq:
                    continue
                idf = self.idf.get(token, 0.0)
                score += idf * freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(score)
        return out


class EmbeddingCache:
    """Кэш векторов на диске: переживает перезапуски и экономит запросы к модели."""

    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model
        self._data: dict[str, list[float]] = {}
        if path.exists():
            try:
                stored = json.loads(path.read_text(encoding="utf-8"))
                if stored.get("model") == model:
                    self._data = stored.get("vectors", {})
            except (json.JSONDecodeError, OSError):
                self._data = {}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    def get(self, text: str) -> list[float] | None:
        return self._data.get(self.key(text))

    def put_many(self, pairs: Iterable[tuple[str, list[float]]]) -> None:
        changed = False
        for text, vector in pairs:
            self._data[self.key(text)] = vector
            changed = True
        if changed:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"model": self.model, "vectors": self._data}, ensure_ascii=False),
                encoding="utf-8",
            )


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return num / (na * nb)


class HybridIndex:
    """Гибридный поисковый индекс по корпусу."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Callable[[list[str]], list[list[float]]] | None = None,
        embedder_name: str = "BM25",
        embedder_note: str = "",
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.embedder_name = embedder_name
        self.embedder_note = embedder_note
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self.cache = EmbeddingCache(settings.data_dir / ".index" / "embeddings.json", embedder_name)
        self._vectors: list[list[float]] | None = None
        self._semantic_ready = False
        #: чем именно был последний поиск (BM25 или гибрид) — это и показывается в ответе
        self.last_mode = ""

    # --- семантическая часть -------------------------------------------------
    def _cached_vectors(self) -> list[list[float]] | None:
        """Векторы всех чанков из кэша на диске — без модели.

        Так семантику может считать процесс, который модель не загружает: сервер
        инструментов. Вектор запроса ему передаёт клиент (см. `semantic_scores`).
        """
        if self._vectors:
            return self._vectors
        if not self.chunks:
            return None
        vectors = [self.cache.get(c.text) for c in self.chunks]
        if any(v is None for v in vectors):
            return None
        self._vectors = [v for v in vectors if v is not None]
        return self._vectors

    def semantic_scores(self, query_vector: Sequence[float]) -> list[float] | None:
        """Косинус между вектором запроса и векторами чанков, нормированный в 0..1.

        None — векторов корпуса нет (кэш не построен): остаётся только BM25.
        """
        vectors = self._cached_vectors()
        if not vectors:
            return None
        raw = [_cosine(query_vector, v) for v in vectors]
        best = max(raw) if raw else 0.0
        if best <= 0:
            return None
        return [max(0.0, r) / best for r in raw]

    def _query_vector(self, query: str) -> list[float] | None:
        """Вектор запроса своей моделью — если модель доступна в этом процессе."""
        if not self.embedder or not self._ensure_vectors():
            return None
        try:
            return list(self.embedder([query])[0])
        except Exception:  # noqa: BLE001 — модель не ответила: работаем на BM25
            return None

    def embed_query(self, text: str) -> list[float] | None:
        """Публичная точка для клиента: вектор запроса + заодно кэш векторов корпуса."""
        return self._query_vector(text)

    def prepare_vectors(self) -> bool:
        """Строит и кэширует векторы всего корпуса (в клиенте — моделью, в сервере — нечем)."""
        return self._ensure_vectors()

    def _ensure_vectors(self) -> bool:
        """Готовит векторы корпуса (из кэша или у модели). False — семантика недоступна."""
        if self._semantic_ready:
            return True
        if self._vectors is not None:
            return False  # уже пробовали и не вышло — не долбим модель на каждом запросе
        if not self.embedder:
            return False
        texts = [c.text for c in self.chunks]
        started = time.perf_counter()
        vectors: list[list[float] | None] = [self.cache.get(t) for t in texts]
        missing = [i for i, v in enumerate(vectors) if v is None]
        debug = settings.debug
        if missing:
            try:
                fresh = self.embedder([texts[i] for i in missing])
            except Exception as exc:  # сеть/ключ/лимиты — не рушим контур, остаёмся на BM25
                self._vectors = []
                self.embedder_note = self.embedder_note or f"{type(exc).__name__}: {str(exc)[:80]}"
                if debug:
                    print(f"[rag] семантика недоступна: {self.embedder_note}", file=sys.stderr, flush=True)
                return False
            if len(fresh) != len(missing):
                self._vectors = []
                return False
            self.cache.put_many((texts[i], vec) for i, vec in zip(missing, fresh))
            for i, vec in zip(missing, fresh):
                vectors[i] = vec
        self._vectors = [v or [] for v in vectors]
        self._semantic_ready = all(self._vectors)
        if debug:
            print(
                f"[rag] векторы готовы за {time.perf_counter() - started:.1f} с: из кэша "
                f"{len(texts) - len(missing)}, посчитано {len(missing)}, контур: {self.mode}",
                file=sys.stderr,
                flush=True,
            )
        return self._semantic_ready

    def search(
        self,
        query: str,
        top_k: int = 5,
        doc_type: str | None = None,
        query_vector: Sequence[float] | None = None,
    ) -> list[Hit]:
        """Поиск по корпусу. `query_vector` — вектор запроса от клиента (если он его посчитал)."""
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        lexical = self.bm25.scores(q_tokens)
        max_lex = max(lexical) if lexical else 0.0
        lex_norm = [s / max_lex if max_lex > 0 else 0.0 for s in lexical]

        semantic: list[float] | None = None
        if q_tokens:
            vector = list(query_vector) if query_vector else self._query_vector(query)
            if vector:
                semantic = self.semantic_scores(vector)
        if semantic is not None:
            source = "вектор запроса от клиента" if query_vector else "вектор запроса посчитан здесь"
            self.last_mode = f"BM25 + {self.embedder_name} ({source})"
        else:
            self.last_mode = "BM25 (семантика в этом запросе не участвовала: нет вектора запроса или кэша векторов)"

        hits: list[Hit] = []
        for i, chunk in enumerate(self.chunks):
            if doc_type and chunk.doc_type != doc_type:
                continue
            lex = lex_norm[i]
            sem = semantic[i] if semantic else None
            score = lex if sem is None else 0.45 * lex + 0.55 * sem
            if score >= MIN_SCORE:
                hits.append(Hit(chunk=chunk, score=score, lexical=round(lex, 4), semantic=None if sem is None else round(sem, 4)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, top_k)]

    @property
    def mode(self) -> str:
        """Честное описание контура: BM25, гибрид или почему семантики нет.

        Векторы строятся лениво, поэтому здесь же делается попытка их подготовить —
        иначе «режим» описывал бы состояние, которого ещё не было. Если модель живёт
        не в этом процессе (сервер инструментов), честно говорим, откуда векторы.
        """
        if self.embedder:
            if self._ensure_vectors():
                return f"BM25 + {self.embedder_name}"
            return f"BM25 (семантика недоступна: {self.embedder_note or 'модель не дала векторы'})"
        if self._cached_vectors():
            return f"BM25 + {self.embedder_name} (векторы корпуса из кэша, вектор запроса — от клиента)"
        return f"BM25 (семантика выключена: {self.embedder_note or 'источник семантики не задан'})"


def _semantic_name_hint() -> str:
    """Имя контура семантики, которое построил бы клиент.

    Нужно серверу инструментов: он модель не загружает, но обязан назвать кэш так же,
    как клиент, иначе кэш векторов не совпадёт и семантика молча отключится.
    """
    backend = settings.embed_backend.lower()
    if backend == "gigachat":
        return f"эмбеддинги GigaChat ({settings.embed_model})"
    if backend in {"local", "auto"}:
        return f"локальные эмбеддинги ({settings.local_embed_model})"
    return "BM25"


def make_embedder() -> tuple[Callable[[list[str]], list[list[float]]] | None, str, str]:
    """Выбирает источник семантических векторов.

    Возвращает (функция кодирования или None, имя для отчёта, пояснение).

    Порядок по умолчанию: локальная модель sentence-transformers -> эмбеддинги GigaChat ->
    только BM25. Локальная модель выбрана основной сознательно: эмбеддинги GigaChat на тарифе
    GIGACHAT_API_PERS отвечают 402 Payment Required, а локальная работает офлайн и бесплатно.
    """
    if not settings.use_embeddings:
        return None, "BM25", "эмбеддинги отключены (PROMTECH_USE_EMBEDDINGS=0)"

    if getattr(settings, "role", "client") == "server" and not getattr(settings, "server_embed", False):
        # Процесс-инструмент не тянет torch: на этой машине загрузка C-расширений numpy
        # внутри него занимала ~100 с (замеры — в REPORT.md). Вектор запроса считает
        # клиент, векторы корпуса сервер берёт из кэша на диске.
        return None, _semantic_name_hint(), (
            "модель эмбеддингов не загружается в процессе-инструменте: "
            "вектор запроса считает клиент, векторы корпуса — из кэша"
        )

    order = {
        "local": ["local"],
        "gigachat": ["gigachat"],
        "none": [],
        "auto": ["local", "gigachat"],
    }.get(settings.embed_backend.lower(), ["local", "gigachat"])

    errors: list[str] = []
    for backend in order:
        if backend == "local":
            try:
                from sentence_transformers import SentenceTransformer

                # Модель уже на диске — сеть для неё не нужна. Но sentence-transformers
                # всё равно ходит на HuggingFace за метаданными, и на rate-limit (429)
                # уходит в ретраи с нарастающими паузами: в отдельном процессе это
                # превращалось в 100 секунд ожидания на первом поиске. Поэтому сначала
                # пробуем полностью офлайн, и только если модели локально нет — идём в сеть.
                saved = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
                os.environ["HF_HUB_OFFLINE"] = "1"
                os.environ["TRANSFORMERS_OFFLINE"] = "1"
                try:
                    model = SentenceTransformer(settings.local_embed_model, local_files_only=True)
                except Exception:
                    for key, value in saved.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
                    model = SentenceTransformer(settings.local_embed_model)

                def encode_local(texts: list[str]) -> list[list[float]]:
                    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                    return [list(map(float, row)) for row in vectors]

                return encode_local, f"локальные эмбеддинги ({settings.local_embed_model})", ""
            except Exception as exc:  # noqa: BLE001 — нет пакета, нет модели, нет места на диске
                detail = f"{type(exc).__name__}: {str(exc)[:120]}"
                errors.append(f"local: {detail}")
                if settings.debug:
                    print(f"[rag] локальные эмбеддинги недоступны: {detail}", file=sys.stderr, flush=True)
        elif backend == "gigachat":
            if not settings.has_llm:
                errors.append("gigachat: нет ключа GIGACHAT_CREDENTIALS")
                continue
            try:
                from .llm import embed_texts

                embed_texts(["проверка"])
                return embed_texts, f"эмбеддинги GigaChat ({settings.embed_model})", ""
            except Exception as exc:  # noqa: BLE001 — чаще всего 402 на бесплатном тарифе
                errors.append(f"gigachat: {type(exc).__name__} {str(exc)[:60]}")

    return None, "BM25", "; ".join(errors) if errors else "источник семантики не задан"


@lru_cache(maxsize=1)
def get_index() -> HybridIndex:
    """Индекс строится один раз на процесс."""
    started = time.perf_counter()
    embedder, name, note = make_embedder()
    index = HybridIndex(load_corpus(), embedder=embedder, embedder_name=name, embedder_note=note)
    if settings.debug:
        print(
            f"[rag] контур: {name}; чанков: {len(index.chunks)}; сборка за {time.perf_counter() - started:.1f} с"
            + (f"; причина резерва: {note}" if note else ""),
            file=sys.stderr,
            flush=True,
        )
    return index
