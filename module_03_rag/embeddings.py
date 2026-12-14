"""Выбор модели эмбеддингов — одна точка для ingestion.py и vector_store.py.

В задании модуля 3 эмбеддинги считает локальная модель
`paraphrase-multilingual-MiniLM-L12-v2` (пакет sentence-transformers). Она остаётся
основным вариантом: именно она даёт те числа, которые ожидаются в практиках.

Но у локальной модели есть цена: пакет тянет за собой torch (гигабайты), а на машине
без интернета или без места индекс не собрать вовсе. Поэтому здесь же лежат два
резервных варианта, и выбор попадает в манифест индекса (поле `model`), чтобы нельзя
было случайно смешать векторы разных моделей:

* `st`       — sentence-transformers, локальная модель (по умолчанию, если установлена);
* `gigachat` — эмбеддинги GigaChat (`EmbeddingsGigaR`), нужен ключ в .env;
* `hash`     — лексический резерв: разреженное хэширование слов без внешних зависимостей.

Переключение: `PROMTECH_EMBED_BACKEND=st|gigachat|hash` (по умолчанию `auto`).
Векторы нормализуются, поэтому косинус и скалярное произведение дают одно и то же.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from pathlib import Path

import numpy as np

ST_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
GIGACHAT_MODEL = "EmbeddingsGigaR"
HASH_DIM = 512
_TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
BASE_DIR = Path(__file__).parent


class Embedder:
    """Общий интерфейс: имя модели, размерность вектора, кодирование текстов."""

    name = "?"
    backend = "auto"
    dimension = 0

    def encode(
        self,
        texts,
        batch_size: int = 64,
        normalize_embeddings: bool = False,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms

    @staticmethod
    def _as_batch(texts):
        return [texts] if isinstance(texts, str) else list(texts)


class SentenceTransformerEmbedder(Embedder):
    """Основной вариант: локальная многоязычная модель из задания."""

    backend = "st"

    def __init__(self, model_name: str = ST_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        # Сначала берём модель с диска (она уже скачана), и только если её там нет —
        # идём в сеть: обращение к HuggingFace за метаданными легко ловит rate-limit (429).
        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)
        self.name = model_name
        try:
            dimension = self._model.get_embedding_dimension()
        except AttributeError:  # в старых версиях метод назывался иначе
            dimension = self._model.get_sentence_embedding_dimension()
        self.dimension = int(dimension)

    def encode(self, texts, batch_size=64, normalize_embeddings=False, show_progress_bar=False) -> np.ndarray:
        single = isinstance(texts, str)
        vectors = np.asarray(
            self._model.encode(
                self._as_batch(texts),
                batch_size=batch_size,
                show_progress_bar=show_progress_bar,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if normalize_embeddings:
            vectors = self._normalize(vectors)
        return vectors[0] if single else vectors


class GigaChatEmbedder(Embedder):
    """Резерв: эмбеддинги GigaChat. Нужен ключ GIGACHAT_CREDENTIALS."""

    backend = "gigachat"

    def __init__(self) -> None:
        from dotenv import load_dotenv

        load_dotenv(BASE_DIR / ".env")
        # удобство: ключ можно не дублировать, а взять из проекта финального модуля
        load_dotenv(BASE_DIR.parent / "module_08_assistant" / ".env")
        from gigachat import GigaChat

        credentials = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
        if not credentials:
            raise RuntimeError("нет GIGACHAT_CREDENTIALS — положите ключ в .env")
        self._client = GigaChat(
            credentials=credentials,
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS").strip(),
            model=GIGACHAT_MODEL,
            verify_ssl_certs=os.getenv("GIGACHAT_VERIFY_SSL", "1").strip() != "0",
            timeout=90,
        )
        probe = self._request(["проверка размерности"])
        self.name = f"{GIGACHAT_MODEL} (GigaChat API)"
        self.dimension = len(probe[0])

    def _request(self, texts: list[str]) -> list[list[float]]:
        try:
            response = self._client.embeddings(texts)
        except TypeError:
            response = self._client.embeddings(texts=texts)
        data = sorted(response.data, key=lambda d: getattr(d, "index", 0))
        return [list(map(float, item.embedding)) for item in data]

    def encode(self, texts, batch_size=64, normalize_embeddings=False, show_progress_bar=False) -> np.ndarray:
        single = isinstance(texts, str)
        batch = self._as_batch(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(batch), batch_size):
            vectors.extend(self._request(batch[start : start + batch_size]))
        matrix = np.asarray(vectors, dtype=np.float32)
        if normalize_embeddings:
            matrix = self._normalize(matrix)
        return matrix[0] if single else matrix


class HashEmbedder(Embedder):
    """Последний резерв: лексическое хэширование слов, без моделей и сети.

    Такой вектор — не семантика, а мешок слов, спроецированный в фиксированную
    размерность. Он честно ловит точные термины (коды, номера форм), но не умеет
    синонимов; в манифест попадает имя «hash», чтобы это было видно.
    """

    name = "hash (лексический резерв, DimHash)"
    backend = "hash"

    def __init__(self, dimension: int = HASH_DIM) -> None:
        self.dimension = dimension

    def _one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        for token in _TOKEN_RE.findall(text or ""):
            digest = int(hashlib.md5(token.casefold().encode("utf-8")).hexdigest()[:8], 16)
            sign = 1.0 if (digest >> 12) % 2 == 0 else -1.0
            vector[digest % self.dimension] += sign
        return vector

    def encode(self, texts, batch_size=64, normalize_embeddings=False, show_progress_bar=False) -> np.ndarray:
        single = isinstance(texts, str)
        matrix = np.vstack([self._one(t) for t in self._as_batch(texts)])
        if normalize_embeddings:
            matrix = self._normalize(matrix)
        return matrix[0] if single else matrix


def make_embedder(prefer: str | None = None) -> Embedder:
    """Выбирает рабочего поставщика эмбеддингов.

    prefer: `auto` (по умолчанию), `st`, `gigachat`, `hash`.
    В режиме `auto` порядок такой: локальная модель -> GigaChat -> лексический резерв.
    """
    prefer = (prefer or os.getenv("PROMTECH_EMBED_BACKEND", "auto")).strip().lower()

    order = {
        "st": ["st"],
        "gigachat": ["gigachat"],
        "hash": ["hash"],
        "auto": ["st", "gigachat", "hash"],
    }.get(prefer, ["st", "gigachat", "hash"])

    errors: list[str] = []
    for backend in order:
        try:
            if backend == "st":
                return SentenceTransformerEmbedder()
            if backend == "gigachat":
                return GigaChatEmbedder()
            return HashEmbedder()
        except Exception as exc:  # noqa: BLE001 — важен любой сбой: нет пакета, нет ключа, нет сети
            errors.append(f"{backend}: {exc}")
    raise RuntimeError("не удалось выбрать модель эмбеддингов: " + "; ".join(errors))


if __name__ == "__main__":
    embedder = make_embedder()
    sample = embedder.encode(["давление нагнетания насоса", "срок устранения неисправностей"],
                             normalize_embeddings=True)
    print(f"модель: {embedder.name}")
    print(f"размерность: {embedder.dimension}")
    print(f"косинус двух фраз: {float((sample[0] @ sample[1])):.3f}")
    sys.exit(0)
