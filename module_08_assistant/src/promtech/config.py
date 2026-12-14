"""Настройки помощника смены.

Всё, что зависит от окружения (ключ модели, лимит шагов, пути), собрано здесь.
Ключ читается только из .env или переменных окружения и никогда не пишется в код.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# корень проекта: <...>/module_08_assistant
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

load_dotenv(ROOT / ".env")


def _flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Единая точка чтения окружения."""

    data_dir: Path = DATA_DIR
    outbox_dir: Path = field(
        default_factory=lambda: Path(os.getenv("PROMTECH_OUTBOX") or (ROOT / "outbox"))
    )
    credentials: str = field(default_factory=lambda: os.getenv("GIGACHAT_CREDENTIALS", "").strip())
    scope: str = field(default_factory=lambda: os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS").strip())
    model: str = field(default_factory=lambda: os.getenv("PROMTECH_MODEL", "GigaChat-3-Ultra").strip())
    model_fallbacks: list[str] = field(
        default_factory=lambda: [
            item.strip()
            for item in os.getenv(
                "PROMTECH_MODEL_FALLBACKS", "GigaChat-2-Max,GigaChat-2-Pro,GigaChat-2"
            ).split(",")
            if item.strip()
        ]
    )
    embed_model: str = field(
        default_factory=lambda: os.getenv("PROMTECH_EMBED_MODEL", "EmbeddingsGigaR").strip()
    )
    local_embed_model: str = field(
        default_factory=lambda: os.getenv("PROMTECH_LOCAL_EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2").strip()
    )
    embed_backend: str = field(default_factory=lambda: os.getenv("PROMTECH_EMBED_BACKEND", "auto").strip())
    max_steps: int = field(default_factory=lambda: int(os.getenv("PROMTECH_MAX_STEPS", "10")))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("PROMTECH_LLM_TIMEOUT", "120")))
    tool_timeout: float = field(default_factory=lambda: float(os.getenv("PROMTECH_TOOL_TIMEOUT", "150")))
    use_embeddings: bool = field(default_factory=lambda: _flag("PROMTECH_USE_EMBEDDINGS", "1"))
    #: роль процесса: "client" (в нём живёт модель) или "server" (процесс-инструмент)
    role: str = field(default_factory=lambda: os.getenv("PROMTECH_ROLE", "client").strip().lower())
    #: разрешить серверу инструментов грузить модель самому (по умолчанию — нельзя, см. REPORT.md)
    server_embed: bool = field(default_factory=lambda: _flag("PROMTECH_SERVER_EMBED", "0"))
    verify_ssl: bool = field(default_factory=lambda: _flag("GIGACHAT_VERIFY_SSL", "1"))
    debug: bool = field(default_factory=lambda: _flag("PROMTECH_DEBUG", "0"))

    def has_llm(self) -> bool:
        """Есть ли ключ доступа к модели."""
        return bool(self.credentials)


settings = Settings()
