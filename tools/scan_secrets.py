"""Сканер секретов: не даёт закоммитить ключи, пароли и токены.

Два режима:

    python tools/scan_secrets.py              # проверить весь репозиторий (рабочую копию)
    python tools/scan_secrets.py --staged     # проверить только то, что уходит в коммит

Второй режим используется git-хуком `.githooks/pre-commit` (подключается командой
`git config core.hooksPath .githooks`). Код возврата 1 — найдено, коммит блокируется.

Сканер намеренно простой и объяснимый: набор шаблонов плюс отдельная проверка «секретный
файл попал в индекс git». Он не заменяет gitignore, а страхует его.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ключ GigaChat в файле", re.compile(r"GIGACHAT_CREDENTIALS\s*=\s*[A-Za-z0-9+/=]{20,}")),
    (
        "base64-ключ доступа",
        re.compile(r"\b(?=[A-Za-z0-9+/=]{60,}\b)(?=[A-Za-z0-9+/=]*[A-Z])(?=[A-Za-z0-9+/=]*[a-z])[A-Za-z0-9+/=]{60,}\b"),
    ),
    ("токен в заголовке", re.compile(r"(?:Bearer|Basic)\s+[A-Za-z0-9\-._~+/]{20,}")),
    ("ключ вида sk-...", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("приватный ключ", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("пароль в коде", re.compile(r"(?:password|passwd|pwd|пароль)\s*[:=]\s*['\"][^'\"\s]{6,}['\"]", re.IGNORECASE)),
    ("ключ API в коде", re.compile(r"(?:api[_-]?key|apikey|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9\-_.]{16,}['\"]", re.IGNORECASE)),
    ("client_secret", re.compile(r"client[_-]?secret\s*[:=]\s*[A-Za-z0-9\-_]{10,}", re.IGNORECASE)),
]

SECRET_FILE = re.compile(r"(^|/)(\.env(\..+)?|credentials[^/]*|[^/]*\.(pem|key|p12|pfx|jks))$", re.IGNORECASE)
ALLOW_FILES = {".env.example", "scan_secrets.py"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", ".idea", ".rag_cache", "node_modules"}
TEXT_SUFFIXES = {
    "", ".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml", ".cfg", ".ini", ".env", ".example",
    ".sh", ".ps1", ".bat", ".js", ".ts", ".html", ".css", ".sql", ".jsonl", ".gitignore", ".template",
}
BINARY_SUFFIXES = {
    ".pdf", ".zip", ".docx", ".xlsx", ".pptx", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".mp4", ".mkv",
    ".wav", ".mp3", ".ttf", ".woff", ".woff2", ".exe", ".dll", ".so", ".whl", ".gz", ".7z", ".rar", ".bin",
}


def _is_binary(raw: bytes) -> bool:
    """Бинарный файл: нулевой байт в начале или слишком много непечатаемых символов."""
    head = raw[:4096]
    if b"\x00" in head:
        return True
    printable = sum(1 for byte in head if byte in b"\t\n\r" or 32 <= byte < 127 or byte >= 0xC0)
    return bool(head) and printable / len(head) < 0.85


def _is_text(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return False
    if path.suffix.lower() in TEXT_SUFFIXES:
        return True
    return path.suffix == ""


def scan_text(text: str, label: str) -> list[str]:
    findings: list[str] = []
    for name, pattern in PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).replace("\n", " ")
            if len(snippet) > 60:
                snippet = snippet[:57] + "..."
            findings.append(f"{label}: {name} -> {snippet}")
    return findings


def _tracked(path: Path, repo: Path) -> bool:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "--error-unmatch", str(path.relative_to(repo))],
            capture_output=True,
            text=True,
        )
        return out.returncode == 0
    except (OSError, ValueError):
        return False


def scan_paths(paths: list[Path], repo: Path | None = None) -> list[str]:
    """Проверяет файлы и каталоги. Возвращает список проблем (пусто — всё чисто)."""
    findings: list[str] = []
    root = Path(repo) if repo else _guess_repo(paths[0] if paths else Path.cwd())
    for path in paths:
        targets = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
        for file in targets:
            if any(part in SKIP_DIRS for part in file.parts):
                continue
            name = file.name
            if SECRET_FILE.search(str(file).replace("\\", "/")) and name not in ALLOW_FILES:
                rel = _rel(file, root)
                if root and _tracked(file, root):
                    findings.append(f"{rel}: секретный файл попал в индекс git")
                continue
            if name in ALLOW_FILES or not _is_text(file):
                continue
            if file.stat().st_size > 2_000_000:
                continue
            try:
                raw = file.read_bytes()
            except OSError:
                continue
            if _is_binary(raw):
                continue
            findings.extend(scan_text(raw.decode("utf-8", errors="ignore"), _rel(file, root)))
    return findings


def scan_staged(repo: Path) -> list[str]:
    """Проверяет содержимое файлов из индекса git (то, что уйдёт в коммит)."""
    names = subprocess.run(
        ["git", "-C", str(repo), "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    findings: list[str] = []
    for name in names:
        if any(part in SKIP_DIRS for part in Path(name).parts):
            continue
        file_name = Path(name).name
        if SECRET_FILE.search(name.replace("\\", "/")) and file_name not in ALLOW_FILES:
            findings.append(f"{name}: секретный файл добавляется в git")
            continue
        if file_name in ALLOW_FILES or not _is_text(Path(name)):
            continue
        blob = subprocess.run(["git", "-C", str(repo), "show", f":{name}"], capture_output=True).stdout
        if not blob or len(blob) > 2_000_000 or _is_binary(blob):
            continue
        findings.extend(scan_text(blob.decode("utf-8", errors="ignore"), name))
    return findings


def _rel(path: Path, root: Path | None) -> str:
    try:
        return str(path.relative_to(root)) if root else str(path)
    except ValueError:
        return str(path)


def _guess_repo(start: Path) -> Path:
    current = start if start.is_dir() else start.parent
    for candidate in [current, *current.parents]:
        if (candidate / ".git").exists():
            return candidate
    return current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сканер секретов репозитория.")
    parser.add_argument("paths", nargs="*", type=Path, help="что проверять (по умолчанию — репозиторий)")
    parser.add_argument("--staged", action="store_true", help="проверить только файлы из индекса git")
    args = parser.parse_args(argv)

    repo = _guess_repo(args.paths[0] if args.paths else Path.cwd())
    findings = scan_staged(repo) if args.staged else scan_paths(args.paths or [repo], repo)

    if findings:
        print("Сканер секретов нашёл проблемы:\n", file=sys.stderr)
        for line in findings:
            print(f"  - {line}", file=sys.stderr)
        print("\nУберите секрет из файла, добавьте файл в .gitignore или вынесите значение в .env.", file=sys.stderr)
        return 1
    print("Сканер секретов: проблем не найдено.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
