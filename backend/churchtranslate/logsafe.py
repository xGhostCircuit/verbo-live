"""Redact secrets from every log record (operator tokens in URLs, auth headers)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

_PATTERNS = [
    (re.compile(r"(token=)[A-Za-z0-9_\-]+"), r"\1[REDACTED]"),
    (re.compile(r"(x-operator-token['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9_\-]+", re.I), r"\1[REDACTED]"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{40,}={0,2}"), "[REDACTED-TUNNEL-TOKEN]"),  # Cloudflare tunnel token (base64 JSON)
]


def redact(text: str) -> str:
    for pat, repl in _PATTERNS:
        text = pat.sub(repl, text)
    return text


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        clean = redact(msg)
        if clean != msg:
            record.msg, record.args = clean, ()
        return True


def install() -> None:
    """Attach to the loggers that can see request URLs (uvicorn) and to the root logger."""
    f = RedactingFilter()
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        lg = logging.getLogger(name)
        if not any(isinstance(x, RedactingFilter) for x in lg.filters):
            lg.addFilter(f)


LOG_BYTES, LOG_FILES = 5 * 2**20, 5  # at most ~30 MB of logs, oldest dropped


def file_log(folder: Path) -> Path:
    """Write the app's log to <folder>/churchtranslate.log (rotating), secrets removed, for after-service diagnosis.
    Request lines (every phone's audio fetch) are left out; warnings and errors from the web server are kept."""
    from logging.handlers import RotatingFileHandler  # noqa: PLC0415

    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "churchtranslate.log"
    root = logging.getLogger()
    if any(isinstance(h, RotatingFileHandler) and Path(h.baseFilename) == path for h in root.handlers):
        return path
    h = RotatingFileHandler(path, maxBytes=LOG_BYTES, backupCount=LOG_FILES, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    h.addFilter(RedactingFilter())  # on the handler: also covers records propagated from child loggers
    h.setLevel(logging.INFO)
    root.addHandler(h)
    logging.getLogger("uvicorn.error").addHandler(h)  # uvicorn's loggers do not propagate to the root
    return path
