"""Transcript export (English source; Russian columns join when translation lands)."""

from __future__ import annotations

import json

from churchtranslate.contracts import FinalTranscriptSegment, ThoughtTranslation, TranslationStatus

FAILED_MARK = "[перевод не выполнен — английский текст]"


def _ts(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def _ru(t: ThoughtTranslation) -> str:
    if t.status == TranslationStatus.TRANSLATED and t.effective_ru:
        return t.effective_ru  # operator corrections win; the model's original stays in history
    return f"{FAILED_MARK} {t.en_text}"  # never silently missing


def export_translation(thoughts: list[ThoughtTranslation], fmt: str, bilingual: bool) -> tuple[str, str]:
    def body(t: ThoughtTranslation) -> str:
        return f"{_ru(t)}\n{t.en_text}" if bilingual else _ru(t)

    if fmt == "txt":
        sep = "\n\n" if bilingual else " "
        return sep.join(body(t) for t in thoughts) + "\n", "text/plain; charset=utf-8"
    if fmt == "srt":
        lines = [f"{i}\n{_ts(t.start_s, ',')} --> {_ts(t.end_s, ',')}\n{body(t)}\n" for i, t in enumerate(thoughts, 1)]
        return "\n".join(lines), "application/x-subrip; charset=utf-8"
    if fmt == "vtt":
        cues = [f"{_ts(t.start_s, '.')} --> {_ts(t.end_s, '.')}\n{body(t)}\n" for t in thoughts]
        return "WEBVTT\n\n" + "\n".join(cues), "text/vtt; charset=utf-8"
    raise ValueError(fmt)


def export_session(
    segs: list[FinalTranscriptSegment],
    fmt: str,
    thoughts: list[ThoughtTranslation] | None = None,
    lang: str = "en",
) -> tuple[str, str]:
    if fmt == "json":
        data = {"english": [s.model_dump(mode="json") for s in segs],
                "translations": [t.model_dump(mode="json") for t in thoughts or []]}  # fmt: skip
        return json.dumps(data, ensure_ascii=False, indent=2), "application/json"
    if lang in ("ru", "both"):
        return export_translation(thoughts or [], fmt, bilingual=lang == "both")
    if fmt == "txt":
        parts: list[str] = []
        for s in segs:
            if s.paragraph_start and parts:
                parts.append("\n\n")
            elif parts:
                parts.append(" ")
            parts.append(s.effective_text)
        return "".join(parts) + "\n", "text/plain; charset=utf-8"
    if fmt == "srt":
        lines = [
            f"{i}\n{_ts(s.start_s, ',')} --> {_ts(s.end_s, ',')}\n{s.effective_text}\n" for i, s in enumerate(segs, 1)
        ]
        return "\n".join(lines), "application/x-subrip; charset=utf-8"
    if fmt == "vtt":
        cues = [f"{_ts(s.start_s, '.')} --> {_ts(s.end_s, '.')}\n{s.effective_text}\n" for s in segs]
        return "WEBVTT\n\n" + "\n".join(cues), "text/vtt; charset=utf-8"
    raise ValueError(fmt)
