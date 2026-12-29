"""Optional conversation-export / usage-stats addon (``g4f[export]``).

Opt-in and disabled by default: nothing in g4f imports this module at
startup, nothing is recorded or exported automatically, and no network
or API key is involved. It only runs when a user explicitly invokes
``g4f export`` / ``g4f stats`` (see ``g4f/cli/export.py``) or imports it.

Input is the JSONL written by the existing opt-in request store
(``g4f.tools.request_store``, enabled per request with
``store_request=True`` or ``G4F_STORE_REQUESTS=1``): one record per
line with ``messages``, ``response``, ``model``, ``provider``,
``usage``, ``duration`` and optional ``error``. Plain conversation
JSON (a list of messages, or ``{"messages": [...]}``) is accepted too,
so exports from other tools can be converted.

Export formats: Markdown, plain text, JSON and standalone HTML
(standard library only, everything escaped). Usage stats aggregate
counts, errors, tokens and duration per provider/model. The only
optional dependency is ``rich``, used solely for
``g4f stats --format rich`` and imported lazily; without it that one
format raises :class:`ExportDependencyError` with the install hint
while text/JSON stats and all exports keep working.
"""

from __future__ import annotations

import datetime
import html
import importlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "INSTALL_HINT",
    "ExportDependencyError",
    "ExportError",
    "LoadResult",
    "default_input_dir",
    "export_records",
    "format_stats_rich",
    "format_stats_text",
    "is_available",
    "load_records",
    "record_messages",
    "usage_stats",
]

INSTALL_HINT = (
    "rich is not installed. Install the optional export extra with "
    "'pip install \"g4f[export]\"' (or 'pip install rich'), or use "
    "--format text / --format json. No API key is needed."
)

FORMATS = ("md", "txt", "json", "html")


class ExportError(RuntimeError):
    """No input records, unknown format, or unreadable input."""


class ExportDependencyError(ExportError):
    """rich (the optional ``g4f[export]`` dependency) is missing."""


@dataclass
class LoadResult:
    records: List[Dict[str, Any]] = field(default_factory=list)
    skipped: int = 0
    sources: List[str] = field(default_factory=list)


def is_available() -> bool:
    """True when rich (the ``g4f[export]`` extra) is importable."""
    try:
        importlib.import_module("rich")
    except ImportError:
        return False
    return True


def default_input_dir() -> Path:
    """The opt-in request store directory (``.requests`` in the cache dir)."""
    try:
        from .tools.request_store import store_dir

        return store_dir()
    except Exception:
        return Path.home() / ".g4f" / "cache" / ".requests"


def _as_record(value: Any) -> Optional[Dict[str, Any]]:
    if isinstance(value, dict):
        if isinstance(value.get("messages"), list):
            return value
        if "role" in value and "content" in value:
            return {"messages": [value]}
        return None
    if isinstance(value, list) and value and all(isinstance(m, dict) for m in value):
        return {"messages": value}
    return None


def _load_file(path: Path, result: LoadResult) -> None:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    data: Any = None
    if path.suffix != ".jsonl":
        try:
            data = json.loads(text)
        except ValueError:
            pass
    if data is None and path.suffix != ".jsonl" and "\n{" not in text:
        result.skipped += 1
        return
    if data is None:
        # Not splitlines(): the text can have other line separators (U+2028).
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            try:
                record = _as_record(json.loads(line))
            except ValueError:
                record = None
            if record is None:
                result.skipped += 1
            else:
                result.records.append(record)
    else:
        items = data if isinstance(data, list) and data and isinstance(data[0], dict) and "messages" in data[0] else [data]
        for item in items:
            record = _as_record(item)
            if record is None:
                result.skipped += 1
            else:
                result.records.append(record)
    result.sources.append(str(path))


def load_records(paths: Sequence[Path]) -> LoadResult:
    """Load records from files/directories (dirs: their ``*.jsonl`` files)."""
    result = LoadResult()
    for raw in paths:
        path = raw.expanduser()
        if path.is_dir():
            files = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json"))
            if not files:
                raise ExportError(f"No .jsonl/.json files in {path}")
            for file in files:
                _load_file(file, result)
        elif path.is_file():
            _load_file(path, result)
        else:
            raise ExportError(f"Input not found: {path}")
    return result


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif part.get("type") in ("image_url", "image", "input_image"):
                    parts.append("[image]")
                elif part.get("type"):
                    parts.append(f"[{part['type']}]")
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def record_messages(record: Dict[str, Any], include_reasoning: bool = True) -> List[Dict[str, str]]:
    """Normalized ``[{role, content}]`` for one record, response appended."""
    messages: List[Dict[str, str]] = []
    for message in record.get("messages") or []:
        if not isinstance(message, dict):
            continue
        text = _content_text(message.get("content"))
        reasoning = message.get("reasoning_content")
        if include_reasoning and isinstance(reasoning, str) and reasoning:
            text = f"{text}\n\n[reasoning]\n{reasoning}" if text else f"[reasoning]\n{reasoning}"
        messages.append({"role": str(message.get("role") or "user"), "content": text})
    response = record.get("response")
    if isinstance(response, dict):
        text = _content_text(response.get("content"))
        reasoning = response.get("reasoning_content")
        if include_reasoning and isinstance(reasoning, str) and reasoning:
            text = f"{text}\n\n[reasoning]\n{reasoning}" if text else f"[reasoning]\n{reasoning}"
        entry = {"role": str(response.get("role") or "assistant"), "content": text}
        if text and (not messages or messages[-1] != entry):
            messages.append(entry)
    return messages


def _title(record: Dict[str, Any], index: int) -> str:
    bits = [str(record[key]) for key in ("provider", "model") if record.get(key)]
    created = record.get("created")
    if isinstance(created, (int, float)):
        bits.append(datetime.datetime.fromtimestamp(created).strftime("%Y-%m-%d %H:%M"))
    return " · ".join(bits) if bits else f"Conversation {index + 1}"


def export_records(
    records: Sequence[Dict[str, Any]],
    format: str = "md",
    include_reasoning: bool = True,
) -> str:
    """Export records as Markdown, text, JSON or standalone HTML."""
    if format not in FORMATS:
        raise ExportError(f"Unknown format {format!r}, expected one of: {', '.join(FORMATS)}")
    if not records:
        raise ExportError("No records to export")
    conversations = [record_messages(r, include_reasoning) for r in records]
    if format == "json":
        return json.dumps(
            [
                {
                    "title": _title(record, i),
                    "provider": record.get("provider"),
                    "model": record.get("model"),
                    "created": record.get("created"),
                    "messages": messages,
                }
                for i, (record, messages) in enumerate(zip(records, conversations))
            ],
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    if format == "md":
        blocks: List[str] = []
        for i, (record, messages) in enumerate(zip(records, conversations)):
            lines = [f"# {_title(record, i)}", ""]
            for message in messages:
                lines += [f"## {message['role']}", "", message["content"], ""]
            blocks.append("\n".join(lines).rstrip())
        return "\n\n---\n\n".join(blocks) + "\n"
    if format == "txt":
        blocks = []
        for i, (record, messages) in enumerate(zip(records, conversations)):
            lines = [_title(record, i), "=" * len(_title(record, i)), ""]
            for message in messages:
                lines += [f"{message['role']}:", message["content"], ""]
            blocks.append("\n".join(lines).rstrip())
        return "\n\n".join(blocks) + "\n"
    # html: standalone, everything escaped, no external assets/scripts.
    sections: List[str] = []
    for i, (record, messages) in enumerate(zip(records, conversations)):
        parts = [f"<section><h1>{html.escape(_title(record, i))}</h1>"]
        for message in messages:
            role = html.escape(message["role"])
            body = html.escape(message["content"]).replace("\n", "<br>\n")
            parts.append(f'<div class="msg {role}"><h2>{role}</h2><p>{body}</p></div>')
        parts.append("</section>")
        sections.append("\n".join(parts))
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>g4f conversation export</title>"
        "<style>body{font-family:system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem}"
        ".msg{border:1px solid #8884;border-radius:.5rem;padding:.5rem 1rem;margin:1rem 0}"
        "h2{font-size:.85rem;text-transform:uppercase;opacity:.7}</style></head><body>\n"
        + "\n".join(sections)
        + "\n</body></html>\n"
    )


def _token_counts(usage: Any) -> Tuple[int, int, int, bool]:
    if not isinstance(usage, dict):
        return 0, 0, 0, False
    def pick(*keys: str) -> int:
        for key in keys:
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return int(value)
        return 0
    prompt = pick("prompt_tokens", "input_tokens")
    completion = pick("completion_tokens", "output_tokens")
    total = pick("total_tokens") or (prompt + completion)
    return prompt, completion, total, bool(prompt or completion or total)


def usage_stats(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate counts/errors/tokens/duration, overall and per provider/model."""
    records = list(records)
    by_provider: Dict[str, Dict[str, int]] = {}
    by_model: Dict[str, Dict[str, int]] = {}
    errors = 0
    prompt_tokens = completion_tokens = total_tokens = with_usage = 0
    durations: List[float] = []
    created_values: List[float] = []

    def bump(table: Dict[str, Dict[str, int]], key: Any, is_error: bool, tokens: int) -> None:
        name = str(key) if key else "(unknown)"
        row = table.setdefault(name, {"requests": 0, "errors": 0, "total_tokens": 0})
        row["requests"] += 1
        row["errors"] += int(is_error)
        row["total_tokens"] += tokens

    for record in records:
        is_error = bool(record.get("error"))
        errors += int(is_error)
        prompt, completion, total, has_usage = _token_counts(record.get("usage"))
        prompt_tokens += prompt
        completion_tokens += completion
        total_tokens += total
        with_usage += int(has_usage)
        bump(by_provider, record.get("provider"), is_error, total)
        bump(by_model, record.get("model"), is_error, total)
        duration = record.get("duration")
        if isinstance(duration, (int, float)):
            durations.append(float(duration))
        created = record.get("created")
        if isinstance(created, (int, float)):
            created_values.append(float(created))

    def iso(value: Optional[float]) -> Optional[str]:
        if value is None:
            return None
        return datetime.datetime.fromtimestamp(value).isoformat(timespec="seconds")

    return {
        "requests": len(records),
        "errors": errors,
        "first": iso(min(created_values) if created_values else None),
        "last": iso(max(created_values) if created_values else None),
        "tokens": {
            "prompt": prompt_tokens,
            "completion": completion_tokens,
            "total": total_tokens,
            "records_with_usage": with_usage,
        },
        "duration_seconds": {
            "total": round(sum(durations), 3),
            "average": round(sum(durations) / len(durations), 3) if durations else None,
            "records_with_duration": len(durations),
        },
        "by_provider": dict(sorted(by_provider.items())),
        "by_model": dict(sorted(by_model.items())),
    }


def _stats_lines(stats: Dict[str, Any]) -> List[str]:
    tokens = stats["tokens"]
    duration = stats["duration_seconds"]
    lines = [
        f"Requests: {stats['requests']} (errors: {stats['errors']})",
        f"Period: {stats['first'] or '-'} .. {stats['last'] or '-'}",
        f"Tokens: {tokens['total']} total "
        f"({tokens['prompt']} prompt + {tokens['completion']} completion, "
        f"from {tokens['records_with_usage']} records with usage)",
        f"Duration: {duration['total']}s total, "
        f"{duration['average'] if duration['average'] is not None else '-'}s average",
    ]
    for label, key in (("By provider", "by_provider"), ("By model", "by_model")):
        lines += ["", f"{label}:"]
        for name, row in stats[key].items():
            lines.append(
                f"  {name}: {row['requests']} requests, "
                f"{row['errors']} errors, {row['total_tokens']} tokens"
            )
    return lines


def format_stats_text(stats: Dict[str, Any]) -> str:
    return "\n".join(_stats_lines(stats)) + "\n"


def format_stats_rich(stats: Dict[str, Any]) -> str:
    """Stats as rich tables (the only part needing ``g4f[export]``)."""
    try:
        console_module = importlib.import_module("rich.console")
        table_module = importlib.import_module("rich.table")
    except ImportError as error:
        raise ExportDependencyError(INSTALL_HINT) from error
    buffer = io.StringIO()
    console = console_module.Console(file=buffer, width=100)
    tokens = stats["tokens"]
    console.print(
        f"Requests: {stats['requests']} (errors: {stats['errors']})  "
        f"Tokens: {tokens['total']}  Period: {stats['first'] or '-'} .. {stats['last'] or '-'}"
    )
    for label, key in (("By provider", "by_provider"), ("By model", "by_model")):
        table = table_module.Table(title=label)
        for column in ("Name", "Requests", "Errors", "Tokens"):
            table.add_column(column)
        for name, row in stats[key].items():
            table.add_row(name, str(row["requests"]), str(row["errors"]), str(row["total_tokens"]))
        console.print(table)
    return buffer.getvalue()
