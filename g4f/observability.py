from __future__ import annotations

"""Lightweight in-process tracing for provider attempts and sandbox runs.

This complements :mod:`g4f.tracing` (optional Langfuse export of chat
requests) with a dependency-free, always-available event buffer that the
health endpoints (``g4f.api.health_routes``) can expose for dashboards:
what ran, how long it took, and whether it failed.

Events are metadata only.  Callers must never pass prompts, commands,
file contents or credentials; as a second line of defence attribute keys
that look secret-bearing are dropped and string values are truncated.

Usage::

    with span("provider", "Pollinations"):
        ...  # records ok/latency, or the exception type on failure

    async with aspan("sandbox", "shell_execute"):
        ...

    record_event("provider", "Pollinations", ok=True, latency=0.42)

Disable with ``G4F_DISABLE_TRACING=1``.  Buffer size (events kept, oldest
dropped first) via ``G4F_TRACE_BUFFER`` (default 500, max 10000).
"""

import logging
import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

#: Event kinds understood by the health endpoints / dashboards.
KINDS = ("provider", "sandbox", "http", "tool")

_SECRET_HINTS = (
    "secret", "token", "api_key", "apikey", "authorization", "auth",
    "cookie", "credential", "password", "session", "prompt", "command",
    "content", "body",
)
_MAX_VALUE_LEN = 200


def _disabled() -> bool:
    return os.environ.get("G4F_DISABLE_TRACING", "").lower() in ("1", "true")


def _buffer_size() -> int:
    try:
        return min(10000, max(10, int(os.environ.get("G4F_TRACE_BUFFER", "500"))))
    except ValueError:
        return 500


def _sanitize(attrs: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {}
    for key, value in (attrs or {}).items():
        lowered = str(key).lower()
        if any(hint in lowered for hint in _SECRET_HINTS):
            continue
        if isinstance(value, str):
            value = value[:_MAX_VALUE_LEN]
        elif not isinstance(value, (int, float, bool, type(None))):
            value = str(value)[:_MAX_VALUE_LEN]
        clean[str(key)] = value
    return clean


class TraceBuffer:
    """Thread-safe ring buffer of trace events (newest last)."""

    _events: "deque[Dict[str, Any]]" = deque(maxlen=_buffer_size())
    _lock = threading.Lock()
    _seq = 0

    @classmethod
    def record(cls, kind: str, name: str, ok: bool = True,
               latency: Optional[float] = None, error: Optional[str] = None,
               attrs: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Append one event; *latency* in seconds.  Returns the event."""
        if _disabled() or not name:
            return None
        with cls._lock:
            # Honour a changed G4F_TRACE_BUFFER without a restart.
            if cls._events.maxlen != _buffer_size():
                cls._events = deque(cls._events, maxlen=_buffer_size())
            cls._seq += 1
            event = {
                "seq": cls._seq,
                "ts": time.time(),
                "kind": kind if kind in KINDS else "tool",
                "name": str(name)[:_MAX_VALUE_LEN],
                "ok": bool(ok),
                "latency_ms": None if latency is None else round(latency * 1000.0, 2),
                "error": None if error is None else str(error)[:_MAX_VALUE_LEN],
                "attrs": _sanitize(attrs),
            }
            cls._events.append(event)
        logger.debug(
            "trace %s %s ok=%s latency_ms=%s error=%s",
            event["kind"], event["name"], event["ok"],
            event["latency_ms"], event["error"],
        )
        return event

    @classmethod
    def snapshot(cls, limit: int = 100,
                 kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """Most recent events (newest first), optionally filtered by kind."""
        with cls._lock:
            events = list(cls._events)
        if kind:
            events = [e for e in events if e["kind"] == kind]
        return list(reversed(events[-max(1, limit):]))

    @classmethod
    def summary(cls) -> Dict[str, Dict[str, Any]]:
        """Per ``kind:name`` aggregates: count, errors, avg/max latency."""
        with cls._lock:
            events = list(cls._events)
        out: Dict[str, Dict[str, Any]] = {}
        for event in events:
            key = f"{event['kind']}:{event['name']}"
            entry = out.setdefault(key, {
                "kind": event["kind"], "name": event["name"], "count": 0,
                "errors": 0, "latency_ms_avg": None, "latency_ms_max": None,
                "last_ts": None, "last_ok": None,
            })
            entry["count"] += 1
            entry["errors"] += 0 if event["ok"] else 1
            entry["last_ts"] = event["ts"]
            entry["last_ok"] = event["ok"]
            if event["latency_ms"] is not None:
                prev = entry["latency_ms_avg"]
                timed = entry.get("_timed", 0) + 1
                entry["_timed"] = timed
                entry["latency_ms_avg"] = round(
                    event["latency_ms"] if prev is None
                    else prev + (event["latency_ms"] - prev) / timed, 2)
                entry["latency_ms_max"] = max(
                    event["latency_ms"], entry["latency_ms_max"] or 0.0)
        for entry in out.values():
            entry.pop("_timed", None)
        return out

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._events.clear()
            cls._seq = 0


def record_event(kind: str, name: str, ok: bool = True,
                 latency: Optional[float] = None, error: Optional[str] = None,
                 attrs: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    return TraceBuffer.record(kind, name, ok=ok, latency=latency,
                              error=error, attrs=attrs)


@contextmanager
def span(kind: str, name: str,
         attrs: Optional[Dict[str, Any]] = None) -> Iterator[None]:
    """Time a block; record success, or the exception type on failure."""
    started = time.monotonic()
    logger.debug("trace start %s %s", kind, name)
    try:
        yield
    except BaseException as exc:
        record_event(kind, name, ok=False, latency=time.monotonic() - started,
                     error=type(exc).__name__, attrs=attrs)
        raise
    record_event(kind, name, ok=True, latency=time.monotonic() - started,
                 attrs=attrs)


@asynccontextmanager
async def aspan(kind: str, name: str,
                attrs: Optional[Dict[str, Any]] = None) -> AsyncIterator[None]:
    """Async variant of :func:`span` (provider attempts, sandbox runs)."""
    started = time.monotonic()
    logger.debug("trace start %s %s", kind, name)
    try:
        yield
    except BaseException as exc:
        record_event(kind, name, ok=False, latency=time.monotonic() - started,
                     error=type(exc).__name__, attrs=attrs)
        raise
    record_event(kind, name, ok=True, latency=time.monotonic() - started,
                 attrs=attrs)
