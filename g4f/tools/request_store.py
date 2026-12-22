"""Opt-in storage of chat requests and their responses.

Off by default. Turn it on for one request with ``store_request=True`` (the
GUI's "Store requests" setting sends it), or for every request with the
environment variable ``G4F_STORE_REQUESTS=1``.

Each finished request becomes one JSON line in
``<cookies dir>/.requests/YYYY-MM-DD.jsonl``. A record holds the request
(model, provider, messages, tools and sampling parameters) and the answer
(text, reasoning, tool calls, finish reason, usage or error), in the
OpenAI chat format, so the files can be replayed for debugging or turned into
a fine-tuning set directly.

API keys, cookies, headers and other credentials are never written: only the
fields in ``_REQUEST_FIELDS`` are kept, and the messages are stored as sent.
The files are private data: they stay on this machine.
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .. import debug
from ..cookies import get_cache_path
from ..providers.response import (
    FinishReason,
    ProviderInfo,
    Reasoning,
    ToolCalls,
    Usage,
)

ENV_FLAG = "G4F_STORE_REQUESTS"

# Request fields worth keeping. Everything else (api_key, cookies, headers,
# base_url with credentials, proxy, ...) is dropped.
_REQUEST_FIELDS = (
    "tools",
    "tool_choice",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "response_format",
    "stop",
    "seed",
    "stream",
    "web_search",
    "conversation_id",
)

_lock = threading.Lock()


def store_dir() -> Path:
    return Path(get_cache_path(".requests"))


def enabled_by_env() -> bool:
    return os.environ.get(ENV_FLAG, "").strip().lower() in ("1", "true", "yes", "on")


class RequestRecord:
    """Collects one request's answer while it streams, then writes it."""

    def __init__(self, provider: Any, model: str, messages: Any, kwargs: Dict[str, Any]) -> None:
        self.started = time.time()
        self.data: Dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "created": int(self.started),
            "provider": getattr(provider, "__name__", str(provider)),
            "model": model,
            "messages": _plain(messages),
        }
        for key in _REQUEST_FIELDS:
            if kwargs.get(key) is not None:
                self.data[key] = _plain(kwargs[key])
        self.text: List[str] = []
        self.reasoning: List[str] = []
        self.tool_calls: List[Any] = []
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.done = False

    @classmethod
    def start(cls, provider: Any, model: str, messages: Any,
              kwargs: Dict[str, Any]) -> Optional["RequestRecord"]:
        """Pop ``store_request`` from kwargs; return a record when storing."""
        wanted = kwargs.pop("store_request", None)
        if not (wanted or (wanted is None and enabled_by_env())):
            return None
        try:
            return cls(provider, model, messages, kwargs)
        except Exception as error:  # never break the request for this
            debug.log(f"Request store: {error}")
            return None

    def add(self, chunk: Any) -> None:
        try:
            if isinstance(chunk, str):
                self.text.append(chunk)
            elif isinstance(chunk, Reasoning):
                if chunk.token:
                    self.reasoning.append(chunk.token)
            elif isinstance(chunk, ToolCalls):
                self.tool_calls.extend(_plain(chunk.list))
            elif isinstance(chunk, FinishReason):
                self.finish_reason = chunk.reason
            elif isinstance(chunk, Usage):
                self.usage = chunk.get_dict()
            elif isinstance(chunk, ProviderInfo):
                self.data["provider"] = getattr(chunk, "name", self.data["provider"])
                self.data["model"] = getattr(chunk, "model", None) or self.data["model"]
        except Exception:
            pass

    def finish(self, error: Optional[BaseException] = None) -> None:
        if self.done:
            return
        self.done = True
        message: Dict[str, Any] = {"role": "assistant", "content": "".join(self.text)}
        if self.reasoning:
            message["reasoning_content"] = "".join(self.reasoning)
        if self.tool_calls:
            message["tool_calls"] = self.tool_calls
        self.data["response"] = message
        if self.finish_reason:
            self.data["finish_reason"] = self.finish_reason
        if self.usage:
            self.data["usage"] = self.usage
        if error is not None:
            self.data["error"] = {"type": type(error).__name__, "message": str(error)}
        self.data["duration"] = round(time.time() - self.started, 3)
        try:
            folder = store_dir()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{datetime.date.today()}.jsonl"
            line = json.dumps(self.data, ensure_ascii=False, default=str)
            with _lock, path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as write_error:
            debug.log(f"Request store: failed to write: {write_error}")


def _plain(value: Any) -> Any:
    """JSON-safe deep copy (drops bytes/images, keeps text)."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (bytes, bytearray)):
        return f"<{len(value)} bytes>"
    if hasattr(value, "get_dict"):
        try:
            return _plain(value.get_dict())
        except Exception:
            pass
    try:
        return copy.deepcopy(str(value))
    except Exception:
        return None
