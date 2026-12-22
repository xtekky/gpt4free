"""Respect upstream ``Retry-After`` and avoid re-sending failing requests.

* :func:`parse_retry_after` reads ``Retry-After`` (seconds or an HTTP date)
  and ``retry-after-ms`` from any case-insensitive header mapping (aiohttp,
  requests, curl_cffi). :func:`g4f.requests.raise_for_status` stores the
  result on the raised error as ``retry_after``.
* :class:`FailedRequests` remembers recently failed requests. Sending the
  identical request again (same provider, model, messages, tools and key)
  before the upstream's ``Retry-After`` has passed fails fast with the same
  error instead of hitting the upstream again. Errors without a
  ``Retry-After`` that will fail the same way again (auth, unknown model,
  4xx) are remembered for :attr:`FailedRequests.DEFAULT_TTL` seconds, which
  stops tight client retry loops. Set ``G4F_RETRY_FAILED_REQUESTS=1`` to
  turn this off.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

from .. import debug
from ..errors import (
    MissingAuthError,
    ModelNotFoundError,
    PaymentRequiredError,
    RateLimitError,
    ResponseStatusError,
)

#: Upper bound for a cooldown taken from Retry-After (quota resets can point
#: at midnight; longer values are treated as this).
MAX_RETRY_AFTER = 86400.0


def parse_retry_after(headers: Any) -> Optional[float]:
    """Seconds to wait from ``retry-after-ms`` / ``Retry-After``, or None."""
    if not headers:
        return None
    try:
        millis = headers.get("retry-after-ms")
        if millis:
            return _clamp(float(millis) / 1000)
        value = headers.get("retry-after")
    except (AttributeError, TypeError, ValueError):
        return None
    if value is None:
        return None
    value = str(value).strip()
    try:
        return _clamp(float(value))
    except ValueError:
        pass
    try:
        # Deferred: email is only needed for HTTP-date values, and this
        # module is imported by ``import g4f``.
        import email.utils

        when = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    return _clamp(when.timestamp() - time.time())


def _clamp(seconds: float) -> Optional[float]:
    if math.isnan(seconds):
        return None
    return min(max(seconds, 0.0), MAX_RETRY_AFTER)


def retry_after_of(error: BaseException) -> Optional[float]:
    """The ``retry_after`` an error carries, if any."""
    value = getattr(error, "retry_after", None)
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def retry_after_header(error: BaseException) -> Optional[str]:
    """``Retry-After`` header value (whole seconds) for an API error response."""
    seconds = retry_after_of(error)
    if seconds is None:
        return None
    return str(max(1, math.ceil(seconds)))


class FailedRequests:
    """Recently failed requests, keyed by a hash of the request."""

    #: Seconds an error without Retry-After is remembered.
    DEFAULT_TTL: float = 10.0
    MAX_ENTRIES: int = 1024
    _entries: Dict[str, Tuple[float, float, BaseException]] = {}
    _lock = threading.Lock()

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("G4F_RETRY_FAILED_REQUESTS", "").lower() not in ("1", "true", "yes")

    @staticmethod
    def key(provider: Any, model: Optional[str], messages: Any, kwargs: Dict[str, Any]) -> str:
        name = getattr(provider, "__name__", str(provider))
        parts = {
            "provider": name,
            "model": model,
            "messages": messages,
            "tools": kwargs.get("tools"),
            "api_key": kwargs.get("api_key"),
            "base_url": kwargs.get("base_url"),
        }
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()

    @classmethod
    def ttl_for(cls, error: BaseException) -> Optional[float]:
        """How long *error* predicts the same request keeps failing, or None."""
        retry_after = retry_after_of(error)
        if retry_after is not None:
            return retry_after
        if isinstance(error, (MissingAuthError, ModelNotFoundError,
                              PaymentRequiredError, RateLimitError)):
            return cls.DEFAULT_TTL
        if isinstance(error, ResponseStatusError):
            status = _status_of(error)
            # 4xx: the request itself is the problem. 5xx may be transient.
            if status is not None and 400 <= status < 500:
                return cls.DEFAULT_TTL
        return None

    @classmethod
    def record(cls, key: str, error: BaseException) -> None:
        if not cls.enabled():
            return
        ttl = cls.ttl_for(error)
        if not ttl:
            return
        now = time.time()
        with cls._lock:
            if len(cls._entries) >= cls.MAX_ENTRIES:
                for stale in [k for k, (until, _, _) in cls._entries.items() if until <= now]:
                    del cls._entries[stale]
                while len(cls._entries) >= cls.MAX_ENTRIES:
                    del cls._entries[next(iter(cls._entries))]
            cls._entries[key] = (now + ttl, now, error)

    @classmethod
    def check(cls, key: str) -> None:
        """Raise the remembered error if this request failed recently."""
        if not cls.enabled():
            return
        now = time.time()
        with cls._lock:
            entry = cls._entries.get(key)
            if entry is None:
                return
            until, failed_at, error = entry
            if until <= now:
                del cls._entries[key]
                return
        remaining = until - now
        debug.log(
            f"Not re-sending a request that failed {now - failed_at:.0f}s ago "
            f"(retry in {remaining:.0f}s): {error}"
        )
        raise _repeat(error, remaining)

    @classmethod
    def clear(cls) -> None:
        with cls._lock:
            cls._entries.clear()


def _status_of(error: BaseException) -> Optional[int]:
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    text = str(error)
    if text.startswith("Response "):
        try:
            return int(text.split()[1].rstrip(":"))
        except (IndexError, ValueError):
            return None
    return None


def _repeat(error: BaseException, remaining: float) -> BaseException:
    """A fresh copy of *error* (so tracebacks don't pile up on one object)."""
    message = f"{error} (identical request failed recently; retry in {math.ceil(remaining)}s)"
    try:
        copy = type(error)(message)
    except Exception:
        return error
    for name, value in vars(error).items():
        setattr(copy, name, value)
    setattr(copy, "retry_after", remaining)
    return copy
