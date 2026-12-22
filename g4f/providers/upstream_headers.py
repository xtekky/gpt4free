"""Upstream response headers passed on to API responses.

Providers built on OpenaiTemplate yield the upstream's informational headers
(rate limits, request ids, processing time) as a HeadersResponse; the client
stores them on the completion as ``_headers``. :func:`upstream_headers` turns
that into headers for the API response.
"""

from __future__ import annotations

from typing import Any, Dict

#: Never forwarded: they describe the upstream connection, not this response,
#: or would set state (cookies) on the API's origin.
_BLOCKED = {
    "connection", "keep-alive", "transfer-encoding", "content-length",
    "content-encoding", "content-type", "set-cookie", "server", "date",
    "x-forwarded-for", "x-real-ip",
}

#: Prefixes / names an upstream uses for information a client can act on.
FORWARDED_PREFIXES = ("x-", "openai-", "anthropic-")
FORWARDED_NAMES = {"request-id", "retry-after", "retry-after-ms"}


def is_forwarded(name: str) -> bool:
    lower = name.lower()
    if lower in _BLOCKED or lower.startswith("access-control-"):
        return False
    return lower in FORWARDED_NAMES or lower.startswith(FORWARDED_PREFIXES)


def upstream_headers(obj: Any) -> Dict[str, str]:
    """Latin-1-safe forwarded headers from an object's ``_headers``."""
    source = getattr(obj, "_headers", None)
    if source is None:
        return {}
    items = source.get_dict() if hasattr(source, "get_dict") else dict(source)
    headers = {}
    for key, value in items.items():
        if value is None or not is_forwarded(str(key)):
            continue
        key = str(key).encode("latin-1", "ignore").decode("latin-1")
        headers[key] = str(value).encode("latin-1", "ignore").decode("latin-1")
    return headers
