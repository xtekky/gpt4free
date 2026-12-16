"""Loop guard between the g4f.space API worker and the pass server.

The worker marks each request it proxies to pass.g4f.space with
``x-g4f-pass-hop``. While the server handles such a request, the marker is
copied onto its own requests to g4f.space (a provider's ``backup_url`` such
as ``https://g4f.space/api/groq``). When the worker would proxy one of those
back to pass.g4f.space it answers 508 instead of looping until a timeout.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, MutableMapping, Optional
from urllib.parse import urlsplit

PASS_HOP_HEADER = "x-g4f-pass-hop"

_pass_hop: ContextVar[Optional[str]] = ContextVar("g4f_pass_hop", default=None)


def set_pass_hop(value: Optional[str]) -> Token[Optional[str]]:
    """Remember the incoming marker for the current request context."""
    return _pass_hop.set(value or None)


def reset_pass_hop(token: Token[Optional[str]]) -> None:
    _pass_hop.reset(token)


def _is_g4f_space(url: Any) -> bool:
    try:
        host = (urlsplit(str(url)).hostname or "").lower()
    except ValueError:
        return False
    return host == "g4f.space" or host.endswith(".g4f.space")


def add_pass_hop(url: Any, headers: Optional[MutableMapping[str, Any]]) -> Optional[MutableMapping[str, Any]]:
    """Add the marker to *headers* for a g4f.space *url*, when one is set.

    *headers* is changed in place when given; ``None`` becomes a new dict
    only when the marker is added. Returns the headers to send.
    """
    value = _pass_hop.get()
    if not value or not _is_g4f_space(url):
        return headers
    if headers is None:
        headers = {}
    headers[PASS_HOP_HEADER] = value
    return headers
