"""Headroom integration.

This module integrates the optional `headroom-ai` package
(https://github.com/headroomlabs-ai/headroom) as a prompt-compression
plugin.

When the ``headroom`` Python package is installed, ``optimize_messages``
compresses OpenAI-style messages before they reach providers, reducing
input tokens. The integration is fail-open: if Headroom is unavailable or
compression fails, the original messages are left unchanged.

Environment variables:
    G4F_HEADROOM: Set to ``0``/``false``/``no``/``off`` to disable.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

from ..typing import Messages
from .. import debug

_AVAILABLE: Optional[bool] = None
_COMPRESS_FUNC = None  # type: Optional[Any]


def _detect() -> Tuple[bool, Any]:
    """Probe the environment for the headroom package."""
    global _AVAILABLE, _COMPRESS_FUNC
    if _AVAILABLE is not None:
        return _AVAILABLE, _COMPRESS_FUNC

    if os.environ.get("G4F_HEADROOM", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        _AVAILABLE = False
        _COMPRESS_FUNC = None
        return _AVAILABLE, _COMPRESS_FUNC

    try:
        from headroom import compress  # type: ignore

        _COMPRESS_FUNC = compress
        _AVAILABLE = True
    except Exception:
        _AVAILABLE = False
        _COMPRESS_FUNC = None

    return _AVAILABLE, _COMPRESS_FUNC


def is_available() -> bool:
    """Return ``True`` when the headroom package is importable."""
    available, _ = _detect()
    return bool(available)


def optimize_messages(
    messages: Messages,
    model: Optional[str] = None,
    tools: Any = None,
) -> Tuple[int, Dict[str, str]]:
    """Compress prompt messages in place using Headroom.

    Mutates ``messages`` and returns ``(saved_tokens, logs)``. When
    Headroom is not installed or disabled, returns ``(0, {})``.
    """
    if not messages:
        return 0, {}

    available, compress_func = _detect()
    if not available or compress_func is None:
        return 0, {}

    try:
        kwargs: Dict[str, Any] = {}
        if model:
            kwargs["model"] = model
        # Headroom compress() accepts OpenAI-style message dicts.
        result = compress_func(messages, **kwargs)
        new_messages = getattr(result, "messages", None)
        saved_tokens = getattr(result, "tokens_saved", 0)

        if isinstance(new_messages, list) and new_messages:
            messages[:] = new_messages

        if not isinstance(saved_tokens, int):
            try:
                saved_tokens = int(saved_tokens)
            except Exception:
                saved_tokens = 0

        if saved_tokens > 0:
            return saved_tokens, {
                "headroom": f"Headroom saved ~{saved_tokens} tokens"
            }
        return 0, {}
    except Exception as exc:
        debug.error("Headroom compression failed:", exc)
        return 0, {}


__all__ = [
    "is_available",
    "optimize_messages",
]
