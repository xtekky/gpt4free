from __future__ import annotations

import re
import json
import logging

from typing import Any, AsyncGenerator, AsyncIterator, Collection, Iterator, Optional


def filter_markdown(
    text: Any,
    allowed_types: Optional[Collection[Optional[str]]] = None,
    default: Optional[str] = None,
) -> Optional[str]:
    """
    Parses code block from a string.

    Args:
        text (str): A string containing a code block.

    Returns:
        str: Parsed code block content, or default.
    """
    if not isinstance(text, str):
        return default
    start = text.find("```")
    if start == -1:
        return default
    first_nl = text.find("\n", start + 3)
    if first_nl == -1:
        return default
    tag = text[start + 3 : first_nl].strip("\r\n\t ")
    match_tag = tag if tag else None
    end = text.find("\n```", first_nl)
    if end != -1:
        code = text[first_nl + 1 : end]
        if code.endswith("\r"):
            code = code[:-1]
    else:
        code = text[first_nl + 1 :]
    if (
        allowed_types is None
        or match_tag in allowed_types
        or (not match_tag and ("" in allowed_types or None in allowed_types))
    ):
        return code
    return default


def filter_json(text: str) -> str:
    """
    Parses JSON code block from a string.

    Args:
        text (str): A string containing a JSON code block.

    Returns:
        dict: A dictionary parsed from the JSON code block.
    """
    stripped = text.strip("^\n ")
    code = filter_markdown(text, ["", "json"], stripped)
    return stripped if code is None else code


def find_stop(
    stop: Optional[list[str]], content: str, chunk: Optional[str] = None
) -> tuple[int, str, Optional[str]]:
    first = -1
    # A standalone media object is not text. In particular, never scan
    # its rendered markup or URL for a stop marker.
    if stop and isinstance(content, str):
        full_length = len(content)
        # Use the earliest stop sequence, not the first one in the list.
        for candidate in list(stop):
            position = content.find(candidate) if candidate else -1
            if position != -1 and (first == -1 or position < first):
                first = position
        if first != -1:
            content = content[:first]
        if chunk is not None and first != -1:
            chunk = str(chunk)
            # The chunk is the tail of the content: keep only the part that
            # lies before the stop sequence (it may have started in an
            # earlier chunk, in which case nothing of this chunk is kept).
            chunk_start = full_length - len(chunk)
            chunk = chunk[: max(0, first - chunk_start)]
    return first, content, chunk


def filter_none(**kwargs: Any) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


def safe_close(generator: Optional[Iterator[Any]]) -> None:
    """Sync twin of safe_aclose: close a provider generator deterministically.

    Without this, closing the client stream only abandoned the provider
    generator to the GC/finalizer, which may run after its event loop is
    gone. Lists/plain iterators have no close() and are left alone.
    """
    try:
        if generator:
            close = getattr(generator, "close", None)
            if close is not None:
                close()
    except Exception as e:
        logging.warning(f"Error while closing generator: {e}")


async def safe_aclose(generator: Optional[AsyncIterator[Any]]) -> None:
    try:
        if generator:
            aclose = getattr(generator, "aclose", None)
            if aclose is not None:
                await aclose()
    except Exception as e:
        logging.warning(f"Error while closing generator: {e}")


def merge_tool_calls(
    existing: Optional[list[dict[str, Any]]], new: Optional[list[Any]]
) -> list[dict[str, Any]]:
    """Merge streamed tool-call fragments into complete tool calls.

    Providers yield OpenAI style deltas: the first fragment of a call carries
    ``id``/``function.name``, later fragments only carry an ``index`` and more
    ``function.arguments``.  A fragment that repeats a known ``id`` together
    with a name replaces the call (cumulative providers); any other fragment
    with a new id or index starts a new call.
    """
    # Each merge produces a new snapshot. Do not rewrite earlier deltas.
    result = [dict(call) for call in existing or []]
    for fragment in new or []:
        if not isinstance(fragment, dict):
            continue
        fragment = dict(fragment)
        function = dict(fragment.get("function") or {})
        arguments = function.get("arguments")
        if arguments is not None and not isinstance(arguments, str):
            try:
                arguments = json.dumps(arguments)
            except (TypeError, ValueError):
                arguments = str(arguments)
        index, call_id, name = fragment.get("index"), fragment.get("id"), function.get("name")
        target: Optional[dict[str, Any]] = None
        for call in reversed(result):
            same_index = index is not None and call.get("index") == index
            same_id = call_id is not None and call.get("id") == call_id
            if same_id or (same_index and (not call_id or not call.get("id"))):
                target = call
                break
        if target is None or (call_id and name and target.get("id") == call_id
                              and (target.get("function") or {}).get("name")):
            function["arguments"] = arguments or ""
            fragment["function"] = function
            if target is not None:
                # Cumulative updates may omit the original index and type.
                target.update(fragment)
            else:
                result.append(fragment)
            continue
        target_function = dict(target.get("function") or {})
        if name and not target_function.get("name"):
            target_function["name"] = name
        if arguments:
            target_function["arguments"] = (target_function.get("arguments") or "") + arguments
        target["function"] = target_function
        for key in ("id", "index", "type"):
            if fragment.get(key) is not None and target.get(key) is None:
                target[key] = fragment[key]
    return result
