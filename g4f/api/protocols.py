"""Protocol translation between the four public LLM wire formats and g4f.

g4f internally speaks OpenAI *Chat Completions*.  This module converts
requests and (streaming) responses for:

* Anthropic Messages      (/v1/messages)
* OpenAI Responses        (/v1/responses)
* Gemini generateContent  (/v1beta/models/{model}:generateContent)

The helpers are pure functions / small state machines without I/O so they
can be unit-tested in isolation and reused by any transport.

Design goals:

* Native streaming - every protocol emits its own native SSE event
  sequence (message_start / content_block_delta ..., response.* events,
  Gemini GenerateContentResponse chunks) instead of leaking OpenAI chunks.
* Tool use - tool definitions, tool calls and tool results are translated
  in both directions, including incremental argument streaming.
* Interleaved thinking - reasoning deltas that arrive between text or tool
  calls open new thinking / reasoning blocks in order.
"""

from __future__ import annotations

import json
import secrets
import time
from collections import OrderedDict
from typing import Any, Iterable, Iterator, Optional, cast

__all__ = [
    "normalize_chunk",
    "normalize_completion",
    "estimate_tokens",
    # Anthropic
    "anthropic_request_to_chat",
    "AnthropicStreamEncoder",
    "chat_completion_to_anthropic",
    "anthropic_error",
    # Responses
    "responses_request_to_chat",
    "ResponsesStreamEncoder",
    "chat_completion_to_responses",
    "ResponseStore",
    # Gemini
    "gemini_request_to_chat",
    "GeminiStreamEncoder",
    "chat_completion_to_gemini",
    "gemini_error",
]

_THINK_MARKERS = {"<think>", "</think>"}


# --------------------------------------------------------------------------- #
# Generic helpers                                                             #
# --------------------------------------------------------------------------- #

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _new_id(prefix: str, length: int = 24) -> str:
    return f"{prefix}{secrets.token_hex(length // 2)}"


def _dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)


def _json_arguments(arguments: Any) -> str:
    if arguments is None:
        return "{}"
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(arguments)


def _parse_arguments(arguments: Any) -> Any:
    if isinstance(arguments, dict):
        return arguments
    if not arguments:
        return {}
    try:
        value = json.loads(arguments)
    except (TypeError, ValueError):
        return {"_raw": arguments}
    return value if isinstance(value, dict) else {"value": value}


def estimate_tokens(value: Any) -> int:
    """Cheap, dependency-free token estimate (~4 characters per token)."""
    if value is None:
        return 0
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            value = str(value)
    return max(1, (len(value) + 3) // 4) if value else 0


def _text_from_blocks(content: Any) -> str:
    """Flatten text-ish content blocks (any protocol) into a string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if text is None and isinstance(block.get("content"), (str, list)):
                text = _text_from_blocks(block.get("content"))
            if text is None and "output" in block:
                text = block["output"] if isinstance(block["output"], str) else _dumps(block["output"])
            if text:
                parts.append(str(text))
    return "\n".join(parts)


def _simplify_content(parts: list[Any]) -> Any:
    """Collapse a list of OpenAI content parts to a string when text-only."""
    if not parts:
        return ""
    if all(p.get("type") == "text" for p in parts):
        return "\n".join(p.get("text", "") for p in parts)
    return parts


def _usage_numbers(usage: Any) -> tuple[Any, ...]:
    prompt = _get(usage, "prompt_tokens", 0) or _get(usage, "input_tokens", 0) or 0
    completion = _get(usage, "completion_tokens", 0) or _get(usage, "output_tokens", 0) or 0
    details = _get(usage, "completion_tokens_details")
    reasoning = _get(details, "reasoning_tokens", 0) or 0
    try:
        return int(prompt), int(completion), int(reasoning)
    except (TypeError, ValueError):
        return 0, 0, 0


# --------------------------------------------------------------------------- #
# Normalisation of g4f outputs                                                #
# --------------------------------------------------------------------------- #

def _normalize_tool_call(tool_call: Any, position: int) -> dict[str, Any]:
    function = _get(tool_call, "function") or {}
    index = _get(tool_call, "index")
    arguments = _get(function, "arguments", "")
    return {
        "index": index if isinstance(index, int) else position,
        "id": _get(tool_call, "id"),
        "name": _get(function, "name"),
        "arguments": "" if arguments in (None, "") else _json_arguments(arguments),
    }


def is_normalized(chunk: Any) -> bool:
    return isinstance(chunk, dict) and "tool_calls" in chunk and "text" in chunk and "choices" not in chunk


def normalize_chunk(chunk: Any) -> dict[str, Any]:
    """Turn a g4f ChatCompletionChunk (object or dict) into a flat dict.

    Returns {"text", "reasoning", "tool_calls", "finish_reason", "usage",
    "model"}.  Missing values are None / empty.
    """
    if is_normalized(chunk):
        return cast(dict[str, Any], chunk)
    out = {
        "text": None,
        "reasoning": None,
        "tool_calls": [],
        "finish_reason": None,
        "usage": _get(chunk, "usage"),
        "model": _get(chunk, "model"),
    }
    choices = _get(chunk, "choices") or []
    if not choices:
        return out
    choice = choices[0]
    delta = _get(choice, "delta") or _get(choice, "message") or {}
    content = _get(delta, "content")
    if content is not None and not isinstance(content, str):
        content = str(content)
    out["text"] = content or None
    reasoning = _get(delta, "reasoning")
    if reasoning is None:
        reasoning = _get(delta, "reasoning_content")
    if reasoning is not None:
        reasoning = str(reasoning)
        if reasoning.strip() in _THINK_MARKERS:
            reasoning = None
    out["reasoning"] = reasoning or None
    out["tool_calls"] = [
        _normalize_tool_call(tc, i) for i, tc in enumerate(_get(delta, "tool_calls") or [])
    ]
    out["finish_reason"] = _get(choice, "finish_reason")
    return out


def normalize_completion(result: Any) -> dict[str, Any]:
    """Normalise a non-streaming g4f ChatCompletion."""
    choices = _get(result, "choices") or []
    message = _get(choices[0], "message") if choices else {}
    content = _get(message, "content")
    if content is not None and not isinstance(content, str):
        content = str(content)
    reasoning = _get(message, "reasoning")
    if reasoning is None:
        reasoning = _get(message, "reasoning_content")
    if reasoning is not None:
        reasoning = str(reasoning)
        for marker in _THINK_MARKERS:
            reasoning = reasoning.replace(marker, "")
    tool_calls = [
        _normalize_tool_call(tc, i) for i, tc in enumerate(_get(message, "tool_calls") or [])
    ]
    for tc in tool_calls:
        tc["id"] = tc["id"] or _new_id("call_")
        tc["name"] = tc["name"] or ""
    return {
        "id": _get(result, "id"),
        "model": _get(result, "model"),
        "text": content or "",
        "reasoning": reasoning.strip() if reasoning else "",
        "tool_calls": tool_calls,
        "finish_reason": _get(choices[0], "finish_reason") if choices else None,
        "usage": _get(result, "usage"),
    }


class _ToolCallAccumulator:
    """Merges streamed tool-call fragments by index/id.

    Providers either emit complete tool calls in one chunk or OpenAI-style
    fragments (first fragment carries id/name, the rest only arguments).
    feed() yields (event, call) tuples where event is "start" (new call) or
    "delta" (call["delta"] holds the new argument text).

    The clients read one call at a time, so when a model writes several at
    once the later ones wait until the first is complete. flush() returns
    what is still waiting.
    """

    def __init__(self) -> None:
        self.calls: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._by_index: dict[Any, str] = {}
        self._current: Optional[str] = None
        self._waiting: list[str] = []

    def _is_complete(self, key: Optional[str]) -> bool:
        if key is None:
            return True
        try:
            json.loads(self.calls[key]["arguments"])
        except ValueError:
            return False
        return True

    def _release(self, all_calls: bool = False) -> Iterator[tuple[Any, ...]]:
        while self._waiting and (all_calls or self._is_complete(self._current)):
            self._current = self._waiting.pop(0)
            call = self.calls[self._current]
            yield "start", call
            if call["arguments"]:
                yield "delta", {**call, "delta": call["arguments"]}

    def flush(self) -> Iterator[tuple[Any, ...]]:
        yield from self._release(all_calls=True)
        self._current = None

    def feed(self, tool_calls: Iterable[dict[str, Any]]) -> Iterator[tuple[Any, ...]]:
        for tc in tool_calls:
            key = None
            if tc.get("id") and tc["id"] in self.calls:
                key = tc["id"]
            elif not tc.get("id") and tc.get("index") in self._by_index:
                key = self._by_index[tc["index"]]
            elif not tc.get("id") and not tc.get("name") and self.calls:
                key = next(iter(reversed(self.calls)))
            if key is None:
                call_id = tc.get("id") or _new_id("call_")
                call = {"id": call_id, "name": tc.get("name") or "", "arguments": ""}
                self.calls[call_id] = call
                self._by_index[tc.get("index")] = call_id
                key = call_id
                if self._waiting or not self._is_complete(self._current):
                    self._waiting.append(key)
                else:
                    self._current = key
                    yield "start", call
            call = self.calls[key]
            if tc.get("name") and not call["name"]:
                call["name"] = tc["name"]
            delta = tc.get("arguments") or ""
            if delta:
                # Some providers resend the full argument string each time.
                if call["arguments"] and delta.startswith(call["arguments"]):
                    delta = delta[len(call["arguments"]):]
                if delta:
                    call["arguments"] += delta
                    if key not in self._waiting:
                        yield "delta", {**call, "delta": delta}
                        if self._waiting:
                            yield from self._release()


# --------------------------------------------------------------------------- #
# Anthropic Messages                                                          #
# --------------------------------------------------------------------------- #

_ANTHROPIC_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}

_EFFORT_BY_BUDGET = ((2048, "low"), (8192, "medium"), (32768, "high"))


def _budget_to_effort(budget: Optional[int]) -> str:
    if not budget:
        return "medium"
    for limit, effort in _EFFORT_BY_BUDGET:
        if budget <= limit:
            return effort
    return "xhigh"


def _anthropic_image_part(block: dict[str, Any]) -> Optional[dict[str, Any]]:
    source = block.get("source") or {}
    if source.get("type") == "base64":
        media_type = source.get("media_type", "image/png")
        return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{source.get('data', '')}"}}
    if source.get("type") == "url" and source.get("url"):
        return {"type": "image_url", "image_url": {"url": source["url"]}}
    return None


def anthropic_tools_to_chat(tools: Optional[list[Any]]) -> Optional[list[Any]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict) or not tool.get("name"):
            continue
        schema = tool.get("input_schema")
        if schema is None:
            # Server-side tools (web_search_20250305, bash_20250124, ...) have
            # no schema; expose them as free-form functions.
            schema = {"type": "object", "properties": {}}
        function = {"name": tool["name"], "parameters": schema}
        if tool.get("description"):
            function["description"] = tool["description"]
        converted.append({"type": "function", "function": function})
    return converted or None


def anthropic_tool_choice_to_chat(tool_choice: Any) -> Any:
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return {"any": "required"}.get(tool_choice, tool_choice)
    kind = tool_choice.get("type")
    if kind == "any":
        return "required"
    if kind == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    if kind in ("auto", "none"):
        return kind
    return None


def anthropic_messages_to_chat(system: Any, messages: list[Any]) -> list[Any]:
    chat: list[Any] = []
    system_text = _text_from_blocks(system) if system else ""
    if system_text:
        chat.append({"role": "system", "content": system_text})
    for message in messages or []:
        role = _get(message, "role", "user")
        content = _get(message, "content", "")
        if isinstance(content, str):
            chat.append({"role": role, "content": content})
            continue
        if role == "assistant":
            texts, tool_calls, thinking = [], [], []
            for block in content or []:
                kind = block.get("type") if isinstance(block, dict) else None
                if isinstance(block, str):
                    texts.append(block)
                elif kind == "text":
                    texts.append(block.get("text", ""))
                elif kind in ("tool_use", "server_tool_use"):
                    tool_calls.append({
                        "id": block.get("id") or _new_id("toolu_"),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": _json_arguments(block.get("input") or {}),
                        },
                    })
                elif kind == "thinking" and block.get("thinking"):
                    thinking.append(block["thinking"])
            entry: dict[str, Any] = {"role": "assistant", "content": "".join(texts)}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if thinking:
                entry["reasoning_content"] = "\n".join(thinking)
            chat.append(entry)
            continue
        parts: list[Any] = []
        for block in content or []:
            if isinstance(block, str):
                parts.append({"type": "text", "text": block})
                continue
            kind = block.get("type")
            if kind == "tool_result":
                # Tool results must directly follow the assistant tool call.
                if parts:
                    chat.append({"role": role, "content": _simplify_content(parts)})
                    parts = []
                result = _text_from_blocks(block.get("content"))
                if block.get("is_error"):
                    result = f"Error: {result}"
                chat.append({"role": "tool", "tool_call_id": block.get("tool_use_id", ""), "content": result})
            elif kind == "text":
                parts.append({"type": "text", "text": block.get("text", "")})
            elif kind == "image":
                image = _anthropic_image_part(block)
                if image:
                    parts.append(image)
            elif kind == "document":
                source = block.get("source") or {}
                if source.get("type") == "text":
                    parts.append({"type": "text", "text": source.get("data", "")})
                elif source.get("type") == "content":
                    parts.append({"type": "text", "text": _text_from_blocks(source.get("content"))})
        if parts:
            chat.append({"role": role, "content": _simplify_content(parts)})
    return chat


def anthropic_request_to_chat(body: dict[str, Any]) -> dict[str, Any]:
    """Translate an Anthropic Messages request body into chat kwargs."""
    kwargs: dict[str, Any] = {
        "messages": anthropic_messages_to_chat(body.get("system"), body.get("messages") or []),
        "max_tokens": body.get("max_tokens"),
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "stop": body.get("stop_sequences"),
        "tools": anthropic_tools_to_chat(body.get("tools")),
        "tool_choice": anthropic_tool_choice_to_chat(body.get("tool_choice")),
    }
    thinking = body.get("thinking") or {}
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive"):
        kwargs["reasoning_effort"] = _budget_to_effort(thinking.get("budget_tokens"))
    if body.get("reasoning_effort"):
        kwargs["reasoning_effort"] = body["reasoning_effort"]
    tool_choice = body.get("tool_choice")
    if isinstance(tool_choice, dict) and tool_choice.get("disable_parallel_tool_use"):
        kwargs["parallel_tool_calls"] = False
    return {k: v for k, v in kwargs.items() if v is not None}


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {_dumps(data)}\n\n"


def anthropic_error(message: str, error_type: str = "api_error") -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


class AnthropicStreamEncoder:
    """Turns normalised chat chunks into Anthropic Messages SSE events."""

    def __init__(self, model: str, input_tokens: int = 0, message_id: Optional[str] = None) -> None:
        self.model = model
        self.message_id = message_id or _new_id("msg_")
        self.input_tokens = input_tokens
        self.output_tokens = 0
        self.index = -1
        self.block: Optional[str] = None  # "text" | "thinking" | "tool_use"
        self.tool_key: Optional[str] = None
        self.tools = _ToolCallAccumulator()
        self.used_tools = False
        self.started = False
        self.finished = False
        self.finish_reason: Optional[str] = None

    def start(self) -> Iterator[str]:
        if self.started:
            return
        self.started = True
        yield _sse("message_start", {
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
            },
        })
        yield _sse("ping", {"type": "ping"})

    def _close_block(self) -> Iterator[str]:
        if self.block is None:
            return
        if self.block == "thinking":
            yield _sse("content_block_delta", {
                "type": "content_block_delta",
                "index": self.index,
                "delta": {"type": "signature_delta", "signature": _new_id("g4f_sig_", 32)},
            })
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": self.index})
        self.block = None
        self.tool_key = None

    def _open_block(self, kind: str, content_block: dict[str, Any]) -> Iterator[str]:
        yield from self._close_block()
        self.index += 1
        self.block = kind
        yield _sse("content_block_start", {
            "type": "content_block_start", "index": self.index, "content_block": content_block,
        })

    def feed(self, chunk: Any) -> Iterator[str]:
        part = normalize_chunk(chunk)
        yield from self.start()
        if part["reasoning"] or part["text"]:
            yield from self._tool_events(self.tools.flush())
        if part["reasoning"]:
            if self.block != "thinking":
                yield from self._open_block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
            self.output_tokens += estimate_tokens(part["reasoning"])
            yield _sse("content_block_delta", {
                "type": "content_block_delta", "index": self.index,
                "delta": {"type": "thinking_delta", "thinking": part["reasoning"]},
            })
        if part["text"]:
            if self.block != "text":
                yield from self._open_block("text", {"type": "text", "text": ""})
            self.output_tokens += estimate_tokens(part["text"])
            yield _sse("content_block_delta", {
                "type": "content_block_delta", "index": self.index,
                "delta": {"type": "text_delta", "text": part["text"]},
            })
        yield from self._tool_events(self.tools.feed(part["tool_calls"]))
        if part["usage"] is not None:
            prompt, completion, _ = _usage_numbers(part["usage"])
            if prompt:
                self.input_tokens = prompt
            if completion:
                self.output_tokens = max(self.output_tokens, completion)
        if part["finish_reason"]:
            self.finish_reason = part["finish_reason"]

    def _tool_events(self, events: Iterable[tuple[Any, ...]]) -> Iterator[str]:
        for event, call in events:
            if event == "start":
                self.used_tools = True
                yield from self._open_block("tool_use", {
                    "type": "tool_use", "id": call["id"], "name": call["name"], "input": {},
                })
                self.tool_key = call["id"]
            elif event == "delta":
                if self.tool_key != call["id"]:
                    # Fragment for an earlier call after another block opened:
                    # Anthropic cannot reopen blocks, so start a fresh one.
                    yield from self._open_block("tool_use", {
                        "type": "tool_use", "id": call["id"], "name": call["name"], "input": {},
                    })
                    self.tool_key = call["id"]
                self.output_tokens += estimate_tokens(call["delta"])
                yield _sse("content_block_delta", {
                    "type": "content_block_delta", "index": self.index,
                    "delta": {"type": "input_json_delta", "partial_json": call["delta"]},
                })

    def finish(self, finish_reason: Optional[str] = None) -> Iterator[str]:
        if self.finished:
            return
        yield from self.start()
        yield from self._tool_events(self.tools.flush())
        yield from self._close_block()
        self.finished = True
        reason = finish_reason or self.finish_reason
        stop_reason = "tool_use" if self.used_tools else _ANTHROPIC_STOP.get(reason or "stop", "end_turn")
        yield _sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
        })
        yield _sse("message_stop", {"type": "message_stop"})

    def error(self, message: str, error_type: str = "api_error") -> Iterator[str]:
        self.finished = True
        yield _sse("error", anthropic_error(message, error_type))


def chat_completion_to_anthropic(result: Any, model: str, input_tokens: int = 0) -> dict[str, Any]:
    data = normalize_completion(result)
    content: list[Any] = []
    if data["reasoning"]:
        content.append({"type": "thinking", "thinking": data["reasoning"], "signature": _new_id("g4f_sig_", 32)})
    if data["text"]:
        content.append({"type": "text", "text": data["text"]})
    for tc in data["tool_calls"]:
        content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": _parse_arguments(tc["arguments"])})
    if not content:
        content.append({"type": "text", "text": ""})
    prompt, completion, _ = _usage_numbers(data["usage"])
    stop_reason = "tool_use" if data["tool_calls"] else _ANTHROPIC_STOP.get(data["finish_reason"] or "stop", "end_turn")
    return {
        "id": _new_id("msg_"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt or input_tokens,
            "output_tokens": completion or estimate_tokens(data["text"] + data["reasoning"]),
        },
    }


# --------------------------------------------------------------------------- #
# OpenAI Responses                                                            #
# --------------------------------------------------------------------------- #

def _responses_content_to_parts(content: Any) -> Any:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[Any] = []
    for block in content if isinstance(content, list) else [content]:
        if isinstance(block, str):
            parts.append({"type": "text", "text": block})
            continue
        kind = block.get("type")
        if kind in ("input_text", "output_text", "text", "summary_text", "refusal"):
            parts.append({"type": "text", "text": block.get("text") or block.get("refusal") or ""})
        elif kind == "input_image":
            url = block.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
        elif kind == "image_url":
            parts.append(block)
        elif kind == "input_file":
            parts.append({"type": "text", "text": f"[file {block.get('filename', '')}]"})
    return _simplify_content(parts)


def responses_tools_to_chat(tools: Optional[list[Any]]) -> Optional[list[Any]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and "function" in tool:
            converted.append(tool)  # already chat-shaped
        elif tool.get("type") == "function" and tool.get("name"):
            function = {
                "name": tool["name"],
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            }
            if tool.get("description"):
                function["description"] = tool["description"]
            if tool.get("strict") is not None:
                function["strict"] = tool["strict"]
            converted.append({"type": "function", "function": function})
        elif tool.get("type") == "custom" and tool.get("name"):
            # Free-form (grammar) tools - expose a single string argument.
            converted.append({"type": "function", "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]},
            }})
    return converted or None


def responses_tool_choice_to_chat(tool_choice: Any) -> Any:
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    if tool_choice.get("type") == "function" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    if "function" in tool_choice:
        return tool_choice
    return None


def responses_input_to_chat(input_value: Any, instructions: Optional[str] = None) -> list[Any]:
    chat: list[Any] = []
    if instructions:
        chat.append({"role": "system", "content": instructions})
    if input_value is None:
        return chat
    if isinstance(input_value, str):
        chat.append({"role": "user", "content": input_value})
        return chat
    pending_reasoning: list[Any] = []
    for item in input_value:
        if isinstance(item, str):
            chat.append({"role": "user", "content": item})
            continue
        kind = item.get("type")
        if kind in ("function_call", "custom_tool_call", "local_shell_call"):
            if kind == "custom_tool_call":
                arguments = {"input": item.get("input", "")}
            elif kind == "local_shell_call":
                arguments = item.get("action") or {}
            else:
                arguments = item.get("arguments")
            default_name = "local_shell" if kind == "local_shell_call" else ""
            call = {
                "id": item.get("call_id") or item.get("id") or _new_id("call_"),
                "type": "function",
                "function": {"name": item.get("name") or default_name, "arguments": _json_arguments(arguments)},
            }
            last = chat[-1] if chat else None
            if last and last.get("role") == "assistant" and "tool_calls" in last:
                last["tool_calls"].append(call)
            else:
                entry = {"role": "assistant", "content": "", "tool_calls": [call]}
                if pending_reasoning:
                    entry["reasoning_content"] = "\n".join(pending_reasoning)
                    pending_reasoning = []
                chat.append(entry)
        elif kind in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
            output = item.get("output", "")
            if not isinstance(output, str):
                output = _text_from_blocks(output) if isinstance(output, list) else _dumps(output)
            chat.append({"role": "tool", "tool_call_id": item.get("call_id", ""), "content": output})
        elif kind == "reasoning":
            summary = _text_from_blocks(item.get("summary") or [])
            if summary:
                pending_reasoning.append(summary)
        elif kind in (None, "message"):
            role = item.get("role", "user")
            if role == "developer":
                role = "system"
            entry = {"role": role, "content": _responses_content_to_parts(item.get("content"))}
            if role == "assistant" and pending_reasoning:
                entry["reasoning_content"] = "\n".join(pending_reasoning)
                pending_reasoning = []
            chat.append(entry)
        # Other item types (item_reference, web_search_call, ...) are ignored.
    return chat


def responses_request_to_chat(body: dict[str, Any], history: Optional[list[Any]] = None) -> dict[str, Any]:
    messages = responses_input_to_chat(body.get("input"), body.get("instructions"))
    if history:
        history = list(history)
        if body.get("instructions"):
            # Instructions of the new turn replace previous system prompts.
            history = [m for m in history if m.get("role") != "system"]
            messages = messages[:1] + history + messages[1:]
        else:
            messages = history + messages
    kwargs: dict[str, Any] = {
        "messages": messages,
        "max_tokens": body.get("max_output_tokens") or body.get("max_tokens"),
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "tools": responses_tools_to_chat(body.get("tools")),
        "tool_choice": responses_tool_choice_to_chat(body.get("tool_choice")),
        "parallel_tool_calls": body.get("parallel_tool_calls"),
    }
    reasoning = body.get("reasoning") or {}
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if isinstance(effort, str):
        effort = {"minimal": "low", "xhigh": "xhigh"}.get(effort, effort)
    if effort in ("none", "low", "medium", "high", "xhigh"):
        kwargs["reasoning_effort"] = effort
    text = body.get("text") or {}
    fmt = text.get("format") if isinstance(text, dict) else None
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {
            k: fmt[k] for k in ("name", "schema", "strict", "description") if k in fmt
        }}
    elif isinstance(fmt, dict) and fmt.get("type") == "json_object":
        kwargs["response_format"] = {"type": "json_object"}
    return {k: v for k, v in kwargs.items() if v is not None}


class ResponseStore:
    """Small in-memory LRU used to resolve previous_response_id."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._items: OrderedDict[str, list[Any]] = OrderedDict()

    def get(self, response_id: Optional[str]) -> Optional[list[Any]]:
        if not response_id or response_id not in self._items:
            return None
        self._items.move_to_end(response_id)
        return self._items[response_id]

    def put(self, response_id: str, messages: list[Any]) -> None:
        self._items[response_id] = messages
        self._items.move_to_end(response_id)
        while len(self._items) > self.maxsize:
            self._items.popitem(last=False)

    def pop(self, response_id: str) -> Optional[list[Any]]:
        return self._items.pop(response_id, None)

    def __len__(self) -> int:
        return len(self._items)


def responses_output_to_messages(output: list[Any]) -> list[Any]:
    """Convert Responses output items back into chat history messages."""
    return responses_input_to_chat(output)


def _output_text(output: list[Any]) -> str:
    return "".join(
        c.get("text", "")
        for item in output if item.get("type") == "message"
        for c in item.get("content", []) if c.get("type") == "output_text"
    )


def _response_object(response_id: str, model: str, status: str, output: list[Any], usage: Optional[dict[str, Any]],
                     body: Optional[dict[str, Any]] = None, created_at: Optional[int] = None) -> dict[str, Any]:
    body = body or {}
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at or int(time.time()),
        "status": status,
        "error": None,
        "incomplete_details": None,
        "instructions": body.get("instructions"),
        "max_output_tokens": body.get("max_output_tokens"),
        "model": model,
        "output": output,
        "output_text": _output_text(output),
        "parallel_tool_calls": body.get("parallel_tool_calls", True),
        "previous_response_id": body.get("previous_response_id"),
        "reasoning": body.get("reasoning") or {"effort": None, "summary": None},
        "store": body.get("store", True),
        "temperature": body.get("temperature"),
        "text": body.get("text") or {"format": {"type": "text"}},
        "tool_choice": body.get("tool_choice", "auto"),
        "tools": body.get("tools") or [],
        "top_p": body.get("top_p"),
        "truncation": body.get("truncation", "disabled"),
        "usage": usage,
        "metadata": body.get("metadata") or {},
    }


def _responses_usage(input_tokens: int, output_tokens: int, reasoning_tokens: int = 0) -> dict[str, Any]:
    return {
        "input_tokens": input_tokens,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": input_tokens + output_tokens,
    }


class ResponsesStreamEncoder:
    """Turns normalised chat chunks into OpenAI Responses SSE events."""

    def __init__(self, model: str, body: Optional[dict[str, Any]] = None, input_tokens: int = 0,
                 response_id: Optional[str] = None) -> None:
        self.model = model
        self.body = body or {}
        self.response_id = response_id or _new_id("resp_", 32)
        self.created_at = int(time.time())
        self.input_tokens = input_tokens
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.sequence = 0
        self.output: list[Any] = []
        self.current: Optional[dict[str, Any]] = None  # open output item
        self.current_kind: Optional[str] = None
        self.tool_items: dict[str, Any] = {}
        self.tools = _ToolCallAccumulator()
        self.started = False
        self.finished = False
        self.finish_reason: Optional[str] = None
        self.status: Optional[str] = None

    def _event(self, event_type: str, **data: Any) -> str:
        payload = {"type": event_type, "sequence_number": self.sequence, **data}
        self.sequence += 1
        return _sse(event_type, payload)

    def snapshot(self, status: str) -> dict[str, Any]:
        usage = None
        if status != "in_progress":
            usage = _responses_usage(self.input_tokens, self.output_tokens, self.reasoning_tokens)
        return _response_object(self.response_id, self.model, status, self.output, usage, self.body, self.created_at)

    def start(self) -> Iterator[str]:
        if self.started:
            return
        self.started = True
        yield self._event("response.created", response=self.snapshot("in_progress"))
        yield self._event("response.in_progress", response=self.snapshot("in_progress"))

    def _close(self) -> Iterator[str]:
        item, kind = self.current, self.current_kind
        if item is None:
            return
        index = self.output.index(item)
        if kind == "message":
            part = item["content"][0]
            yield self._event("response.output_text.done", item_id=item["id"], output_index=index,
                              content_index=0, text=part["text"], logprobs=[])
            yield self._event("response.content_part.done", item_id=item["id"], output_index=index,
                              content_index=0, part=part)
            item["status"] = "completed"
        elif kind == "reasoning":
            part = item["summary"][0]
            yield self._event("response.reasoning_summary_text.done", item_id=item["id"], output_index=index,
                              summary_index=0, text=part["text"])
            yield self._event("response.reasoning_summary_part.done", item_id=item["id"], output_index=index,
                              summary_index=0, part=part)
        elif kind == "function_call":
            yield self._event("response.function_call_arguments.done", item_id=item["id"], output_index=index,
                              arguments=item["arguments"])
            item["status"] = "completed"
        yield self._event("response.output_item.done", output_index=index, item=item)
        self.current = None
        self.current_kind = None

    def _open(self, kind: str, item: dict[str, Any]) -> Iterator[str]:
        yield from self._close()
        self.output.append(item)
        self.current, self.current_kind = item, kind
        index = len(self.output) - 1
        added = dict(item)
        if kind == "message":
            added["content"] = []
        elif kind == "reasoning":
            added["summary"] = []
        yield self._event("response.output_item.added", output_index=index, item=added)
        if kind == "message":
            yield self._event("response.content_part.added", item_id=item["id"], output_index=index, content_index=0,
                              part={"type": "output_text", "text": "", "annotations": []})
        elif kind == "reasoning":
            yield self._event("response.reasoning_summary_part.added", item_id=item["id"], output_index=index,
                              summary_index=0, part={"type": "summary_text", "text": ""})

    def feed(self, chunk: Any) -> Iterator[str]:
        part = normalize_chunk(chunk)
        yield from self.start()
        if part["reasoning"] or part["text"]:
            yield from self._tool_events(self.tools.flush())
        if part["reasoning"]:
            if self.current_kind != "reasoning":
                yield from self._open("reasoning", {
                    "id": _new_id("rs_", 32), "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": ""}],
                })
            assert self.current is not None
            self.current["summary"][0]["text"] += part["reasoning"]
            tokens = estimate_tokens(part["reasoning"])
            self.output_tokens += tokens
            self.reasoning_tokens += tokens
            yield self._event("response.reasoning_summary_text.delta", item_id=self.current["id"],
                              output_index=len(self.output) - 1, summary_index=0, delta=part["reasoning"])
        if part["text"]:
            if self.current_kind != "message":
                yield from self._open("message", {
                    "id": _new_id("msg_", 32), "type": "message", "status": "in_progress", "role": "assistant",
                    "content": [{"type": "output_text", "text": "", "annotations": [], "logprobs": []}],
                })
            assert self.current is not None
            self.current["content"][0]["text"] += part["text"]
            self.output_tokens += estimate_tokens(part["text"])
            yield self._event("response.output_text.delta", item_id=self.current["id"],
                              output_index=len(self.output) - 1, content_index=0, delta=part["text"], logprobs=[])
        yield from self._tool_events(self.tools.feed(part["tool_calls"]))
        if part["usage"] is not None:
            prompt, completion, reasoning = _usage_numbers(part["usage"])
            if prompt:
                self.input_tokens = prompt
            if completion:
                self.output_tokens = max(self.output_tokens, completion)
            if reasoning:
                self.reasoning_tokens = reasoning
        if part["finish_reason"]:
            self.finish_reason = part["finish_reason"]

    def _tool_events(self, events: Iterable[tuple[Any, ...]]) -> Iterator[str]:
        for event, call in events:
            if event == "start":
                item = {
                    "id": _new_id("fc_", 32), "type": "function_call", "status": "in_progress",
                    "arguments": "", "call_id": call["id"], "name": call["name"],
                }
                self.tool_items[call["id"]] = item
                yield from self._open("function_call", item)
            elif event == "delta":
                item = self.tool_items[call["id"]]
                if not item["name"] and call["name"]:
                    item["name"] = call["name"]
                item["arguments"] += call["delta"]
                self.output_tokens += estimate_tokens(call["delta"])
                if self.current is item:
                    yield self._event("response.function_call_arguments.delta", item_id=item["id"],
                                      output_index=self.output.index(item), delta=call["delta"])

    def finish(self, finish_reason: Optional[str] = None) -> Iterator[str]:
        if self.finished:
            return
        yield from self.start()
        yield from self._tool_events(self.tools.flush())
        yield from self._close()
        self.finished = True
        reason = finish_reason or self.finish_reason
        if reason == "length":
            self.status = "incomplete"
            snapshot = self.snapshot("incomplete")
            snapshot["incomplete_details"] = {"reason": "max_output_tokens"}
            yield self._event("response.incomplete", response=snapshot)
        else:
            self.status = "completed"
            yield self._event("response.completed", response=self.snapshot("completed"))

    def error(self, message: str, code: str = "server_error") -> Iterator[str]:
        yield from self.start()
        self.finished = True
        self.status = "failed"
        snapshot = self.snapshot("failed")
        snapshot["error"] = {"code": code, "message": message}
        yield self._event("error", code=code, message=message, param=None)
        yield self._event("response.failed", response=snapshot)


def chat_completion_to_responses(result: Any, model: str, body: Optional[dict[str, Any]] = None,
                                 input_tokens: int = 0, response_id: Optional[str] = None) -> dict[str, Any]:
    data = normalize_completion(result)
    output: list[Any] = []
    if data["reasoning"]:
        output.append({"id": _new_id("rs_", 32), "type": "reasoning",
                       "summary": [{"type": "summary_text", "text": data["reasoning"]}]})
    if data["text"] or not data["tool_calls"]:
        output.append({"id": _new_id("msg_", 32), "type": "message", "status": "completed", "role": "assistant",
                       "content": [{"type": "output_text", "text": data["text"], "annotations": [], "logprobs": []}]})
    for tc in data["tool_calls"]:
        output.append({"id": _new_id("fc_", 32), "type": "function_call", "status": "completed",
                       "arguments": tc["arguments"] or "{}", "call_id": tc["id"], "name": tc["name"]})
    prompt, completion, reasoning = _usage_numbers(data["usage"])
    usage = _responses_usage(prompt or input_tokens,
                             completion or estimate_tokens(data["text"] + data["reasoning"]),
                             reasoning)
    obj = _response_object(response_id or _new_id("resp_", 32), model, "completed", output, usage, body)
    if data["finish_reason"] == "length":
        obj["status"] = "incomplete"
        obj["incomplete_details"] = {"reason": "max_output_tokens"}
    return obj


# --------------------------------------------------------------------------- #
# Gemini generateContent                                                      #
# --------------------------------------------------------------------------- #

_GEMINI_FINISH = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "tool_calls": "STOP",
    "content_filter": "SAFETY",
}


def gemini_schema_to_json_schema(schema: Any) -> Any:
    """Gemini uses OpenAPI-style upper-case types; convert to JSON Schema."""
    if isinstance(schema, list):
        return [gemini_schema_to_json_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type" and isinstance(value, str):
            out[key] = value.lower()
        elif key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {k: gemini_schema_to_json_schema(v) for k, v in value.items()}
        elif key in ("items", "anyOf", "oneOf", "allOf", "not", "additionalProperties"):
            out[key] = gemini_schema_to_json_schema(value)
        elif key == "nullable":
            continue
        else:
            out[key] = value
    if schema.get("nullable") and isinstance(out.get("type"), str):
        out["type"] = [out["type"], "null"]
    return out


def gemini_tools_to_chat(tools: Optional[list[Any]]) -> Optional[list[Any]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        declarations = tool.get("functionDeclarations") or tool.get("function_declarations") or []
        for decl in declarations:
            if not decl.get("name"):
                continue
            params = decl.get("parametersJsonSchema") or decl.get("parameters_json_schema")
            if params is None:
                params = gemini_schema_to_json_schema(decl.get("parameters") or {"type": "object", "properties": {}})
            function = {"name": decl["name"], "parameters": params}
            if decl.get("description"):
                function["description"] = decl["description"]
            converted.append({"type": "function", "function": function})
    return converted or None


def gemini_tool_config_to_chat(tool_config: Optional[dict[str, Any]]) -> Any:
    if not tool_config:
        return None
    cfg = tool_config.get("functionCallingConfig") or tool_config.get("function_calling_config") or {}
    mode = str(cfg.get("mode", "AUTO")).upper()
    allowed = cfg.get("allowedFunctionNames") or cfg.get("allowed_function_names") or []
    if mode == "NONE":
        return "none"
    if mode in ("ANY", "VALIDATED"):
        if len(allowed) == 1:
            return {"type": "function", "function": {"name": allowed[0]}}
        return "required"
    return "auto"


def gemini_contents_to_chat(contents: list[Any], system_instruction: Any = None) -> list[Any]:
    chat: list[Any] = []
    if system_instruction:
        if isinstance(system_instruction, dict):
            system_instruction = system_instruction.get("parts") or []
        text = _text_from_blocks(system_instruction)
        if text:
            chat.append({"role": "system", "content": text})
    pending: dict[str, Any] = {}
    for content in contents or []:
        if isinstance(content, str):
            chat.append({"role": "user", "content": content})
            continue
        role = "assistant" if content.get("role") == "model" else "user"
        parts_out: list[Any] = []
        tool_calls: list[Any] = []
        thinking: list[Any] = []
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            call = part.get("functionCall") or part.get("function_call")
            response = part.get("functionResponse") or part.get("function_response")
            inline = part.get("inlineData") or part.get("inline_data")
            file_data = part.get("fileData") or part.get("file_data")
            if call:
                call_id = call.get("id") or _new_id("call_")
                pending.setdefault(call.get("name", ""), []).append(call_id)
                tool_calls.append({"id": call_id, "type": "function", "function": {
                    "name": call.get("name", ""), "arguments": _json_arguments(call.get("args") or {})}})
            elif response:
                if parts_out:
                    chat.append({"role": role, "content": _simplify_content(parts_out)})
                    parts_out = []
                name = response.get("name", "")
                call_id = response.get("id")
                if call_id and call_id in pending.get(name, []):
                    pending[name].remove(call_id)
                elif not call_id and pending.get(name):
                    call_id = pending[name].pop(0)
                result = response.get("response")
                if isinstance(result, dict) and len(result) == 1 and set(result) <= {"output", "result", "content"}:
                    result = next(iter(result.values()))
                chat.append({"role": "tool", "tool_call_id": call_id or name,
                             "content": result if isinstance(result, str) else _dumps(result)})
            elif part.get("thought") and part.get("text"):
                thinking.append(part["text"])
            elif "text" in part:
                parts_out.append({"type": "text", "text": part.get("text") or ""})
            elif inline:
                mime = inline.get("mimeType") or inline.get("mime_type") or "application/octet-stream"
                parts_out.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{inline.get('data', '')}"}})
            elif file_data:
                uri = file_data.get("fileUri") or file_data.get("file_uri")
                if uri:
                    parts_out.append({"type": "image_url", "image_url": {"url": uri}})
        if role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": _text_from_blocks(parts_out)}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if thinking:
                entry["reasoning_content"] = "\n".join(thinking)
            if entry["content"] or tool_calls:
                chat.append(entry)
        elif parts_out:
            chat.append({"role": role, "content": _simplify_content(parts_out)})
    return chat


def gemini_request_to_chat(body: dict[str, Any]) -> dict[str, Any]:
    gen = body.get("generationConfig") or body.get("generation_config") or {}
    kwargs: dict[str, Any] = {
        "messages": gemini_contents_to_chat(
            body.get("contents") or [],
            body.get("systemInstruction") or body.get("system_instruction"),
        ),
        "max_tokens": gen.get("maxOutputTokens") or gen.get("max_output_tokens"),
        "temperature": gen.get("temperature"),
        "top_p": gen.get("topP") or gen.get("top_p"),
        "stop": gen.get("stopSequences") or gen.get("stop_sequences"),
        "tools": gemini_tools_to_chat(body.get("tools")),
        "tool_choice": gemini_tool_config_to_chat(body.get("toolConfig") or body.get("tool_config")),
    }
    thinking = gen.get("thinkingConfig") or gen.get("thinking_config") or {}
    budget = thinking.get("thinkingBudget", thinking.get("thinking_budget"))
    level = thinking.get("thinkingLevel") or thinking.get("thinking_level")
    if budget == 0:
        kwargs["reasoning_effort"] = "none"
    elif isinstance(budget, int) and budget > 0:
        kwargs["reasoning_effort"] = _budget_to_effort(budget)
    elif isinstance(level, str) and level.lower() in ("low", "medium", "high"):
        kwargs["reasoning_effort"] = level.lower()
    mime = gen.get("responseMimeType") or gen.get("response_mime_type")
    schema = gen.get("responseJsonSchema") or gen.get("responseSchema") or gen.get("response_schema")
    if mime == "application/json":
        if schema:
            kwargs["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "response", "schema": gemini_schema_to_json_schema(schema)}}
        else:
            kwargs["response_format"] = {"type": "json_object"}
    return {k: v for k, v in kwargs.items() if v is not None}


def gemini_error(message: str, code: int = 500, status: str = "INTERNAL") -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "status": status}}


def _gemini_usage(prompt: int, completion: int, reasoning: int = 0) -> dict[str, Any]:
    usage = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": max(0, completion - reasoning),
        "totalTokenCount": prompt + completion,
    }
    if reasoning:
        usage["thoughtsTokenCount"] = reasoning
    return usage


class GeminiStreamEncoder:
    """Turns normalised chat chunks into Gemini GenerateContentResponse chunks.

    Function calls are emitted as soon as their arguments form valid JSON
    (Gemini delivers functionCall parts whole, never as fragments).  With
    sse=False the output is a streamed JSON array (the default Gemini wire
    format when ?alt=sse is not requested).
    """

    def __init__(self, model: str, input_tokens: int = 0, sse: bool = True) -> None:
        self.model = model
        self.response_id = _new_id("", 24)
        self.input_tokens = input_tokens
        self.output_tokens = 0
        self.reasoning_tokens = 0
        self.tools = _ToolCallAccumulator()
        self.emitted_calls: set[Any] = set()
        self.finish_reason: Optional[str] = None
        self.sse = sse
        self.count = 0
        self.finished = False

    def _wrap(self, payload: dict[str, Any]) -> str:
        self.count += 1
        if self.sse:
            return f"data: {_dumps(payload)}\n\n"
        prefix = "[" if self.count == 1 else ",\r\n"
        return prefix + _dumps(payload)

    def _chunk(self, parts: list[Any], finish: Optional[str] = None, usage: bool = False) -> dict[str, Any]:
        candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}, "index": 0}
        if finish:
            candidate["finishReason"] = finish
        payload: dict[str, Any] = {"candidates": [candidate], "modelVersion": self.model, "responseId": self.response_id}
        if usage:
            payload["usageMetadata"] = _gemini_usage(self.input_tokens, self.output_tokens, self.reasoning_tokens)
        return payload

    def _ready_calls(self, force: bool = False) -> list[Any]:
        parts = []
        for call in self.tools.calls.values():
            if call["id"] in self.emitted_calls:
                continue
            args = call["arguments"]
            if not force:
                if not args:
                    continue
                try:
                    parsed = json.loads(args)
                except ValueError:
                    continue
            else:
                parsed = _parse_arguments(args)
            self.emitted_calls.add(call["id"])
            if not isinstance(parsed, dict):
                parsed = {"value": parsed}
            parts.append({"functionCall": {"id": call["id"], "name": call["name"], "args": parsed}})
        return parts

    def feed(self, chunk: Any) -> Iterator[str]:
        part = normalize_chunk(chunk)
        parts: list[Any] = []
        if part["reasoning"]:
            tokens = estimate_tokens(part["reasoning"])
            self.output_tokens += tokens
            self.reasoning_tokens += tokens
            parts.append({"text": part["reasoning"], "thought": True})
        if part["text"]:
            self.output_tokens += estimate_tokens(part["text"])
            parts.append({"text": part["text"]})
        if part["tool_calls"]:
            for _ in self.tools.feed(part["tool_calls"]):
                pass
            parts.extend(self._ready_calls())
        if part["usage"] is not None:
            prompt, completion, reasoning = _usage_numbers(part["usage"])
            if prompt:
                self.input_tokens = prompt
            if completion:
                self.output_tokens = max(self.output_tokens, completion)
            if reasoning:
                self.reasoning_tokens = reasoning
        if part["finish_reason"]:
            self.finish_reason = part["finish_reason"]
        if parts:
            yield self._wrap(self._chunk(parts))

    def finish(self, finish_reason: Optional[str] = None) -> Iterator[str]:
        if self.finished:
            return
        self.finished = True
        parts = self._ready_calls(force=True)
        reason = finish_reason or self.finish_reason or "stop"
        yield self._wrap(self._chunk(parts or [{"text": ""}], _GEMINI_FINISH.get(reason, "STOP"), usage=True))
        if not self.sse:
            yield "]"

    def error(self, message: str, code: int = 500) -> Iterator[str]:
        self.finished = True
        payload = gemini_error(message, code)
        if self.sse:
            yield f"data: {_dumps(payload)}\n\n"
        else:
            yield ("[" if self.count == 0 else ",\r\n") + _dumps(payload) + "]"


def chat_completion_to_gemini(result: Any, model: str, input_tokens: int = 0) -> dict[str, Any]:
    data = normalize_completion(result)
    parts: list[Any] = []
    if data["reasoning"]:
        parts.append({"text": data["reasoning"], "thought": True})
    if data["text"]:
        parts.append({"text": data["text"]})
    for tc in data["tool_calls"]:
        parts.append({"functionCall": {"id": tc["id"], "name": tc["name"], "args": _parse_arguments(tc["arguments"])}})
    if not parts:
        parts.append({"text": ""})
    prompt, completion, reasoning = _usage_numbers(data["usage"])
    reasoning = reasoning or (estimate_tokens(data["reasoning"]) if data["reasoning"] else 0)
    completion = completion or (estimate_tokens(data["text"]) + reasoning)
    return {
        "candidates": [{
            "content": {"role": "model", "parts": parts},
            "finishReason": _GEMINI_FINISH.get(data["finish_reason"] or "stop", "STOP"),
            "index": 0,
        }],
        "usageMetadata": _gemini_usage(prompt or input_tokens, completion, reasoning),
        "modelVersion": model,
        "responseId": _new_id("", 24),
    }
