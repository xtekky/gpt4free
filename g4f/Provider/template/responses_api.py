"""Client side of the OpenAI Responses API (``POST /responses``).

Some upstreams (GitHub Copilot's newer models, for example) only serve a
model on ``/responses``. These helpers turn a chat-completions style request
into a Responses request and the Responses event stream back into g4f
response chunks, so an OpenAI-compatible provider can use either path.
"""
from __future__ import annotations

import json
from typing import Any, AsyncIterator, Optional

from ..helper import filter_none
from ...providers.response import FinishReason, Reasoning, ToolCalls, Usage
from ...errors import ResponseError


def _text_parts(content: Any, role: str) -> list[Any]:
    """Chat message content (str or parts) as Responses content parts."""
    text_type = "output_text" if role == "assistant" else "input_text"
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": text_type, "text": content}] if content else []
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append({"type": text_type, "text": part})
            continue
        kind = part.get("type")
        if kind in ("text", "input_text", "output_text"):
            parts.append({"type": text_type, "text": part.get("text", "")})
        elif kind in ("image_url", "input_image") and role != "assistant":
            url = part.get("image_url")
            if isinstance(url, dict):
                url = url.get("url")
            if url:
                parts.append({"type": "input_image", "image_url": url})
    return parts


def _system_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        part.get("text", "") if isinstance(part, dict) else str(part)
        for part in content or []
    )


def chat_messages_to_input(messages: list[Any]) -> tuple[Optional[str], list[Any]]:
    """Split chat messages into Responses ``instructions`` and ``input``."""
    instructions = []
    items = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        if role in ("system", "developer"):
            text = _system_text(content)
            if text:
                instructions.append(text)
            continue
        if role == "tool":
            output = content if isinstance(content, str) else json.dumps(content)
            items.append({
                "type": "function_call_output",
                "call_id": message.get("tool_call_id", ""),
                "output": output,
            })
            continue
        parts = _text_parts(content, role)
        if parts:
            items.append({"role": role, "content": parts})
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function", {})
                arguments = function.get("arguments", "")
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments)
                items.append({
                    "type": "function_call",
                    "call_id": call.get("id", ""),
                    "name": function.get("name", ""),
                    "arguments": arguments,
                })
    return ("\n\n".join(instructions) or None), items


def chat_tools_to_responses(tools: Optional[list[Any]]) -> Optional[list[Any]]:
    if not tools:
        return None
    converted = []
    for tool in tools:
        function = tool.get("function") if tool.get("type") == "function" else None
        if function is None:
            converted.append(tool)
            continue
        converted.append(filter_none(
            type="function",
            name=function.get("name"),
            description=function.get("description"),
            parameters=function.get("parameters"),
            strict=function.get("strict"),
        ))
    return converted


def chat_tool_choice_to_responses(tool_choice: Any) -> Any:
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        name = tool_choice.get("function", {}).get("name") or tool_choice.get("name")
        return {"type": "function", "name": name}
    return tool_choice


def build_responses_request(
    model: str,
    messages: list[Any],
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    tools: Optional[list[Any]] = None,
    tool_choice: Any = None,
    parallel_tool_calls: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    instructions, items = chat_messages_to_input(messages)
    return filter_none(
        model=model,
        instructions=instructions,
        input=items,
        stream=True,
        store=False,
        max_output_tokens=max_tokens or kwargs.get("max_completion_tokens"),
        temperature=temperature,
        top_p=top_p,
        tools=chat_tools_to_responses(tools),
        tool_choice=chat_tool_choice_to_responses(tool_choice),
        parallel_tool_calls=parallel_tool_calls,
        reasoning={"effort": reasoning_effort} if reasoning_effort else None,
    )


def _error_message(event: dict[str, Any]) -> str:
    error = event.get("error") or event.get("response", {}).get("error") or {}
    if isinstance(error, dict):
        return error.get("message") or json.dumps(error)
    return str(error or event)


async def read_responses_stream(events: AsyncIterator[dict[str, Any]]) -> AsyncIterator[Any]:
    """g4f chunks from Responses API stream events."""
    tool_calls = []
    reasoning = False
    async for event in events:
        kind = event.get("type", "")
        if kind == "response.output_text.delta":
            if reasoning:
                reasoning = False
                yield Reasoning(status="")
            if event.get("delta"):
                yield event["delta"]
        elif kind in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
            if event.get("delta"):
                reasoning = True
                yield Reasoning(event["delta"])
        elif kind == "response.output_item.done":
            item = event.get("item", {})
            if item.get("type") == "function_call":
                tool_calls.append({
                    "id": item.get("call_id") or item.get("id", ""),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", ""),
                    },
                })
        elif kind in ("response.completed", "response.incomplete", "response.done"):
            response = event.get("response", {})
            if tool_calls:
                yield ToolCalls(tool_calls)
            if response.get("usage"):
                yield Usage.from_dict(response["usage"])
            if tool_calls:
                yield FinishReason("tool_calls")
            elif kind == "response.incomplete":
                yield FinishReason("length")
            else:
                yield FinishReason("stop")
            return
        elif kind in ("response.failed", "error"):
            raise ResponseError(_error_message(event))
    if tool_calls:
        yield ToolCalls(tool_calls)
