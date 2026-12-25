from __future__ import annotations

import random
import string
from pathlib import Path

from typing import Any, Iterable, Optional, cast

from ..typing import Message, Messages, Cookies, AsyncIterator, Iterator
from .response import JsonResponse, HiddenResponse
from .. import debug


def to_string(value: Any) -> str:
    if isinstance(value, str):
        return value
    elif isinstance(value, dict):
        if "text" in value:
            return str(value["text"])
        elif "name" in value:
            return ""
        elif "bucket_id" in value:
            from ..files import get_bucket_dir
            from ..tools.files import read_bucket
            bucket_dir = Path(get_bucket_dir(str(value["bucket_id"])))
            return "".join(read_bucket(bucket_dir))
        return ""
    elif isinstance(value, list):
        return "".join([to_string(v) for v in value if v.get("type", "text") == "text"])
    elif value is None:
        return ""
    return str(value)


def render_messages(messages: Messages) -> Iterator[Any]:
    for idx, message in enumerate(messages):
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            yield {
                **message,
                "content": to_string(message["content"]),
            }
        else:
            yield message


def format_prompt(
    messages: Messages,
    add_special_tokens: bool = False,
    do_continue: bool = False,
    include_system: bool = True,
) -> str:
    """
    Format a series of messages into a single string, optionally adding special tokens.

    Args:
        messages (Messages): A list of message dictionaries, each containing 'role' and 'content'.
        add_special_tokens (bool): Whether to add special formatting tokens.

    Returns:
        str: A formatted string containing all messages.
    """
    if not add_special_tokens and len(messages) <= 1:
        return to_string(messages[0]["content"])
    pairs = [
        (str(message["role"]), to_string(message["content"]))
        for message in messages
        if include_system or message.get("role") not in ("developer", "system")
    ]
    formatted = "\n".join(
        [
            f"{role.capitalize()}: {content}"
            for role, content in pairs
            if content.strip()
        ]
    )
    if do_continue:
        return formatted
    return f"{formatted}\nAssistant:"


def get_system_prompt(messages: Messages) -> str:
    return "\n".join(
        [to_string(m["content"]) for m in messages if m["role"] in ("developer", "system")]
    )


def fold_system_messages(messages: Messages) -> Messages:
    """Fold system/developer messages into the following user message.

    ChatGPT's web backend only honours client-sent ``user`` messages; a
    message with author role ``system`` is accepted but ignored, so the
    instruction never reaches the model (#3634). Prepending it to the
    next user message (the shape that demonstrably works) keeps it in
    the conversation. A trailing system message is appended to the last
    user message, and a system-only request becomes a user message.
    Input messages are not mutated.
    """
    folded: Messages = []
    pending: list[str] = []
    for original in messages:
        if original.get("role") in ("developer", "system"):
            text = to_string(original.get("content")).strip()
            if text:
                pending.append(text)
            continue
        message = cast(Message, dict(original))
        if pending and message.get("role") == "user":
            prefix = "\n\n".join(pending)
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = [
                    {"type": "text", "text": f"{prefix}\n\n"},
                    *content,
                ]
            else:
                message["content"] = f"{prefix}\n\n{to_string(content)}"
            pending = []
        folded.append(message)
    if pending:
        text = "\n\n".join(pending)
        for message in reversed(folded):
            if message.get("role") == "user":
                content = message.get("content")
                if isinstance(content, list):
                    message["content"] = [
                        *content,
                        {"type": "text", "text": f"\n\n{text}"},
                    ]
                else:
                    message["content"] = f"{to_string(content)}\n\n{text}"
                break
        else:
            folded.append({"role": "user", "content": text})
    return folded


def with_system_prompt(messages: Messages, prompt: str) -> str:
    """Prepend any system/developer instructions to a plain-text prompt."""
    system = get_system_prompt(messages).strip()
    if not system or prompt.startswith(system):
        return prompt
    return f"{system}\n\n{prompt}" if prompt else system


def get_last_user_message(messages: Messages, include_buckets: bool = True) -> str:
    user_messages: list[str] = []
    for message in messages[::-1]:
        if message.get("role") == "user" or not user_messages:
            if message.get("role") != "user":
                continue
            content: Any = message.get("content")
            if include_buckets:
                content = to_string(content).strip()
            if isinstance(content, str):
                user_messages.append(content)
            else:
                for content_item in content:
                    if content_item.get("type") == "text":
                        content = (content_item.get("text") or "").strip()
                        if content:
                            user_messages.append(content)
        else:
            return "\n".join(user_messages[::-1])
    return "\n".join(user_messages[::-1])


def get_last_message(messages: Messages, prompt: Optional[str] = None) -> Optional[str]:
    if prompt is None:
        for message in messages[::-1]:
            content = to_string(message.get("content")).strip()
            if content:
                prompt = content
    return prompt


def format_media_prompt(messages: Messages, prompt: Optional[str] = None) -> str:
    if prompt is None:
        return get_last_user_message(messages)
    return prompt


def format_prompt_max_length(messages: Messages, max_lenght: int) -> str:
    prompt = format_prompt(messages)
    start = len(prompt)
    if start > max_lenght:
        if len(messages) > 6:
            prompt = format_prompt(messages[:3] + messages[-3:])
        if len(prompt) > max_lenght:
            if len(messages) > 2:
                prompt = format_prompt(
                    [m for m in messages if m["role"] == "system"] + messages[-1:]
                )
            if len(prompt) > max_lenght:
                prompt = to_string(messages[-1]["content"])
        debug.log(f"Messages trimmed from: {start} to: {len(prompt)}")
    return prompt


def get_random_string(length: int = 10) -> str:
    """
    Generate a random string of specified length, containing lowercase letters and digits.

    Args:
        length (int, optional): Length of the random string to generate. Defaults to 10.

    Returns:
        str: A random string of the specified length.
    """
    return "".join(
        random.choice(string.ascii_lowercase + string.digits) for _ in range(length)
    )


def get_random_hex(length: int = 32) -> str:
    """
    Generate a random hexadecimal string with n length.

    Returns:
        str: A random hexadecimal string of n characters.
    """
    return "".join(random.choice("abcdef" + string.digits) for _ in range(length))


def filter_none(**kwargs: Any) -> dict[str, Any]:
    return {key: value for key, value in kwargs.items() if value is not None}


async def async_concat_chunks(chunks: AsyncIterator[Any]) -> str:
    return concat_chunks([chunk async for chunk in chunks])


def concat_chunks(chunks: Iterable[Any]) -> str:
    return "".join(
        [
            str(chunk)
            for chunk in chunks
            if chunk
            and not isinstance(chunk, (JsonResponse, HiddenResponse, Exception))
        ]
    )


def format_cookies(cookies: Cookies) -> str:
    return "; ".join([f"{k}={v}" for k, v in cookies.items()])


def _has_image_in_messages(messages: Messages) -> bool:
    has_image = False
    for m in messages:
        if isinstance(m.get("content"), list):
            for c in m.get("content"):
                if isinstance(c, dict) and c.get("type") == "image_url":
                    has_image = True
                    break
            if has_image:
                break
    return has_image