from __future__ import annotations

import requests
import json
import base64
from typing import Any, Optional, cast

from ..helper import filter_none
from ...typing import AsyncResult, Messages, MediaListType
from ...requests import StreamSession, raise_for_status
from ...providers.response import FinishReason, ToolCalls, Usage
from ...errors import MissingAuthError
from ...image import to_bytes, is_accepted_format
from ..template import OpenaiTemplate


class Anthropic(OpenaiTemplate):
    label = "Anthropic API"
    url = "https://console.anthropic.com"
    screenshot_url = "https://anthropic.com"
    login_url = "https://console.anthropic.com/settings/keys"
    working = True
    base_url = "https://api.anthropic.com/v1"
    needs_auth = True
    supports_stream = True
    supports_system_message = True
    supports_message_history = True
    default_model = "claude-sonnet-4-6"

    # Current Claude models. Claude 3.x, Sonnet 4, Opus 4 and Opus 4.1 are
    # retired and return 404 not_found_error from the Messages API.
    models = [
        # Claude 5 models
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
        # Claude 4.x models
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-haiku-4-5",
    ]

    models_aliases = {
        "claude-4.6-opus": "claude-opus-4-6",
        "claude-4.6-sonnet": "claude-sonnet-4-6",
        "claude-4.5-haiku": "claude-haiku-4-5",
    }

    @classmethod
    def get_models(cls, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        if not cls.models:
            url = f"https://api.anthropic.com/v1/models"
            headers = {
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            }
            if api_key:
                headers["x-api-key"] = api_key
            response = requests.get(url, headers=headers)
            raise_for_status(response)
            models = response.json()
            cls.models = [model["id"] for model in models["data"]]
        return cls.models

    # Anthropic Messages API parameters, not the OpenAI ones of the template.
    @classmethod
    async def create_async_generator(  # type: ignore[override]
        cls,
        model: str,
        messages: Messages,
        proxy: Optional[str] = None,
        timeout: int = 120,
        media: Optional[MediaListType] = None,
        api_key: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: int = 4096,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[list[str]] = None,
        stream: bool = False,
        headers: Optional[dict[str, Any]] = None,
        impersonate: Optional[str] = None,
        tools: Optional[list[Any]] = None,
        beta_headers: Optional[list[Any]] = None,
        extra_body: dict[str, Any] = {},
        **kwargs: Any,
    ) -> AsyncResult:
        if api_key is None:
            raise MissingAuthError('Add a "api_key"')

        # Handle image inputs
        if media is not None:
            insert_images = []
            for image, _ in media:
                image_data = to_bytes(image)
                insert_images.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": is_accepted_format(image_data),
                            "data": base64.b64encode(image_data).decode(),
                        },
                    }
                )
            messages[-1]["content"] = cast(Any, [
                *insert_images,
                {"type": "text", "text": messages[-1]["content"]},
            ])

        # Extract system messages
        system: Optional[str] = "\n".join(
            [
                str(message["content"])
                for message in messages
                if message.get("role") == "system"
            ]
        )
        if system:
            messages = [
                message for message in messages if message.get("role") != "system"
            ]
        else:
            system = None

        # Get model name
        model_name = cls.get_model(model, api_key=api_key)

        # Special handling for Opus 4.1 parameters<!--citation:6-->
        if "opus-4-1" in model_name:
            # Opus 4.1 doesn't allow both temperature and top_p
            if temperature is not None and top_p is not None:
                top_p = None  # Prefer temperature over top_p

        async with StreamSession(
            proxy=proxy,
            headers=cls.get_headers(stream, api_key, headers, beta_headers),
            timeout=timeout,
            impersonate=impersonate,
        ) as session:
            data = filter_none(
                messages=messages,
                model=model_name,
                temperature=temperature,
                max_tokens=max_tokens,
                top_k=top_k,
                top_p=top_p,
                stop_sequences=stop,
                system=system,
                stream=stream,
                tools=tools,
                **extra_body,
            )
            async with session.post(f"{cls.base_url}/messages", json=data) as response:
                await raise_for_status(response)
                if not stream:
                    data = await response.json()
                    cls.raise_error(data)
                    tool_calls = []
                    if "type" in data and data["type"] == "message":
                        for content in data["content"]:
                            if content["type"] == "text":
                                yield content["text"]
                            elif content["type"] == "tool_use":
                                tool_calls.append(
                                    {
                                        "id": content["id"],
                                        "type": "function",
                                        "function": {
                                            "name": content["name"],
                                            "arguments": json.dumps(content["input"]),
                                        },
                                    }
                                )
                        if tool_calls:
                            yield ToolCalls(tool_calls)
                        if data.get("stop_reason") == "end_turn":
                            yield FinishReason("stop")
                        elif data.get("stop_reason") == "max_tokens":
                            yield FinishReason("length")
                        if "usage" in data:
                            yield Usage(**data["usage"])
                else:
                    content_block = None
                    partial_json = []
                    tool_calls = []
                    async for line in response.iter_lines():
                        if line.startswith(b"data: "):
                            chunk = line[6:]
                            if chunk == b"[DONE]":
                                break
                            data = json.loads(chunk)
                            cls.raise_error(data)
                            if "type" in data:
                                if data["type"] == "content_block_start":
                                    content_block = data["content_block"]
                                elif data["type"] == "content_block_delta":
                                    if (
                                        content_block
                                        and content_block["type"] == "text"
                                    ):
                                        yield data["delta"]["text"]
                                    elif (
                                        content_block
                                        and content_block["type"] == "tool_use"
                                    ):
                                        partial_json.append(
                                            data["delta"]["partial_json"]
                                        )
                                elif data["type"] == "message_delta":
                                    if data["delta"].get("stop_reason") == "end_turn":
                                        yield FinishReason("stop")
                                    elif (
                                        data["delta"].get("stop_reason") == "max_tokens"
                                    ):
                                        yield FinishReason("length")
                                    if "usage" in data:
                                        yield Usage(**data["usage"])
                                elif data["type"] == "content_block_stop":
                                    if (
                                        content_block
                                        and content_block["type"] == "tool_use"
                                    ):
                                        tool_calls.append(
                                            {
                                                "id": content_block["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": content_block["name"],
                                                    "arguments": "".join(partial_json),
                                                },
                                            }
                                        )
                                        partial_json = []
                                    content_block = None
                    if tool_calls:
                        yield ToolCalls(tool_calls)

    @classmethod
    def get_headers(
        cls,
        stream: bool,
        api_key: Optional[str] = None,
        headers: Optional[dict[str, Any]] = None,
        beta_headers: Optional[list[Any]] = None,
    ) -> dict[str, Any]:
        result = {
            "Accept": "text/event-stream" if stream else "application/json",
            "Content-Type": "application/json",
            **({"x-api-key": api_key} if api_key is not None else {}),
            "anthropic-version": "2023-06-01",
            **({} if headers is None else headers),
        }

        # Add beta headers for special features<!--citation:6--><!--citation:7--><!--citation:8-->
        if beta_headers:
            result["anthropic-beta"] = ",".join(beta_headers)

        return result
