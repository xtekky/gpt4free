from __future__ import annotations

import asyncio

import requests

from ..helper import filter_none, format_media_prompt
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin, RaiseErrorMixin
from ...typing import Union, AsyncResult, Messages, MediaListType
from ...requests import StreamSession, raise_for_status, sse_stream
from ...requests.pass_hop import add_pass_hop
from ...tools.tool_support import normalize_stream_tool_calls
from ...image import use_aspect_ratio
from ...image.copy_images import save_response_media
from ...providers.response import *
from ...tools.media import render_messages
from ...config import SPACE_URL, AppConfig
from ...version import get_user_agent
from ...errors import MissingAuthError
from ... import debug
from typing import Any, Optional, Protocol, cast


class OpenaiTemplate(AsyncGeneratorProvider, ProviderModelMixin, RaiseErrorMixin):
    base_url = ""
    backup_url: Optional[str] = None
    api_key: Optional[str] = None
    api_endpoint: Optional[str] = None
    supports_message_history = True
    supports_system_message = True
    default_model: Optional[str] = ""
    fallback_models: list[str] = []
    sort_models = True
    models_needs_auth = False
    use_model_names = False
    ssl: Any = None
    add_user = True
    use_image_size = False
    max_tokens: Optional[int] = None
    supports_native_tools: bool = True
    _checked_api_keys: dict[str, Any] = {}
    add_thought_signature: Optional[bool] = None
    headers: dict[str, str] = {
        "Content-Type": "application/json"
    }

    @classmethod
    async def get_quota(cls, *, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        """Get the quota information for the API key."""
        if not api_key:
            from ...tools.run_tools import AuthManager

            api_key = AuthManager.load_api_key(cls)
        if api_key and cls.models_needs_auth and cls.quota_url is None:
            cls.quota_url = f"{cls.base_url or cls.backup_url}/models"
        if cls.quota_url is not None:
            return await super().get_quota(api_key=api_key, **kwargs)
        if not api_key and cls.needs_auth:
            raise MissingAuthError("API key is required.")
        raise NotImplementedError("Quota URL is not defined for this provider.")

    @classmethod
    async def get_health(cls, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        """Check provider availability without issuing a chat completion request."""
        if not api_key:
            from ...tools.run_tools import AuthManager

            api_key = AuthManager.load_api_key(cls)
        if cls.health_url is not None or cls.quota_url is not None:
            return await super().get_health(api_key=api_key, **kwargs)
        if not api_key and cls.needs_auth:
            raise MissingAuthError("API key is required.")
        # No dedicated endpoint: probe the model listings instead. The backup
        # URL is tried first because it is the one that works without a key.
        candidates = []
        for base in (cls.backup_url, cls.base_url):
            if base and f"{base}/models" not in candidates:
                candidates.append(f"{base}/models")
        if not candidates:
            raise NotImplementedError(
                f"{cls.__name__} does not implement get_health method"
            )
        result: Optional[dict[str, Any]] = None
        for url in candidates:
            result = await cls.probe_health(url, api_key)
            if result["ok"]:
                break
        assert result is not None
        return result

    @classmethod
    async def test_api_key(cls, api_key: str) -> dict[str, Any]:
        if api_key in cls._checked_api_keys:
            return cast(dict[str, Any], cls._checked_api_keys[api_key])
        url = f"{cls.base_url}/chat/completions"
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        json_data = {
            **({"model": cls.default_model} if cls.default_model else {}),
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
            "reasoning_effort": cls.default_reasoning_effort,
        }
        headers["User-Agent"] = get_user_agent()
        async with StreamSession() as session:
            async with session.post(url, headers=headers, json=json_data) as response:
                await raise_for_status(response)
                result = await response.json()
                cls._checked_api_keys[api_key] = result
                return cast(dict[str, Any], result)

    @classmethod
    def is_provider_api_key(cls, api_key: str) -> bool:
        return True if (
            api_key
            and isinstance(api_key, str)
            and not api_key.startswith("g4f_")
            and not api_key.startswith("gfs_")
        ) else False

    @classmethod
    def _resolve_base_url(cls, api_key: Optional[str] = None, base_url: Optional[str] = None) -> tuple[str, Optional[str]]:
        """Pick the effective base URL, treating empty strings as unset.

        Returns ``(base_url, api_key)``; the API key is cleared when the
        chosen URL is not the g4f.space gateway it was issued for, and
        filled from the app config for gateway URLs without a key.
        """
        if isinstance(base_url, str):
            base_url = base_url.strip().rstrip("/") or None
        if base_url is None:
            if api_key and cls.is_provider_api_key(api_key):
                base_url = cls.base_url
            else:
                base_url = cls.backup_url or cls.base_url
                if not (base_url or "").startswith(SPACE_URL):
                    api_key = None
            if isinstance(base_url, str):
                base_url = base_url.strip().rstrip("/") or None
            if base_url is None:
                raise NotImplementedError(
                    "No base_url or backup_url specified."
                )
            if base_url.startswith(SPACE_URL) and not api_key:
                api_key = AppConfig.g4f_space_api_key
        return base_url, api_key

    @classmethod
    def get_models(
        cls,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs: Any,
    ) -> list[str]:
        if not cls.models:
            try:
                if api_key is None and cls.api_key is not None:
                    api_key = cls.api_key
                if (
                    cls.models_needs_auth
                    and (not api_key
                    or AppConfig.disable_custom_api_key
                    or not cls.is_provider_api_key(api_key))
                ):
                    from ...tools.run_tools import AuthManager

                    api_key = AuthManager.load_api_key(cls)
                explicit_base_url = bool(
                    isinstance(base_url, str) and base_url.strip()
                )
                base_url, api_key = cls._resolve_base_url(api_key, base_url)
                if not explicit_base_url:
                    if cls.needs_auth and cls.models_needs_auth and not api_key:
                        raise MissingAuthError("API key is required.")
                elif (
                    not base_url.startswith(SPACE_URL)
                    and api_key
                    and (api_key.startswith("g4f_") or api_key.startswith("gfs_"))
                ):
                    raise ValueError("Invalid API key for the specified base_url.")

                # Plain requests, not StreamSession: add the loop guard here.
                response = requests.get(
                    f"{base_url}/models",
                    headers=add_pass_hop(base_url, cls.get_headers(False, api_key)),
                    verify=cls.ssl,
                    timeout=timeout,
                )
                response.raise_for_status()
                data = response.json()
                data = (
                    data.get("data", data.get("models"))
                    if isinstance(data, dict)
                    else data
                )
                if (not cls.needs_auth or cls.models_needs_auth or api_key) and data:
                    cls.live += 1
                cls.image_models = [
                    model.get("model")
                    if model.get("model")
                    else model.get("name")
                    if cls.use_model_names
                    else model.get("id", model.get("name"))
                    for model in data
                    if model.get("image")
                    or model.get("type") == "image"
                    or model.get("supports_images")
                ]
                for model in data:
                    if not model.get("image") and model.get("type") != "image" and not model.get("supports_images"):
                        continue
                    if cls.use_model_names:
                        cls.image_models.append(model.get("name"))
                        continue
                    cls.image_models.append(
                        model.get("model") if model.get("model")
                        else model.get("id", model.get("name"))
                    )
                cls.vision_models = cls.vision_models.copy()
                for model in data:
                    if not model.get("vision"):
                        continue
                    if cls.use_model_names:
                        cls.vision_models.append(model.get("name"))
                        continue
                    cls.vision_models.append(
                        model.get("model") if model.get("model")
                        else model.get("id", model.get("name"))
                    )
                new_models: dict[str, Any] = {}
                for model in data:
                    if cls.use_model_names:
                        model_id = model.get("name")
                    else:
                        model_id = model.get("model") if model.get("model") else model.get("id", model.get("name"))
                    new_models[model_id] = {"id": model_id, **model}
                cls.models = cast(Any, new_models)
                cls.models_count = {}
                for model in data:
                    if not len(model.get("providers", [])):
                        continue
                    if cls.use_model_names:
                        model_id = model.get("name")
                    else:
                        model_id = model.get("model") if model.get("model") else model.get("id", model.get("name"))
                    cls.models_count[model_id] = len(
                        model.get("providers", [])
                    )
                if cls.sort_models and isinstance(cls.models, list):
                    cls.models.sort()
            except MissingAuthError:
                raise
            except Exception as e:
                if cls.fallback_models:
                    debug.error(e)
                    return cls.fallback_models
                raise
        return cls.models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        *,
        proxy: Optional[str] = None,
        conversation: Optional[JsonConversation] = None,
        media: Optional[MediaListType] = None,
        api_key: Optional[str] = None,
        api_endpoint: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        stop: Optional[Union[str, list[str]]] = None,
        stream: Optional[bool] = None,
        prompt: Optional[str] = None,
        user: Optional[str] = None,
        headers: Optional[dict[str, Any]] = None,
        impersonate: Optional[str] = None,
        download_media: bool = True,
        extra_parameters: list[str] = [
            "tools",
            "parallel_tool_calls",
            "tool_choice",
            "reasoning_effort",
            "logit_bias",
            "modalities",
            "audio",
            "stream_options",
            "include_reasoning",
            "response_format",
            "max_completion_tokens",
            "reasoning_effort",
            "search_settings",
            "prompt_cache_key",
        ],
        extra_body: Optional[dict[str, Any]] = None,
        yield_request: bool = True,
        **kwargs: Any,
    ) -> AsyncResult:
        if api_key is None and cls.api_key is not None:
            api_key = cls.api_key
        base_url, api_key = cls._resolve_base_url(api_key, base_url)
        if cls.needs_auth and api_key is None:
            raise MissingAuthError('Add a "api_key"')
        async with StreamSession(
            proxy=proxy,
            headers=cls.get_headers(bool(stream), api_key, headers),
            impersonate=impersonate,
        ) as session:
            if cls.models:
                model = cls.get_model(model, api_key=api_key, base_url=base_url)
            else:
                # The first lookup downloads the model list with blocking
                # `requests`; run it in a thread so the event loop (and every
                # other in-flight stream on it) is not frozen meanwhile.
                model = await asyncio.to_thread(
                    cls.get_model, model, api_key=api_key, base_url=base_url
                )

            # Proxy for image generation feature
            if model and model in cls.image_models or prompt:
                prompt = format_media_prompt(messages, prompt)
                size = use_aspect_ratio(
                    {"width": kwargs.get("width"), "height": kwargs.get("height")},
                    kwargs.get("aspect_ratio", None) or "",
                )
                size = (
                    {"size": f"{size['width']}x{size['height']}", **size}
                    if cls.use_image_size and "width" in size and "height" in size
                    else size
                )
                data = {"prompt": prompt, "model": model, **size}

                # Handle media if provided
                if media is not None:
                    data["image_url"] = next(
                        (
                            media_url
                            for media_url, _ in media
                            if isinstance(media_url, str)
                            and media_url.startswith(("http://", "https://"))
                        ),
                        None,
                    )
                async with session.post(
                    f"{base_url.rstrip('/')}/images/generations", json=data, ssl=cls.ssl
                ) as response:
                    content_type = response.headers.get("content-type", "")
                    if content_type.startswith("application/json"):
                        data = await response.json()
                        cls.raise_error(data, response.status, response.headers)
                        model = data.get("model")
                        if model:
                            yield ProviderInfo(**cls.get_dict(), model=model)
                    elif content_type.startswith("text/plain"):
                        raise Exception("Unexpected response: " + await response.text())
                    else:
                        raise Exception("Unexpected content type: " + content_type)
                    await raise_for_status(response)
                    yield ImageResponse(
                        [
                            f"data:image/png;base64,{image['b64_json']}"
                            if image.get("url") is None
                            else image["url"]
                            for image in data["data"]
                        ],
                        prompt,
                    )
                return

            if cls.add_thought_signature or "gemini" in model:
                for msg in messages:
                    tool_calls = msg.get("tool_calls")
                    if msg["role"] == "assistant" and tool_calls:
                        parts = []
                        content = msg.get("content")
                        if isinstance(content, str) and content.strip():
                            parts.append({"text": content})
                        for tool_call in tool_calls:
                            tool_call_dict = cast(dict[str, Any], tool_call)
                            if tool_call_dict.get("type") == "function":
                                if "extra_content" not in tool_call_dict:
                                    tool_call_dict["extra_content"] = {}
                                if "google" not in tool_call_dict["extra_content"]:
                                    tool_call_dict["extra_content"]["google"] = {}
                                if "thought_signature" not in tool_call_dict.get("extra_content", {}).get("google", {}):
                                    tool_call_dict["extra_content"]["google"][
                                        "thought_signature"
                                    ] = "skip_thought_signature_validator"

            if stream or stream is None:
                kwargs.setdefault("stream_options", {"include_usage": True})
            extra_params = {
                key: kwargs[key] for key in extra_parameters if key in kwargs
            }
            if extra_body is None:
                extra_body = {}
            data = filter_none(
                messages=list(render_messages(messages, media)),
                model=model,
                temperature=temperature,
                max_tokens=max_tokens if max_tokens is not None else cls.max_tokens,
                top_p=top_p,
                stop=stop,
                stream="audio" not in extra_params if stream is None else stream,
                user=user if cls.add_user else None,
                conversation=conversation.get_dict() if conversation else None,
                **extra_params,
                **extra_body,
            )
            if api_endpoint is None:
                if api_endpoint is None:
                    api_endpoint = cls.api_endpoint
                if api_endpoint is None:
                    api_endpoint = f"{base_url.rstrip('/')}/chat/completions"
            if yield_request:
                yield JsonRequest.from_dict(data)
            # Drop parameters this upstream already rejected earlier
            cache_key: tuple[Any, ...] = (base_url, model)
            for key in _UNSUPPORTED_PARAMS.get(cache_key, set()):
                data.pop(key, None)
            if cache_key in _FLATTEN_CONTENT:
                data["messages"] = flatten_text_content(data["messages"])
            for _attempt in range(_MAX_COMPAT_RETRIES + 1):
                async with session.post(api_endpoint, json=data, ssl=cls.ssl) as response:
                    if response.status == 400 and _attempt < _MAX_COMPAT_RETRIES:
                        error_text = await response.text()
                        if _apply_compat_fix(data, error_text, cache_key):
                            continue
                        await raise_for_status(response, _extract_error_message(error_text))
                    async for chunk in read_response(
                        response,
                        bool(stream),
                        prompt or "",
                        cls.get_dict(),
                        download_media,
                        yield_request=yield_request,
                    ):
                        yield chunk
                    return

    @classmethod
    def get_headers(
        cls, stream: bool, api_key: Optional[str] = None, headers: Optional[dict[str, Any]] = None
    ) -> dict[str, Any]:
        return {
            "Accept": "text/event-stream" if stream else "application/json",
            "User-Agent": get_user_agent(),
            **cls.headers,
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            **({} if headers is None else headers),
        }


class _ReadableResponse(Protocol):
    """What read_response needs; satisfied by both the curl_cffi
    StreamResponse and a plain aiohttp ClientResponse (Pollinations)."""

    @property
    def ok(self) -> bool: ...
    @property
    def status(self) -> int: ...
    @property
    def headers(self) -> Any: ...
    async def json(self) -> Any: ...
    async def text(self) -> str: ...


async def read_response(
    response: _ReadableResponse,
    stream: bool,
    prompt: str,
    provider_info: dict[str, Any],
    download_media: bool,
    yield_request: bool = True,
) -> AsyncResult:
    if yield_request:
        # Rate-limit counters, request ids etc., passed on by the API.
        from ...providers.upstream_headers import is_forwarded
        yield HeadersResponse.from_dict(
            {
                key: value
                for key, value in response.headers.items()
                if is_forwarded(key)
            }
        )
    content_type = response.headers.get(
        "content-type", "text/event-stream" if stream else "application/json"
    )
    model: Optional[str] = None
    if content_type.startswith("application/json"):
        data = await response.json()
        if isinstance(data, list):
            data = next(iter(data), {})
        if yield_request and isinstance(data, dict):
            yield JsonResponse.from_dict(data)
        OpenaiTemplate.raise_error(data, response.status, response.headers)
        await raise_for_status(response)
        model = data.get("model")
        if model:
            yield ProviderInfo(**provider_info, model=model)
        if "usage" in data:
            yield Usage.from_dict(data["usage"])
        if "conversation" in data:
            yield JsonConversation.from_dict(data["conversation"])
        if "choices" in data:
            choice = next(iter(data["choices"]), None)
            message = choice.get("message", {}) if choice else {}
            if choice and "content" in message and message["content"]:
                yield message["content"].strip()
            if "tool_calls" in message:
                yield ToolCalls(message["tool_calls"])
            if choice:
                reasoning_content = choice.get("delta", {}).get(
                    "reasoning_content", choice.get("delta", {}).get("reasoning")
                )
                if reasoning_content:
                    yield Reasoning(reasoning_content, status="")
            audio = message.get("audio", {})
            if "data" in audio:
                if download_media:
                    async for chunk in save_response_media(audio, prompt, [model]):
                        yield chunk
                else:
                    yield AudioResponse(
                        f"data:audio/mpeg;base64,{audio['data']}",
                        transcript=audio.get("transcript"),
                    )
            if (
                choice
                and "finish_reason" in choice
                and choice["finish_reason"] is not None
            ):
                yield FinishReason(choice["finish_reason"])
                return
    elif content_type.startswith("text/event-stream"):
        await raise_for_status(response)
        reasoning = False
        first = True
        model_returned = False
        tool_calls_index = 0
        async for data in sse_stream(response):
            yield JsonResponse.from_dict(data)
            OpenaiTemplate.raise_error(data)
            model = data.get("model")
            if not model_returned and model:
                yield ProviderInfo(**provider_info, model=model)
                model_returned = True
            choice = next(iter(data.get("choices", [])), None)
            if choice:
                content = choice.get("delta", {}).get("content")
                if content:
                    if first:
                        content = content.lstrip()
                    if content:
                        first = False
                        if reasoning:
                            yield Reasoning(status="")
                            reasoning = False
                        yield content
                tool_calls = choice.get("delta", {}).get("tool_calls")
                if tool_calls:
                    normalized_calls = normalize_stream_tool_calls(
                        tool_calls, tool_calls_index
                    )
                    tool_calls_index += len(normalized_calls)
                    yield ToolCalls(normalized_calls)
                reasoning_content = choice.get("delta", {}).get(
                    "reasoning_content", choice.get("delta", {}).get("reasoning")
                )
                if reasoning_content:
                    reasoning = True
                    yield Reasoning(reasoning_content)
            if "usage" in data and data["usage"] and "total_tokens" in data["usage"]:
                yield Usage.from_dict(data["usage"])
            if "conversation" in data and data["conversation"]:
                yield JsonConversation.from_dict(data["conversation"])
            if choice and choice.get("finish_reason") is not None:
                yield FinishReason(choice["finish_reason"])
    else:
        await raise_for_status(response)
        async for chunk in save_response_media(response, prompt, [model] if model else []):
            yield chunk


# ---------------------------------------------------------------------------
# Upstream compatibility self-healing
#
# Many OpenAI-compatible backends (Groq, Gemini's OpenAI endpoint, Cloudflare
# Workers AI, ...) reject optional fields that clients such as Codex/Hermes
# send (e.g. `prompt_cache_key`, `reasoning_effort`). Instead of failing the
# whole request we drop the rejected field, retry once, and remember the
# result per (base_url, model) so later requests skip the extra round trip.
# ---------------------------------------------------------------------------
import re as _re
import json as _json

_MAX_COMPAT_RETRIES = 3
_UNSUPPORTED_PARAMS: dict[tuple[Any, ...], set[str]] = {}
_FLATTEN_CONTENT: set[tuple[Any, ...]] = set()

# Optional fields that are safe to drop without changing the request meaning.
_DROPPABLE_PARAMS = {
    "prompt_cache_key",
    "reasoning_effort",
    "stream_options",
    "include_reasoning",
    "search_settings",
    "parallel_tool_calls",
    "logit_bias",
    "user",
    "conversation",
    "max_completion_tokens",
    "service_tier",
    "store",
    "metadata",
}

_PARAM_PATTERNS = (
    _re.compile(r"property '([A-Za-z0-9_]+)' is unsupported"),
    _re.compile(r'Unknown name \\*"([A-Za-z0-9_]+)\\*"'),
    _re.compile(r"`([A-Za-z0-9_]+)` is not supported"),
    _re.compile(r"Unrecognized request argument supplied: ([A-Za-z0-9_]+)"),
    _re.compile(r"'([A-Za-z0-9_]+)' is not (?:a )?(?:supported|permitted|allowed)"),
    _re.compile(r"Extra inputs are not permitted[^\n]*?'([A-Za-z0-9_]+)'"),
)


def _extract_error_message(text: str) -> str:
    try:
        payload = _json.loads(text)
    except (ValueError, TypeError):
        return text
    if isinstance(payload, list):
        payload = payload[0] if payload else {}
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            return error.get("message") or text
        errors = payload.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            return errors[0].get("message") or text
        if isinstance(error, str):
            return error
    return text


def flatten_text_content(messages: list[Any]) -> list[Any]:
    """Turn text-only content-part arrays into plain strings."""
    result = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and all(
            isinstance(part, dict) and part.get("type", "text") == "text" for part in content
        ):
            message = {
                **message,
                "content": "\n".join(str(part.get("text", "")) for part in content),
            }
        result.append(message)
    return result


def _apply_compat_fix(data: dict[str, Any], error_text: str, cache_key: tuple[Any, ...]) -> bool:
    """Mutate `data` to work around a 400 error. Returns True if a retry makes sense."""
    for pattern in _PARAM_PATTERNS:
        for name in pattern.findall(error_text):
            if name in data and name in _DROPPABLE_PARAMS:
                data.pop(name, None)
                _UNSUPPORTED_PARAMS.setdefault(cache_key, set()).add(name)
                debug.log(f"OpenaiTemplate: upstream rejected '{name}', retrying without it")
                return True
    # Cloudflare Workers AI style: content must be a string, not an array
    if "not in 'array'" in error_text or "content must be a string" in error_text.lower():
        flattened = flatten_text_content(data.get("messages", []))
        if flattened != data.get("messages"):
            data["messages"] = flattened
            _FLATTEN_CONTENT.add(cache_key)
            debug.log("OpenaiTemplate: upstream wants string content, retrying flattened")
            return True
    return False
