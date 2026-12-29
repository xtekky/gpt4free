from __future__ import annotations

import re
import json
import os
import math
import asyncio
import time
import datetime
import hashlib
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, Dict, List, Optional, Tuple, Union, cast

try:
    from aiofile import async_open

    has_aiofile = True
except ImportError:
    has_aiofile = False

from ..typing import Messages
from ..client.helper import safe_aclose
from ..providers.helper import filter_none
from ..providers.asyncio import run_async, to_sync_generator
from ..providers.response import (
    Reasoning,
    FinishReason,
    Sources,
    Usage,
    ProviderInfo,
    HeadersResponse,
    JsonConversation,
)
from .optimize_request import optimize_request
from .token_optimizer import optimize_messages
from .headroom import optimize_messages as headroom_optimize_messages
from ..providers.types import ProviderType
from ..providers.base_provider import (
    get_async_provider_method,
    get_provider_method,
    wait_for,
)
from ..cookies import get_cache_path
from ..config import AppConfig
from .web_search import do_search, get_search_message
from .auth import AuthManager as AuthManager
from .tool_support import normalize_tool_defs, normalize_tool_calls
from .. import debug
from ..providers.retry_after import FailedRequests
from .request_store import RequestRecord



# ---- In-memory conversation cache -------------------------------------------
# Stores the ``JsonConversation`` session state yielded by the underlying
# provider, keyed by a hash of all messages except the last user message and the
# last assistant/bot response (combined with the model name).  When the same
# conversation prefix is seen again the cached ``JsonConversation`` is passed to
# the provider so it can continue the session without starting fresh.
#
# This cache is applied for ALL providers (not only tool-emulated ones) so that
# web-API providers that rely on a server-side conversation handle can resume
# across multi-turn tool interactions.

_conversation_cache: dict[str, dict[str, Any]] = {}
_CACHE_MAX_SIZE = 128
_CACHE_TTL = 3600 * 12  # 1h * 12 = 12h


def _messages_cache_key(messages: Messages, model: str) -> Optional[str]:
    """Build a cache key from all messages except the last user message and the
    last assistant/bot response, combined with the model name.

    Returns ``None`` when there is no conversation history to cache on (e.g.
    only a single user message with no prior turns).
    """
    if not messages:
        return None
    last_user_idx = None
    last_assistant_idx = None
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user" and last_user_idx is None:
            last_user_idx = i
        elif role == "assistant" and last_assistant_idx is None:
            last_assistant_idx = i
        if last_user_idx is not None and last_assistant_idx is not None:
            break
    exclude = {idx for idx in (last_user_idx, last_assistant_idx) if idx is not None}
    if len(exclude) >= len(messages):
        return None
    parts = [model] if model else []
    for i, msg in enumerate(messages):
        if i in exclude:
            continue
        try:
            parts.append(
                json.dumps(msg, sort_keys=True, ensure_ascii=True, default=str)
            )
        except Exception:
            return None
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _cache_get(key: Optional[str]) -> Optional[JsonConversation]:
    """Return cached ``JsonConversation`` for *key* or ``None`` on miss / expiry."""
    if not key:
        return None
    entry = _conversation_cache.get(key)
    if entry is None:
        return None
    if time.time() - entry["time"] > _CACHE_TTL:
        _conversation_cache.pop(key, None)
        return None
    return cast(JsonConversation, entry["conversation"])


def _cache_put(key: Optional[str], conversation: JsonConversation) -> None:
    """Store *conversation* under *key*, evicting oldest entries when full."""
    if not key or conversation is None:
        return
    if len(_conversation_cache) >= _CACHE_MAX_SIZE:
        oldest = sorted(_conversation_cache.items(), key=lambda kv: kv[1]["time"])
        for k, _ in oldest[: max(1, len(_conversation_cache) - _CACHE_MAX_SIZE + 1)]:
            _conversation_cache.pop(k, None)
    _conversation_cache[key] = {"conversation": conversation, "time": time.time()}


# Constants
BUCKET_INSTRUCTIONS = """
Instruction: Make sure to add the sources of cites using [[domain]](Url) notation after the reference. Example: [[a-z0-9.]](http://example.com)
"""

TOOL_NAMES = {
    "SEARCH": "search_tool",
}


def is_provider_api_key(api_key: Any) -> bool:
    return bool(
        isinstance(api_key, str)
        and api_key
        and not api_key.startswith("g4f_")
        and not api_key.startswith("gfs_")
    )


def provider_supports_native_tools(provider: ProviderType) -> bool:
    """Return True if the provider supports native OpenAI-style tool calls.

    Providers that extend ``OpenaiTemplate`` (or set ``supports_native_tools = True``)
    are assumed to forward ``tools``/``tool_choice`` to an OpenAI-compatible endpoint
    and therefore do not need prompt-injection emulation.
    """
    return bool(getattr(provider, "supports_native_tools", False))


class ToolHandler:
    """Handles processing of different tool types"""

    @staticmethod
    def validate_arguments(data: dict[str, Any]) -> dict[str, Any]:
        """Validate and parse tool arguments"""
        if "arguments" in data:
            if isinstance(data["arguments"], str):
                data["arguments"] = json.loads(data["arguments"])
            if not isinstance(data["arguments"], dict):
                raise ValueError(
                    "Tool function arguments must be a dictionary or a json string"
                )
            else:
                return filter_none(**data["arguments"])
        else:
            return {}

    @staticmethod
    async def process_search_tool(
        messages: Messages, tool: dict[str, Any]
    ) -> Tuple[Messages, Optional[Sources]]:
        """Process search tool requests"""
        messages = copy_request(messages)
        args = ToolHandler.validate_arguments(tool["function"])
        content = messages[-1].get("content")
        if not isinstance(content, str):
            return messages, None
        messages[-1]["content"], sources = await do_search(content, **args)
        return messages, sources

    @staticmethod
    async def process_tools(
        messages: Messages, tool_calls: List[dict[str, Any]], provider: Any
    ) -> Tuple[Messages, Optional[Sources], Dict[str, Any]]:
        """Process all tool calls and return updated messages and kwargs"""
        if not tool_calls:
            return messages, None, {}

        extra_kwargs: Dict[str, Any] = {}
        messages = messages.copy()
        sources: Optional[Sources] = None

        for tool in tool_calls:
            if tool.get("type") != "function":
                continue

            function_name = tool.get("function", {}).get("name")

            debug.log(f"Processing tool call: {function_name}")
            if function_name == TOOL_NAMES["SEARCH"]:
                messages, sources = await ToolHandler.process_search_tool(
                    messages, tool
                )

        return messages, sources, extra_kwargs


class ThinkingProcessor:
    """Processes thinking chunks"""

    @staticmethod
    def process_thinking_chunk(
        chunk: str, start_time: float = 0
    ) -> Tuple[float, List[Union[str, Reasoning]]]:
        """Process a thinking chunk and return timing and results."""
        results: List[Union[str, Reasoning]] = []

        # Handle non-thinking chunk
        if not start_time and "<think>" not in chunk and "</think>" not in chunk:
            return 0, [chunk]

        # Handle thinking start
        if "<think>" in chunk and "`<think>`" not in chunk:
            before_think, *after = chunk.split("<think>", 1)

            if before_think:
                results.append(before_think)

            results.append(Reasoning(status="🤔 Is thinking...", is_thinking="<think>"))

            if after:
                after_text = after[0]
                if "</think>" in after_text:
                    thinking_text, *after_end = after_text.split("</think>", 1)
                    results.append(Reasoning(thinking_text))
                    results.append(Reasoning(status="", is_thinking="</think>"))
                    if after_end:
                        results.append(after_end[0])
                    return 0, results
                else:
                    results.append(Reasoning(after_text))

            return time.time(), results

        # Handle thinking end
        if "</think>" in chunk:
            before_end, *after = chunk.split("</think>", 1)

            if before_end:
                results.append(Reasoning(before_end))

            thinking_duration = time.time() - start_time if start_time > 0 else 0

            status = (
                f"Thought for {thinking_duration:.2f}s" if thinking_duration > 1 else ""
            )
            results.append(Reasoning(status=status, is_thinking="</think>"))

            # Make sure to handle text after the closing tag
            if after and after[0].strip():
                results.append(after[0])

            return 0, results

        # Handle ongoing thinking
        if start_time:
            return start_time, [Reasoning(chunk)]

        return start_time, [chunk]


async def perform_web_search(
    messages: Messages, web_search_param: Any
) -> Tuple[Messages, Optional[Sources]]:
    """Perform web search and return updated messages and sources"""
    messages = copy_request(messages)
    sources: Optional[Sources] = None

    if not web_search_param:
        return messages, sources

    try:
        search_query = (
            web_search_param
            if isinstance(web_search_param, str) and web_search_param != "true"
            else None
        )
        content = messages[-1].get("content")
        if isinstance(content, str):
            messages[-1]["content"], sources = await do_search(content, search_query)
    except Exception as e:
        debug.error("Couldn't do web search:", e)

    return messages, sources


def copy_request(value: Any) -> Any:
    """Copy the lists and dicts of a request, sharing everything inside.

    The steps below condense prompts, name tool results and add search
    results in place. Without a copy those edits end up in the caller's own
    message history, and the next request sends them again.
    """
    if isinstance(value, dict):
        return {key: copy_request(item) for key, item in value.items()}
    if isinstance(value, list):
        return [copy_request(item) for item in value]
    return value


def prepare_tool_messages(messages: Messages) -> None:
    """Complete tool messages with the fields that strict providers require."""
    # Kimi K3 tool messages need a resolvable tool name. Resolve it from the
    # assistant tool_calls instead of using the raw tool_call_id (OpenAI ids
    # such as "call_123" are not function names and break other providers).
    resolve_tool_message_names(messages)

    # The `reasoning_content` in the thinking mode must be passed back to the API.
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and message.get("tool_calls")
        ):
            message["reasoning_content"] = message.get("reasoning_content", "")


def resolve_tool_message_names(messages: Messages) -> None:
    """
    Give ``role: tool`` messages a resolvable function name.

    Some providers (e.g. Kimi) require the name, but the OpenAI API only
    guarantees the ``tool_call_id`` on tool messages. Derive the name from the
    assistant ``tool_calls`` (or a ``name:index`` style id) instead of using
    the raw id as the name, which providers like Gemini reject.
    """
    tool_names_by_id = {}
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("tool_calls"), list)
        ):
            for tool_call in message.get("tool_calls") or []:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function") or {}
                if tool_call.get("id") and function.get("name"):
                    tool_names_by_id[tool_call["id"]] = function["name"]
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "tool":
            continue
        tool_call_id = message.get("tool_call_id") or ""
        name = tool_names_by_id.get(tool_call_id)
        if not name and ":" in tool_call_id:
            name = tool_call_id.split(":", 1)[0]
        if name and (
            not message.get("name") or message.get("name") == tool_call_id
        ):
            message["name"] = name


def emulate_tools(
    provider: ProviderType,
    model: str,
    messages: Messages,
    stream: bool,
    kwargs: Dict[str, Any],
) -> AsyncIterator[Any]:
    """The answer of a provider without tool calls, with its calls parsed."""
    from ..providers.tool_support import ToolSupportProvider

    options = {
        key: value
        for key, value in kwargs.items()
        if key not in ("stream", "stream_timeout", "parallel_tool_calls", "web_search")
    }
    return cast(
        AsyncIterator[Any],
        ToolSupportProvider.create_async_generator(
            model=model, messages=messages, stream=stream, provider=provider, **options
        ),
    )


async def async_iter_run_tools(
    provider: ProviderType,
    model: str,
    messages: Messages,
    tool_calls: Optional[List[dict[str, Any]]] = None,
    **kwargs: Any,
) -> AsyncIterator[Any]:
    """Asynchronously run tools and yield results"""

    # Optimize the system prompt and tool descriptions to reduce token usage.
    # This is applied for all providers and the saved tokens are tracked.
    # Opt-in request/response storage (store_request=True or
    # G4F_STORE_REQUESTS=1); records the request as the caller sent it.
    record = RequestRecord.start(provider, model, messages, kwargs)
    messages = copy_request(messages)
    if kwargs.get("tools"):
        kwargs["tools"] = copy_request(kwargs["tools"])
    tools_ref = kwargs.get("tools")
    saved_tokens, _optimize_logs = optimize_request(messages, tools_ref)
    
    # Optional token-optimizer plugin: compress the prompt messages before
    # they reach the provider. Only active when the `token_optimizer` package
    # is installed in the environment.
    to_saved, _to_logs = optimize_messages(messages, tools_ref)
    if to_saved:
        saved_tokens += to_saved
        debug.log(f"Token Optimizer plugin: saved ~{to_saved} tokens")

    # Optional Headroom integration: compress prompt messages when the
    # `headroom-ai` package is installed. Fail-open and cache-safe.
    hr_saved, _hr_logs = headroom_optimize_messages(messages, model=model, tools=tools_ref)
    if hr_saved:
        saved_tokens += hr_saved
        debug.log(f"Headroom: saved ~{hr_saved} tokens")

    prepare_tool_messages(messages)

    tool_emulation = kwargs.pop("tool_emulation", None)
    if tool_emulation is None:
        tool_emulation = os.environ.get("G4F_TOOL_EMULATION", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    stream = bool(kwargs.get("stream"))
    tools = kwargs.get("tools")
    if tools:
        tools = normalize_tool_defs(tools)
        kwargs["tools"] = tools
    if tool_calls:
        tool_calls = normalize_tool_calls(tool_calls)

    # Auto-enable tool emulation for providers without native tool support
    # (i.e. web-API providers that are not OpenaiTemplate subclasses).
    if tools and not tool_calls and not tool_emulation:
        if not provider_supports_native_tools(provider):
            tool_emulation = True

    # Process web search
    sources: Optional[Sources] = None
    web_search = kwargs.get("web_search")
    if web_search:
        debug.log(f"Performing web search with value: {web_search}")
        messages, sources = await perform_web_search(messages, web_search)

    # Get API key
    if (
        not kwargs.get("api_key")
        or AppConfig.disable_custom_api_key
        or not is_provider_api_key(kwargs.get("api_key"))
    ):
        api_key = AuthManager.load_api_key(provider) or kwargs.get("api_key")
        if api_key:
            kwargs["api_key"] = api_key

    # Process tool calls
    if tool_calls:
        messages, sources, extra_kwargs = await ToolHandler.process_tools(
            messages, tool_calls, provider
        )
        kwargs.update(extra_kwargs)

    # Build a cache key from all messages except the last user message and the
    # last assistant/bot response.  A cache hit supplies the cached
    # ``JsonConversation`` to the provider so it can continue the session.
    cache_key = _messages_cache_key(messages, model)
    cached_conversation = _cache_get(cache_key)
    if cached_conversation is not None:
        kwargs["conversation"] = cached_conversation
    conversation: Optional[JsonConversation] = kwargs.get("conversation")

    # Generate response. An identical request that just failed (e.g. a 429
    # with Retry-After) fails fast instead of being sent upstream again.
    failed_key = FailedRequests.key(provider, model, messages, kwargs)
    FailedRequests.check(failed_key)
    response: Any
    if tool_emulation and tools and not tool_calls:
        # Collects the whole answer before the first chunk, so the timeouts
        # between two chunks do not apply.
        response = emulate_tools(provider, model, messages, stream, kwargs)
    else:
        method = get_async_provider_method(provider)
        response = method(model=model, messages=messages, **kwargs)
        timeout = (
            kwargs.get("stream_timeout")
            if getattr(provider, "use_stream_timeout", False)
            else kwargs.get("timeout")
        )
        response = wait_for(response, timeout=timeout) if stream else response

    try:
        usage_model = model or getattr(provider, "default_model", model)
        usage_provider = getattr(provider, "__name__", type(provider).__name__)
        usage_label = getattr(provider, "label", usage_provider)
        completion_tokens = 0
        usage: Optional[Usage] = None
        async for chunk in response:
            if record is not None:
                record.add(chunk)
            if isinstance(chunk, FinishReason):
                if sources is not None:
                    yield sources
                    sources = None
                yield chunk
                continue
            elif isinstance(chunk, Sources):
                sources = None
            elif isinstance(chunk, str):
                completion_tokens += round(len(chunk.encode("utf-8")) / 4)
            elif isinstance(chunk, ProviderInfo):
                usage_model = getattr(chunk, "model", usage_model)
                usage_provider = getattr(chunk, "name", usage_provider)
            elif isinstance(chunk, Usage):
                usage = chunk
            elif isinstance(chunk, JsonConversation):
                conversation = chunk
            yield chunk

        # Store the JsonConversation session state in the cache for reuse on
        # subsequent requests that share the same conversation prefix.
        if cached_conversation is None and conversation is not None:
            _cache_put(cache_key, conversation)
        if usage is None:
            usage = get_usage(messages, completion_tokens)
            yield usage
        if record is not None:
            record.add(usage)
            record.finish()
        usage_payload: Dict[str, Any] = {
            "user": kwargs.get("user"),
            "model": usage_model,
            "provider": usage_provider,
            "label": usage_label,
            **usage.get_dict(),
        }
        estimated_cost = usage_payload.get("pollen_cost") or usage_payload.get("market_cost") or usage_payload.get("estimated_cost")
        if estimated_cost is not None:
            debug.log(f"Model: {usage_model}, Estimated cost: {estimated_cost}")
        prompt_tokens = usage_payload.get("prompt_tokens") or 0
        if saved_tokens:
            usage_payload["saved_tokens"] = saved_tokens
            prompt_tokens += saved_tokens
            saved_percent = (
                round(saved_tokens / prompt_tokens * 100)
                if prompt_tokens > 0 and saved_tokens > 0
                else 0
            )
            debug.log(
                "Saved tokens:",
                (
                    f"{int(saved_tokens/1000)}k"
                    if saved_tokens >= 1000
                    else str(saved_tokens)
                )
                + f"/{prompt_tokens} tokens ({saved_percent}%)",
            )
        prompt_details = usage_payload.get("prompt_tokens_details") or {}
        cached_tokens = prompt_details.get("cached_tokens") or 0
        if cached_tokens > 0 and prompt_tokens > 0:
            debug.log(
                "Cached tokens:",
                (
                    f"{int(cached_tokens/1000)}k"
                    if cached_tokens >= 1000
                    else str(cached_tokens)
                )
                + f"/{prompt_tokens} tokens ({round(cached_tokens / prompt_tokens * 100)}%)",
            )
        write_usage(usage_payload)

        if completion_tokens > 0:
            provider.live += 1
    except Exception as error:
        provider.live -= 1
        FailedRequests.record(failed_key, error)
        if record is not None:
            record.finish(error)
        raise
    finally:
        # Closing this wrapper does not close an "async for" iterator.
        # Stop sequences and token limits can end the stream mid-response.
        await safe_aclose(response)

    # Yield sources if available
    if sources is not None:
        yield sources


def iter_run_tools(
    provider: ProviderType,
    model: str,
    messages: Messages,
    tool_calls: Optional[List[dict[str, Any]]] = None,
    **kwargs: Any,
) -> Iterator[Any]:
    """Run tools synchronously and yield results"""

    # Optimize the system prompt and tool descriptions to reduce token usage.
    # This is applied for all providers and the saved tokens are tracked.
    # Opt-in request/response storage (store_request=True or
    # G4F_STORE_REQUESTS=1); records the request as the caller sent it.
    record = RequestRecord.start(provider, model, messages, kwargs)
    messages = copy_request(messages)
    if kwargs.get("tools"):
        kwargs["tools"] = copy_request(kwargs["tools"])
    tools_ref = kwargs.get("tools")
    saved_tokens, _optimize_logs = optimize_request(messages, tools_ref)

    # Optional token-optimizer plugin: compress the prompt messages before
    # they reach the provider. Only active when the `token_optimizer` package
    # is installed in the environment.
    to_saved, _to_logs = optimize_messages(messages, tools_ref)
    if to_saved:
        saved_tokens += to_saved
        debug.log(f"Token Optimizer plugin: saved ~{to_saved} tokens")

    # Optional Headroom integration: compress prompt messages when the
    # `headroom-ai` package is installed. Fail-open and cache-safe.
    hr_saved, _hr_logs = headroom_optimize_messages(messages, model=model, tools=tools_ref)
    if hr_saved:
        saved_tokens += hr_saved
        debug.log(f"Headroom: saved ~{hr_saved} tokens")

    prepare_tool_messages(messages)

    tool_emulation = kwargs.pop("tool_emulation", None)
    if tool_emulation is None:
        tool_emulation = os.environ.get("G4F_TOOL_EMULATION", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )

    stream = bool(kwargs.get("stream"))
    tools = kwargs.get("tools")
    if tools:
        tools = normalize_tool_defs(tools)
        kwargs["tools"] = tools
    if tool_calls:
        tool_calls = normalize_tool_calls(tool_calls)

    # Auto-enable tool emulation for providers without native tool support
    # (i.e. web-API providers that are not OpenaiTemplate subclasses).
    if tools and not tool_calls and not tool_emulation:
        if not provider_supports_native_tools(provider):
            tool_emulation = True

    # Process web search
    web_search = kwargs.get("web_search")
    sources: Optional[Sources] = None

    if web_search:
        debug.log(f"Performing web search with value: {web_search}")
        try:
            messages, sources = run_async(perform_web_search(messages, web_search))
        except Exception as e:
            debug.error("Couldn't do web search:", e)

    # Get API key if needed
    if (
        not kwargs.get("api_key")
        or AppConfig.disable_custom_api_key
        or not is_provider_api_key(kwargs.get("api_key"))
    ):
        api_key = AuthManager.load_api_key(provider) or kwargs.get("api_key")
        if api_key:
            kwargs["api_key"] = api_key

    # Process tool calls
    if tool_calls:
        for tool in tool_calls:
            if tool.get("type") == "function":
                function_name = tool.get("function", {}).get("name")
                debug.log(f"Processing tool call: {function_name}")
                if function_name == TOOL_NAMES["SEARCH"]:
                    arguments = ToolHandler.validate_arguments(tool["function"])
                    content = messages[-1].get("content")
                    if isinstance(content, str):
                        messages[-1]["content"] = get_search_message(
                            content,
                            raise_search_exceptions=True,
                            **arguments,
                        )

    # Build a cache key from all messages except the last user message and the
    # last assistant/bot response.  A cache hit supplies the cached
    # ``JsonConversation`` to the provider so it can continue the session.
    cache_key = _messages_cache_key(messages, model)
    cached_conversation = _cache_get(cache_key)
    if cached_conversation is not None:
        kwargs["conversation"] = cached_conversation
    conversation: Optional[JsonConversation] = kwargs.get("conversation")

    # Process response chunks
    failed_key = None
    try:
        thinking_start_time = 0.0
        processor = ThinkingProcessor()
        usage_model = model or getattr(provider, "default_model", model)
        usage_provider = getattr(provider, "__name__", type(provider).__name__)
        usage_label = getattr(provider, "label", usage_provider)
        completion_tokens = 0
        usage: Optional[Usage] = None
        failed_key = FailedRequests.key(provider, model, messages, kwargs)
        FailedRequests.check(failed_key)
        response: Any
        if tool_emulation and tools and not tool_calls:
            response = to_sync_generator(
                emulate_tools(provider, model, messages, stream, kwargs), stream=stream
            )
        else:
            method = get_provider_method(provider)
            response = method(model=model, messages=messages, provider=provider, **kwargs)
        for chunk in response:
            if record is not None:
                record.add(chunk)
            if isinstance(chunk, FinishReason):
                if sources is not None:
                    yield sources
                    sources = None
                yield chunk
                continue
            elif isinstance(chunk, Sources):
                sources = None
            elif isinstance(chunk, str):
                completion_tokens += round(len(chunk.encode("utf-8")) / 4)
            elif isinstance(chunk, ProviderInfo):
                usage_model = getattr(chunk, "model", usage_model)
                usage_provider = getattr(chunk, "name", usage_provider)
            elif isinstance(chunk, Usage):
                usage = chunk
            elif isinstance(chunk, JsonConversation):
                conversation = chunk
            if not isinstance(chunk, str):
                yield chunk
                continue

            thinking_start_time, results = processor.process_thinking_chunk(
                chunk, thinking_start_time
            )
            for result in results:
                yield result

        # Store the JsonConversation session state in the cache for reuse on
        # subsequent requests that share the same conversation prefix.
        if cached_conversation is None and conversation is not None:
            _cache_put(cache_key, conversation)
        if usage is None:
            usage = get_usage(messages, completion_tokens)
            yield usage
        if record is not None:
            record.add(usage)
            record.finish()
        usage_payload: Dict[str, Any] = {
            "user": kwargs.get("user"),
            "model": usage_model,
            "provider": usage_provider,
            "label": usage_label,
            **usage.get_dict(),
        }
        cost = usage_payload.get("pollen_cost") or usage_payload.get("market_cost") or usage_payload.get("estimated_cost")
        if cost is not None:
            debug.log(f"Cost: {cost}")
        if saved_tokens:
            usage_payload["saved_tokens"] = saved_tokens
            prompt_tokens = (usage_payload.get("prompt_tokens") or 0) + saved_tokens
            saved_percent = (
                round(saved_tokens / prompt_tokens * 100)
                if prompt_tokens > 0 and saved_tokens > 0
                else 0
            )
            debug.log(
                f"Token savings: {saved_tokens}/{prompt_tokens} tokens ({saved_percent}%)"
            )
        write_usage(usage_payload)
        if completion_tokens > 0:
            provider.live += 1
    except Exception as error:
        provider.live -= 1
        if failed_key is not None:
            FailedRequests.record(failed_key, error)
        if record is not None:
            record.finish(error)
        raise

    if sources is not None:
        yield sources


def write_usage(usage: Dict[str, Any]) -> None:
    """Add a line to today's usage file.

    Runs after the answer was sent, so a full or read-only disk must not turn
    the request into a failed one.
    """
    try:
        usage_dir = Path(get_cache_path(".usage"))
        usage_dir.mkdir(parents=True, exist_ok=True)
        with (usage_dir / f"{datetime.date.today()}.jsonl").open("a", encoding="utf-8") as f:
            f.write(f"{json.dumps(usage)}\n")
    except Exception as e:
        debug.log(f"Failed to write usage: {e}")


def caculate_prompt_tokens(messages: Messages) -> int:
    """Calculate the total number of tokens in messages"""
    token_count = 1  # Bos Token
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            token_count += math.floor(len(content.encode("utf-8")) / 4)
            token_count += 4  # Role and start/end message token
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    token_count += math.floor(len(item.encode("utf-8")) / 4)
                elif isinstance(item.get("text"), str):
                    token_count += math.floor(len(item["text"].encode("utf-8")) / 4)
                token_count += 4  # Role and start/end message token
    return token_count


def get_usage(messages: Messages, completion_tokens: int) -> Usage:
    prompt_tokens = caculate_prompt_tokens(messages)
    return Usage(
        completion_tokens=completion_tokens,
        prompt_tokens=prompt_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
