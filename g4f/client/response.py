from __future__ import annotations

import random
import string
import time
from typing import TYPE_CHECKING, Any, AsyncIterator, Iterator, Optional, Union

from ..providers.asyncio import to_sync_generator
from ..providers.response import (
    AudioResponse,
    BaseConversation,
    FinishReason,
    HeadersResponse,
    HiddenResponse,
    JsonConversation,
    JsonRequest,
    JsonResponse,
    MediaResponse,
    ProviderInfo,
    Reasoning,
    ResponseType,
    ToolCalls,
    Usage,
)
from ..providers.types import ProviderType

from .helper import filter_json, filter_none, find_stop, merge_tool_calls, safe_aclose, safe_close

if TYPE_CHECKING:
    # The stub models (and pydantic with them) load lazily inside the
    # functions that build a response; importing them here made
    # ``import g4f`` pay for pydantic before any user code ran.
    from .stubs import ChatCompletion, ChatCompletionChunk, ToolCallModel, UsageModel

ChatCompletionResponseType = Iterator[
    Union["ChatCompletion", "ChatCompletionChunk", BaseConversation]
]
AsyncChatCompletionResponseType = AsyncIterator[
    Union["ChatCompletion", "ChatCompletionChunk", BaseConversation]
]


def add_chunk(content: Any, chunk: Any) -> Any:
    if content == "" and isinstance(chunk, (MediaResponse, AudioResponse)):
        content = chunk
    elif not isinstance(chunk, (Reasoning, ToolCalls)):
        content = str(content) + str(chunk)
    return content


def _process_chunk(
    content: Any, chunk: Any, stream: bool, stop: Optional[list[str]]
) -> tuple[Any, tuple[Any, ...], bool]:
    """Return accumulated or pending text, stream deltas, and stop state."""
    if not stream:
        first, content, _ = find_stop(stop, add_chunk(content, chunk))
        return content, (), first != -1
    # Keep side channels live even when a text prefix is undecided.
    # They may reach the caller before that prefix, but never interrupt
    # stop matching on the text channel.
    if not stop or isinstance(chunk, (Reasoning, ToolCalls)):
        return content, (chunk,), False
    if not isinstance(chunk, str):
        # Media separates text runs. Flush any prefix before the original
        # object without looking for stop sequences in its rendered markup.
        return "", (content, chunk) if content else (chunk,), False

    first, text, _ = find_stop(stop, content + chunk)
    end = len(text)
    if first == -1:
        # Deltas cannot be retracted. Hold only the longest suffix that
        # could become a stop sequence when the next text chunk arrives.
        for marker in stop:
            if not marker:
                continue
            for start in range(max(0, len(text) - len(marker) + 1), end):
                if text[start] == marker[0] and marker.startswith(text[start:]):
                    end = start
                    break
    return text[end:], (text[:end],) if end else (), first != -1


def _stream_chunk(
    chunk: Any,
    completion_id: str,
    provider_info: Optional[ProviderInfo],
    headers: Optional[HeadersResponse],
) -> ChatCompletionChunk:
    from .stubs import ChatCompletionChunk

    delta = ChatCompletionChunk.model_construct(
        chunk, None, completion_id, int(time.time())
    )
    if provider_info is not None:
        delta.provider = provider_info.name
        delta.model = provider_info.model
    if headers is not None:
        delta._headers = headers
    return delta


def _is_empty_reasoning(chunk: Any) -> bool:
    """True for bare end-of-thinking markers, i.e. Reasoning(status="").

    They carry no text; rendering them would inject a stray newline into the
    reasoning stream of API clients.
    """
    return (
        isinstance(chunk, Reasoning)
        and chunk.token is None
        and chunk.is_thinking is None
        and chunk.label is None
        and not chunk.status
    )


def resolve_media(kwargs: dict[str, Any], image: Any = None, image_name: Optional[str] = None) -> None:
    if image is not None:
        kwargs["media"] = [(image, getattr(image, "name", image_name))]
    elif "images" in kwargs:
        kwargs["media"] = kwargs.pop("images")
    if kwargs.get("media") is None:
        kwargs.pop("media", None)
    elif not isinstance(kwargs["media"], list):
        kwargs["media"] = [kwargs["media"]]
    if "media" in kwargs:
        # Do not rewrite a caller-owned list when normalizing bare inputs.
        kwargs["media"] = [
            item if isinstance(item, (list, tuple)) else (item, getattr(item, "name", None))
            for item in kwargs["media"]
        ]


def get_name(provider: Union[ProviderType, str]) -> str:
    if isinstance(provider, str):
        return provider
    return getattr(provider, "__name__", type(provider).__name__)


def iter_response(
    response: Union[Iterator[Union[str, ResponseType]]],
    stream: bool,
    response_format: Optional[dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    stop: Optional[list[str]] = None,
    provider_info: Optional[ProviderInfo] = None,
) -> ChatCompletionResponseType:
    from .stubs import ChatCompletion, ChatCompletionChunk, ToolCallModel, UsageModel

    content = ""
    reasoning = []
    finish_reason = None
    tool_calls = None
    streamed_tools = False
    usage: Optional[Usage] = None
    conversation: Optional[JsonConversation] = None
    completion_id = "".join(random.choices(string.ascii_letters + string.digits, k=28))
    idx = 0
    headers: Optional[HeadersResponse] = None

    if hasattr(response, "__aiter__"):
        response = to_sync_generator(response)

    # Close the provider generator deterministically (sync twin of
    # async_iter_response's safe_aclose finally): on consumer close(),
    # on stop/max_tokens break, on error, and on exhaustion. Without
    # this the provider was abandoned to the GC/finalizer, which may
    # run after its event loop is already gone.
    try:
        for chunk in response:
            if _is_empty_reasoning(chunk):
                continue
            if isinstance(chunk, FinishReason):
                finish_reason = chunk.reason
                continue
            elif isinstance(chunk, JsonConversation):
                conversation = chunk
                continue
            elif isinstance(chunk, ToolCalls):
                if not chunk.get_list():
                    continue
                if not stream:
                    tool_calls = merge_tool_calls(tool_calls, chunk.get_list())
                    continue
                streamed_tools = True
            elif isinstance(chunk, Usage):
                usage = chunk
                continue
            elif isinstance(chunk, ProviderInfo):
                provider_info = chunk
                continue
            elif isinstance(chunk, Reasoning) and not stream:
                reasoning.append(chunk)
            elif isinstance(chunk, HeadersResponse):
                headers = chunk
                continue
            elif isinstance(chunk, (HiddenResponse, Exception, JsonRequest, JsonResponse)):
                continue
            elif not chunk:
                continue

            content, deltas, stopped = _process_chunk(content, chunk, stream, stop)
            idx += 1

            if stopped:
                finish_reason = "stop"
            elif max_tokens is not None and idx >= max_tokens:
                finish_reason = "length"

            for delta in deltas:
                yield _stream_chunk(delta, completion_id, provider_info, headers)

            if finish_reason is not None:
                break

        usage_model = (
            UsageModel.model_construct(completion_tokens=idx, total_tokens=idx)
            if usage is None
            else UsageModel.model_construct(**usage.get_dict())
        )

        finish_reason = (
            "tool_calls"
            if tool_calls or (streamed_tools and finish_reason is None)
            else ("stop" if finish_reason is None else finish_reason)
        )

        chat_completion: Union[ChatCompletion, ChatCompletionChunk]
        if stream:
            if content:
                yield _stream_chunk(content, completion_id, provider_info, headers)
            chat_completion = ChatCompletionChunk.model_construct(
                None, finish_reason, completion_id, int(time.time()), usage=usage_model,
                conversation=conversation,
            )
        else:
            if response_format is not None and "type" in response_format:
                if response_format["type"] == "json_object":
                    content = filter_json(content)
            chat_completion = ChatCompletion.model_construct(
                content,
                finish_reason,
                completion_id,
                int(time.time()),
                usage=usage_model,
                **(
                    filter_none(
                        tool_calls=[
                            ToolCallModel.model_construct(**tool_call)
                            for tool_call in tool_calls
                        ]
                    )
                    if tool_calls is not None
                    else {}
                ),
                conversation=None if conversation is None else conversation.get_dict(),
                reasoning=reasoning if reasoning else None,
            )
        if provider_info is not None:
            chat_completion.provider = provider_info.name
            chat_completion.model = provider_info.model
        if headers is not None:
            chat_completion._headers = headers
        yield chat_completion
    finally:
        safe_close(response)


async def async_iter_response(
    response: AsyncIterator[Union[str, ResponseType]],
    stream: bool,
    response_format: Optional[dict[str, Any]] = None,
    max_tokens: Optional[int] = None,
    stop: Optional[list[str]] = None,
    provider_info: Optional[ProviderInfo] = None,
) -> AsyncChatCompletionResponseType:
    from .stubs import ChatCompletion, ChatCompletionChunk, ToolCallModel, UsageModel

    content = ""
    reasoning = []
    finish_reason = None
    completion_id = "".join(random.choices(string.ascii_letters + string.digits, k=28))
    idx = 0
    tool_calls = None
    streamed_tools = False
    usage: Optional[Usage] = None
    conversation: Optional[JsonConversation] = None
    headers: Optional[HeadersResponse] = None

    try:
        async for chunk in response:
            if _is_empty_reasoning(chunk):
                continue
            if isinstance(chunk, FinishReason):
                finish_reason = chunk.reason
                continue
            elif isinstance(chunk, JsonConversation):
                conversation = chunk
                continue
            elif isinstance(chunk, ToolCalls):
                if not chunk.get_list():
                    continue
                if not stream:
                    tool_calls = merge_tool_calls(tool_calls, chunk.get_list())
                    continue
                streamed_tools = True
            elif isinstance(chunk, Usage):
                usage = chunk
                continue
            elif isinstance(chunk, ProviderInfo):
                provider_info = chunk
                continue
            elif isinstance(chunk, Reasoning) and not stream:
                reasoning.append(chunk)
            elif isinstance(chunk, HeadersResponse):
                headers = chunk
                continue
            elif isinstance(
                chunk, (HiddenResponse, Exception, JsonRequest, JsonResponse)
            ):
                continue
            elif not chunk:
                continue

            content, deltas, stopped = _process_chunk(content, chunk, stream, stop)
            idx += 1

            if stopped:
                finish_reason = "stop"
            elif max_tokens is not None and idx >= max_tokens:
                finish_reason = "length"

            for delta in deltas:
                yield _stream_chunk(delta, completion_id, provider_info, headers)

            if finish_reason is not None:
                break

        finish_reason = (
            "tool_calls"
            if tool_calls or (streamed_tools and finish_reason is None)
            else ("stop" if finish_reason is None else finish_reason)
        )

        usage_model = (
            UsageModel.model_construct(completion_tokens=idx, total_tokens=idx)
            if usage is None
            else UsageModel.model_construct(**usage.get_dict())
        )

        chat_completion: Union[ChatCompletion, ChatCompletionChunk]
        if stream:
            if content:
                yield _stream_chunk(content, completion_id, provider_info, headers)
            chat_completion = ChatCompletionChunk.model_construct(
                None,
                finish_reason,
                completion_id,
                int(time.time()),
                usage=usage_model,
                conversation=conversation,
            )
        else:
            if response_format is not None and "type" in response_format:
                if response_format["type"] == "json_object":
                    content = filter_json(content)
            chat_completion = ChatCompletion.model_construct(
                content,
                finish_reason,
                completion_id,
                int(time.time()),
                usage=usage_model,
                **(
                    filter_none(
                        tool_calls=[
                            ToolCallModel.model_construct(**tool_call)
                            for tool_call in tool_calls
                        ]
                    )
                    if tool_calls
                    else {}
                ),
                conversation=conversation,
                reasoning=reasoning if reasoning else None,
            )
        if headers is not None:
            chat_completion._headers = headers
        if provider_info is not None:
            chat_completion.provider = provider_info.name
            chat_completion.model = provider_info.model
        yield chat_completion
    finally:
        await safe_aclose(response)
