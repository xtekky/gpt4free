from __future__ import annotations

from ..typing import Union, Messages
from ..locals.provider import LocalProvider
from ..locals.models import get_models
from ..client.response import iter_response
from ..client.helper import filter_none
from ..client.types import IterResponse
from typing import Any, Iterator, Optional

from ..client.stubs import ChatCompletion, ChatCompletionChunk
from ..providers.response import BaseConversation

LocalResult = Union[ChatCompletion, ChatCompletionChunk, BaseConversation]


class LocalClient:
    def __init__(self, **kwargs: Any) -> None:
        self.chat: Chat = Chat(self)

    @staticmethod
    def list_models() -> list[str]:
        return list(get_models())


class Completions:
    def __init__(self, client: LocalClient) -> None:
        self.client: LocalClient = client

    def create(
        self,
        messages: Messages,
        model: str,
        stream: bool = False,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[list[str], str]] = None,
        **kwargs: Any,
    ) -> Union[Iterator[LocalResult], LocalResult]:
        stop = [stop] if isinstance(stop, str) else stop
        response = LocalProvider.create_completion(
            model,
            messages,
            stream,
            **filter_none(
                max_tokens=max_tokens,
                stop=stop,
            ),
            **kwargs,
        )
        results = iter_response(response, stream, response_format, max_tokens, stop)
        return results if stream else next(results)


class Chat:
    completions: Completions

    def __init__(self, client: LocalClient) -> None:
        self.completions = Completions(client)
