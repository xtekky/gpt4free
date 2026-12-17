from __future__ import annotations

import os

from ..providers.types import BaseProvider
from ..config import AppConfig
from typing import TYPE_CHECKING, Any, AsyncIterator, Dict, Iterator, Optional, Union

if TYPE_CHECKING:
    # Only used in the aliases below: importing .stubs eagerly would
    # load pydantic on ``import g4f`` before any response exists.
    from .stubs import ChatCompletion, ChatCompletionChunk

Proxies = Union[Dict[str, str], str]
IterResponse = Iterator[Union["ChatCompletion", "ChatCompletionChunk"]]
AsyncIterResponse = AsyncIterator[Union["ChatCompletion", "ChatCompletionChunk"]]


class Client:
    def __init__(
        self,
        api_key: Optional[str] = None,
        proxies: Optional[Proxies] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.api_key: Optional[str] = api_key
        self.proxies = proxies
        self.proxy: Optional[str] = self.get_proxy()
        self.base_url: Optional[str] = base_url

    def get_proxy(self) -> Union[str, None]:
        if isinstance(self.proxies, str):
            return self.proxies
        elif self.proxies is None:
            return AppConfig.proxy
        elif "all" in self.proxies:
            return self.proxies["all"]
        elif "https" in self.proxies:
            return self.proxies["https"]
        return None
