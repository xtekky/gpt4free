from __future__ import annotations

import os
import logging
from typing import Any, Coroutine, Optional, Union

from . import debug, version

# Resolved lazily on first access (PEP 562, see g4f/version.py):
# computing it at import time dragged in ``importlib.metadata`` (plus
# ``email``, ``zipfile``/``shutil`` and ``inspect``) for every importer.
__version__: Optional[str]


def __getattr__(name: str) -> Any:
    if name == "__version__":
        value = version.utils.current_version
        globals()["__version__"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"__version__"})

from .models import Model
from .client import Client, AsyncClient
from .client.factory import ClientFactory, create_custom_provider
from .typing import Messages, CreateResult, AsyncResult, ImageType
from .cookies import get_cookies, get_cookies_async, set_cookies
from .providers.types import ProviderType
from .providers.base_provider import get_async_provider_method, get_provider_method
from .providers.helper import concat_chunks, async_concat_chunks
from .providers.asyncio import to_sync_generator
from .client.service import get_model_and_provider

# Configure logger
logger = logging.getLogger("g4f")
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter(logging.BASIC_FORMAT))
logger.addHandler(handler)
logger.setLevel(logging.ERROR)


class ChatCompletion:
    @staticmethod
    def _prepare_request(
        model: Union[Model, str],
        messages: Messages,
        provider: Union[ProviderType, str, None],
        stream: bool,
        image: ImageType,
        image_name: Optional[str],
        ignore_working: bool,
        ignore_stream: bool,
        **kwargs: Any,
    ) -> tuple[str, ProviderType, dict[str, Any]]:
        """Shared pre-processing for sync/async create methods."""
        if image is not None:
            kwargs["media"] = [(image, image_name)]
        elif "images" in kwargs:
            kwargs["media"] = kwargs.pop("images")

        model, provider = get_model_and_provider(
            model,
            provider,
            stream,
            ignore_working,
            ignore_stream,
            has_images="media" in kwargs,
        )

        if "proxy" not in kwargs:
            proxy = os.environ.get("G4F_PROXY")
            if proxy:
                kwargs["proxy"] = proxy
        if ignore_stream:
            kwargs["ignore_stream"] = True

        return model, provider, kwargs

    @staticmethod
    def create(
        model: Union[Model, str],
        messages: Messages,
        provider: Union[ProviderType, str, None] = None,
        stream: bool = False,
        image: Optional[ImageType] = None,
        image_name: Optional[str] = None,
        ignore_working: bool = False,
        ignore_stream: bool = False,
        **kwargs: Any,
    ) -> Union[CreateResult, str]:
        model, provider, kwargs = ChatCompletion._prepare_request(
            model,
            messages,
            provider,
            stream,
            image,
            image_name,
            ignore_working,
            ignore_stream,
            **kwargs,
        )
        method = get_provider_method(provider)
        result = method(model, messages, stream=stream, **kwargs)
        return result if stream or ignore_stream else concat_chunks(result)

    @staticmethod
    def create_async(
        model: Union[Model, str],
        messages: Messages,
        provider: Union[ProviderType, str, None] = None,
        stream: bool = False,
        image: Optional[ImageType] = None,
        image_name: Optional[str] = None,
        ignore_working: bool = False,
        ignore_stream: bool = False,
        **kwargs: Any,
    ) -> Union[AsyncResult, Coroutine[Any, Any, str]]:
        model, provider, kwargs = ChatCompletion._prepare_request(
            model,
            messages,
            provider,
            stream,
            image,
            image_name,
            ignore_working,
            ignore_stream,
            **kwargs,
        )
        method = get_async_provider_method(provider)
        result: AsyncResult = method(model, messages, stream=stream, **kwargs)
        if not stream and not ignore_stream and hasattr(result, "__aiter__"):
            return async_concat_chunks(result)
        return result
