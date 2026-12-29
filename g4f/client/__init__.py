"""Public client API for g4f.

This module exposes :class:`Client` and :class:`AsyncClient`.
Supporting machinery (factories, provider resolution, response models and
helpers) lives in the sibling modules and is imported privately here.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncIterator,
    Awaitable,
    Iterable,
    Iterator,
    Optional,
    TypeVar,
    Union,
    cast,
)

from .. import debug as _debug
from ..errors import NoMediaResponseError as _NoMediaResponseError
from ..image import copy_images as _copy_images
from ..providers import response as _provider_response
from ..providers.asyncio import run_async, to_async_iterator as _to_async_iterator
from ..providers.retry_provider import IterListProvider as _IterListProvider
from ..providers.types import ProviderType as _ProviderType
from ..typing import ImageType as _ImageType, Messages as _Messages

from . import factory as _factory
from . import helper as _helper
from . import models as _models
from . import response as _response
from . import service as _service
from . import types as _types
from .types import Client as _BaseClient
from .factory import ClientFactory, create_custom_provider

if TYPE_CHECKING:
    from ..models import Model as _Model
    # The stub models (and pydantic with them) are imported inside the
    # methods that build a response; importing them here made
    # ``import g4f`` pay for pydantic before any user code ran.
    from . import stubs as _stubs

__all__ = ["Client", "AsyncClient", "ClientFactory", "create_custom_provider"]

_T = TypeVar("_T")


def _first_and_close_sync(iterator: Iterator[_T]) -> _T:
    """Sync twin of _first_and_close: first item, then close the stream.

    Taking only ``next(gen)`` abandons the generator suspended at its
    yield, so its finally (closing the provider) would only run at GC
    time, possibly after the provider's event loop is gone.
    """
    try:
        return next(iterator)
    finally:
        _helper.safe_close(iterator)


async def _first_and_close(aiter: AsyncIterator[_T]) -> _T:
    """Return the first item of an async generator and close it.

    Taking only ``anext(gen)`` abandons the generator suspended at its
    yield; the asyncgen finalizer then schedules ``aclose()`` on a loop
    that may already be gone ("coroutine method 'aclose' ... was never
    awaited"). Closing explicitly runs its cleanup deterministically.
    """
    try:
        # Not anext()/getattr(): the native (pyaot) build cannot hand its own
        # generators to CPython builtins.
        async for item in aiter:
            return item
        raise StopAsyncIteration
    finally:
        # Callers pass async generators; AsyncIterator has no aclose().
        await aiter.aclose()  # type: ignore[attr-defined]


class Client(_BaseClient):
    def __init__(
        self,
        provider: Optional[_ProviderType] = None,
        media_provider: Optional[_ProviderType] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.base_url and provider is None:
            provider = _factory.create_custom_provider(
                base_url=self.base_url, api_key=self.api_key
            )
        self.chat: Chat = Chat(self, provider)
        if media_provider is None:
            media_provider = kwargs.get("image_provider", provider)
        self.models: _models.ClientModels = _models.ClientModels(
            self, provider, media_provider
        )
        self.images: Images = Images(self, media_provider)
        self.media: Images = self.images


class Completions:
    def __init__(self, client: Client, provider: Optional[_ProviderType] = None) -> None:
        self.client: Client = client
        self.provider: Optional[_ProviderType] = provider

    def create(
        self,
        messages: _Messages,
        model: Union[str, _Model] = "",
        provider: Optional[_ProviderType] = None,
        stream: Optional[bool] = False,
        proxy: Optional[str] = None,
        image: Optional[_ImageType] = None,
        image_name: Optional[str] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[list[str], str]] = None,
        ignore_stream: Optional[bool] = False,
        raw: Optional[bool] = False,
        api_key: Any = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ChatCompletion:
        from . import stubs as _stubs

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        _response.resolve_media(kwargs, image, image_name)
        # Model objects are accepted too; anything else passes through as is.
        model_name: str = (
            model.get_long_name()
            if not isinstance(model, str) and hasattr(model, "name")
            else cast(str, model)
        )
        if provider is None:
            provider = self.provider
            if provider is None:
                from ..providers.any_provider import AnyProvider

                provider = AnyProvider
        if isinstance(provider, str):
            provider = _service.convert_to_provider(provider)
        stop = [stop] if isinstance(stop, str) else stop
        if ignore_stream:
            kwargs["ignore_stream"] = True

        from ..tools.run_tools import iter_run_tools

        response = iter_run_tools(
            provider,
            model=model_name,
            messages=messages,
            stream=stream,
            **_helper.filter_none(
                proxy=self.client.proxy if proxy is None else proxy,
                max_tokens=max_tokens,
                stop=stop,
                api_key=self.client.api_key if api_key is None else api_key,
                base_url=self.client.base_url if base_url is None else base_url,
            ),
            **kwargs,
        )

        provider_info = _provider_response.ProviderInfo(
            **provider.get_dict(), model=model_name
        )

        def fallback(
            response: Iterable[Any],
        ) -> _response.ChatCompletionResponseType:
            return _response.iter_response(
                iter(response),
                bool(stream),
                response_format,
                max_tokens,
                stop,
                provider_info,
            )

        if raw:

            def raw_response(response: Iterator[Any]) -> Iterator[Any]:
                chunks: list[Any] = []
                started = False
                try:
                    for chunk in response:
                        if isinstance(chunk, _provider_response.JsonResponse):
                            yield chunk
                            started = True
                        else:
                            chunks.append(chunk)
                finally:
                    # Consumer close() / early exit must close the
                    # provider generator, not abandon it to the GC.
                    _helper.safe_close(response)
                if not started:
                    fallback_iter = fallback(chunks)
                    try:
                        yield from fallback_iter
                    finally:
                        _helper.safe_close(fallback_iter)

            # The declared return type covers the non-stream case; with
            # stream=True callers get an iterator of chunks.
            if stream:
                return cast(_stubs.ChatCompletion, raw_response(response))
            return cast(
                _stubs.ChatCompletion, _first_and_close_sync(raw_response(response))
            )
        if stream:
            return cast(_stubs.ChatCompletion, fallback(response))
        return cast(_stubs.ChatCompletion, _first_and_close_sync(fallback(response)))

    def stream(
        self, messages: _Messages, model: str = "", **kwargs: Any
    ) -> _types.IterResponse:
        # create() is declared to return ChatCompletion, but with
        # stream=True it returns the chunk iterator (see create()).
        return cast(
            _types.IterResponse, self.create(messages, model, stream=True, **kwargs)
        )


class Chat:
    completions: Completions

    def __init__(self, client: Client, provider: Optional[_ProviderType] = None) -> None:
        self.completions = Completions(client, provider)


class Images:
    def __init__(self, client: Client, provider: Optional[_ProviderType] = None) -> None:
        self.client: Union[Client, AsyncClient] = client
        self.provider: Optional[_ProviderType] = provider

    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        proxy: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        """
        Synchronous generate method that runs the async_generate method in an event loop.
        """
        return run_async(
            self.async_generate(
                prompt, model, provider, response_format, proxy, **kwargs
            )
        )

    async def get_provider_handler(
        self,
        model: Optional[str],
        provider: Optional[_ProviderType],
        default: _ProviderType,
    ) -> _ProviderType:
        provider_handler: Union[_ProviderType, str, None]
        if provider is None:
            provider_handler = self.provider
            if provider_handler is None:
                provider_handler = (
                    default if model is None else self.client.models.get(model, default)
                )
        else:
            provider_handler = provider
        if isinstance(provider_handler, str):
            provider_handler = _service.convert_to_provider(provider_handler)
        if provider_handler is None:
            # An empty provider name resolves to nothing: use the default.
            return default
        return provider_handler

    async def async_generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        proxy: Optional[str] = None,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        from ..Provider import PollinationsImage

        provider_handler = await self.get_provider_handler(
            model, provider, PollinationsImage
        )
        provider_name = _response.get_name(provider_handler)
        if proxy is None:
            proxy = self.client.proxy
        if api_key is None:
            api_key = self.client.api_key
        error = None
        response = None
        if isinstance(provider_handler, _IterListProvider):
            for provider in provider_handler.get_providers():
                try:
                    response = await self._generate_image_response(
                        provider,
                        _response.get_name(provider),
                        model,
                        prompt,
                        proxy=proxy,
                        api_key=api_key,
                        **kwargs,
                    )
                    if response is not None:
                        provider_name = _response.get_name(provider)
                        break
                except Exception as e:
                    error = e
                    _debug.error(f"{_response.get_name(provider)}:", e)
        else:
            response = await self._generate_image_response(
                provider_handler,
                provider_name,
                model,
                prompt,
                proxy=proxy,
                api_key=api_key,
                **kwargs,
            )
        if response is None:
            if error is not None:
                raise error
            raise _NoMediaResponseError(f"No media response from {provider_name}")
        return await self._process_image_response(
            response,
            model,
            provider_name,
            kwargs.get("download_media", True),
            response_format,
            proxy,
        )

    async def _generate_image_response(
        self,
        provider_handler: _ProviderType,
        provider_name: str,
        model: Optional[str],
        prompt: str,
        prompt_prefix: str = "Generate a image: ",
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Optional[_provider_response.MediaResponse]:
        messages = [{"role": "user", "content": f"{prompt_prefix}{prompt}"}]
        items: list[
            Union[_provider_response.MediaResponse, _provider_response.AudioResponse]
        ] = []
        if isinstance(api_key, dict):
            api_key = api_key.get(provider_handler.get_parent())
        if hasattr(provider_handler, "create_async_generator"):
            async for item in provider_handler.create_async_generator(
                model, messages, stream=True, prompt=prompt, api_key=api_key, **kwargs
            ):
                if isinstance(
                    item,
                    (
                        _provider_response.MediaResponse,
                        _provider_response.AudioResponse,
                    ),
                ) and not isinstance(item, _provider_response.HiddenResponse):
                    items.append(item)
        elif hasattr(provider_handler, "create_completion"):
            for item in provider_handler.create_completion(
                model, messages, True, prompt=prompt, api_key=api_key, **kwargs
            ):
                if isinstance(
                    item,
                    (
                        _provider_response.MediaResponse,
                        _provider_response.AudioResponse,
                    ),
                ) and not isinstance(item, _provider_response.HiddenResponse):
                    items.append(item)
        else:
            raise ValueError(
                f"Provider {provider_name} does not support image generation"
            )
        urls: list[str] = []
        for item in items:
            if isinstance(item, _provider_response.AudioResponse):
                urls.append(item.to_uri())
            elif isinstance(item.urls, str):
                urls.append(item.urls)
            elif isinstance(item.urls, list):
                urls.extend(item.urls)
        if not urls:
            return None
        alt = getattr(items[0], "alt", "")
        # Only a container for urls/alt/options here; never rendered via str().
        return _provider_response.MediaResponse(urls, alt, items[0].options)  # type: ignore[abstract]

    def create_variation(
        self,
        image: _ImageType,
        image_name: Optional[str] = None,
        prompt: str = "Create a variation of this image",
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        return run_async(
            self.async_create_variation(
                image=image,
                image_name=image_name,
                prompt=prompt,
                model=model,
                provider=provider,
                response_format=response_format,
                **kwargs,
            )
        )

    async def async_create_variation(
        self,
        *,
        image: _ImageType,
        image_name: Optional[str] = None,
        prompt: str = "Create a variation of this image",
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        proxy: Optional[str] = None,
        api_key: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        from ..Provider import OpenaiAccount

        provider_handler = await self.get_provider_handler(
            model, provider, OpenaiAccount
        )
        provider_name = _response.get_name(provider_handler)
        if proxy is None:
            proxy = self.client.proxy
        if api_key is None:
            api_key = self.client.api_key
        _response.resolve_media(kwargs, image, image_name)
        error = None
        response = None
        if isinstance(provider_handler, _IterListProvider):
            for provider in provider_handler.get_providers():
                try:
                    response = await self._generate_image_response(
                        provider,
                        _response.get_name(provider),
                        model,
                        prompt,
                        proxy=proxy,
                        api_key=api_key,
                        **kwargs,
                    )
                    if response is not None:
                        provider_name = _response.get_name(provider)
                        break
                except Exception as e:
                    error = e
                    _debug.error(f"{_response.get_name(provider)}:", e)
        else:
            response = await self._generate_image_response(
                provider_handler,
                provider_name,
                model,
                prompt,
                proxy=proxy,
                api_key=api_key,
                **kwargs,
            )
        if response is None:
            if error is not None:
                raise error
            raise _NoMediaResponseError(f"No media response from {provider_name}")
        return await self._process_image_response(
            response,
            model,
            provider_name,
            kwargs.get("download_media", True),
            response_format,
            proxy,
        )

    async def _process_image_response(
        self,
        response: _provider_response.MediaResponse,
        model: Optional[str],
        provider: str,
        download_media: bool,
        response_format: Optional[str] = None,
        proxy: Optional[str] = None,
    ) -> _stubs.ImagesResponse:
        from . import stubs as _stubs

        if response_format == "url":
            # Return original URLs without saving locally
            images = [
                _stubs.Image.model_construct(url=image, revised_prompt=response.alt)
                for image in response.get_list()
            ]
        elif response_format == "b64_json":
            # Convert URLs directly to base64 without saving
            async def get_b64_from_url(url: str) -> _stubs.Image:
                if url.startswith("data:"):
                    header, separator, data = url.partition(",")
                    if not separator or not header.lower().endswith(";base64"):
                        raise ValueError("Expected a base64 data URI")
                    return _stubs.Image.model_construct(
                        b64_json=data, revised_prompt=response.alt
                    )
                if url.startswith("/media/"):
                    # Saved files carry their source as "?url=https://...".
                    name = os.path.basename(url.split("?", 1)[0])
                    with open(
                        os.path.join(_copy_images.get_media_dir(), name),
                        "rb",
                    ) as f:
                        b64_data = base64.b64encode(f.read()).decode()
                        return _stubs.Image.model_construct(
                            b64_json=b64_data, revised_prompt=response.alt
                        )
                import aiohttp

                async with aiohttp.ClientSession(
                    cookies=response.get("cookies")
                ) as session:
                    async with session.get(url, proxy=proxy) as resp:
                        if resp.status == 200:
                            b64_data = base64.b64encode(await resp.read()).decode()
                            return _stubs.Image.model_construct(
                                b64_json=b64_data, revised_prompt=response.alt
                            )
                return _stubs.Image.model_construct(
                    url=url, revised_prompt=response.alt
                )

            images = await asyncio.gather(
                *[get_b64_from_url(image) for image in response.get_list()]
            )
        else:
            # Save locally for None (default) case
            urls = response.get_list()
            if (
                download_media
                or response.get("cookies")
                or response.get("headers")
            ):
                urls = await _copy_images.copy_media(
                    response.get_list(),
                    response.get("cookies"),
                    response.get("headers"),
                    proxy,
                    response.alt,
                )
            images = [
                _stubs.Image.model_construct(url=image, revised_prompt=response.alt)
                for image in urls
            ]

        return _stubs.ImagesResponse.model_construct(
            created=int(time.time()), data=images, model=model, provider=provider
        )


class AsyncClient(_BaseClient):
    def __init__(
        self,
        provider: Optional[_ProviderType] = None,
        media_provider: Optional[_ProviderType] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.base_url and provider is None:
            provider = _factory.create_custom_provider(
                base_url=self.base_url, api_key=self.api_key
            )
        self.chat: AsyncChat = AsyncChat(self, provider)
        if media_provider is None:
            media_provider = kwargs.get("image_provider", provider)
        self.models: _models.ClientModels = _models.ClientModels(
            self, provider, media_provider
        )
        self.images: AsyncImages = AsyncImages(self, media_provider)
        self.media: AsyncImages = self.images


class AsyncChat:
    completions: AsyncCompletions

    def __init__(self, client: AsyncClient, provider: Optional[_ProviderType] = None) -> None:
        self.completions = AsyncCompletions(client, provider)


class AsyncCompletions:
    def __init__(self, client: AsyncClient, provider: Optional[_ProviderType] = None) -> None:
        self.client: AsyncClient = client
        self.provider: Optional[_ProviderType] = provider

    def create(
        self,
        messages: _Messages,
        model: Union[str, _Model] = "",
        provider: Optional[_ProviderType] = None,
        stream: Optional[bool] = False,
        proxy: Optional[str] = None,
        image: Optional[_ImageType] = None,
        image_name: Optional[str] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[list[str], str]] = None,
        ignore_stream: Optional[bool] = False,
        raw: Optional[bool] = False,
        api_key: Any = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> Awaitable[_stubs.ChatCompletion]:
        from . import stubs as _stubs

        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        _response.resolve_media(kwargs, image, image_name)
        # Model objects are accepted too; anything else passes through as is.
        model_name: str = (
            model.get_long_name()
            if not isinstance(model, str) and hasattr(model, "name")
            else cast(str, model)
        )
        if provider is None:
            provider = self.provider
            if provider is None:
                from ..providers.any_provider import AnyProvider

                provider = AnyProvider
        if isinstance(provider, str):
            provider = _service.convert_to_provider(provider)
        stop = [stop] if isinstance(stop, str) else stop
        if ignore_stream:
            kwargs["ignore_stream"] = True

        from ..tools.run_tools import async_iter_run_tools

        response = async_iter_run_tools(
            provider,
            model=model_name,
            messages=messages,
            stream=stream,
            **_helper.filter_none(
                proxy=self.client.proxy if proxy is None else proxy,
                max_tokens=max_tokens,
                stop=stop,
                api_key=self.client.api_key if api_key is None else api_key,
                base_url=self.client.base_url if base_url is None else base_url,
            ),
            **kwargs,
        )

        def fallback(
            response: AsyncIterator[Any],
        ) -> _response.AsyncChatCompletionResponseType:
            provider_info = _provider_response.ProviderInfo(
                **provider.get_dict(), model=model_name
            )
            return _response.async_iter_response(
                response,
                bool(stream),
                response_format,
                max_tokens,
                stop,
                provider_info,
            )

        if raw:

            async def raw_response(response: AsyncIterator[Any]) -> AsyncIterator[Any]:
                chunks: list[Any] = []
                started = False
                try:
                    async for chunk in response:
                        if isinstance(chunk, _provider_response.JsonResponse):
                            yield chunk
                            started = True
                        else:
                            chunks.append(chunk)
                finally:
                    await _helper.safe_aclose(response)
                if not started:
                    async for chunk in fallback(_to_async_iterator(chunks)):
                        yield chunk

            # The declared return type covers the non-stream case; with
            # stream=True callers get an async iterator of chunks.
            if stream:
                return cast(Awaitable[_stubs.ChatCompletion], raw_response(response))
            return _first_and_close(raw_response(response))
        if stream:
            return cast(Awaitable[_stubs.ChatCompletion], fallback(response))
        return cast(
            Awaitable[_stubs.ChatCompletion], _first_and_close(fallback(response))
        )

    def stream(
        self, messages: _Messages, model: str = "", **kwargs: Any
    ) -> AsyncIterator[_stubs.ChatCompletionChunk]:
        # String cast: evaluating _stubs here would load pydantic
        # before create() has built any response.
        return cast(
            "AsyncIterator[_stubs.ChatCompletionChunk]",
            self.create(messages, model, stream=True, **kwargs),
        )


class AsyncImages(Images):
    def __init__(self, client: AsyncClient, provider: Optional[_ProviderType] = None) -> None:
        self.client: AsyncClient = client
        self.provider: Optional[_ProviderType] = provider

    async def generate(  # type: ignore[override]  # async counterpart of Images.generate
        self,
        prompt: str,
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        return await self.async_generate(
            prompt, model, provider, response_format, **kwargs
        )

    async def create_variation(  # type: ignore[override]  # async counterpart of Images.create_variation
        self,
        image: _ImageType,
        model: Optional[str] = None,
        provider: Optional[_ProviderType] = None,
        response_format: Optional[str] = None,
        **kwargs: Any,
    ) -> _stubs.ImagesResponse:
        return await self.async_create_variation(
            image=image,
            model=model,
            provider=provider,
            response_format=response_format,
            **kwargs,
        )
