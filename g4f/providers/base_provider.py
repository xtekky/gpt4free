from __future__ import annotations

import asyncio
import random
from abc import abstractmethod
from collections.abc import AsyncGenerator
import json
import re
from inspect import signature, Parameter, iscoroutinefunction
import threading
import typing
from typing import Any, AsyncIterator, Callable, Iterator, Optional, Union, cast
from pathlib import Path

NoneType = type(None)

from ..typing import AsyncResult, Messages
from .types import BaseProvider
from .asyncio import run_async, to_sync_generator, to_async_iterator
from .response import BaseConversation, AuthResult
from ..cookies import get_cookies_dir
# Direct submodule import: the package attribute of the same name is
# shadowed by the submodule in this import cycle (mypy: module not callable).
from ..requests.raise_for_status import raise_for_status
from ..requests.defaults import DEFAULT_HEADERS
from ..errors import (
    ResponseError,
    MissingAuthError,
    NoValidHarFileError,
    PaymentRequiredError,
    CloudflareError,
    BadRequestError,
    RateLimitError,
)
from .. import debug

SAFE_PARAMETERS = [
    "model",
    "messages",
    "stream",
    "timeout",
    "media",
    "response_format",
    "prompt",
    "negative_prompt",
    "tools",
    "conversation",
    "history_disabled",
    "temperature",
    "top_k",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "max_tokens",
    "stop",
    "api_key",
    "seed",
    "width",
    "height",
    "max_retries",
    "web_search",
    "cache",
    "guidance_scale",
    "num_inference_steps",
    "randomize_seed",
    "safe",
    "enhance",
    "private",
    "aspect_ratio",
    "n",
    "transparent",
    "reasoning_effort",
]

BASIC_PARAMETERS = {
    "provider": None,
    "model": "",
    "messages": [],
    "stream": False,
    "timeout": 0,
    "response_format": None,
    "max_tokens": 4096,
    "stop": ["stop1", "stop2"],
}

PARAMETER_EXAMPLES = {
    "proxy": "http://user:password@127.0.0.1:3128",
    "temperature": 1,
    "top_k": 1,
    "top_p": 1,
    "frequency_penalty": 1,
    "presence_penalty": 1,
    "messages": [{"role": "system", "content": ""}, {"role": "user", "content": ""}],
    "media": [["data:image/jpeg;base64,...", "filename.jpg"]],
    "response_format": {"type": "json_object"},
    "conversation": {
        "conversation_id": "550e8400-e29b-11d4-a716-...",
        "message_id": "550e8400-e29b-11d4-a716-...",
    },
    "seed": 42,
    "tools": [],
    "width": 1024,
    "height": 1024,
    "reasoning_effort": "medium",
    "aspect_ratio": "1:1",
}


async def wait_for(response: AsyncIterator[Any], timeout: Optional[int] = None) -> AsyncIterator[Any]:
    try:
        if timeout is not None:
            while True:
                try:
                    async def wait_for_next() -> Any:
                        try:
                            return await response.__anext__()
                        except (TimeoutError, asyncio.TimeoutError) as e:
                            raise TimeoutError(str(e) or "The operation timed out") from e
                    yield await asyncio.wait_for(wait_for_next(), timeout=timeout)
                except (TimeoutError, asyncio.TimeoutError) as e:
                    if str(e):
                        raise TimeoutError(str(e)) from e
                    raise TimeoutError(
                        "The operation timed out after {} seconds".format(timeout)
                    ) from e
                except StopAsyncIteration:
                    break
        else:
            async for chunk in response:
                yield chunk
    finally:
        close = getattr(response, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                pass


def get_async_provider_method(provider: Any) -> Callable[..., AsyncIterator[Any]]:
    if hasattr(provider, "create_async_generator"):
        method: Callable[..., AsyncIterator[Any]] = provider.create_async_generator
        return method
    if hasattr(provider, "create_async"):

        async def wrap_async(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            yield await provider.create_async(*args, **kwargs)

        return wrap_async
    if hasattr(provider, "create_completion"):

        async def wrap_sync(*args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            for chunk in provider.create_completion(*args, **kwargs):
                yield chunk

        return wrap_sync
    raise NotImplementedError(f"{provider.__name__} does not implement an async method")


def get_provider_method(provider: Any) -> Callable[..., Iterator[Any]]:
    if hasattr(provider, "create_completion"):
        method: Callable[..., Iterator[Any]] = provider.create_completion
        return method
    if hasattr(provider, "create_async_generator"):

        def wrap_generator(*args: Any, **kwargs: Any) -> Iterator[Any]:
            return to_sync_generator(
                provider.create_async_generator(*args, **kwargs),
                stream=provider.supports_stream,
            )

        return wrap_generator
    if hasattr(provider, "create_async"):

        def wrap_async(*args: Any, **kwargs: Any) -> Iterator[Any]:
            yield run_async(provider.create_async(*args, **kwargs))

        return wrap_async
    raise NotImplementedError(f"{provider.__name__} does not implement a create method")


class AbstractProvider(BaseProvider):
    @classmethod
    def get_parameters(cls, *, as_json: bool = False) -> dict[str, Any]:
        params: dict[str, Any] = {
            name: parameter
            for name, parameter in signature(
                cls.create_async_generator
                if issubclass(cls, AsyncGeneratorProvider)
                else cls.create_async
                if issubclass(cls, AsyncProvider)
                else getattr(cls, "create_completion")
            ).parameters.items()
            if name in SAFE_PARAMETERS and (name != "stream" or cls.supports_stream)
        }
        if as_json:

            def get_type_as_var(annotation: Any, key: str, default: Any = None) -> Any:
                if key in PARAMETER_EXAMPLES:
                    if key == "messages" and not cls.supports_system_message:
                        return [cast(list[Any], PARAMETER_EXAMPLES[key])[-1]]
                    return PARAMETER_EXAMPLES[key]
                if isinstance(annotation, type):
                    if issubclass(annotation, int):
                        return 0
                    elif issubclass(annotation, float):
                        return 0.0
                    elif issubclass(annotation, bool):
                        return False
                    elif issubclass(annotation, str):
                        return ""
                    elif issubclass(annotation, dict):
                        return {}
                    elif issubclass(annotation, list):
                        return []
                    elif issubclass(annotation, BaseConversation):
                        return {}
                    elif issubclass(annotation, NoneType):
                        return {}
                elif annotation is None:
                    return None
                elif annotation == "str" or annotation == "list[str]":
                    return default
                elif isinstance(annotation, getattr(typing, "_GenericAlias")):
                    if annotation.__origin__ is Union:
                        return get_type_as_var(annotation.__args__[0], key, default)
                else:
                    return str(annotation)

            return {
                name: (
                    param.default
                    if isinstance(param, Parameter)
                    and param.default is not Parameter.empty
                    and param.default is not None
                    else get_type_as_var(param.annotation, name, param.default)
                    if isinstance(param, Parameter)
                    else param
                )
                for name, param in cast(dict[str, Any], {
                    **BASIC_PARAMETERS,
                    **params,
                    **{
                        "provider": cls.__name__,
                        "model": getattr(cls, "default_model", ""),
                        "stream": cls.supports_stream,
                    },
                }).items()
            }
        return params

    @classmethod
    def get_params(cls) -> str:
        """
        Returns the parameters supported by the provider.

        Args:
            cls (type): The class on which this property is called.

        Returns:
            str: A string listing the supported parameters.
        """

        def get_type_name(annotation: type[Any]) -> str:
            return (
                getattr(annotation, "__name__", str(annotation))
                if annotation is not Parameter.empty
                else ""
            )

        args = ""
        for name, param in cls.get_parameters().items():
            args += f"\n    {name}"
            args += f": {get_type_name(param.annotation)}"
            default_value = (
                getattr(cls, "default_model", "") if name == "model" else param.default
            )
            default_value = (
                f'"{default_value}"'
                if isinstance(default_value, str)
                else default_value
            )
            args += (
                f" = {default_value}" if param.default is not Parameter.empty else ""
            )
            args += ","

        return f"({args}\n)"


class AsyncProvider(AbstractProvider):
    """
    Provides asynchronous functionality for creating completions.
    """

    @staticmethod
    @abstractmethod
    async def create_async(model: str, messages: Messages, **kwargs: Any) -> str:
        """
        Abstract method for creating asynchronous results.

        Args:
            model (str): The model to use for creation.
            messages (Messages): The messages to process.
            **kwargs: Additional keyword arguments.

        Raises:
            NotImplementedError: If this method is not overridden in derived classes.

        Returns:
            str: The created result as a string.
        """
        raise NotImplementedError()


class AsyncGeneratorProvider(AbstractProvider):
    """
    Provides asynchronous generator functionality for streaming results.
    """

    supports_stream = True
    use_stream_timeout = True
    quota_url: Optional[str] = None
    health_url: Optional[str] = None
    quota_lock = threading.Lock()
    default_reasoning_effort: Union[str, bool, None] = "none"

    @classmethod
    async def get_quota(cls, *, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        """Get the quota information for the API key."""
        if not api_key and cls.needs_auth:
            raise MissingAuthError("API key is required.")
        if not cls.quota_url:
            raise NotImplementedError(
                f"{cls.__name__} does not implement get_quota method"
            )
        from aiohttp import ClientSession

        async with ClientSession() as session:
            async with session.get(cls.quota_url, headers={"Authorization": f"Bearer {api_key}"} if api_key else None) as response:
                await raise_for_status(response)
                quota: dict[str, Any] = await response.json()
                return quota

    @classmethod
    async def probe_health(cls, url: str, api_key: Optional[str] = None) -> dict[str, Any]:
        """GET a single health URL and report the outcome without raising.

        When the URL to probe is the quota URL itself, the quota payload
        is the health signal, so it is fetched via get_quota() (which
        providers may override) instead of a bare GET. A different URL
        (a dedicated health_url or a /models catalog) is probed as
        given, even when a quota_url also exists: previously any
        quota_url short-circuited the probe, so the health URL was
        never checked, the result fabricated ``status: 0, ok: True``,
        and a failing quota endpoint raised out of the health route
        instead of being reported in the payload. MissingAuthError and
        NotImplementedError still propagate so the routes can answer
        401/501.
        """
        if cls.quota_url and url == cls.quota_url:
            try:
                quota = await cls.get_quota(api_key=api_key)
            except (MissingAuthError, NotImplementedError):
                raise
            except Exception as e:
                return {"url": url, "status": 0, "ok": False, "quota": None, "error": str(e)}
            return {"url": url, "status": 0, "ok": True, "quota": quota}
        try:
            from aiohttp import ClientSession

            async with ClientSession() as session:
                async with session.get(url, headers={"Authorization": f"Bearer {api_key}"} if api_key else None) as response:
                    result = {"url": url, "status": response.status, "ok": response.ok}
                    # A model listing is not quota data; skip the (potentially
                    # huge) body so the health payload stays small.
                    if url.rstrip("/").endswith("/models"):
                        result["quota"] = None
                    else:
                        try:
                            result["quota"] = await response.json()
                        except Exception:
                            result["quota"] = None
                    if not response.ok:
                        result["error"] = f"HTTP {response.status}"
            return result
        except Exception as e:
            # Unreachable hosts must not turn into a 500 on the health route.
            return {"url": url, "status": 0, "ok": False, "quota": None, "error": str(e)}

    @classmethod
    async def get_health(cls, *, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        """Check provider availability.

        Only ever issues a GET against ``health_url`` (falling back to
        ``quota_url``); never a chat completion request. Upstream HTTP errors
        are reported in the payload instead of being raised, so the health
        endpoint itself stays reachable.
        """
        url = cls.health_url or cls.quota_url
        if not url:
            raise NotImplementedError(
                f"{cls.__name__} does not implement get_health method"
            )
        if not api_key and cls.needs_auth:
            raise MissingAuthError("API key is required.")
        return await cls.probe_health(url, api_key)

    @classmethod
    @abstractmethod
    def create_async_generator(
        cls, model: str, messages: Messages, **kwargs: Any
    ) -> AsyncResult:
        """
        Abstract method for creating an asynchronous generator.

        Args:
            model (str): The model to use for creation.
            messages (Messages): The messages to process.
            **kwargs: Additional keyword arguments.

        Raises:
            NotImplementedError: If this method is not overridden in derived classes.

        Returns:
            AsyncResult: An asynchronous generator yielding results.
        """
        raise NotImplementedError()


class ProviderModelMixin:
    default_model: Optional[str] = None
    default_image_model: Optional[str] = None
    default_vision_model: Optional[str] = None
    models: list[str] = []
    model_aliases: Optional[dict[str, Union[str, list[str]]]] = None
    models_count: dict[str, Any] = {}
    image_models: list[Any] = []
    vision_models: list[Any] = []
    video_models: list[Any] = []
    audio_models: dict[str, Any] = {}
    last_model: Optional[str] = None
    models_loaded: bool = False
    models_tags: Optional[dict[str, list[str]]] = None

    @classmethod
    # Catalogues are dict[str, Any] for template providers and
    # list[str] elsewhere; annotating only list[str] made pyaot's
    # Any-conversion check raise on the dict in the native binary.
    def get_models(
        cls, *, api_key: Optional[str] = None, **kwargs: Any
    ) -> dict[str, Any] | list[str]:
        if not cls.models and cls.default_model is not None:
            cls.models = [cls.default_model]
        if not cls.models_loaded and hasattr(cls, "get_cache_file"):
            if getattr(cls, "get_cache_file")().exists():
                setattr(cls, "live", getattr(cls, "live", 0) + 1)
        cls.models_loaded = True
        return cls.models

    @classmethod
    def get_model(cls, model: str, **kwargs: Any) -> str:
        if isinstance(model, str):
            model = model.strip()
        if (not model or model == "auto") and cls.default_model:
            return cls.default_model
        if cls.model_aliases is not None and model in cls.model_aliases:
            alias = cls.model_aliases[model]
            if isinstance(alias, list):
                selected_model = random.choice(alias)
                debug.log(
                    f"{cls.__name__}: Selected model '{selected_model}' from alias '{model}'"
                )
                return selected_model
            debug.log(f"{cls.__name__}: Using model '{alias}' for alias '{model}'")
            return alias
        
        models = [] if iscoroutinefunction(cls.get_models) else cls.get_models(**kwargs)
        if isinstance(models, dict):
            models = list(models.keys())
        first_model = ""
        for m in models or []:
            if not isinstance(m, str) or not m.strip():
                continue
            if not first_model:
                first_model = m
            if not model or model == "auto":
                if m == "auto" or m.endswith("/free"):
                    cls.default_model = m
                    return m
            elif m.lower().endswith(model.lower()):
                debug.log(f"{cls.__name__}: Using model '{m}'")
                return m
        if not model or model == "auto":
            # Upstream APIs reject an empty model ("model must be a
            # non-empty string when provided"); fall back to the
            # provider's first listed model instead of sending "".
            if first_model:
                cls.default_model = first_model
                return first_model
            return cls.default_model or model
        return model


MODEL_CAPABILITY_TAGS = ("image", "vision", "audio", "video")


def get_model_tags(
    provider: Any,
    model_id: str,
    model: str | dict[str, Any] | None = None,
    extra_tags: Optional[list[str]] = None,
) -> list[str]:
    """
    Return the capability tags for a model in a provider's model list.

    Capabilities are exposed as tags (image, vision, audio, video) instead
    of separate boolean fields. Tags from upstream model data, the provider's
    capability lists and ``models_tags`` are merged without duplicates.
    """
    tags: list[str] = []

    def add(tag: Any) -> None:
        if tag and tag not in tags:
            tags.append(tag)

    for tag in extra_tags or []:
        add(tag)

    if isinstance(model, dict):
        upstream_tags = model.get("tags") or []
        if isinstance(upstream_tags, str):
            upstream_tags = [upstream_tags]
        for tag in upstream_tags:
            add(tag)
        for tag in MODEL_CAPABILITY_TAGS:
            if model.get(tag) is True:
                add(tag)
            elif model.get("type") == tag:
                add(tag)

    for tag in MODEL_CAPABILITY_TAGS:
        capability_models = getattr(provider, f"{tag}_models", None)
        if capability_models and model_id in capability_models:
            add(tag)
        if model_id and model_id == getattr(provider, f"default_{tag}_model", None):
            add(tag)

    for tag in (getattr(provider, "models_tags", None) or {}).get(model_id, []):
        add(tag)

    return tags


class RaiseErrorMixin:
    @staticmethod
    def raise_error(data: dict[str, Any], status: Optional[int] = None, headers: Any = None) -> None:
        """Raise the error in an API error body. *headers* (the response's)
        supply Retry-After, stored on the error as ``retry_after``."""
        message = None
        if "error_message" in data:
            message = data["error_message"]
        elif "error" in data:
            if isinstance(data["error"], str):
                message = data["error"]
            elif isinstance(data["error"], bool):
                message = str(data)
            elif "code" in data["error"] and data["error"]["code"]:
                message = "\n".join(
                    [
                        e
                        for e in [
                            f'Error {data["error"]["code"]}: {data["error"]["message"]}',
                            data["error"].get("failed_generation"),
                        ]
                        if e is not None
                    ]
                )
            elif "message" in data["error"]:
                message = data["error"]["message"]
            else:
                message = str(data["error"])
        if message is not None:
            if status is None:
                raise ResponseError(f"Error: {message}")
            error: Exception
            if status == 401:
                error = MissingAuthError(f"Error {status}: {message}")
            elif status == 402:
                error = PaymentRequiredError(f"Error {status}: {message}")
            elif status == 400:
                error = BadRequestError(f"Error {status}: {message}")
            elif status == 429:
                error = RateLimitError(f"Error {status}: {message}", status_code=status)
            else:
                error = ResponseError(f"Error {status}: {message}")
            from .retry_after import parse_retry_after
            setattr(error, "retry_after", parse_retry_after(headers))
            setattr(error, "status_code", status)
            raise error


class AuthFileMixin:
    @staticmethod
    def _safe_cache_name(value: object) -> str:
        name = str(value) if value is not None else ""
        name = name.replace("/", "_").replace("\\", "_").replace("..", "_")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
        return name or "provider"

    @classmethod
    def get_cache_file(cls) -> Path:
        raw_name = cls.parent if hasattr(cls, "parent") else cls.__name__
        safe_name = cls._safe_cache_name(raw_name)
        return Path(get_cookies_dir()) / f"auth_{safe_name}.json"

    @classmethod
    def delete_cache_file(cls) -> None:
        cache_file = cls.get_cache_file()
        if cache_file.exists():
            try:
                cache_file.unlink()
            except OSError:
                pass


class AsyncAuthedProvider(AsyncGeneratorProvider, AuthFileMixin):
    @classmethod
    async def on_auth_async(cls, **kwargs: Any) -> AsyncIterator[Any]:
        """Log in; yields progress and finally an AuthResult."""
        if "api_key" not in kwargs:
            raise MissingAuthError(f"API key is required for {cls.__name__}")
        yield AuthResult()

    @classmethod
    def create_authed(
        cls, model: str, messages: Messages, auth_result: AuthResult, **kwargs: Any
    ) -> AsyncResult:
        """Generate a response with a valid *auth_result* (async generator)."""
        raise NotImplementedError(f"{cls.__name__} does not implement create_authed")

    @classmethod
    def reset_auth(cls) -> None:
        """
        Invalidate cached authentication after an auth failure.

        Removes the persisted auth cache file. Providers that keep auth
        state in class attributes (e.g. an access token) should override
        this to clear that in-memory state as well, so the following
        login performs a fresh authentication instead of reusing the
        rejected credentials.
        """
        cls.delete_cache_file()

    @classmethod
    def write_cache_file(cls, cache_file: Path, auth_result: Optional[AuthResult] = None) -> None:
        if auth_result is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            try:

                def toJSON(obj: Any) -> Any:
                    if hasattr(obj, "get_dict"):
                        return obj.get_dict()
                    return str(obj)

                with cache_file.open("w") as file:
                    json.dump(auth_result, file, default=toJSON)
            except TypeError as e:
                raise RuntimeError(
                    f"Failed to save: {auth_result.get_dict()}\n{type(e).__name__}: {e}"
                )
        # elif cache_file.exists():
        #    cache_file.unlink()

    @classmethod
    def get_auth_result(cls) -> AuthResult:
        """
        Retrieves the authentication result from cache.
        """
        cache_file = cls.get_cache_file()
        if cache_file.exists():
            try:
                with cache_file.open("r") as f:
                    return AuthResult(**json.load(f))
            except json.JSONDecodeError:
                cache_file.unlink()
                raise MissingAuthError(f"Invalid auth file: {cache_file}")
        else:
            raise MissingAuthError

    @classmethod
    async def create_async_generator(
        cls, model: str, messages: Messages, **kwargs: Any
    ) -> AsyncResult:
        auth_result: Optional[AuthResult] = None
        cache_file: Optional[Path] = cls.get_cache_file()
        try:
            auth_result = cls.get_auth_result()
            response = to_async_iterator(
                cls.create_authed(model, messages, **kwargs, auth_result=auth_result)
            )
            if "stream_timeout" in kwargs or "timeout" in kwargs:
                timeout = (
                    kwargs.get("stream_timeout")
                    if cls.use_stream_timeout
                    else kwargs.get("timeout")
                )
                while True:
                    try:
                        yield await asyncio.wait_for(
                            response.__anext__(), timeout=timeout
                        )
                    except (TimeoutError, asyncio.TimeoutError) as e:
                        raise TimeoutError(
                            "The operation timed out after {} seconds in {}".format(
                                timeout, cls.__name__
                            )
                        ) from e
                    except StopAsyncIteration:
                        break
            else:
                async for chunk in response:
                    yield chunk
        except (MissingAuthError, NoValidHarFileError, CloudflareError):
            # The cached auth is no longer valid (e.g. a revoked or expired
            # access token). Drop the persisted cache file and any in-memory
            # auth state so the re-login below fetches fresh credentials
            # instead of reusing the rejected ones.
            cls.reset_auth()
            response = cls.on_auth_async(**kwargs)
            async for chunk in response:
                if isinstance(chunk, AuthResult):
                    auth_result = chunk
                else:
                    yield chunk
            if auth_result is None:
                raise MissingAuthError(f"{cls.__name__}: login returned no credentials")
            response = to_async_iterator(
                cls.create_authed(model, messages, **kwargs, auth_result=auth_result)
            )
            async for chunk in response:
                if cache_file is not None:
                    cls.write_cache_file(cache_file, auth_result)
                    cache_file = None
                yield chunk


class ExplicitAuthMixin(AsyncAuthedProvider):
    """Explicit caller credentials bypass browser login and the auth cache.

    Use in place of ``AsyncAuthedProvider``. The provider implements
    ``_explicit_auth`` for its own credential shape (which kwargs count
    as credentials, and what ``AuthResult`` they build -- see the
    helpers below) and keeps its browser login in ``on_auth_async``,
    yielding ``_explicit_auth(...)`` as-is when it is not None so the
    browser only launches for callers without credentials of their own.

    When ``_explicit_auth`` returns an ``AuthResult``,
    ``create_async_generator`` hands it straight to ``create_authed``
    for this request only: no browser launch, and the persisted auth
    cache is neither read (a stale cached login must not shadow the
    explicit credentials) nor written/reset (they must not leak into
    later requests, and a rejection propagates instead of silently
    falling back to the browser). Without explicit credentials the
    regular ``AsyncAuthedProvider`` cache/login flow runs unchanged.
    """

    @classmethod
    def _explicit_auth(cls, kwargs: dict[str, Any]) -> Optional[AuthResult]:
        """Build an AuthResult from caller-supplied credentials, if any.

        Return None when *kwargs* carry no usable credential, so the
        cached/browser login stays in charge.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement _explicit_auth"
        )

    @staticmethod
    def _explicit_token(kwargs: dict[str, Any]) -> Optional[str]:
        """The caller's ``token``/``api_key``, stripped, or None."""
        token = kwargs.get("token") or kwargs.get("api_key")
        if isinstance(token, str) and token.strip():
            return token.strip()
        return None

    @staticmethod
    def _caller_headers(kwargs: dict[str, Any]) -> dict[str, Any]:
        """Caller-supplied ``headers`` with lowercased names."""
        return {
            str(key).lower(): value
            for key, value in (kwargs.get("headers") or {}).items()
        }

    @classmethod
    def _bearer_authorization(
        cls, kwargs: dict[str, Any], caller_headers: dict[str, Any]
    ) -> Optional[str]:
        """Authorization value from ``token``/``api_key`` or the header.

        A token is taken with or without the ``Bearer`` prefix; without
        one, an ``authorization`` entry in *caller_headers* (already
        lowercased, see ``_caller_headers``) is used as-is.
        """
        token = cls._explicit_token(kwargs)
        if token is not None:
            return (
                token if token.lower().startswith("bearer ") else f"Bearer {token}"
            )
        header_auth = caller_headers.get("authorization")
        if isinstance(header_auth, str) and header_auth.strip():
            return header_auth.strip()
        return None

    @classmethod
    def _explicit_auth_result(
        cls,
        kwargs: dict[str, Any],
        *,
        cookies: Optional[dict[str, Any]] = None,
        caller_headers: Optional[dict[str, Any]] = None,
        referer: Optional[str] = None,
        authorization: Optional[str] = None,
        copy_proxy: bool = True,
        **extra: Any,
    ) -> AuthResult:
        """Assemble the explicit-credentials ``AuthResult``.

        Headers start from ``DEFAULT_HEADERS``, take *referer* when
        given, then the caller's headers (*caller_headers*, defaulting
        to ``_caller_headers(kwargs)``), then *authorization* when
        given. Cookies default to a copy of the caller's ``cookies``.
        A caller ``proxy`` is copied onto the result unless
        *copy_proxy* is False. *extra* fields (e.g. a provider token)
        are stored on the result as-is.
        """
        headers: dict[str, Any] = dict(DEFAULT_HEADERS)
        if referer is not None:
            headers["referer"] = referer
        headers.update(
            cls._caller_headers(kwargs) if caller_headers is None else caller_headers
        )
        if authorization is not None:
            headers["authorization"] = authorization
        auth_result = AuthResult(
            headers=headers,
            cookies=dict(kwargs.get("cookies") or {}) if cookies is None else cookies,
            impersonate="chrome",
            **extra,
        )
        if copy_proxy and kwargs.get("proxy"):
            auth_result.proxy = kwargs["proxy"]
        return auth_result

    @classmethod
    async def create_async_generator(
        cls, model: str, messages: Messages, **kwargs: Any
    ) -> AsyncResult:
        auth_result = cls._explicit_auth(kwargs)
        if auth_result is None:
            async for chunk in super().create_async_generator(
                model, messages, **kwargs
            ):
                yield chunk
            return
        # Caller-supplied credentials are used only for this request:
        # see the class docstring for the no-browser/no-cache contract.
        response = cast(
            "AsyncGenerator[Any, None]",
            cls.create_authed(model, messages, auth_result=auth_result, **kwargs),
        )
        timeout = (
            kwargs.get("stream_timeout")
            if cls.use_stream_timeout
            else kwargs.get("timeout")
        )
        try:
            while True:
                try:
                    yield await asyncio.wait_for(response.__anext__(), timeout=timeout)
                except TimeoutError as error:
                    raise TimeoutError(
                        "The operation timed out after {} seconds in {}".format(
                            timeout, cls.__name__
                        )
                    ) from error
                except StopAsyncIteration:
                    break
        finally:
            await response.aclose()
