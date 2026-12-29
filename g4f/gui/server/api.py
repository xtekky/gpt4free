from __future__ import annotations

import inspect
import json
import logging
import os
import time
import asyncio
import threading
from datetime import date
from pathlib import Path
from typing import Any, Coroutine, Optional, Iterator, Union, cast
from flask import send_from_directory, request
from inspect import signature
import concurrent.futures

try:
    from PIL import Image

    has_pillow = True
except ImportError:
    has_pillow = False

from ...client.helper import safe_close
from ...errors import VersionNotFoundError, MissingAuthError
from ...image.copy_images import copy_media, ensure_media_dir, get_media_dir
from ...image import get_width_height
from ...tools.run_tools import iter_run_tools
from ...providers.base_provider import (
    MODEL_CAPABILITY_TAGS,
    ProviderModelMixin,
    get_model_tags,
)
from ...providers.retry_provider import BaseRetryProvider
from ...providers.helper import format_media_prompt
from ...providers.response import *
from ...providers.any_model_map import model_map
from ...providers.any_provider import AnyProvider
from ...providers.provider_info import (
    normalize_model_names,
    normalize_version as _normalize_version,
    provider_info,
    with_any_provider,
)
from ...providers.cache import FileStorage
from ...config import AppConfig
from ...version import utils as version_utils
from ...Provider import ProviderLoader
from ...providers.asyncio import run_async
from ...providers.types import ProviderType
from ...typing import Messages
from ...files import secure_filename
from ... import Provider
from ... import debug

logger = logging.getLogger(__name__)
storage = FileStorage()

# Refresh the packaged providers.json cache after this many seconds.
PROVIDERS_CACHE_TTL = 5 * 60
# Set to False when the packaged cache file cannot be written (e.g. read-only install).
_providers_cache_writable = True


class Api:
    models_lock = threading.RLock()
    providers_lock = threading.Lock()
    # In-memory caches: the GUI requests provider/model lists several times
    # while initializing /chat/, so avoid re-reading the disk cache or
    # rebuilding the same lists on every request.
    _providers_memory_cache: Optional[list[dict[str, Any]]] = None
    _providers_memory_key: Optional[tuple[str, ...]] = None
    _providers_memory_at = 0.0
    _models_memory_cache: Optional[dict[str, list[Any]]] = None
    _models_memory_at = 0.0
    PROVIDERS_MEMORY_TTL = 30.0
    MODELS_MEMORY_TTL = 5 * 60

    @staticmethod
    async def get_provider_models(
        provider: str, api_key: Optional["str | None"] = None, base_url: Optional["str | None"] = None, ignored: Optional["list[str] | None"] = None
    ) -> Any:
        def get_model_data(
            provider: type[ProviderModelMixin], model: str | dict[str, Any], default: bool = False
        ) -> dict[str, Any]:
            model_id: Any = model.get("id") if isinstance(model, dict) else model
            tags = get_model_tags(provider, model_id, model)
            model_data = {
                key: value
                for key, value in (model.items() if isinstance(model, dict) else [])
                if key not in MODEL_CAPABILITY_TAGS
            }
            return {
                "id": model_id,
                "label": model_id,
                "default": default or model_id == provider.default_model,
                "count": False
                if provider.models_count is None
                else provider.models_count.get(model_id),
                **model_data,
                "tags": tags,
            }
        provider_name = provider
        provider_cls: Any = provider
        try:
            provider_cls = ProviderLoader.from_name(provider_name)
            if isinstance(provider_cls, type) and issubclass(provider_cls, ProviderModelMixin):
                has_grouped_models = hasattr(provider_cls, "get_grouped_models")
                method: Any = (
                    getattr(provider_cls, "get_grouped_models")
                    if has_grouped_models
                    else provider_cls.get_models
                )
                models: Any
                if "api_key" in signature(provider_cls.get_models).parameters:
                    models = method(api_key=api_key, base_url=base_url)
                elif "ignored" in signature(provider_cls.get_models).parameters:
                    models = method(ignored=ignored)
                else:
                    models = method()
                if inspect.isawaitable(models):
                    models = await models
                if has_grouped_models:
                    return [
                        {
                            "group": model.get("group"),
                            "models": [
                                get_model_data(provider_cls, name)
                                for name in (
                                    model.get("models", {}).values()
                                    if isinstance(model.get("models"), dict)
                                    else model.get("models", [])
                                )
                            ],
                        }
                        if model.get("models")
                        else model
                        for model in models
                    ]
                if isinstance(models, dict):
                    models = [{"id": key, **value} for key, value in models.items()]
                return [
                    get_model_data(provider_cls, model)
                    for model in models
                ]
            elif hasattr(provider_cls, "models"):
                return getattr(provider_cls, "models")
        except ImportError as e:
            debug.log(f"Error getting provider models for {provider_cls}:", e)
        if provider_cls in model_map:
            return [get_model_data(AnyProvider, provider_cls, True)]

        return []

    # The provider-info build lives in g4f.providers.provider_info so
    # etc/tool/generate_registry.py can regenerate providers.json
    # without importing flask; these keep the Api surface unchanged.
    _provider_info = staticmethod(provider_info)
    _with_any_provider = staticmethod(with_any_provider)

    @staticmethod
    def get_providers() -> list[dict[str, Any]]:
        cache_key = tuple(ProviderLoader.ignored)
        now = time.monotonic()
        cached = Api._providers_memory_cache
        if (
            cached is not None
            and Api._providers_memory_key == cache_key
            and now - Api._providers_memory_at < Api.PROVIDERS_MEMORY_TTL
        ):
            return cached
        with Api.providers_lock:
            # Re-check after acquiring the lock: concurrent GUI requests
            # (providers, status, chat) should only build this list once.
            now = time.monotonic()
            cached = Api._providers_memory_cache
            if (
                cached is not None
                and Api._providers_memory_key == cache_key
                and now - Api._providers_memory_at < Api.PROVIDERS_MEMORY_TTL
            ):
                return cached
            if not ProviderLoader.ignored:
                on_disk = Api._read_providers_cache()
                if on_disk is not None:
                    result = Api._with_any_provider(on_disk)
                    Api._providers_memory_cache = result
                    Api._providers_memory_key = cache_key
                    Api._providers_memory_at = now
                    return result
                if not _providers_cache_writable:
                    saved = storage.get(f"{version_utils.current_version}/providers")
                    if saved is not None and Api._providers_cache_is_current(saved):
                        result = Api._with_any_provider(saved)
                        Api._providers_memory_cache = result
                        Api._providers_memory_key = cache_key
                        Api._providers_memory_at = now
                        return result
            result = [
                Api._provider_info(provider)
                for provider in Provider.__providers__
                if provider.working
            ]
            result = Api._with_any_provider(result)
            storage.set(f"{version_utils.current_version}/providers", result)
            Api._write_providers_cache(result)
            Api._providers_memory_cache = result
            Api._providers_memory_key = cache_key
            Api._providers_memory_at = now
            return result

    @staticmethod
    def _providers_cache_file() -> Path:
        return Path(__file__).resolve().parents[2] / "providers.json"

    @staticmethod
    def _write_providers_cache(result: list[Any]) -> bool:
        """Persist the provider list to a JSON file inside the g4f package."""
        global _providers_cache_writable
        if not _providers_cache_writable:
            return False
        try:
            with open(Api._providers_cache_file(), "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            return True
        except OSError as e:
            logger.warning(f"Failed to write providers cache: {e}")
            _providers_cache_writable = False
            return False

    @staticmethod
    def _providers_cache_is_current(providers: Any) -> bool:
        """True when a cached provider list matches the live registry.

        The packaged providers.json went stale unnoticed because the only
        staleness check was an mtime TTL in dev mode. Comparing names is
        cheap and unconditional: it also covers demo/Android/read-only
        installs, where the file mtime is meaningless and a rebuild is
        served from memory/storage when the file cannot be rewritten.
        """
        if not isinstance(providers, list):
            return False
        names = {
            provider.get("name")
            for provider in providers
            if isinstance(provider, dict)
        }
        if len(names) != len(providers):
            return False
        expected = {AnyProvider.__name__} | {
            provider.__name__
            for provider in Provider.__providers__
            if provider.working
        }
        return names == expected

    @staticmethod
    def _read_providers_cache() -> list[Any] | None:
        """Read the packaged provider list, returning None when missing or stale."""
        try:
            cache_file = Api._providers_cache_file()
            if not cache_file.exists():
                return None
            if AppConfig.dev and not AppConfig.demo:
                if time.time() - cache_file.stat().st_mtime > PROVIDERS_CACHE_TTL:
                    return None
            with open(cache_file, "r", encoding="utf-8") as f:
                providers = cast("list[Any] | None", json.load(f))
            if not Api._providers_cache_is_current(providers):
                logger.info("providers.json is stale; rebuilding provider list")
                return None
            return providers
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Failed to read providers cache: {e}")
            return None

    def get_all_models(self) -> dict[str, list[Any]]:
        now = time.monotonic()
        cached = Api._models_memory_cache
        if (
            cached is not None
            and now - Api._models_memory_at < Api.MODELS_MEMORY_TTL
        ):
            return cached
        with self.models_lock:
            now = time.monotonic()
            cached = Api._models_memory_cache
            if (
                cached is not None
                and now - Api._models_memory_at < Api.MODELS_MEMORY_TTL
            ):
                return cached
            result = self._load_all_models()
            Api._models_memory_cache = result
            Api._models_memory_at = now
            return result

    def _load_all_models(self) -> dict[str, list[Any]]:
        # One entry per day: providers change their models without a new
        # g4f version, and a list that was loaded offline is empty.
        storage_key = f"{version_utils.current_version}/{date.today()}/all_models"
        saved = storage.get(storage_key)
        if isinstance(saved, dict):
            # A stale cache may hold nested/dict model entries; normalize
            # on read so consumers always see dict[str, list[str]].
            return {
                str(name): normalize_model_names(models)
                for name, models in saved.items()
            }
        with self.models_lock:

            def safe_get_provider_models(provider: Any) -> tuple[str, list[str]]:
                try:
                    models: Any = provider.get_models(timeout=10)
                    if inspect.isawaitable(models):
                        models = run_async(cast("Coroutine[Any, Any, Any]", models))
                    return provider.__name__, normalize_model_names(models)
                except MissingAuthError as e:
                    return provider.__name__, []
                except Exception as e:
                    debug.error(f"{provider.__name__}: get_models error:", e)
                    return provider.__name__, []

            providers = [
                p
                for p in Provider.__providers__
                if p.working and hasattr(p, "get_models")
            ]
            results: dict[str, list[Any]] = {}

            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as executor:
                futures = {
                    executor.submit(safe_get_provider_models, p): p for p in providers
                }
                for future in concurrent.futures.as_completed(futures):
                    name, models = future.result()
                    results[name] = models

            storage.set(storage_key, results)
            return results

    @staticmethod
    def get_version() -> dict[str, Any]:
        current_version = None
        latest_version = None
        try:
            current_version = version_utils.current_version
            try:
                if request.args.get("cache"):
                    latest_version = version_utils.latest_version_cached
            except RuntimeError:
                pass
            if latest_version is None:
                latest_version = version_utils.latest_version
        except VersionNotFoundError:
            pass
        return {
            "version": _normalize_version(current_version),
            "latest_version": _normalize_version(latest_version),
        }

    def serve_images(self, name: str) -> Any:
        ensure_media_dir()
        filename = secure_filename(os.path.basename(name))
        if not filename:
            return "Not found", 404
        return send_from_directory(os.path.abspath(get_media_dir()), filename)

    def _prepare_conversation_kwargs(self, json_data: dict[str, Any]) -> dict[str, Any]:
        kwargs = {**json_data}
        model = kwargs.pop("model", None)
        provider = kwargs.pop("provider", None)
        messages = kwargs.pop("messages", None)
        action = kwargs.get("action")
        if action == "continue":
            if "tool_calls" not in kwargs:
                kwargs["tool_calls"] = []
            kwargs["tool_calls"].append(
                {"function": {"name": "continue_tool"}, "type": "function"}
            )
        conversation = kwargs.pop("conversation", None)
        if isinstance(conversation, dict):
            kwargs["conversation"] = JsonConversation(**conversation)
        return {
            "model": model,
            "provider": provider,
            "messages": messages,
            "ignore_stream": True,
            **kwargs,
        }

    def _create_response_stream(
        self,
        kwargs: dict[str, Any],
        provider: Optional[ProviderType],
        download_media: bool = True,
        tempfiles: list[str] | None = None,
    ) -> Iterator[Any]:
        try:
            yield from self._response_events(kwargs, provider, download_media)
        finally:
            # Also runs when the reader left: nothing may be yielded here.
            for tempfile in tempfiles or []:
                try:
                    os.remove(tempfile)
                except Exception as e:
                    logger.exception(e)

    def _response_events(
        self,
        kwargs: dict[str, Any],
        provider: Optional[ProviderType],
        download_media: bool = True,
    ) -> Iterator[Any]:
        def decorated_log(*values: Any, file: Any = None) -> None:
            debug.logs.append(" ".join([str(value) for value in values]))
            if debug.logging:
                debug.log_handler(*values, file=file)

        debug.log = decorated_log
        proxy = os.environ.get("G4F_PROXY")
        try:
            model = kwargs.get("model")
            provider_handler: ProviderType = provider or AnyProvider
            provider_name: Optional[str] = (
                getattr(provider_handler, "__name__") if provider_handler else None
            )
            if "user" in kwargs:
                debug.error("User:", kwargs.get("user", "Unknown"))
                debug.error("Referrer:", kwargs.get("referer", ""))
                debug.error("User-Agent:", kwargs.get("user-agent", ""))
        except Exception as e:
            logger.exception(e)
            yield self._format_json(
                "error", type(e).__name__, message=get_error_message(e)
            )
            return
        if not isinstance(provider_handler, BaseRetryProvider):
            yield self.handle_provider(provider_handler, model)
            if hasattr(provider_handler, "get_parameters"):
                yield self._format_json(
                    "parameters", provider_handler.get_parameters(as_json=True)
                )
        result: Any = None
        try:
            result = iter_run_tools(
                provider_handler,
                **{
                    **kwargs,
                    "model": model,
                    "download_media": download_media,
                    "proxy": proxy,
                },
            )
            for chunk in result:
                if isinstance(chunk, ProviderInfo):
                    model = getattr(chunk, "model", None) or model
                    # ProviderInfo exposes the provider as "name".
                    provider_name = getattr(chunk, "name", None) or getattr(chunk, "provider", None) or provider_name
                    yield self.handle_provider(chunk, model)
                elif isinstance(chunk, JsonConversation):
                    if provider_name is not None:
                        yield self._format_json(
                            "conversation",
                            chunk.get_dict()
                            if provider_name == "AnyProvider"
                            else {provider_name: chunk.get_dict()},
                        )
                elif isinstance(chunk, Exception):
                    logger.exception(chunk)
                    yield self._format_json(
                        "message", get_error_message(chunk), error=type(chunk).__name__
                    )
                elif isinstance(chunk, RequestLogin):
                    yield self._format_json("preview", chunk.to_string())
                elif isinstance(chunk, PreviewResponse):
                    yield self._format_json("preview", chunk.to_string())
                elif isinstance(chunk, ImagePreview):
                    yield self._format_json(
                        "preview", chunk.to_string(), urls=chunk.urls, alt=chunk.alt
                    )
                elif isinstance(chunk, MediaResponse):
                    media: Any = chunk
                    if download_media or chunk.get("cookies") or chunk.get("headers"):
                        chunk.alt = format_media_prompt(
                            cast(Messages, kwargs.get("messages")), chunk.alt
                        )
                        width, height = get_width_height(
                            chunk.get("width"), chunk.get("height")
                        )
                        tags: list[Any] = [
                            model,
                            kwargs.get("aspect_ratio"),
                            kwargs.get("resolution"),
                        ]
                        media = run_async(
                            copy_media(
                                chunk.get_list(),
                                chunk.get("cookies"),
                                chunk.get("headers"),
                                proxy=proxy,
                                alt=chunk.alt,
                                tags=tags,
                                add_url=True,
                                timeout=kwargs.get("timeout"),
                                return_target=True
                                if isinstance(chunk, ImageResponse)
                                else False,
                            )
                        )
                        options: dict[str, Any] = {}
                        target_paths, urls = get_target_paths_and_urls(media)
                        if target_paths:
                            if has_pillow:
                                try:
                                    with Image.open(target_paths[0]) as img:
                                        width, height = img.size
                                        options = {"width": width, "height": height}
                                except Exception as e:
                                    logger.exception(e)
                            options["target_paths"] = target_paths
                        media = (
                            ImageResponse(urls, chunk.alt, options)
                            if isinstance(chunk, ImageResponse)
                            else VideoResponse(media, chunk.alt)
                        )
                    yield self._format_json(
                        "content", str(media), urls=media.urls, alt=media.alt
                    )
                elif isinstance(chunk, SynthesizeData):
                    yield self._format_json("synthesize", chunk.get_dict())
                elif isinstance(chunk, TitleGeneration):
                    yield self._format_json("title", chunk.title)
                elif isinstance(chunk, Parameters):
                    yield self._format_json("parameters", chunk.get_dict())
                elif isinstance(chunk, FinishReason):
                    yield self._format_json("finish", chunk.get_dict())
                elif isinstance(chunk, Usage):
                    yield self._format_json(
                        "usage", chunk.get_dict(), model=model, provider=provider_name
                    )
                elif isinstance(chunk, Reasoning):
                    yield self._format_json("reasoning", **chunk.get_dict())
                elif isinstance(chunk, YouTubeResponse):
                    yield self._format_json("content", chunk.to_string())
                elif isinstance(chunk, AudioResponse):
                    yield self._format_json("content", str(chunk), data=chunk.data)
                elif isinstance(chunk, SuggestedFollowups):
                    yield self._format_json("suggestions", chunk.suggestions)
                elif isinstance(chunk, DebugResponse):
                    yield self._format_json("log", chunk.log)
                elif isinstance(chunk, ContinueResponse):
                    yield self._format_json("continue", chunk.text)
                elif isinstance(chunk, VariantResponse):
                    yield self._format_json("variant", chunk.text)
                elif isinstance(chunk, ToolCalls):
                    yield self._format_json("tool_calls", chunk.list)
                elif isinstance(chunk, RawResponse):
                    yield self._format_json(getattr(chunk, "type"), **chunk.get_dict())
                elif isinstance(chunk, JsonRequest):
                    yield self._format_json("request", chunk.get_dict())
                elif isinstance(chunk, JsonResponse):
                    yield self._format_json("response", chunk.get_dict())
                elif isinstance(chunk, PlainTextResponse):
                    yield self._format_json("response", chunk.text)
                elif isinstance(chunk, HeadersResponse):
                    yield self._format_json("headers", chunk.get_dict())
                else:
                    yield self._format_json("content", str(chunk))
        except MissingAuthError as e:
            yield self._format_json(
                "auth", type(e).__name__, message=get_error_message(e)
            )
        except (TimeoutError, asyncio.exceptions.CancelledError) as e:
            if "user" in kwargs:
                debug.error(e, "User:", kwargs.get("user", "Unknown"))
            yield self._format_json(
                "error", type(e).__name__, message=get_error_message(e)
            )
        except Exception as e:
            if "user" in kwargs:
                debug.error(e, "User:", kwargs.get("user", "Unknown"))
            logger.exception(e)
            yield self._format_json(
                "error", type(e).__name__, message=get_error_message(e)
            )
        finally:
            # The reader can leave at any chunk: stop the provider then.
            safe_close(result)
        yield from self._yield_logs()

    def _yield_logs(self) -> Iterator[Any]:
        if debug.logs:
            for log in debug.logs:
                yield self._format_json("log", log)
            debug.logs = []

    def _format_json(self, response_type: str, content: Any = None, **kwargs: Any) -> Any:
        if content is not None and isinstance(response_type, str):
            return {"type": response_type, response_type: content, **kwargs}
        return {"type": response_type, **kwargs}

    def handle_provider(self, provider_handler: Any, model: Any) -> Any:
        if not getattr(provider_handler, "model", False):
            return self._format_json(
                "provider", {**provider_handler.get_dict(), "model": model}
            )
        return self._format_json("provider", provider_handler.get_dict())


def get_error_message(exception: BaseException) -> str:
    return f"{type(exception).__name__}: {exception}"


def get_target_paths_and_urls(
    media: list[Union[str, tuple[str, str]]]
) -> tuple[list[str], list[str]]:
    target_paths: list[str] = []
    urls: list[str] = []
    for item in media:
        if isinstance(item, tuple):
            item, target_path = item
            target_paths.append(target_path)
        urls.append(item)
    return target_paths, urls
