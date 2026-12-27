from __future__ import annotations

import os
import time
import random
import requests
import asyncio
import json
from urllib.parse import quote, quote_plus
from datetime import datetime
from typing import Any, Optional, cast
from aiohttp import ClientSession, ClientTimeout
from pathlib import Path

from ..helper import filter_none, format_media_prompt
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ...typing import AsyncResult, Messages, MediaListType
from ...image import is_data_an_audio
from ...errors import MissingAuthError
from ...version import get_user_agent
from ...requests.raise_for_status import raise_for_status
from ...requests.aiohttp import get_connector
from ...image import use_aspect_ratio
from ...providers.response import (
    ImageResponse,
    Reasoning,
    VideoResponse,
    JsonRequest,
    PreviewResponse,
)
from ...tools.media import render_messages
from ...tools.auth import AuthManager
from ...config import get_cache_dir
from ...files import secure_filename
from ...config import AppConfig
from ..template.OpenaiTemplate import OpenaiTemplate, read_response
from ... import debug


class Pollinations(AsyncGeneratorProvider, ProviderModelMixin):
    label = "Pollinations 🌸"
    url = "https://pollinations.ai"
    login_url = "https://enter.pollinations.ai"
    base_url = "https://gen.pollinations.ai/v1"
    backup_url = "https://g4f.space/api/pollinations"
    active_by_default = True
    working = True
    supports_native_tools = True
    models_need_auth = True

    # API endpoints.  Text generation deliberately does not use the
    # Classic legacy endpoint (text.pollinations.ai): probed
    # 2026-12-16 it serves a single anonymous text model
    # (openai-fast) at one request per 45s and 100 replies/day/IP.
    # Anonymous text goes through the worker catalog instead, keyed
    # text through gen.pollinations.ai; only anonymous image
    # generation still uses the Classic image endpoint.
    image_api_endpoint = "https://image.pollinations.ai/prompt/{}"
    image_models_endpoint = "https://image.pollinations.ai/models"
    gen_image_api_endpoint = "https://gen.pollinations.ai/image/{}"
    gen_text_api_endpoint = "https://gen.pollinations.ai/v1/chat/completions"
    gen_text_models_endpoint = "https://gen.pollinations.ai/text/models"
    gen_image_models_endpoint = "https://gen.pollinations.ai/image/models"
    quota_url = "https://pollinations.g4f.space/quota"
    health_url = "https://gen.pollinations.ai/v1/models"
    worker_api_endpoint = "https://pollinations.g4f.space/v1/chat/completions"
    worker_models_endpoint = "https://pollinations.g4f.space/v1/models"

    # Models configuration
    default_voice = "alloy"
    text_models: Any = {}
    image_models: Any = {}
    audio_models: dict[str, Any] = {}
    vision_models: list[Any] = []
    model_aliases = {
        "gpt-4o": "openai-fast",
        "gpt-4o-mini": "openai-fast",
        "gpt-4": "openai-fast",
        "gpt-3.5-turbo": "openai-fast",
        "qwen-coder": "qwen/qwen3-coder-30b-a3b-instruct",
        "qwen-3-coder": "qwen/qwen3-coder-30b-a3b-instruct",
        "qwen-2.5-coder-32b": "qwen/qwen3-coder-30b-a3b-instruct",
        "claude-3.5-sonnet": "claude",
        "claude-3-5-sonnet": "claude",
        "claude-3-sonnet": "claude",
        "gpt-4.1-nano": "openai-fast",
        "llama-4-scout": "llamascout",
        "deepseek-r1": "deepseek-reasoning",
        "mistral-small-3.1-24b": "mistral-small",
        "sdxl-turbo": "turbo",
        "gpt-image": "gptimage",
        "flux-dev": "flux",
        "flux-schnell": "flux",
        "flux-pro": "flux",
        "flux": "flux",
        "flux-kontext": "kontext",
    }
    swap_model_aliases = {v: k for k, v in model_aliases.items()}
    balance: Optional[float] = None
    current_models_endpoint: Optional[str] = None

    @staticmethod
    def get_headers() -> dict[str, Any]:
        """Headers for Pollinations requests: identify as g4f/{version}."""
        return {"accept": "*/*", "user-agent": get_user_agent()}

    @classmethod
    def load_stored_api_key(cls) -> Optional[str]:
        """Read the API key stored by the Pollinations CLI (``polli auth login``)."""
        config_dir = Path.home() / ".pollinations"
        filename = (
            "credentials.staging.json"
            if os.environ.get("POLLINATIONS_ENV") == "staging"
            else "credentials.json"
        )
        try:
            credentials = json.loads(
                (config_dir / filename).read_text(encoding="utf-8")
            )
        except (OSError, ValueError, TypeError):
            return None
        api_key = (
            credentials.get("apiKey") if isinstance(credentials, dict) else None
        )
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None

    @classmethod
    def get_balance(
        cls, api_key: Optional[str] = None, timeout: Optional[float] = None
    ) -> Optional[float]:
        try:
            headers = cls.get_headers()
            if api_key:
                headers["authorization"] = f"Bearer {api_key}"
            response = requests.get(cls.quota_url, headers=headers, timeout=timeout)
            response.raise_for_status()
            data = response.json()
            cls.balance = float(data.get("balance", 0.0))
            debug.log(f"Pollinations balance: {cls.balance:.2f} Pollen")
            return cls.balance
        except Exception as e:
            debug.error(f"Failed to get balance:", e)
            return None

    @classmethod
    def get_models(
        cls, *, api_key: Optional[str] = None, timeout: Optional[float] = None, **kwargs: Any
    ) -> Any:
        if not api_key or AppConfig.disable_custom_api_key:
            api_key = AuthManager.load_api_key(cls)
        if api_key and OpenaiTemplate.is_provider_api_key(api_key):
            debug.log(f"Using Pollinations with provided API key.")
            models_url = cls.gen_text_models_endpoint
            image_url = cls.gen_image_models_endpoint
        else:
            debug.log(f"Authenticated with Pollinations using G4F API.")
            models_url = cls.worker_models_endpoint
            image_url = cls.image_models_endpoint

        if cls.current_models_endpoint != models_url:
            path = (
                Path(get_cache_dir())
                / ".models"
                / datetime.today().strftime("%Y-%m-%d")
                / f"{secure_filename(models_url)}.json"
            )
            if path.exists():
                try:
                    data = path.read_text()
                    models_data = json.loads(data)
                    for key, value in models_data.items():
                        if key == "model_aliases" and isinstance(value, dict):
                            cls.model_aliases.update(value)
                        else:
                            setattr(cls, key, value)
                    cls.swap_model_aliases = {v: k for k, v in cls.model_aliases.items()}
                    return cls.models
                except Exception as e:
                    debug.error(f"Failed to load cached models from {path}: {e}")
            try:
                # Update of image models
                image_response = requests.get(image_url, headers=cls.get_headers(), timeout=timeout)
                if image_response.ok:
                    new_image_models = image_response.json()
                else:
                    new_image_models = []

                # Add image and video models
                cls.vision_models = []
                cls.video_models = [
                    model.get("name")
                    for model in new_image_models
                    if isinstance(model, dict)
                    and "video" in model.get("output_modalities", [])
                ]
                for model in new_image_models:
                    if isinstance(model, dict):
                        if model.get("name") not in cls.video_models:
                            cls.image_models[model.get("name")] = {
                                "id": model.get("name"),
                                **model,
                            }
                        if "image" in model.get("input_modalities", []):
                            cls.vision_models.append(model.get("name"))
                        for alias in model.get("aliases", []):
                            model_name = model.get("name")
                            if isinstance(model_name, str):
                                cls.model_aliases[alias] = model_name
                    else:
                        cls.image_models[model] = {"id": model}

                text_response = requests.get(models_url, headers=cls.get_headers(), timeout=timeout)
                text_response.raise_for_status()
                models = text_response.json()
                models = models if isinstance(models, list) else models.get("data", [])

                # Purpose of audio models
                cls.audio_models = {
                    model.get("name"): model.get("voices")
                    for model in models
                    if "output_modalities" in model
                    and "audio" in model["output_modalities"]
                }
                for alias, model in cls.model_aliases.items():
                    if model in cls.audio_models and alias not in cls.audio_models:
                        cls.audio_models.update({alias: {}})

                cls.vision_models.extend(
                    [
                        model.get("name")
                        for model in models
                        if "image" in model.get("input_modalities", [])
                    ]
                )
                for model in models:
                    for alias in model.get("aliases", []):
                        cls.model_aliases[alias] = model.get("name")
                cls.live += 1
                cls.swap_model_aliases = {v: k for k, v in cls.model_aliases.items()}
                cls.text_models = {
                    model.get("id", model.get("name")): {
                        "id": model.get("id", model.get("name")),
                        **model,
                    }
                    for model in models
                    if not model.get("image") and not model.get("video")
                }
                new_models: dict[str, Any] = cls.text_models.copy()
                new_models.update(cls.image_models)
                cls.models = cast(Any, new_models)
            finally:
                cls.current_models_endpoint = models_url
            # Cache the models to a file
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "w") as f:
                    json.dump(
                        {
                            "text_models": cls.text_models,
                            "image_models": cls.image_models,
                            "video_models": cls.video_models,
                            "audio_models": cls.audio_models,
                            "vision_models": cls.vision_models,
                            "model_aliases": cls.model_aliases,
                            "models": cls.models,
                            "swap_model_aliases": cls.swap_model_aliases,
                        },
                        f,
                        indent=4,
                    )
            except Exception as e:
                debug.error(f"Failed to cache models to {path}: {e}")
        return cls.models

    @classmethod
    def get_grouped_models(cls, **kwargs: Any) -> list[dict[str, Any]]:
        cls.get_models(**kwargs)
        return [
            {"group": "Text Generation", "models": cls.text_models},
            {"group": "Image Generation", "models": cls.image_models},
            {"group": "Video Generation", "models": cls.video_models},
            {"group": "Audio Generation", "models": list(cls.audio_models.keys())},
        ]

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        stream: bool = True,
        proxy: Optional[str] = None,
        cache: Optional[bool] = None,
        api_key: Optional[str] = None,
        extra_body: Optional[dict[str, Any]] = None,
        # Image generation parameters
        prompt: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
        nologo: bool = True,
        private: bool = False,
        enhance: Optional[bool] = None,
        safe: bool = False,
        transparent: bool = False,
        n: int = 1,
        # Text generation parameters
        media: Optional[MediaListType] = None,
        temperature: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        top_p: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        extra_parameters: list[str] = [
            "tools",
            "parallel_tool_calls",
            "tool_choice",
            "reasoning_effort",
            "logit_bias",
            "voice",
            "modalities",
            "audio",
            "prompt_cache_key",
        ],
        **kwargs: Any,
    ) -> AsyncResult:
        if not api_key or AppConfig.disable_custom_api_key:
            api_key = AuthManager.load_api_key(cls)
        if cache is None:
            cache = kwargs.get("action") is None or kwargs.get("action") != "variant"
        if extra_body is None:
            extra_body = {}
        if not model:
            has_audio = "audio" in kwargs or "audio" in kwargs.get("modalities", [])
            if not has_audio and media is not None:
                for media_data, filename in media:
                    audio_data = media_data if isinstance(media_data, str) else None
                    if is_data_an_audio(audio_data, filename):
                        has_audio = True
                        break
            model = "openai-audio" if has_audio else cast(str, cls.default_model)
        if cls.get_models(api_key=api_key, timeout=kwargs.get("timeout", 15)):
            if not model:
                # default_model is None until models load; never send an
                # empty model upstream (rejected as non-empty-string).
                model = next(iter(getattr(cls, "text_models", {}) or {}), "") or cls.get_model("")
            if model in cls.model_aliases:
                mapped = cls.model_aliases[model]
                model = random.choice(mapped) if isinstance(mapped, list) else mapped
        debug.log(f"Using model: {model}")
        alias = cls.swap_model_aliases.get(model, model)
        if alias in cls.image_models or alias in cls.video_models:
            async for chunk in cls._generate_image(
                model="gptimage" if model == "transparent" else model,
                alias=alias,
                prompt=format_media_prompt(messages, prompt),
                media=media,
                proxy=proxy,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                seed=seed,
                cache=cache,
                nologo=nologo,
                private=private,
                enhance=enhance,
                safe=safe,
                transparent=transparent or model == "transparent",
                n=n,
                api_key=api_key,
            ):
                yield chunk
        else:
            if prompt is not None and len(messages) == 1:
                messages = [{"role": "user", "content": prompt}]
            async for result in cls._generate_text(
                model=model,
                messages=messages,
                media=media,
                proxy=proxy,
                temperature=temperature,
                presence_penalty=presence_penalty,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                response_format=response_format,
                seed=seed,
                cache=cache,
                stream=stream,
                extra_parameters=extra_parameters,
                api_key=api_key,
                extra_body=extra_body,
                **kwargs,
            ):
                yield result

    @classmethod
    async def _generate_image(
        cls,
        model: str,
        alias: str,
        prompt: str,
        media: Optional[MediaListType],
        proxy: Optional[str],
        aspect_ratio: Optional[str],
        width: Optional[int],
        height: Optional[int],
        seed: Optional[int],
        cache: Optional[bool],
        nologo: bool,
        private: bool,
        enhance: Optional[bool],
        safe: bool,
        transparent: bool,
        n: int,
        api_key: Optional[str],
        timeout: int = 0,
    ) -> AsyncResult:
        if enhance is None:
            enhance = True if model == "flux" else False
        params: dict[str, Any] = {
            "model": model,
            "nologo": str(nologo).lower(),
            "private": str(private).lower(),
            "enhance": str(enhance).lower(),
            "safe": str(safe).lower(),
        }
        if not model or model == "auto":
            del params["model"]
        if transparent:
            params["transparent"] = "true"
        image = (
            [
                data
                for data, _ in media
                if isinstance(data, str) and data.startswith("http")
            ]
            if media
            else []
        )
        if image:
            params["image"] = ",".join(image)
        if alias in cls.video_models:
            params["aspectRatio"] = aspect_ratio
        elif model != "gptimage":
            params = use_aspect_ratio(
                {"width": width, "height": height, **params},
                "1:1" if aspect_ratio is None else aspect_ratio,
            )
        query = "&".join(
            f"{k}={quote(str(v))}" for k, v in params.items() if v is not None
        )
        encoded_prompt = prompt.strip()
        if model == "gptimage" and aspect_ratio is not None:
            encoded_prompt = f"{encoded_prompt} aspect-ratio: {aspect_ratio}"
        encoded_prompt = quote_plus(encoded_prompt)[
            : 4096 - len(cls.image_api_endpoint) - len(query) - 8
        ].rstrip("%")
        if api_key and OpenaiTemplate.is_provider_api_key(api_key):
            url = cls.gen_image_api_endpoint
        else:
            url = cls.image_api_endpoint
        url = url.format(f"{encoded_prompt}?{query}")

        def get_url_with_seed(i: int, seed: Optional[int] = None) -> str:
            if i == 0:
                if not cache and seed is None:
                    seed = random.randint(0, int(2e9))
            else:
                seed = random.randint(0, int(2e9))
            return f"{url}&seed={seed}" if seed else url

        headers = None
        if api_key:
            headers = {"authorization": f"Bearer {api_key}"}
        async with ClientSession(
            headers=cls.get_headers(),
            connector=get_connector(proxy=proxy),
            timeout=ClientTimeout(),
        ) as session:
            responses: set[Any] = set()
            yield Reasoning(
                label=f"Generating {n} {('video' if alias in cls.video_models else 'image') + '' if n == 1 else 's'}"
            )
            finished = 0
            start = time.time()

            async def get_image(responses: set[Any], i: int, seed: Optional[int] = None) -> None:
                try:
                    async with session.get(
                        get_url_with_seed(i, seed),
                        allow_redirects=False,
                        headers=headers,
                    ) as response:
                        await raise_for_status(response)
                except Exception as e:
                    # Report this error only: falling through would also add
                    # "Unexpected content type" for the error's JSON body, and
                    # either could be the one raised.
                    responses.add(e)
                    debug.error(f"Error fetching image:", e)
                    return
                if response.headers.get("x-error-type"):
                    responses.add(
                        PreviewResponse(ImageResponse(str(response.url), prompt))
                    )
                elif response.headers.get("content-type", "").startswith("image/"):
                    responses.add(
                        ImageResponse(str(response.url), prompt, {"headers": headers})
                    )
                elif response.headers.get("content-type", "").startswith("video/"):
                    responses.add(
                        VideoResponse(str(response.url), prompt, {"headers": headers})
                    )
                else:
                    responses.add(
                        Exception(
                            f"Unexpected content type: {response.headers.get('content-type')}"
                        )
                    )

            tasks: list[asyncio.Task[Any]] = []
            for i in range(int(n)):
                tasks.append(asyncio.create_task(get_image(responses, i, seed)))
            while finished < n or len(responses) > 0:
                while len(responses) > 0:
                    item = responses.pop()
                    if isinstance(item, Exception):
                        if finished < 2:
                            yield Reasoning(status="")
                            for task in tasks:
                                task.cancel()
                            if cls.login_url in str(item):
                                raise MissingAuthError(item)
                            raise item
                        else:
                            finished += 1
                            yield Reasoning(
                                label=f"Image {finished}/{n} failed after {time.time() - start:.2f}s: {item}"
                            )
                    else:
                        finished += 1
                        yield Reasoning(
                            label=f"Image {finished}/{n} generated in {time.time() - start:.2f}s"
                        )
                        yield item
                await asyncio.sleep(1)
            yield Reasoning(status="")
            await asyncio.gather(*tasks)

    @classmethod
    async def _generate_text(
        cls,
        model: str,
        messages: Messages,
        media: Optional[MediaListType],
        proxy: Optional[str],
        temperature: Optional[float],
        presence_penalty: Optional[float],
        top_p: Optional[float],
        frequency_penalty: Optional[float],
        response_format: Optional[dict[str, Any]],
        seed: Optional[int],
        cache: bool,
        stream: bool,
        extra_parameters: list[str],
        api_key: Optional[str],
        extra_body: dict[str, Any],
        **kwargs: Any,
     ) -> AsyncResult:
    #     if not cache and seed is None:
    #         seed = random.randint(0, 2**32)

        async with ClientSession(
            headers=cls.get_headers(), connector=get_connector(proxy=proxy)
        ) as session:
            extra_body.update(
                {param: kwargs[param] for param in extra_parameters if param in kwargs}
            )
            if model in cls.audio_models:
                if (
                    "audio" in extra_body
                    and extra_body.get("audio", {}).get("voice") is None
                ):
                    extra_body["audio"]["voice"] = cls.default_voice
                elif "audio" not in extra_body:
                    extra_body["audio"] = {"voice": cls.default_voice}
                if extra_body.get("audio", {}).get("format") is None:
                    extra_body["audio"]["format"] = "mp3"
                    stream = False
                if "modalities" not in extra_body:
                    extra_body["modalities"] = ["text", "audio"]
            data = filter_none(
                messages=list(render_messages(messages, media)),
                model=model,
                temperature=temperature,
                presence_penalty=presence_penalty,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                response_format=response_format,
                stream=stream,
                seed=None if "tools" in extra_body else seed,
                **extra_body,
            )
            if model and api_key and api_key.startswith("sk_"):
                endpoint = cls.gen_text_api_endpoint
            else:
                endpoint = cls.worker_api_endpoint
            headers = None
            if api_key:
                headers = {"authorization": f"Bearer {api_key}"}
            yield JsonRequest.from_dict(data)
            async with session.post(endpoint, json=data, headers=headers) as response:
                if response.status in (400, 404, 500):
                    body = json.dumps(data)
                    stripped_body = f"{body[:200]}...{body[-200:]}" if len(body) > 500 else body[:200] if len(body) > 200 else body
                    debug.error(f"Error: {response.status} - Bad Request: {stripped_body}")
                async for chunk in read_response(
                    response,
                    stream,
                    format_media_prompt(messages),
                    cls.get_dict(),
                    kwargs.get("download_media", True),
                ):
                    yield chunk
