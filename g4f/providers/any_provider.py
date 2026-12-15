from __future__ import annotations

import asyncio
import inspect
import os
import re
import json
from ..typing import AsyncResult, Messages, MediaListType, Union
from ..image import is_data_an_audio
from ..providers.retry_provider import RotatedProvider
from ..providers.config_provider import RouterConfig, ConfigModelProvider
from ..providers.provider_router import ProviderRouter
from ..errors import ModelNotFoundError, RetryProviderError
from ..Provider import ProviderLoader, ProviderUtils, G4FSpace
from .base_provider import (
    AsyncGeneratorProvider,
    ProviderModelMixin,
    get_async_provider_method,
)
from .. import models
from .. import debug
from .asyncio import run_async
from .any_model_map import (
    audio_models,
    image_models,
    vision_models,
    video_models,
    model_map,
    models_count,
    parents,
    model_aliases,
)
from typing import Any, Optional

# Add providers to existing models on map
PROVIDERS_LIST_2 = [
    "OpenaiChat",
    "Pollinations",
    "Gemini",
    "Grok",
    "Qwen",
    "GLM",
    "OpenRouterFree",
]


# Add all models to the model map
PROVIDERS_LIST_3 = [
    "DeepInfra",
    "HuggingFace",
    "PiFreeflow",
]


LABELS = {
    "default": "Default",
    "custom": "Custom Routes",
    "openai": "OpenAI: ChatGPT",
    "llama": "Meta: LLaMA",
    "deepseek": "DeepSeek",
    "qwen": "Alibaba: Qwen",
    "google": "Google: Gemini / Gemma",
    "grok": "xAI: Grok",
    "claude": "Anthropic: Claude",
    "command": "Cohere: Command",
    "phi": "Microsoft: Phi / WizardLM",
    "mistral": "Mistral",
    "Pollinations": "Pollinations AI",
    "voices": "Voices",
    "perplexity": "Perplexity Labs",
    "openrouter": "OpenRouter",
    "glm": "GLM",
    "tulu": "Tulu",
    "reka": "Reka",
    "hermes": "Hermes",
    "video": "Video Generation",
    "image": "Image Generation",
    "other": "Other Models",
}


# The generated any_model_map.py is annotated so the package type-checks.
MODEL_MAP_ANNOTATIONS = {
    "audio_models": "list[str]",
    "image_models": "list[str]",
    "vision_models": "list[str]",
    "video_models": "list[str]",
    "model_map": "dict[str, dict[str, Any]]",
    "models_count": "dict[str, int]",
    "parents": "dict[str, list[str]]",
    "model_aliases": "dict[str, Any]",
}

class AnyModelProviderMixin(ProviderModelMixin):
    """Mixin to provide model-related methods for providers."""

    default_model = "auto"
    audio_models = audio_models
    image_models = image_models
    vision_models = vision_models
    video_models = video_models
    models_count = models_count
    models = list(model_map.keys())
    model_map: dict[str, dict[str, str]] = model_map
    model_aliases: dict[str, str] = model_aliases

    @classmethod
    def extend_ignored(cls, ignored: list[str]) -> list[str]:
        """Extend the ignored list with parent providers."""
        for ignored_provider in ignored:
            if ignored_provider in parents and parents[ignored_provider] not in ignored:
                ignored.extend(parents[ignored_provider])
        return ignored

    @classmethod
    async def get_models(  # type: ignore[override]  # async: callers await it
        cls, ignored: list[str] = [], **kwargs: Any
    ) -> list[str]:
        if not cls.models:
            await cls.update_model_map()
        if not ignored:
            return cls.models
        ignored = cls.extend_ignored(ignored)
        filtered = []
        for model, providers in cls.model_map.items():
            for provider in providers.keys():
                if provider not in ignored:
                    filtered.append(model)
                    break
        return filtered

    @classmethod
    async def update_model_map(cls) -> None:
        await cls.create_model_map()
        file = os.path.join(os.path.dirname(__file__), "any_model_map.py")
        with open(file, "w", encoding="utf-8") as f:
            f.write("from typing import Any\n\n")
            for key, annotation in MODEL_MAP_ANNOTATIONS.items():
                value = getattr(cls, key)
                f.write(
                    f"{key}: {annotation} = {json.dumps(value, indent=2) if isinstance(value, dict) else repr(value)}\n"
                )

    @classmethod
    async def create_model_map(cls) -> None:
        cls.audio_models = []
        cls.image_models = []
        cls.vision_models = []
        cls.video_models = []

        def resolve_provider(p):
            if isinstance(p, str):
                try:
                    return ProviderLoader.from_name(p)
                except ImportError:
                    return None
            return p

        # Get models from the models registry
        cls.model_map = {
            cls.default_model: {
                provider.__name__: ""
                for provider in models.default.best_provider.get_providers()
            },
        }
        cls.model_map.update(
            {
                name: {
                    p.__name__: model.get_long_name()
                    for p in (resolve_provider(provider) for provider in providers)
                    if p and getattr(p, "working", False)
                }
                for name, (model, providers) in models.__models__.items()
            }
        )
        for name, (model, providers) in models.__models__.items():
            if isinstance(model, models.ImageModel):
                cls.image_models.append(name)

        for provider in [
            p
            for p in (resolve_provider(name) for name in PROVIDERS_LIST_3)
            if p is not None
        ]:
            if not provider.working:
                continue
            try:
                new_models = provider.get_models()
                if inspect.isawaitable(new_models):
                    new_models = run_async(new_models)
            except Exception as e:
                debug.error(
                    f"Error getting models for provider {provider.__name__}:", e
                )
                continue
            model_map = {}
            for model in new_models:
                clean_value = clean_name(model)
                if clean_value not in model_map:
                    model_map[clean_value] = model
            if provider.model_aliases is not None:
                model_map.update(provider.model_aliases)
            for alias, model in model_map.items():
                if alias not in cls.model_map:
                    cls.model_map[alias] = {}
                cls.model_map[alias].update({provider.__name__: model})

            # Update special model lists with both original and cleaned names
            if hasattr(provider, "image_models"):
                cls.image_models.extend(provider.image_models)
                cls.image_models.extend(
                    [clean_name(model) for model in provider.image_models]
                )
            if hasattr(provider, "vision_models"):
                cls.vision_models.extend(provider.vision_models)
                cls.vision_models.extend(
                    [clean_name(model) for model in provider.vision_models]
                )
            if hasattr(provider, "video_models"):
                cls.video_models.extend(provider.video_models)
                cls.video_models.extend(
                    [clean_name(model) for model in provider.video_models]
                )

        for provider_name in ProviderLoader.names:
            try:
                provider = ProviderLoader.from_name(provider_name)
                if provider == ProviderLoader.from_name("Perplexity"):
                    for model in provider.fallback_models:
                        if model not in cls.model_map:
                            cls.model_map[model] = {}
                        cls.model_map[model].update({provider.__name__: model})
                elif (
                    provider.working
                    and hasattr(provider, "get_models")
                    and provider
                    not in [
                        AnyProvider,
                        ProviderLoader.from_name("Custom"),
                        ProviderLoader.from_name("PollinationsImage"),
                        ProviderLoader.from_name("OpenaiAccount"),
                    ]
                ):
                    provider_models = await cls.get_provider_models(provider)
                    for model in provider_models:
                        clean = clean_name(model)
                        if clean in cls.model_map:
                            cls.model_map[clean].update({provider.__name__: model})
                    if provider.model_aliases is not None:
                        for alias, model in provider.model_aliases.items():
                            if alias in cls.model_map:
                                cls.model_map[alias].update({provider.__name__: model})
                    if provider == ProviderLoader.from_name("GeminiPro"):
                        for model in cls.model_map.keys():
                            if "gemini" in model or "gemma" in model:
                                cls.model_map[model].update({provider.__name__: model})
            except Exception as e:
                debug.error(
                    f"Error getting models for provider {provider.__name__}:", e
                )
                continue

        # Process audio providers
        for provider in [ProviderLoader.from_name("Pollinations")]:
            if provider.working:
                cls.audio_models.extend(
                    [
                        model
                        for model in provider.audio_models
                        if model not in cls.audio_models
                    ]
                )

        # Update model counts
        for model, providers in cls.model_map.items():
            if len(providers) > 1:
                cls.models_count[model] = len(providers)

        cls.video_models.append("video")
        cls.model_map["video"] = {"Video": "video"}
        cls.audio_models = [*cls.audio_models]

        # Create a mapping of parent providers to their children
        cls.parents = {}
        for provider in ProviderLoader.names:
            provider_instance = ProviderLoader.from_name(provider)
            if provider_instance.working and provider_instance.__name__ != provider_instance.get_parent():
                if provider_instance.get_parent() not in cls.parents:
                    cls.parents[provider_instance.get_parent()] = [provider_instance.__name__]
                elif provider_instance.__name__ not in cls.parents[provider_instance.get_parent()]:
                    cls.parents[provider_instance.get_parent()].append(provider_instance.__name__)

        for model, providers in cls.model_map.items():
            for provider, alias in providers.items():
                if (
                    alias != model
                    and isinstance(alias, str)
                    and alias not in cls.model_map
                ):
                    if cls.model_aliases is None:
                        cls.model_aliases = {}
                    cls.model_aliases[alias] = model

    @classmethod
    async def get_grouped_models(cls, ignored: list[str] = []) -> dict[str, list[str]]:
        unsorted_models = await cls.get_models(ignored=ignored)
        groups = {key: [] for key in LABELS.keys()}

        # Always add default first
        groups["default"].append("auto")
        groups["custom"] = list(RouterConfig.routes.keys())

        for model in unsorted_models:
            if model == "default":
                continue  # Already added

            added = False
            # Check for models with prefix
            key = model.split("-")[0]
            # Check for Mistral company models specifically
            if model.startswith("mistral") and not any(
                x in model for x in ["dolphin", "nous", "openhermes"]
            ):
                groups["mistral"].append(model)
                added = True
            elif (
                model.startswith(
                    ("pixtral-", "ministral-", "codestral", "devstral", "magistral")
                )
                or "mistral" in model
                or "mixtral" in model
            ):
                groups["mistral"].append(model)
                added = True
            # Check for Qwen models
            elif model.startswith(("qwen", "Qwen", "qwq", "qvq")):
                groups["qwen"].append(model)
                added = True
            # Check for Microsoft Phi models
            elif (
                model.startswith(("phi-", "microsoft/")) or "wizardlm" in model.lower()
            ):
                groups["phi"].append(model)
                added = True
            # Check for Meta LLaMA models
            elif model.startswith(("llama-", "meta-llama/", "llama2-", "llama3")):
                groups["llama"].append(model)
                added = True
            elif model == "meta-ai" or model.startswith("codellama-"):
                groups["llama"].append(model)
                added = True
            # Check for Google models
            elif model.startswith(("gemini-", "gemma-", "google/", "bard-")):
                groups["google"].append(model)
                added = True
            # Check for Cohere Command models
            elif model.startswith(("command-", "CohereForAI/", "c4ai-command")):
                groups["command"].append(model)
                added = True
            # Check for DeepSeek models
            elif model.startswith(("deepseek-", "janus-")):
                groups["deepseek"].append(model)
                added = True
            # Check for Perplexity models
            elif model.startswith(("sonar", "sonar-", "pplx-")) or model == "r1-1776":
                groups["perplexity"].append(model)
                added = True
            # Check for image models - UPDATED to include flux check
            elif model in cls.image_models:
                groups["image"].append(model)
                added = True
            # Check for OpenAI models
            elif model.startswith(
                ("gpt-", "chatgpt-", "o1", "o1", "o3", "o4")
            ) or model in ("auto", "searchgpt"):
                groups["openai"].append(model)
                added = True
            elif key in ["minimax", "kimi", "mimo", "nemotron", "tiny"]:
                if key not in groups:
                    groups[key] = []
                groups[key].append(model)
                added = True
            # Check for video models
            elif model in cls.video_models:
                groups["video"].append(model)
                added = True
            if not added:
                for group in LABELS.keys():
                    if model == group or group in model:
                        groups[group].append(model)
                        added = True
                        break
            # If not categorized, check for special cases then put in other
            if not added:
                groups["other"].append(model)
        return [
            {"group": LABELS.get(group, group.title()), "models": names} for group, names in groups.items()
        ]


class DefaultProvider(AsyncGeneratorProvider, AnyModelProviderMixin):
    working = True
    add_g4f_space = False
    supports_native_tools = True

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        stream: bool = True,
        media: Optional[MediaListType] = None,
        ignored: list[str] = [],
        api_key: Optional[Union[str, dict[str, str]]] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        providers = []
        is_auto = not model or model == cls.default_model or model == "default"
        if is_auto:
            model = ""
            has_image = False
            has_audio = False
            if not has_audio and media is not None:
                for media_data, filename in media:
                    if is_data_an_audio(media_data, filename):
                        has_audio = True
                        break
                    has_image = True
            if "audio" in kwargs or "audio" in kwargs.get("modalities", []):
                if kwargs.get("audio", {}).get("language") is None:
                    providers = [
                        ProviderLoader.from_name("PollinationsAudio"),
                        ProviderLoader.from_name("OpenAIFM"),
                        ProviderLoader.from_name("Gemini"),
                    ]
                else:
                    providers = [
                        ProviderLoader.from_name("PollinationsAudio"),
                        ProviderLoader.from_name("OpenAIFM"),
                        ProviderLoader.from_name("EdgeTTS"),
                        ProviderLoader.from_name("gTTS"),
                    ]
            elif has_audio:
                providers = [ProviderLoader.from_name("Pollinations"), ProviderLoader.from_name("MarkItDown")]
            elif has_image:
                providers = models.default_vision.best_provider.get_providers()
            else:
                providers = list(models.default.best_provider.get_providers())
                # Configured API keys and cached logins are also candidates
                # for auto; rank() decides whether they beat the free set.
                providers.extend(ProviderRouter.authed_providers(api_key))
        elif model and (model.startswith("agent-tools") or model.startswith("agent:")):
            from ..Provider.free.AgentTools import AgentTools
            method = get_async_provider_method(AgentTools)
            async for chunk in method(
                model,
                messages,
                stream=stream,
                media=media,
                api_key=api_key,
                **kwargs,
            ):
                yield chunk
            return
        elif model in RouterConfig.routes:
            async for chunk in ConfigModelProvider(
                RouterConfig.routes.get(model)
            ).create_async_generator(
                model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk
            return
        elif model in ProviderUtils.convert:
            provider = ProviderUtils.convert[model]
            if provider.working and provider.get_parent() not in ignored:
                model = None
                providers.append(provider)
        elif model and ":" in model:
            provider_str, submodel = model.split(":", maxsplit=1)
            if provider_str in ProviderUtils.convert:
                provider = ProviderUtils.convert[provider_str]
                method = get_async_provider_method(provider)
                async for chunk in method(
                    submodel,
                    messages,
                    stream=stream,
                    media=media,
                    api_key=api_key,
                    **kwargs,
                ):
                    yield chunk
                return
        else:
            if model not in cls.model_map and cls.model_aliases is not None:
                if model in cls.model_aliases:
                    model = cls.model_aliases[model]
            if model in cls.model_map:
                for provider, alias in cls.model_map[model].items():
                    if (
                        provider not in ProviderLoader.names
                        or provider in ProviderLoader.ignored
                    ):
                        continue
                    try:
                        provider_cls = ProviderLoader.from_name(provider)
                        aliases = getattr(provider_cls, "model_aliases", None) or getattr(
                            provider_cls, "models_aliases", None
                        ) or {}
                        if model not in aliases:
                            provider_cls.model_aliases = {**aliases, model: alias}
                        providers.append(provider_cls)
                    except KeyError:
                        pass
            # The map is generated at import time and cannot know the model
            # catalogue of keyed gateways (Anthropic, APIRoute, xAI, ...).
            # Probe configured/static providers for an additional match.
            known = {provider.__name__ for provider in providers}
            providers.extend(
                await ProviderRouter.discover(
                    model,
                    api_key=api_key,
                    exclude=known,
                    ignored=ignored,
                )
            )
        if not providers and not is_auto and model:
            # Last resort for a model missing from every static list: let free
            # providers fetch their catalogue and look for it.
            providers = await ProviderRouter.discover(
                model,
                api_key=api_key,
                ignored=ignored,
                broad=True,
            )
        providers = ProviderRouter.rank(
            providers,
            model=model,
            has_tools=bool(kwargs.get("tools")),
            api_key=api_key,
            ignored=ignored,
        )

        if len(providers) == 0 and cls.add_g4f_space:
            async for chunk in G4FSpace.create_async_generator(
                model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk
            return
        elif len(providers) == 0:
            raise ModelNotFoundError(
                f"{cls.__name__}: Model {model} not found in any provider."
            )

        debug.log(
            f"{cls.__name__}: Using providers: {[provider.__name__ for provider in providers]} for model '{model}'"
        )

        try:
            async for chunk in RotatedProvider(providers, False).create_async_generator(
                model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk
        except RetryProviderError as e:
             debug.log(f"{cls.__name__}: RetryProviderError encountered: {e}")
             async for chunk in G4FSpace.create_async_generator(
                model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk

class AnyProvider(DefaultProvider):
    working = True
    active_by_default = True
    add_g4f_space = True


# Clean model names function
def clean_name(name: str) -> str:
    name = name.split("/")[-1].split(":")[0].lower()
    # Date patterns
    name = re.sub(r"-\d{4}-\d{2}-\d{2}", "", name)
    # name = re.sub(r'-\d{3,8}', '', name)
    name = re.sub(r"-\d{2}-\d{2}", "", name)
    name = re.sub(r"-[0-9a-f]{8}$", "", name)
    # Version patterns
    name = re.sub(
        r"-(instruct|preview|experimental|v\d+|fp8|bf16|hf|free|tput)$", "", name
    )
    # Other replacements
    name = name.replace("_", ".")
    name = name.replace("c4ai-", "")
    name = name.replace("meta-llama-", "llama-")
    name = name.replace("llama-", "llama").replace("llama", "llama-")
    name = name.replace("qwen-", "qwen").replace("qwen", "qwen-")
    name = name.replace("stable-diffusion-3.5-large", "sd-3.5-large")
    name = name.replace("flux.1-", "flux-")
    name = name.replace("-001", "")
    name = name.replace("-002", "")
    name = name.replace("-instruct", "")
    name = name.replace("-latest", "")
    name = name.replace("gpt-5-1", "gpt-5.1")
    name = name.replace("gpt-5-2", "gpt-5.2")
    name = name.replace("claude-haiku-4.5", "claude-haiku-4-5")
    name = name.replace("claude-sonnet-4.5", "claude-sonnet-4-5")
    if name.startswith("nvidia-"):
        name = name[len("nvidia-"):]
    return name
