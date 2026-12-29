from __future__ import annotations

import inspect
import os
import re
import json
from ..typing import AsyncResult, Messages, MediaListType, Union
from ..image import is_data_an_audio
from ..providers.retry_provider import IterListProvider, RotatedProvider
from ..providers.config_provider import RouterConfig, ConfigModelProvider
from ..providers.provider_router import ProviderRouter
from ..providers.helper import _has_image_in_messages
from ..errors import ModelNotFoundError, RetryProviderError
from ..Provider import ProviderLoader, ProviderUtils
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
from typing import Any, Coroutine, Optional, cast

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

def _provider_by_name(name: str) -> Any:
    """Load a provider; it is used duck-typed (model lists, aliases, ...)."""
    return ProviderLoader.from_name(name)


def _best_providers(model: models.Model) -> list[Any]:
    """The providers of a model whose best_provider is a retry list."""
    best_provider = model.best_provider
    if isinstance(best_provider, IterListProvider):
        return best_provider.get_providers()
    raise TypeError(f"{model.name or 'default'}: best_provider is not a provider list")


class AnyModelProviderMixin(ProviderModelMixin):
    """Mixin to provide model-related methods for providers."""

    default_model = "auto"
    # A list of model names here, not the base class's voice mapping.
    audio_models: list[str] = audio_models  # type: ignore[assignment]
    image_models = image_models
    vision_models = vision_models
    video_models = video_models
    models_count = models_count
    models = list(model_map.keys())
    # Values are a model name or, for alias-list providers
    # (CohereForAI_C4AI_Command), a list of names to choose from.
    # Annotating dict[str, str] made pyaot's Any-conversion check
    # raise "expected str, got 'list'" on the native binary.
    model_map: dict[str, dict[str, Any]] = model_map
    model_aliases = model_aliases
    parents: dict[str, list[str]] = parents

    @classmethod
    def extend_ignored(cls, ignored: list[str]) -> list[str]:
        """Extend the ignored list with parent providers."""
        extended = list(ignored)
        # Iterates the growing list: a child can be a parent itself.
        for ignored_provider in extended:
            for child in parents.get(ignored_provider, ()):
                if child not in extended:
                    extended.append(child)
        return extended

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
    def render_model_map(cls) -> str:
        """Render the current model map as any_model_map.py source.

        Used by update_model_map() and by etc/tool/generate_registry.py
        (which also needs the rendered text for its --check mode).
        """
        lines = ["from typing import Any\n\n"]
        for key, annotation in MODEL_MAP_ANNOTATIONS.items():
            value = getattr(cls, key)
            rendered = (
                json.dumps(value, indent=2) if isinstance(value, dict) else repr(value)
            )
            lines.append(f"{key}: {annotation} = {rendered}\n")
        return "".join(lines)

    @classmethod
    async def update_model_map(cls) -> None:
        await cls.create_model_map()
        file = os.path.join(os.path.dirname(__file__), "any_model_map.py")
        with open(file, "w", encoding="utf-8") as f:
            f.write(cls.render_model_map())

    @classmethod
    async def create_model_map(cls) -> None:
        cls.audio_models = []
        cls.image_models = []
        cls.vision_models = []
        cls.video_models = []
        # Reset the accumulated state too: without this, regenerating
        # kept stale models_count/model_aliases entries from the
        # previously generated file (191 of 232 counts no longer
        # matched the map, and 799 aliases had accumulated).
        cls.models_count = {}
        # Seed with the model registry's legacy-name aliases (e.g.
        # gemini-2.5-pro -> gemini-3.8-flash) so legacy names keep
        # resolving through AnyProvider after a relabel; catalog
        # aliases discovered below are added on top.
        cls.model_aliases = dict(models.ModelRegistry.all_aliases())

        def resolve_provider(p: Any) -> Any:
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
                for provider in _best_providers(models.default)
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
                    new_models = run_async(
                        cast(Coroutine[Any, Any, list[str]], new_models)
                    )
            except Exception as e:
                debug.error(
                    f"Error getting models for provider {provider.__name__}:", e
                )
                continue
            provider_map: dict[str, Any] = {}
            for model_name in new_models:
                clean_value = clean_name(model_name)
                if clean_value not in provider_map:
                    provider_map[clean_value] = model_name
            if provider.model_aliases is not None:
                provider_map.update(provider.model_aliases)
            for alias, model_name in provider_map.items():
                if alias not in cls.model_map:
                    cls.model_map[alias] = {}
                cls.model_map[alias].update({provider.__name__: model_name})

            # Update special model lists with both original and cleaned names
            if hasattr(provider, "image_models"):
                cls.image_models.extend(provider.image_models)
                cls.image_models.extend(
                    [clean_name(name) for name in provider.image_models]
                )
            if hasattr(provider, "vision_models"):
                cls.vision_models.extend(provider.vision_models)
                cls.vision_models.extend(
                    [clean_name(name) for name in provider.vision_models]
                )
            if hasattr(provider, "video_models"):
                cls.video_models.extend(provider.video_models)
                cls.video_models.extend(
                    [clean_name(name) for name in provider.video_models]
                )

        for provider_name in ProviderLoader.names:
            try:
                provider = _provider_by_name(provider_name)
                if provider == ProviderLoader.from_name("Perplexity"):
                    for model_name in provider.fallback_models:
                        if model_name not in cls.model_map:
                            cls.model_map[model_name] = {}
                        cls.model_map[model_name].update({provider.__name__: model_name})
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
                    provider_models = await ProviderRouter.get_provider_models(provider)
                    # clean_name() folds variants onto one key
                    # (models/gemini-3.1-flash-lite-preview ->
                    # gemini-3.1-flash-lite).  Within one provider's
                    # catalog the exact id must win over a variant,
                    # and the first variant wins otherwise; a later
                    # variant must not silently replace the claim.
                    claimed: dict[str, bool] = {}
                    for model_name in provider_models:
                        clean = clean_name(model_name)
                        if clean not in cls.model_map:
                            continue
                        exact = (
                            model_name.split("/")[-1].split(":")[0].lower()
                            == clean
                        )
                        if clean in claimed and (claimed[clean] or not exact):
                            continue
                        claimed[clean] = exact
                        cls.model_map[clean].update({provider.__name__: model_name})
                    # Explicit aliases are applied after the catalog
                    # claims above, so an alias id (e.g. GeminiPro's
                    # models/gemini-3.8-flash) always wins over a
                    # catalog/best_provider claim for the same key.
                    # There is deliberately no name-substring catch-all:
                    # GeminiPro used to claim every key containing
                    # "gemini"/"gemma", including Gemini-web alias
                    # names and gemma-* keys its catalog does not
                    # list, which also let rank() promote it ahead of
                    # the explicit best_provider (e.g. GeminiCLI for
                    # gemini-3-pro-preview, Gemini for gemini-auto
                    # with tools).  A provider may only claim models
                    # from its catalog (live, or its static
                    # fallback_models while unconfigured), its
                    # explicit aliases, or a best_provider entry.
                    if provider.model_aliases is not None:
                        for alias, model_name in provider.model_aliases.items():
                            if alias in cls.model_map:
                                cls.model_map[alias].update({provider.__name__: model_name})
            except Exception as e:
                debug.error(f"Error getting models for provider {provider_name}:", e)
                continue

        # Process audio providers
        for provider in [_provider_by_name("Pollinations")]:
            if provider.working:
                cls.audio_models.extend(
                    [
                        model_name
                        for model_name in provider.audio_models
                        if model_name not in cls.audio_models
                    ]
                )

        # Update model counts
        for model_name, provider_map in cls.model_map.items():
            if len(provider_map) > 1:
                cls.models_count[model_name] = len(provider_map)

        cls.video_models.append("video")
        cls.model_map["video"] = {"Video": "video"}
        cls.audio_models = [*cls.audio_models]

        # Create a mapping of parent providers to their children
        cls.parents = {}
        for provider in ProviderLoader.names:
            provider_instance = _provider_by_name(provider)
            if provider_instance.working and provider_instance.__name__ != provider_instance.get_parent():
                if provider_instance.get_parent() not in cls.parents:
                    cls.parents[provider_instance.get_parent()] = [provider_instance.__name__]
                elif provider_instance.__name__ not in cls.parents[provider_instance.get_parent()]:
                    cls.parents[provider_instance.get_parent()].append(provider_instance.__name__)

        for model_name, provider_map in cls.model_map.items():
            for alias in provider_map.values():
                if (
                    alias != model_name
                    and isinstance(alias, str)
                    and alias not in cls.model_map
                ):
                    if cls.model_aliases is None:
                        cls.model_aliases = {}
                    # A registry legacy-name alias wins over a catalog
                    # alias of the same name: it is the verified
                    # replacement mapping, not a catalog guess.
                    cls.model_aliases.setdefault(alias, model_name)

        # Flat capability lists are membership lists; the catalog
        # loops above append originals plus cleaned names and can
        # duplicate entries.
        for attr in ("audio_models", "image_models", "vision_models", "video_models"):
            setattr(cls, attr, list(dict.fromkeys(getattr(cls, attr))))

        # get_models() serves cls.models; refresh it so a regenerated
        # map is not shadowed by the list imported from the old file.
        cls.models = list(cls.model_map.keys())

    @classmethod
    async def get_grouped_models(cls, ignored: list[str] = []) -> list[dict[str, Any]]:
        unsorted_models = await cls.get_models(ignored=ignored)
        groups: dict[str, list[str]] = {key: [] for key in LABELS.keys()}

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
        providers: list[Any] = []
        # Set when the model name selected a provider: it then gets model None
        # and uses its own default model.
        use_provider_default = False
        is_auto = not model or model == cls.default_model or model == "default"
        if is_auto:
            model = ""
            has_image = _has_image_in_messages(messages)
            has_audio = False
            if not has_audio and media is not None:
                for media_data, filename in media:
                    data_uri = media_data if isinstance(media_data, str) else None
                    if is_data_an_audio(data_uri, filename):
                        has_audio = True
                        break
                    has_image = True
            audio = kwargs.get("audio")
            if audio is not None or "audio" in (kwargs.get("modalities") or ()):
                if (audio or {}).get("language") is None:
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
                providers = _best_providers(models.default_vision)
            else:
                providers = list(_best_providers(models.default))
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
                RouterConfig.routes[model]
            ).create_async_generator(
                model,
                messages,
                stream=stream,
                media=media,
                # It also accepts a single key string (used for every provider).
                api_key=api_key,  # type: ignore[arg-type]
                **kwargs,
            ):
                yield chunk
            return
        elif model in ProviderUtils.convert:
            provider = ProviderUtils.convert[model]
            if provider.working and provider.get_parent() not in ignored:
                use_provider_default = True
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
                    alias_target = cls.model_aliases[model]
                    if isinstance(alias_target, str):
                        model = alias_target
            if model in cls.model_map:
                for provider_name, alias in cls.model_map[model].items():
                    if (
                        provider_name not in ProviderLoader.names
                        or provider_name in ProviderLoader.ignored
                    ):
                        continue
                    try:
                        provider_cls: Any = ProviderLoader.from_name(provider_name)
                        aliases = getattr(provider_cls, "model_aliases", None) or getattr(
                            provider_cls, "models_aliases", None
                        ) or {}
                        if model not in aliases:
                            provider_cls.model_aliases = {**aliases, model: alias}
                        providers.append(provider_cls)
                    except (KeyError, ImportError) as e:
                        # E.g. an optional package of that provider is missing.
                        debug.log(f"{cls.__name__}: skipping {provider_name}: {e}")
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
        # Providers treat a None model as "use your default model".
        run_model: Any = None if use_provider_default else model
        if not providers and not is_auto and run_model:
            # Last resort for a model missing from every static list: let free
            # providers fetch their catalogue and look for it.
            providers = await ProviderRouter.discover(
                run_model,
                api_key=api_key,
                ignored=ignored,
                broad=True,
            )
        providers = ProviderRouter.rank(
            providers,
            model=run_model,
            has_tools=bool(kwargs.get("tools")),
            api_key=api_key,
            ignored=ignored,
        )
        g4f_space: Any = ProviderLoader.from_name("G4FSpace")

        if len(providers) == 0 and cls.add_g4f_space:
            async for chunk in g4f_space.create_async_generator(
                run_model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk
            return
        elif len(providers) == 0:
            raise ModelNotFoundError(
                f"{cls.__name__}: Model {run_model} not found in any provider."
            )

        debug.log(
            f"{cls.__name__}: Using providers: {[provider.__name__ for provider in providers]} for model '{run_model}'"
        )
        if debug.logging:
            # Why this order: health score per provider in try order
            # (full explanation: GET /v1/models/{model}/fallback).
            from .provider_health import ProviderHealth
            from .retry_provider import ProviderCircuitBreaker

            debug.log(
                f"{cls.__name__}: Fallback order by health: "
                + ", ".join(
                    f"{provider.__name__}="
                    f"{ProviderHealth.score(provider.__name__):.0f}"
                    + (
                        ""
                        if ProviderCircuitBreaker.is_available(provider.__name__)
                        else " (cooldown)"
                    )
                    for provider in providers
                )
            )

        try:
            async for chunk in RotatedProvider(providers, False).create_async_generator(
                run_model,
                messages,
                stream=stream,
                media=media,
                # Per-provider key dicts are resolved by the retry provider.
                api_key=api_key,  # type: ignore[arg-type]
                **kwargs,
            ):
                yield chunk
        except RetryProviderError as e:
            debug.log(f"{cls.__name__}: RetryProviderError encountered: {e}")
            async for chunk in g4f_space.create_async_generator(
                run_model, messages, stream=stream, media=media, api_key=api_key, **kwargs
            ):
                yield chunk

class AnyProvider(DefaultProvider):
    working = True
    active_by_default = True
    add_g4f_space = True


# Clean model names function
def clean_name(name: str) -> str:
    if not isinstance(name, str):
        return ""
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
