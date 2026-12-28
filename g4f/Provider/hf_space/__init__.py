from __future__ import annotations

import random

from ...typing import AsyncResult, Messages, MediaListType
from ...errors import ResponseError
from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin

from .BlackForestLabs_Flux1Dev import BlackForestLabs_Flux1Dev
from .BlackForestLabs_Flux1KontextDev import BlackForestLabs_Flux1KontextDev
from .CohereForAI_C4AI_Command import CohereForAI_C4AI_Command
from .StabilityAI_SD35Large import StabilityAI_SD35Large
from typing import Any, Optional, cast


class HuggingSpace(AsyncGeneratorProvider, ProviderModelMixin):
    url = "https://huggingface.co/spaces"
    working = True
    active_by_default = True

    default_model = CohereForAI_C4AI_Command.default_model
    default_image_model = BlackForestLabs_Flux1Dev.default_model
    default_vision_model = None
    providers: list[Any] = [
        BlackForestLabs_Flux1Dev,
        BlackForestLabs_Flux1KontextDev,
        CohereForAI_C4AI_Command,
        StabilityAI_SD35Large,
    ]

    @classmethod
    def get_parameters(cls, **kwargs: Any) -> dict[str, Any]:
        parameters: dict[str, Any] = {}
        for provider in cls.providers:
            parameters = {**parameters, **provider.get_parameters(**kwargs)}
        return parameters

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[str]:
        if not cls.models:
            models = []
            image_models = []
            vision_models = []
            cls.model_aliases = {}
            for provider in cls.providers:
                models.extend(provider.get_models(**kwargs))
                models.extend(
                    []
                    if provider.model_aliases is None
                    else provider.model_aliases.keys()
                )
                image_models.extend(provider.image_models)
                vision_models.extend(provider.vision_models)
                if provider.model_aliases is not None:
                    cls.model_aliases.update(provider.model_aliases)
            models = list(set(models))
            models.sort()
            cls.models = models
            cls.image_models = list(set(image_models))
            cls.vision_models = list(set(vision_models))
        return cast("list[str]", cls.models)

    @classmethod
    async def create_async_generator(
        cls, model: str, messages: Messages, media: Optional[MediaListType] = None, **kwargs: Any
    ) -> AsyncResult:
        if not model:
            model = (cls.default_vision_model if media is not None else cls.default_model) or ""
        is_started = False
        random.shuffle(cls.providers)
        for provider in cls.providers:
            if model in (getattr(provider, "model_aliases", {}) or {}) or model in provider.get_models():
                alias = (
                    provider.model_aliases[model]
                    if model in (getattr(provider, "model_aliases", {}) or {})
                    else model
                )
                async for chunk in provider.create_async_generator(
                    alias, messages, media=media, **kwargs
                ):
                    is_started = True
                    yield chunk
            if is_started:
                return


for provider in HuggingSpace.providers:
    provider.parent = HuggingSpace.__name__
    provider.hf_space = True
