from __future__ import annotations

from typing import Any, Optional

from ..helper import format_media_prompt
from ...typing import AsyncResult, Messages, MediaListType
from .Pollinations import Pollinations


class PollinationsImage(Pollinations):
    label = "PollinationsImage"
    parent = Pollinations.__name__
    active_by_default = False
    default_model = "auto"
    default_vision_model = None
    default_image_model = default_model
    audio_models = {}

    @classmethod
    def get_models(cls, **kwargs: Any) -> Any:
        Pollinations.get_models()
        cls.image_models = {"Auto-Select": "auto", **Pollinations.image_models}
        cls.models = cls.image_models  # type: ignore[assignment]  # image models keyed by name
        return cls.models

    @classmethod
    def get_grouped_models(cls, **kwargs: Any) -> list[dict[str, Any]]:
        cls.get_models()
        return [
            {"group": "Image Generation", "models": cls.image_models},
        ]

    @classmethod
    async def create_async_generator(  # type: ignore[override]  # image-only parameters
        cls,
        model: str,
        messages: Messages,
        media: Optional[MediaListType] = None,
        proxy: Optional[str] = None,
        api_key: Optional[str] = None,
        prompt: Optional[str] = None,
        aspect_ratio: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        seed: Optional[int] = None,
        cache: bool = False,
        nologo: bool = True,
        private: bool = False,
        enhance: bool = False,
        safe: bool = False,
        transparent: bool = False,
        n: int = 1,
        **kwargs: Any,
    ) -> AsyncResult:
        # Calling model updates before creating a generator
        cls.get_models()
        alias = cls.swap_model_aliases.get(model, model)
        model = cls.get_model(model) if model in (cls.model_aliases or {}) else model
        async for chunk in cls._generate_image(
            model=model,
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
            transparent=transparent,
            n=n,
            api_key=api_key,
        ):
            yield chunk
