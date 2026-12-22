from __future__ import annotations

from ..models import ModelUtils, ImageModel, VisionModel
from ..Provider import ProviderUtils
from ..providers.types import ProviderType
from typing import Any, Optional, Union


class ClientModels:
    def __init__(
        self, client: Any, provider: Optional[ProviderType] = None, media_provider: Optional[ProviderType] = None
    ) -> None:
        self.client = client
        self.provider = provider
        self.media_provider = media_provider

    def get(
        self, name: str, default: Optional[ProviderType] = None
    ) -> Union[ProviderType, str, None]:
        """A provider class, or a provider name (some models name theirs)."""
        if name in ModelUtils.convert:
            return ModelUtils.convert[name].best_provider
        if name in ProviderUtils.convert:
            provider: ProviderType = ProviderUtils.convert[name]
            return provider
        return default

    def get_all(self, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        if self.provider is None:
            return []
        if api_key is None:
            api_key = self.client.api_key
        provider: Any = self.provider
        return list(provider.get_models(
            **kwargs, **{} if api_key is None else {"api_key": api_key}
        ))

    def get_vision(self, **kwargs: Any) -> list[str]:
        if self.provider is None:
            return [
                model_id
                for model_id, model in ModelUtils.convert.items()
                if isinstance(model, VisionModel)
            ]
        self.get_all(**kwargs)
        if hasattr(self.provider, "vision_models"):
            return list(getattr(self.provider, "vision_models"))
        return []

    def get_media(self, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        if self.media_provider is None:
            return []
        if api_key is None:
            api_key = self.client.api_key
        provider: Any = self.media_provider
        return list(provider.get_models(
            **kwargs, **{} if api_key is None else {"api_key": api_key}
        ))

    def get_image(self, **kwargs: Any) -> list[str]:
        if self.media_provider is None:
            return [
                model_id
                for model_id, model in ModelUtils.convert.items()
                if isinstance(model, ImageModel)
            ]
        self.get_media(**kwargs)
        if hasattr(self.media_provider, "image_models"):
            return list(getattr(self.media_provider, "image_models"))
        return []

    def get_video(self, **kwargs: Any) -> list[str]:
        if self.media_provider is None:
            return []
        self.get_media(**kwargs)
        if hasattr(self.media_provider, "video_models"):
            return list(getattr(self.media_provider, "video_models"))
        return []
