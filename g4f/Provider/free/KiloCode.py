from __future__ import annotations

import base64
import json
import threading

import requests

from ..template import OpenaiTemplate
from ...tools.auth import AuthManager
from ...typing import AsyncResult, Messages
from typing import Any, Optional

# Tokens from Kilo's OAuth sign-in (the chat UI's Login button) are issued
# for the AI Gateway only: their audience is ai-gateway.kilo.ai.
OAUTH_ISSUER = "https://uts.kiloapps.io"
OAUTH_BASE_URL = "https://ai-gateway.kilo.ai/api/v1"


def is_oauth_token(api_key: Any) -> bool:
    """True for an access token issued by Kilo's OAuth server (a JWT)."""
    if not isinstance(api_key, str) or api_key.count(".") != 2:
        return False
    payload = api_key.split(".")[1]
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (ValueError, TypeError):
        return False
    return isinstance(claims, dict) and claims.get("iss") == OAUTH_ISSUER


class KiloCode(OpenaiTemplate):
    url = "https://kilo.ai"
    login_url = "https://app.kilo.ai"
    base_url = "https://api.kilo.ai/api/gateway"
    working = True
    active_by_default = True
    default_model = "kilo-auto/free"
    default_vision_model = "openrouter/free"
    models_cache_by_auth = True
    models: dict[str, Any] = {}  # type: ignore[assignment]  # model details keyed by id
    vision_models = [default_vision_model]
    image_models = []
    models_count = {}
    _catalogues: dict[str, Any] = {}
    _catalogue_lock = threading.Lock()

    @classmethod
    def get_models(cls, api_key: Optional[str] = None, base_url: Optional[str] = None, timeout: Optional[int] = None, **kwargs: Any) -> Any:
        api_key, _ = AuthManager.resolve_api_key(cls, api_key)
        base_url = (base_url or cls._base_url_for(api_key)).rstrip("/")
        with cls._catalogue_lock:
            if base_url not in cls._catalogues:
                response = requests.get(f"{base_url}/models", timeout=timeout, verify=cls.ssl)
                response.raise_for_status()
                data = response.json()
                data = data.get("data", data.get("models")) if isinstance(data, dict) else data
                if not isinstance(data, list):
                    raise ValueError("KiloCode returned an invalid model catalogue")
                models = {model["id"]: model for model in data}
                cls._catalogues[base_url] = models
                if base_url == cls.base_url.rstrip("/"):
                    cls.models = {
                        model_id: metadata
                        for model_id, metadata in models.items()
                        if metadata.get("isFree") is True
                    }
            models = cls._catalogues[base_url]
        if api_key:
            return models
        return {
            model_id: metadata
            for model_id, metadata in models.items()
            if metadata.get("isFree") is True
        }

    @classmethod
    def _base_url_for(cls, api_key: Any) -> str:
        return OAUTH_BASE_URL if is_oauth_token(api_key) else cls.base_url

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if base_url is None:
            resolved, _ = AuthManager.resolve_api_key(cls, api_key)
            if is_oauth_token(resolved):
                base_url = OAUTH_BASE_URL
        async for chunk in super().create_async_generator(
            model, messages, api_key=api_key, base_url=base_url, **kwargs
        ):
            yield chunk
