from __future__ import annotations

import threading

import requests

from ..template import OpenaiTemplate
from ...tools.auth import AuthManager


class KiloCode(OpenaiTemplate):
    url = "https://kilo.ai"
    login_url = "https://app.kilo.ai"
    base_url = "https://api.kilo.ai/api/gateway"
    working = True
    active_by_default = True
    default_model = "kilo-auto/free"
    default_vision_model = "openrouter/free"
    models_cache_by_auth = True
    models = {}
    vision_models = []
    image_models = []
    models_count = {}
    _catalogues = {}
    _catalogue_lock = threading.Lock()

    @classmethod
    def get_models(cls, api_key: str = None, base_url: str = None, timeout: int = None):
        api_key, _ = AuthManager.resolve_api_key(cls, api_key)
        base_url = (base_url or cls.base_url).rstrip("/")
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
