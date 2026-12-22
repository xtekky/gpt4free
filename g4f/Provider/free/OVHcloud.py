from __future__ import annotations

from ..template import OpenaiTemplate
from typing import Any, Optional

# Model ids that are not chat models (speech, embeddings, moderation).
_NON_CHAT = ("tts", "whisper", "embedding", "bge-", "guard")


class OVHcloud(OpenaiTemplate):
    """OVHcloud AI Endpoints: OpenAI-compatible chat, keyless or with a key.

    Anonymous access works but is rate limited per IP; as of 2026-12 the
    limit is 1 request per year (``x-ratelimit-limit-year: 1``, then 429
    with a Retry-After of weeks, which g4f honors). So the provider is not
    picked automatically; with an OVH AI Endpoints key it is a normal
    provider.
    """
    label = "OVHcloud AI Endpoints"
    url = "https://www.ovhcloud.com/en/public-cloud/ai-endpoints/"
    login_url = "https://www.ovh.com/manager/#/public-cloud/pci/projects"
    base_url = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
    working = True
    active_by_default = False
    needs_auth = False
    default_model = "gpt-oss-120b"
    fallback_models = [
        "gpt-oss-120b",
        "gpt-oss-20b",
        "Meta-Llama-3_3-70B-Instruct",
        "Mistral-Small-3.2-24B-Instruct-2506",
        "Qwen2.5-VL-72B-Instruct",
    ]
    vision_models = ["Qwen2.5-VL-72B-Instruct", "qwen3-vl-30b-a3b"]
    model_aliases = {
        "llama-3.3-70b": "Meta-Llama-3_3-70B-Instruct",
        "mistral-small-3.2-24b": "Mistral-Small-3.2-24B-Instruct-2506",
        "qwen-2.5-vl-72b": "Qwen2.5-VL-72B-Instruct",
    }

    @classmethod
    def get_models(cls, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        models = super().get_models(api_key=api_key, **kwargs)
        if isinstance(models, dict):
            models = list(models)
        models = [
            model for model in models
            if not any(part in model.lower() for part in _NON_CHAT)
        ]
        return models or cls.fallback_models
