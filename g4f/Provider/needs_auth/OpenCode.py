from __future__ import annotations

from ..template import OpenaiTemplate
from typing import Any, Optional


def _is_chat_completions(model: dict[str, Any]) -> bool:
    api = model.get("api")
    if isinstance(api, dict) and api:
        return "chat-completions" in api
    return bool(model.get("recommended_api", "chat-completions") == "chat-completions")


def _is_free(model: dict[str, Any]) -> bool:
    text = (model.get("cost") or {}).get("text") or {}
    return (
        (text.get("input") or {}).get("price") == 0
        and (text.get("output") or {}).get("price") == 0
    )


class OpenCode(OpenaiTemplate):
    """OpenCode Zen with your own API key (https://opencode.ai/auth).

    Zen serves its models through several APIs (chat completions, Anthropic
    messages, OpenAI responses, Gemini); this provider lists the ones on the
    OpenAI-compatible chat completions API, the free ones included. The key
    is billed by OpenCode; the free models cost nothing.
    """
    label = "OpenCode Zen"
    url = "https://opencode.ai/zen"
    login_url = "https://opencode.ai/auth"
    base_url = "https://opencode.ai/zen/v1"
    working = True
    needs_auth = True
    models_needs_auth = False
    active_by_default = False
    default_model = "big-pickle"
    fallback_models = [
        "big-pickle",
        "mimo-v2.6-flash-free",
        "deepseek-v4.1-flash-free",
    ]

    @classmethod
    def get_models(cls, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any] | list[str]:
        models = super().get_models(api_key=api_key, **kwargs)
        # Filter on every call: the template cache is keyed by API key and
        # base URL, so a later call can hand back an unfiltered catalogue
        # for a different key even after an earlier one was filtered.
        if isinstance(models, dict) and models:
            chat = {
                model_id: model for model_id, model in models.items()
                if _is_chat_completions(model)
            }
            if chat:
                cls.models = chat  # type: ignore[assignment]  # catalogue dict
                cls.vision_models = [
                    model_id for model_id, model in chat.items()
                    if any(
                        str(kind).startswith("image/")
                        for kind in (model.get("modalities") or {}).get("input", [])
                    )
                ]
                cls.model_aliases = {
                    model_id.removesuffix("-free"): model_id
                    for model_id, model in chat.items()
                    if model_id.endswith("-free") and _is_free(model)
                    and model_id.removesuffix("-free") not in chat
                }
                return dict(chat)
            return models
        return models
