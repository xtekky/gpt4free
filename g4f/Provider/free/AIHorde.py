from __future__ import annotations

from ..template import OpenaiTemplate
from ...typing import AsyncResult, Messages
from typing import Any, Optional


class AIHorde(OpenaiTemplate):
    """AI Horde: crowdsourced text generation on volunteer workers.

    The OpenAI-compatible front (oai.aihorde.net) accepts the documented
    anonymous key ``0000000000`` -- no signup, lowest queue priority; a
    registered aihorde.net key raises priority.  Prompts are processed on
    community members' machines, so this provider is not active by
    default and must not be picked automatically for private content.
    The model catalogue is whatever workers currently host and changes
    constantly, so it is always fetched live.
    """

    label = "AI Horde"
    url = "https://aihorde.net"
    login_url = "https://aihorde.net/register"
    base_url = "https://oai.aihorde.net/v1"
    working = True
    active_by_default = False
    needs_auth = False
    # Documented anonymous key; a user-supplied key overrides it.
    api_key = "0000000000"
    default_model = "koboldcpp/Llama-3.2-3B-Instruct"
    fallback_models = [
        "koboldcpp/Llama-3.2-3B-Instruct",
        "koboldcpp/gemma-4-E4B-it",
        "koboldcpp/Qwen3-0.6B",
    ]

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        # The Horde's native API has a 16-token minimum generation
        # length and its OpenAI front rejects smaller limits with a
        # 400 instead of raising them (probed 2026-12-16).
        if max_tokens is not None and max_tokens < 16:
            max_tokens = 16
        async for chunk in super().create_async_generator(
            model, messages, max_tokens=max_tokens, **kwargs
        ):
            yield chunk
