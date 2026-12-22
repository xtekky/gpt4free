from __future__ import annotations

from aiohttp import ClientSession

from ..template.OpenaiTemplate import OpenaiTemplate
from ...typing import AsyncResult, Messages, Cookies
from ...requests.raise_for_status import raise_for_status
from ...cookies import get_cookies, get_cookies_async
from typing import Any, Optional


class Cerebras(OpenaiTemplate):
    label = "Cerebras Inference"
    url = "https://chat.cerebras.ai"
    login_url = "https://cloud.cerebras.ai"
    base_url = "https://api.cerebras.ai/v1"
    working = True
    default_model = "llama3.1-70b"
    models = [
        default_model,
        "llama3.1-8b",
        "llama-3.3-70b",
        "deepseek-r1-distill-llama-70b",
    ]
    model_aliases = {
        "llama-3.1-70b": default_model,
        "llama-3.1-8b": "llama3.1-8b",
        "deepseek-r1": "deepseek-r1-distill-llama-70b",
    }

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: Optional[str] = None,
        cookies: Optional[Cookies] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        if api_key is None:
            if cookies is None:
                cookies = await get_cookies_async(".cerebras.ai")
            async with ClientSession(cookies=cookies) as session:
                async with session.get(
                    "https://inference.cerebras.ai/api/auth/session"
                ) as response:
                    await raise_for_status(response)
                    data = await response.json()
                    if data:
                        api_key = data.get("user", {}).get("demoApiKey")
        async for chunk in super().create_async_generator(
            model,
            messages,
            impersonate="chrome",
            api_key=api_key,
            headers={
                "User-Agent": "ex/JS 1.5.0",
            },
            **kwargs,
        ):
            yield chunk
