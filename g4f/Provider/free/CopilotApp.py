from __future__ import annotations

import uuid
import json
import aiohttp

from ..base_provider import AsyncGeneratorProvider, ProviderModelMixin
from ...typing import AsyncResult, Messages
from ..helper import format_prompt
from ...providers.response import SourceLink, Sources
from typing import Any, Optional


class CopilotApp(AsyncGeneratorProvider, ProviderModelMixin):
    label = "Copilot App"
    url = "https://play.google.com/store/apps/details?id=com.microsoft.office.officehubrow"
    working = True
    active_by_default = True

    default_model = "smart"
    models = ["smart", "reasoning", "chat", "study", "search"]
    model_aliases = {
        "copilot": default_model,
        "gpt-4": "chat",
        "gpt-4o": "chat",
        "o1": "reasoning",
        "o1-preview": "reasoning",
        "o3-mini": "reasoning",
        "o3": "reasoning",
        # gpt-5 shut down 2026-12-11; Smart is the consumer mode it
        # named, and its GPT-6 replacement resolves to the same mode.
        "gpt-5": "smart",
        "gpt-6.2-sol": "smart",
        "gpt-4o-mini": "chat",
    }

    @classmethod
    async def get_quota(cls, **kwargs: Any) -> dict[str, Any]:
        return {"live": cls.live}

    @classmethod
    async def create_async_generator(
        cls, model: str, messages: Messages, proxy: Optional[str] = None, **kwargs: Any
    ) -> AsyncResult:
        prompt = format_prompt(messages)

        headers = {
            "Accept-Encoding": "gzip, deflate",
            "Connection": "keep-alive",
            "Content-Type": "application/json",
            "Host": "copilot.microsoft.com",
            "User-Agent": "CopilotNative/30.0.440505001-prod (Android 14; Google; Pixel 8 Pro)",
            "X-Search-UILang": "en-US",
        }

        start_payload = {
            "timeZone": "Europe/Kiev",
            "startNewConversation": True,
            "teenSupportEnabled": True,
            "correctPersonalizationSetting": True,
            "deferredDataUseCapable": True,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    "https://copilot.microsoft.com/c/api/start",
                    headers=headers,
                    json=start_payload,
                    proxy=proxy,
                ) as resp:
                    if resp.status != 200:
                        raise RuntimeError(
                            f"Failed to start conversation: {await resp.text()}"
                        )

                    start_data = await resp.json()
                    conversation_id = start_data.get("currentConversationId")

                client_session_id = str(uuid.uuid4())
                ws_url = f"wss://copilot.microsoft.com/c/api/chat?api-version=2&clientSessionId={client_session_id}"

                async with session.ws_connect(ws_url, headers=headers, proxy=proxy) as ws:
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data)
                            if data.get("event") == "connected":
                                break

                    model_lower = model.lower()
                    if (
                        "reasoning" in model_lower
                        or "think" in model_lower
                        or "o1" in model_lower
                        or "o3" in model_lower
                    ):
                        mode = "reasoning"
                    elif (
                        "smart" in model_lower
                        or "gpt-5" in model_lower
                        or "gpt-6" in model_lower
                    ):
                        mode = "smart"
                    elif "study" in model_lower:
                        mode = "study"
                    elif "search" in model_lower:
                        mode = "search"
                    else:
                        mode = "smart"

                    send_payload = {
                        "event": "send",
                        "content": [{"type": "text", "text": prompt}],
                        "conversationId": conversation_id,
                        "mode": mode,
                    }
                    await ws.send_json(send_payload)

                    sources: dict[str, Any] = {}
                    async for msg in ws:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            data = json.loads(msg.data)
                            event = data.get("event")
                            if event == "appendText":
                                yield data.get("text", "")
                            elif event == "citation":
                                sources[data.get("url")] = data
                                yield SourceLink(
                                    str(list(sources.keys()).index(data.get("url"))),
                                    data.get("url"),
                                )
                            elif event == "done":
                                if sources:
                                    yield Sources(list(sources.values()))
                                cls.live += 1
                                break
                        elif msg.type == aiohttp.WSMsgType.ERROR:
                            raise RuntimeError(f"WebSocket Error: {ws.exception()}")
        except Exception as e:
            cls.live -= 1
            raise RuntimeError(f"Error during CopilotApp interaction: {e}") from e