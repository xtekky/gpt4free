from __future__ import annotations

import asyncio
import json
import os

from ..template import OpenaiTemplate
from ...providers.response import FinishReason, Reasoning, Usage
from ...typing import AsyncResult, Messages
from typing import Any, Optional


def android_local_llm() -> Any:
    """The Android app's LocalLlm (Java, through Chaquopy), or None.

    In the app, llama-server runs on the device and listens on a Unix
    socket in app-private storage; LocalLlm downloads the model and starts
    the server on first use.
    """
    try:
        from java import jclass  # Chaquopy: only inside the Android app
    except ImportError:
        return None
    try:
        local_llm = jclass("dev.g4f.android.LocalLlm")
        return local_llm if local_llm.isAvailable() else None
    except Exception:
        return None


def get_base_url() -> str:
    """The OpenAI-compatible base URL of the local llama.cpp llama-server.

    11435 is the port `sandbox-cli llamacpp` starts it on (8080, llama-server's
    own default, is taken by the g4f API in the sandbox).
    """
    base_url = os.environ.get("LLAMACPP_BASE_URL")
    if base_url:
        base_url = base_url.rstrip("/")
        return base_url if base_url.endswith("/v1") else f"{base_url}/v1"
    host = os.environ.get("LLAMACPP_HOST") or "127.0.0.1"
    port = os.environ.get("LLAMACPP_PORT") or "11435"
    return f"http://{host}:{port}/v1"


class LlamaCpp(OpenaiTemplate):
    """A locally running llama.cpp server: on-device models, for example in
    the Android app's container (Store → llama.cpp), without WebGPU."""

    label = "llama.cpp (local)"
    url = "https://github.com/ggml-org/llama.cpp"
    base_url = get_base_url()
    health_url = f"{base_url}/models"
    working = True
    active_by_default = False
    needs_auth = False
    sort_models = False

    # llama-server serves the one model it was started with and accepts any
    # model name for it.
    default_model = "local"
    models: list[str] = []

    @classmethod
    def get_models(cls, api_key: Optional[str] = None, **kwargs: Any) -> list[str]:
        if cls.models:
            return cls.models
        local_llm = android_local_llm()
        if local_llm is not None:
            # Listed without starting anything: the first request downloads
            # the model and starts the server.
            cls.models = [str(local_llm.MODEL_NAME)]
            cls.default_model = cls.models[0]
            return cls.models
        timeout = kwargs.pop("timeout", 2)
        try:
            models = super().get_models(api_key=api_key, timeout=timeout, **kwargs)
        except Exception:
            # A local service: stay quiet when it is not running.
            return [cls.default_model]
        cls.models = list(models or []) or [cls.default_model]
        cls.default_model = cls.models[0]
        return cls.models

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        stream: Optional[bool] = True,
        **kwargs: Any,
    ) -> AsyncResult:
        local_llm = android_local_llm()
        if local_llm is None:
            async for chunk in super().create_async_generator(model, messages, stream=stream, **kwargs):
                yield chunk
            return
        async for chunk in cls._android_generator(local_llm, model, messages, **kwargs):
            yield chunk

    @classmethod
    async def _android_generator(cls, local_llm: Any, model: str, messages: Messages, **kwargs: Any) -> AsyncResult:
        """Stream from the app's on-device llama-server over its Unix socket."""
        import aiohttp

        start = asyncio.ensure_future(asyncio.to_thread(local_llm.ensureRunning))
        shown = None
        while not start.done():
            percent = int(local_llm.downloadPercent())
            label = f"Downloading the local model: {percent}%" if percent >= 0 else "Starting the local model"
            if label != shown:
                shown = label
                yield Reasoning(status=label)
            await asyncio.sleep(0.5)
        socket_path = str(start.result())
        if shown:
            yield Reasoning(status="")

        body = {
            "model": str(local_llm.MODEL_NAME),
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        for key in ("temperature", "top_p", "max_tokens", "stop", "tools", "tool_choice"):
            if kwargs.get(key) is not None:
                body[key] = kwargs[key]
        connector = aiohttp.UnixConnector(path=socket_path)
        timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            async with session.post("http://localhost/v1/chat/completions", json=body) as response:
                if response.status != 200:
                    raise RuntimeError(f"llama-server: HTTP {response.status}: {(await response.text())[:500]}")
                async for line in response.content:
                    if not line.startswith(b"data: "):
                        continue
                    data = line[6:].strip()
                    if data == b"[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        yield Usage(**chunk["usage"])
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("reasoning_content"):
                            yield Reasoning(delta["reasoning_content"])
                        if delta.get("content"):
                            yield delta["content"]
                        if choice.get("finish_reason"):
                            yield FinishReason(choice["finish_reason"])
