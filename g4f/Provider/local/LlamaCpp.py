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


def get_socket_path() -> Optional[str]:
    """Unix socket of the app-owned llama-server (Android container).

    The container backend cannot use Chaquopy's Java bridge and nothing
    listens on the TCP port there; the app bind-mounts its llama socket
    directory into the container and sets LLAMACPP_SOCKET.
    """
    return os.environ.get("LLAMACPP_SOCKET") or None


def get_socket_model() -> str:
    return os.environ.get("LLAMACPP_MODEL") or "qwen3-0.6b"


def _trigger_android_start() -> None:
    """Ask the Android app (mobile MCP) to start llama-server.

    Non-blocking on the Java side: the model download runs in the
    background, the caller polls the socket health endpoint.
    """
    import urllib.request

    url = os.environ.get("G4F_MOBILE_MCP_URL", "http://127.0.0.1:1338/mcp")
    body = json.dumps({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "startLocalLlm", "arguments": {}},
    }).encode()
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as response:
        payload = json.loads(response.read().decode())
    result = payload.get("result") or {}
    structured = result.get("structuredContent") or {}
    if structured.get("available") is False or str(
            structured.get("status", "")).startswith("error:"):
        raise RuntimeError(
            "llama-server not available in this app build: "
            + str(structured.get("status") or "unknown"))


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
        if get_socket_path():
            cls.models = [get_socket_model()]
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
        if local_llm is not None:
            async for chunk in cls._android_generator(local_llm, model, messages, **kwargs):
                yield chunk
            return
        socket_path = get_socket_path()
        if socket_path:
            async for chunk in cls._socket_generator(socket_path, messages, **kwargs):
                yield chunk
            return
        async for chunk in super().create_async_generator(model, messages, stream=stream, **kwargs):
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
        async for chunk in cls._unix_generator(
                socket_path, str(local_llm.MODEL_NAME), messages, **kwargs):
            yield chunk

    @classmethod
    async def _socket_generator(cls, socket_path: str, messages: Messages,
                                **kwargs: Any) -> AsyncResult:
        """Container path: trigger the app's llama-server, wait, stream."""
        import aiohttp

        await asyncio.to_thread(_trigger_android_start)
        shown = None
        deadline = asyncio.get_running_loop().time() + 600
        while True:
            try:
                connector = aiohttp.UnixConnector(path=socket_path)
                timeout = aiohttp.ClientTimeout(total=5)
                async with aiohttp.ClientSession(
                        connector=connector, timeout=timeout) as session:
                    async with session.get("http://localhost/health") as response:
                        if response.status == 200:
                            break
            except Exception:
                pass
            if asyncio.get_running_loop().time() > deadline:
                raise RuntimeError(
                    "llama-server did not start (model download or server "
                    "start failed; see llama-server.log in the app data)")
            label = "Starting the local model (first use downloads it)"
            if label != shown:
                shown = label
                yield Reasoning(status=label)
            await asyncio.sleep(1)
        if shown:
            yield Reasoning(status="")
        async for chunk in cls._unix_generator(
                socket_path, get_socket_model(), messages, **kwargs):
            yield chunk

    @classmethod
    async def _unix_generator(cls, socket_path: str, model_name: str,
                              messages: Messages, **kwargs: Any) -> AsyncResult:
        import aiohttp

        body = {
            "model": model_name,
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
