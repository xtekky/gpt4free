"""g4f-rs provider bridge.

This tiny worker is the only Python that the Rust runtime talks to.  It exists
because the providers (g4f/Provider and g4f/providers) stay in Python and are
intentionally left untouched.  Everything else - HTTP server, request
validation, auth, OpenAI/GUI response formatting, stop sequences, streaming,
caching, the CLI and the mobile app - lives in Rust.

Protocol: newline-delimited JSON over stdin/stdout.

  -> {"id": 1, "op": "chat", "params": {...}}
  <- {"id": 1, "type": "chunk", "chunk": {...}}      (0..n times)
  <- {"id": 1, "type": "result", "data": ...}        (for non-streaming ops)
  <- {"id": 1, "type": "error", "error": {"type": "...", "message": "..."}}
  <- {"id": 1, "type": "end"}                         (always last)

  -> {"id": 1, "op": "cancel"}   cancels a running request.

Performance:

* orjson is used for the protocol when it is installed (falls back to json).
* Outgoing messages are buffered and written with one syscall per event-loop
  iteration instead of one write + flush per message.
* stdin is read with an asyncio pipe reader (no thread hop per request) where
  the platform supports it.
"""
import asyncio
import importlib
import inspect
import json
import os
import sys
import traceback

# Providers sometimes print().  Keep a private handle on the real stdout for the
# protocol and point fd 1 / sys.stdout at stderr so stray prints can never
# corrupt the JSON stream.
_proto_fd = os.dup(1)
os.dup2(2, 1)
sys.stdout = sys.stderr

PROTOCOL_VERSION = 1

try:  # optional, several times faster than json for both directions
    import orjson as _orjson
except Exception:  # pragma: no cover - depends on the environment
    _orjson = None


def _dumps_json(msg) -> bytes:
    return json.dumps(msg, ensure_ascii=False, default=_default).encode("utf-8", "replace")


if _orjson is not None:
    _ORJSON_OPTS = _orjson.OPT_NON_STR_KEYS | _orjson.OPT_SERIALIZE_NUMPY

    def _dumps(msg) -> bytes:
        try:
            return _orjson.dumps(msg, default=_default, option=_ORJSON_OPTS)
        except Exception:
            # e.g. integers beyond 64 bits or exotic types: use the stdlib.
            return _dumps_json(msg)

    def _loads(data):
        return _orjson.loads(data)
else:
    _dumps = _dumps_json

    def _loads(data):
        return json.loads(data)


_out_buffer: list = []
_flush_handle = None


def _write_all(data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(_proto_fd, view)
        view = view[written:]


def flush() -> None:
    """Write all buffered protocol messages now."""
    global _flush_handle
    _flush_handle = None
    if not _out_buffer:
        return
    data = b"".join(_out_buffer)
    _out_buffer.clear()
    _write_all(data)


def send(msg: dict) -> None:
    global _flush_handle
    _out_buffer.append(_dumps(msg) + b"\n")
    if _flush_handle is not None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        flush()
        return
    # Coalesce everything sent during this loop iteration into one write.
    _flush_handle = loop.call_soon(flush)


def _default(obj):
    if hasattr(obj, "get_dict"):
        try:
            return obj.get_dict()
        except Exception:
            pass
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(exclude_none=True)
        except Exception:
            pass
    if isinstance(obj, (set, tuple)):
        return list(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", "replace")
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in vars(obj).items() if not k.startswith("_")}
    return str(obj)


_mro_cache: dict = {}


def _mro(obj) -> list:
    cls = type(obj)
    names = _mro_cache.get(cls)
    if names is None:
        names = [c.__name__ for c in cls.__mro__ if c is not object]
        _mro_cache[cls] = names
    return names


def encode_chunk(chunk) -> dict:
    """Describe a provider chunk so Rust can do the formatting."""
    if isinstance(chunk, str):
        return {"kind": "text", "text": chunk}
    if isinstance(chunk, BaseException):
        return {"kind": "error", "error": _error(chunk)}
    data = None
    if hasattr(chunk, "get_dict"):
        try:
            data = chunk.get_dict()
        except Exception:
            data = None
    if data is None:
        data = {k: v for k, v in getattr(chunk, "__dict__", {}).items() if not k.startswith("_")}
    if hasattr(chunk, "get_list"):
        try:
            data = dict(data or {}, list=chunk.get_list())
        except Exception:
            pass
    out = {"kind": "object", "types": _mro(chunk), "data": data}
    try:
        out["str"] = str(chunk)
    except Exception:
        out["str"] = ""
    if hasattr(chunk, "to_string"):
        try:
            out["string"] = chunk.to_string()
        except Exception:
            pass
    return out


def _error(exc: BaseException) -> dict:
    return {
        "type": type(exc).__name__,
        "types": _mro(exc),
        "message": str(exc) or type(exc).__name__,
    }


def _provider(name):
    from g4f.client.factory import AbstractClientFactory
    if not name:
        from g4f.providers.any_provider import AnyProvider
        return AnyProvider
    return AbstractClientFactory.create_provider(None, name)


def _provider_info(provider) -> dict:
    get = lambda key, default=None: getattr(provider, key, default)
    return {
        "name": get("__name__", str(provider)),
        "label": get("label") or get("__name__"),
        "parent": get("parent"),
        "url": get("url"),
        "login_url": get("login_url"),
        "image": bool(get("image_models")),
        "vision": bool(get("vision_models")) or bool(get("default_vision_model")),
        "audio": bool(get("audio_models")),
        "video": bool(get("video_models")),
        "nodriver": bool(get("use_nodriver")),
        "hf_space": bool(get("hf_space")),
        "auth": bool(get("needs_auth")),
        "working": bool(get("working")),
        "live": get("live"),
        "active_by_default": get("active_by_default"),
        "login": hasattr(provider, "login"),
    }


async def op_ping(params):
    try:
        from g4f.version import utils
        version = utils.current_version
    except Exception:
        version = None
    return {"protocol": PROTOCOL_VERSION, "version": version, "python": sys.version.split()[0]}


async def op_providers(params):
    from g4f import Provider
    from g4f.providers.any_provider import AnyProvider
    result = [_provider_info(AnyProvider)]
    result += [_provider_info(p) for p in Provider.__providers__ if getattr(p, "working", False)]
    return result


async def op_models(params):
    provider_name = params.get("provider")
    if provider_name:
        from g4f.providers.provider_router import ProviderRouter
        provider = _provider(provider_name)
        models = await ProviderRouter.get_provider_models(
            provider, params.get("api_key"), refresh=bool(params.get("refresh"))
        )
        if isinstance(models, dict):
            models = [dict(value, id=key) if isinstance(value, dict) else value for key, value in models.items()]
        try:
            from g4f.providers.base_provider import get_model_tags
        except ImportError:
            get_model_tags = None
        default_model = getattr(provider, "default_model", None)
        counts = getattr(provider, "models_count", None) or {}
        result = []
        for model in models or []:
            model_id = model.get("id") if isinstance(model, dict) else model
            entry = dict(model) if isinstance(model, dict) else {}
            entry["id"] = model_id
            entry["default"] = model_id == default_model
            entry["count"] = counts.get(model_id)
            if get_model_tags is not None:
                try:
                    entry["tags"] = get_model_tags(provider, model_id, model if isinstance(model, dict) else None)
                except Exception:
                    entry.setdefault("tags", [])
            result.append(entry)
        return {"provider": getattr(provider, "__name__", provider_name), "models": result}
    from g4f.providers.any_provider import AnyProvider
    models = AnyProvider.get_models()
    if asyncio.iscoroutine(models):
        models = await models
    return {"provider": "AnyProvider", "models": list(models or [])}


async def op_chat(params, rid):
    from g4f.tools.run_tools import async_iter_run_tools
    from g4f.providers.response import ProviderInfo, JsonConversation
    params = dict(params)
    provider = _provider(params.pop("provider", None))
    conversation = params.pop("conversation", None)
    if isinstance(conversation, dict):
        params["conversation"] = JsonConversation(**conversation)
    model = params.pop("model", "") or ""
    messages = params.pop("messages")
    raw = bool(params.pop("raw", False))
    media = params.get("media")
    if isinstance(media, list):
        # Uploaded files arrive as {"path": ...} so we can hand providers a Path.
        from pathlib import Path
        params["media"] = [
            (Path(item[0]["path"]) if isinstance(item[0], dict) and "path" in item[0] else item[0], item[1] if len(item) > 1 else None)
            for item in media if isinstance(item, (list, tuple)) and item
        ]
    try:
        from g4f.Provider import ProviderLoader
        params.setdefault("ignored", list(ProviderLoader.ignored))
    except Exception:
        pass
    gui = bool(params.pop("_gui", False))
    if gui and hasattr(provider, "get_parameters"):
        try:
            send({"id": rid, "type": "chunk", "chunk": {"kind": "object", "types": ["Parameters"], "data": provider.get_parameters(as_json=True), "str": ""}})
        except Exception:
            pass
    # Announce the provider first, like the Python client did.
    try:
        info = ProviderInfo(**provider.get_dict(), model=model)
        send({"id": rid, "type": "chunk", "chunk": encode_chunk(info)})
    except Exception:
        pass
    params = {k: v for k, v in params.items() if v is not None}
    response = async_iter_run_tools(provider, model=model, messages=messages, **params)
    try:
        async for chunk in response:
            if not raw and type(chunk).__name__ in ("JsonResponse", "JsonRequest"):
                continue  # only needed for raw mode; avoids doubling traffic
            send({"id": rid, "type": "chunk", "chunk": encode_chunk(chunk)})
    finally:
        aclose = getattr(response, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
    return None


async def op_bench_stream(params, rid):
    """Benchmark-only op (enabled with G4F_BRIDGE_BENCH=1): stream n text chunks."""
    text = str(params.get("text") or "x")
    for i in range(int(params.get("n") or 0)):
        send({"id": rid, "type": "chunk", "chunk": encode_chunk(text)})
        if i % 64 == 0:
            await asyncio.sleep(0)


async def op_images(params):
    from g4f.client import AsyncClient
    params = dict(params)
    client = AsyncClient()
    provider = params.pop("provider", None)
    response = await client.images.generate(
        provider=_provider(provider) if provider else None,
        **{k: v for k, v in params.items() if v is not None},
    )
    return _default(response)


async def op_copy_media(params):
    """Download generated media into the local media dir and render it for the GUI."""
    from g4f.image.copy_images import copy_media
    from g4f.providers.response import ImageResponse, VideoResponse
    is_image = bool(params.get("is_image"))
    alt = params.get("alt") or ""
    media = await copy_media(
        params.get("urls") or [],
        params.get("cookies"),
        params.get("headers"),
        proxy=params.get("proxy"),
        alt=alt,
        tags=params.get("tags"),
        add_url=True,
        timeout=params.get("timeout"),
        return_target=is_image,
    )
    options = {}
    target_paths, urls = [], []
    for item in media:
        if isinstance(item, tuple):
            item, target = item
            target_paths.append(target)
        urls.append(item)
    if target_paths:
        try:
            from PIL import Image
            with Image.open(target_paths[0]) as img:
                options = {"width": img.size[0], "height": img.size[1]}
        except Exception:
            pass
        options["target_paths"] = [str(t) for t in target_paths]
    rendered = ImageResponse(urls, alt, options) if is_image else VideoResponse(urls, alt)
    return {"content": str(rendered), "urls": urls, "alt": alt}


async def op_provider_detail(params):
    provider = _provider(params.get("provider"))
    try:
        parameters = [*provider.get_parameters()] if hasattr(provider, "get_parameters") else []
    except Exception:
        parameters = []
    return {
        "id": provider.__name__,
        "object": "provider",
        "created": 0,
        "url": getattr(provider, "url", None),
        "label": getattr(provider, "label", None),
        "image_models": list(getattr(provider, "image_models", []) or []),
        "vision_models": [m for m in [getattr(provider, "default_vision_model", None)] if m],
        "params": parameters,
    }


async def op_media_dir(params):
    from g4f.image.copy_images import get_media_dir
    return {"media_dir": os.path.abspath(get_media_dir())}


async def _await(value):
    if inspect.isawaitable(value):
        return await value
    return value


async def op_provider_quota(params):
    provider = _provider(params.get("provider"))
    if not hasattr(provider, "get_quota"):
        return {"unsupported": True, "error": "Provider doesn't support get_quota"}
    kwargs = {}
    api_key = params.get("api_key")
    if api_key and api_key != "secret":
        kwargs["api_key"] = api_key
    return {"data": await _await(provider.get_quota(**kwargs))}


async def op_provider_health(params):
    provider = _provider(params.get("provider"))
    if not hasattr(provider, "get_health"):
        return {"unsupported": True, "error": "Provider doesn't support get_health"}
    kwargs = {}
    api_key = params.get("api_key")
    if api_key and api_key != "secret":
        kwargs["api_key"] = api_key
    return {"data": await _await(provider.get_health(**kwargs))}


async def op_markitdown_file(params):
    from g4f.integration.markitdown import MarkItDown

    result = MarkItDown().convert(params["path"], **params.get("kwargs", {}))
    result = await _await(result)
    text = getattr(result, "text_content", result)
    text = await _await(text)
    return {"text": text, "title": getattr(result, "title", None)}


async def op_markitdown_url(params):
    from g4f.integration.markitdown import MarkItDown

    result = MarkItDown().convert_url(params["url"], **params.get("kwargs", {}))
    result = await _await(result)
    text = getattr(result, "text_content", result)
    text = await _await(text)
    return {"text": text, "title": getattr(result, "title", None), "url": params["url"]}


_mcp_singleton = None


def _mcp_server():
    global _mcp_singleton
    if _mcp_singleton is None:
        from g4f.mcp.server import MCPServer

        _mcp_singleton = MCPServer()
    return _mcp_singleton


async def op_mcp_info(params):
    server = _mcp_server()
    return {
        "protocol": "json-rpc-2.0",
        "endpoint": "/mcp",
        "server": server.server_info,
        "sandboxed": server.sandboxed,
        "safe_mode": server.safe_mode,
        "shell_execute": server.shell_enabled,
        "tools": server.get_tool_list(),
    }


async def op_mcp_request(params):
    from g4f.mcp.server import MCPRequest

    server = _mcp_server()
    request = MCPRequest(
        jsonrpc=params.get("jsonrpc", "2.0"),
        id=params.get("id"),
        method=params.get("method"),
        params=params.get("params"),
        origin=params.get("origin"),
        user_id=params.get("user_id"),
        workspace_secret=params.get("workspace_secret"),
    )
    response = await server.handle_request(request)
    if response is None:
        return {"notification": True}
    return {
        "jsonrpc": response.jsonrpc,
        "id": response.id,
        "result": response.result,
        "error": response.error,
    }


async def op_pa_call(params):
    import base64

    from g4f.mcp import pa_provider

    if params.get("registry_method"):
        registry = pa_provider.get_pa_registry()
        result = getattr(registry, params["registry_method"])(
            *params.get("args", []), **params.get("kwargs", {})
        )
    else:
        function = getattr(pa_provider, params["function"])
        result = function(*params.get("args", []), **params.get("kwargs", {}))
    result = await _await(result)
    if params.get("base64") and isinstance(result, (bytes, bytearray)):
        return {"base64": base64.b64encode(bytes(result)).decode()}
    return result


async def op_configure(params):
    from g4f.config import AppConfig

    if "ignore_cookie_files" in params:
        AppConfig.ignore_cookie_files = bool(params["ignore_cookie_files"])
    if params.get("cookies_dir"):
        from g4f.cookies import CookiesConfig

        CookiesConfig.cookies_dir = str(params["cookies_dir"])
    if params.get("media_provider"):
        AppConfig.media_provider = params["media_provider"]
    if params.get("demo") is not None:
        AppConfig.demo = bool(params["demo"])
    return {"ok": True}


async def op_upload_cookies(params):
    import base64

    from g4f.cookies import get_cookies_dir, read_cookie_files

    target = get_cookies_dir()
    os.makedirs(target, exist_ok=True)
    saved = []
    for item in params.get("files") or []:
        filename = os.path.basename(str(item.get("filename") or ""))
        if not filename.endswith((".json", ".har")):
            continue
        data = base64.b64decode(item.get("data") or "")
        path = os.path.join(target, filename)
        with open(path, "wb") as handle:
            handle.write(data)
        saved.append({"filename": filename})
    if saved:
        read_cookie_files()
    return saved


async def op_screenshot(params):
    import base64

    from g4f.requests.cdp import CDPSession

    session = CDPSession()
    await session.start()
    try:
        path = await session.capture_screenshot(params["url"], int(params.get("depth") or 3))
        with open(path, "rb") as handle:
            data = handle.read()
        return {"image": base64.b64encode(data).decode(), "content_type": "image/webp"}
    finally:
        await session.close()


async def op_audio_speech(params):
    import base64
    from g4f.client import AsyncClient
    from g4f.image.copy_images import get_media_dir
    from g4f.providers.response import AudioResponse

    params = dict(params)
    provider = params.pop("provider", None)
    response = await AsyncClient().chat.completions.create(
        provider=_provider(provider) if provider else None,
        **{k: v for k, v in params.items() if v is not None},
    )
    message = response.choices[0].message if response.choices else None
    audio = getattr(message, "audio", None) if message is not None else None
    if audio is not None and getattr(audio, "data", None):
        data = base64.b64decode(audio.data)
        return {"audio": base64.b64encode(data).decode(), "format": params.get("format")}
    content = getattr(message, "content", None)
    if isinstance(content, AudioResponse):
        path = str(content.data).replace("/media", get_media_dir())
        try:
            with open(path, "rb") as handle:
                data = handle.read()
            return {"audio": base64.b64encode(data).decode(), "format": params.get("format")}
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    return {"audio": None, "text": content, "format": params.get("format")}


async def op_workspace_path(params):
    from g4f.mcp.pa_provider import resolve_workspace_path

    resolved, workspace = resolve_workspace_path(
        params["file_path"],
        user_id=params.get("user_id", ""),
        workspace_secret=params.get("workspace_secret", ""),
        for_write=False,
    )
    return {"resolved": str(resolved), "workspace": str(workspace)}


OPS = {
    "ping": op_ping,
    "copy_media": op_copy_media,
    "provider_detail": op_provider_detail,
    "provider_quota": op_provider_quota,
    "provider_health": op_provider_health,
    "markitdown_file": op_markitdown_file,
    "markitdown_url": op_markitdown_url,
    "audio_speech": op_audio_speech,
    "upload_cookies": op_upload_cookies,
    "screenshot": op_screenshot,
    "configure": op_configure,
    "mcp_info": op_mcp_info,
    "mcp_request": op_mcp_request,
    "pa_call": op_pa_call,
    "workspace_path": op_workspace_path,
    "media_dir": op_media_dir,
    "providers": op_providers,
    "models": op_models,
    "images": op_images,
}

tasks = {}


async def handle(msg):
    rid = msg.get("id")
    op = msg.get("op")
    params = msg.get("params") or {}
    try:
        if op == "chat":
            await op_chat(params, rid)
        elif op == "bench_stream" and os.environ.get("G4F_BRIDGE_BENCH"):
            await op_bench_stream(params, rid)
        elif op in OPS:
            send({"id": rid, "type": "result", "data": await OPS[op](params)})
        else:
            raise ValueError(f"Unknown op: {op}")
    except asyncio.CancelledError:
        pass
    except BaseException as exc:  # report everything, keep worker alive
        if os.environ.get("G4F_DEBUG"):
            traceback.print_exc()
        send({"id": rid, "type": "error", "error": _error(exc)})
    finally:
        tasks.pop(rid, None)
        send({"id": rid, "type": "end"})


async def _stdin_lines():
    """Yield raw request lines from stdin."""
    loop = asyncio.get_running_loop()
    reader = None
    if sys.platform != "win32":
        try:
            # Requests can carry base64 media, so allow very long lines.
            reader = asyncio.StreamReader(limit=1 << 30)
            await loop.connect_read_pipe(
                lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
            )
        except Exception:
            reader = None
    if reader is None:
        stdin = sys.stdin.buffer
        while True:
            line = await loop.run_in_executor(None, stdin.readline)
            if not line:
                return
            yield line
    while True:
        line = await reader.readline()
        if not line:
            return
        yield line


async def main():
    send({"id": 0, "type": "ready", "data": await op_ping({})})
    flush()
    async for line in _stdin_lines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = _loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        if msg.get("op") == "cancel":
            task = tasks.get(msg.get("id"))
            if task is not None:
                task.cancel()
            continue
        tasks[msg.get("id")] = asyncio.create_task(handle(msg))
    for task in list(tasks.values()):
        task.cancel()
    flush()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    finally:
        try:
            flush()
        except OSError:
            pass
