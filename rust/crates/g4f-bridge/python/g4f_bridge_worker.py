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
"""
import asyncio
import json
import os
import sys
import traceback

# Providers sometimes print().  Keep a private handle on the real stdout for the
# protocol and point fd 1 / sys.stdout at stderr so stray prints can never
# corrupt the JSON stream.
_proto = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
os.dup2(2, 1)
sys.stdout = sys.stderr

PROTOCOL_VERSION = 1


def send(msg: dict) -> None:
    _proto.write(json.dumps(msg, ensure_ascii=False, default=_default) + "\n")
    _proto.flush()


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


def _mro(obj) -> list:
    return [cls.__name__ for cls in type(obj).__mro__ if cls is not object]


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


OPS = {"ping": op_ping, "copy_media": op_copy_media, "provider_detail": op_provider_detail, "media_dir": op_media_dir, "providers": op_providers, "models": op_models, "images": op_images}

tasks = {}


async def handle(msg):
    rid = msg.get("id")
    op = msg.get("op")
    params = msg.get("params") or {}
    try:
        if op == "chat":
            await op_chat(params, rid)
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


async def main():
    loop = asyncio.get_running_loop()
    send({"id": 0, "type": "ready", "data": await op_ping({})})
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("op") == "cancel":
            task = tasks.get(msg.get("id"))
            if task is not None:
                task.cancel()
            continue
        tasks[msg.get("id")] = asyncio.create_task(handle(msg))
    for task in list(tasks.values()):
        task.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
