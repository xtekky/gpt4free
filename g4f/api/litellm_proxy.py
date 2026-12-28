"""Optional LiteLLM proxy service on the g4f API port.

[g4f[litellm]] installs LiteLLM; this module mounts its proxy ASGI app
inside the g4f FastAPI app under ``/litellm``, so the proxy shares the
g4f port (default 1337, sandbox 8080) instead of running as a separate
process on LiteLLM's default port 4000:

    http://127.0.0.1:1337/litellm/v1/models
    http://litellm.g4f.local/v1/models        (sandbox host routing, same port)

It is opt-in and off by default: nothing is imported unless
``G4F_LITELLM`` is truthy or a config file is named with
``G4F_LITELLM_CONFIG`` (or ``LITELLM_CONFIG``).  The config is a standard
LiteLLM proxy YAML (``model_list``, ``general_settings.master_key``,
``litellm_settings``, ...); without one, LiteLLM serves its empty model
list and routes by provider-prefixed model names (``openai/gpt-...``)
using the usual provider API-key environment variables.

Registration never raises: a missing package or a broken config logs a
warning and leaves the g4f API untouched.

Same-route combining: besides the ``/litellm`` prefix, LiteLLM owns the
public ``/v1/*`` routes and its management paths (``/key/*``, ``/user/*``,
``/team/*``, ``/model/info``, ``/spend/*``, …) at the root of the same
port.  g4f is no longer the ``/v1`` service on this host; it is routed
*through* LiteLLM as a custom provider: model ``g4f/<model>`` (or a
config ``model_name`` whose ``litellm_params.model`` is ``g4f/<model>``)
is answered in-process by the g4f client, so every g4f provider/model
is reachable behind LiteLLM's routing, fallbacks and keys.  The
``litellm.g4f.local`` hostname reaches LiteLLM with its path unchanged
(see ``domain_router``); only the GUI/API surface outside ``/v1``
(``/api/*``, ``/media/*``, …) stays g4f's own.

Requests are authenticated once: when LiteLLM has a master key it checks
the requests it serves (master and virtual keys) and ``G4F_API_KEY`` is
not required on top; without one, g4f's own check applies to them (see
``litellm_authenticates``).
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Iterator, NamedTuple, Optional, cast
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

#: Path prefix the LiteLLM proxy is mounted at on the g4f API.
PREFIX = "/litellm"

_FALSY = ("0", "false", "no", "off", "")
_initialized = False
_init_error: Optional[str] = None
_init_lock: Optional[asyncio.Lock] = None
_litellm_asgi: Any = None
#: Lifespan state of LiteLLM's app, which its requests carry.
_litellm_state: dict[str, Any] = {}


def _truthy(value: Optional[str]) -> bool:
    return value is not None and value.strip().lower() not in _FALSY


def config_path() -> Optional[str]:
    """Return the LiteLLM proxy config YAML path, or ``None``.

    ``G4F_LITELLM_CONFIG`` wins, then ``LITELLM_CONFIG``, then a
    ``litellm.yaml`` in the g4f config directory when one exists.
    """
    for var in ("G4F_LITELLM_CONFIG", "LITELLM_CONFIG"):
        value = os.environ.get(var, "").strip()
        if value:
            return value
    try:
        from ..config import CONFIG_DIR

        candidate = Path(CONFIG_DIR) / "litellm.yaml"
        if candidate.is_file():
            return str(candidate)
    except Exception:  # pragma: no cover - config dir lookup must not break startup
        pass
    return None


def litellm_enabled() -> bool:
    """Return whether the in-process LiteLLM proxy should be mounted."""
    flag = os.environ.get("G4F_LITELLM")
    if flag is not None and flag.strip() != "":
        return _truthy(flag)
    return config_path() is not None


def litellm_installed() -> bool:
    """Return whether the optional ``litellm`` package can be imported."""
    if "litellm" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("litellm") is not None
    except (ImportError, ValueError):
        return False


def _proxy_server_module() -> Any:
    return importlib.import_module("litellm.proxy.proxy_server")


#: LiteLLM provider name g4f registers itself under (`g4f/<model>`).
G4F_PROVIDER = "g4f"


def _g4f_model_name(model: str) -> str:
    """Strip the ``g4f/`` LiteLLM provider prefix from a model name."""
    model = (model or "").strip()
    if model.startswith(f"{G4F_PROVIDER}/"):
        model = model[len(G4F_PROVIDER) + 1 :]
    return model


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict or an attribute-bearing stub object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _plain(value: Any) -> Any:
    """Convert g4f stub models (nested too) to plain dicts and lists."""
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items() if item is not None}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _usage_dict(usage: Any) -> Optional[dict[str, Any]]:
    """Return the token counts of a g4f usage object as LiteLLM reads them."""
    if usage is None:
        return None
    result: dict[str, Any] = {
        key: _get(usage, key) or 0
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    for key, count in (
        ("prompt_tokens_details", "cached_tokens"),
        ("completion_tokens_details", "reasoning_tokens"),
    ):
        value = _get(_get(usage, key), count)
        if value:
            result[key] = {count: value}
    return result


class _Parts(NamedTuple):
    """The parts of a g4f completion or chunk that LiteLLM carries."""

    content: str
    finish: Optional[str]
    usage: Optional[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    reasoning: str


def _chunk_parts(chunk: Any) -> _Parts:
    """Read a g4f chat completion or streaming chunk."""
    content: Any = ""
    finish, tool_calls, reasoning = None, [], ""
    choices = _get(chunk, "choices") or []
    if choices:
        choice = choices[0]
        message = _get(choice, "message") or _get(choice, "delta")
        content = _get(message, "content") or ""
        if isinstance(content, list):
            content = "".join(
                str(_get(part, "text", "") or "") for part in content
            )
        finish = _get(choice, "finish_reason")
        tool_calls = [_plain(call) for call in _get(message, "tool_calls") or []]
        reasoning = (
            _get(message, "reasoning") or _get(message, "reasoning_content") or ""
        )
    return _Parts(
        str(content), finish, _usage_dict(_get(chunk, "usage")), tool_calls,
        str(reasoning),
    )


def _stream_chunks(chunk: Any) -> Iterator[Any]:
    """Translate one g4f chunk into the chunks LiteLLM expects.

    A LiteLLM ``GenericStreamingChunk`` holds a single tool call and no
    reasoning, so one g4f chunk can become several.
    """
    parts = _chunk_parts(chunk)
    if parts.reasoning:
        from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices

        yield ModelResponseStream(
            choices=[
                StreamingChoices(
                    index=0,
                    delta=Delta(role="assistant", reasoning_content=parts.reasoning),
                )
            ]
        )
    for position, call in enumerate(parts.tool_calls):
        yield {
            "text": "",
            "tool_use": {"type": "function", "index": position, **call},
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
        }
    if parts.content or parts.finish is not None or parts.usage is not None:
        yield {
            "text": parts.content,
            "is_finished": parts.finish is not None,
            "finish_reason": parts.finish or "",
            "usage": parts.usage,
            "index": 0,
        }


def _completion_kwargs(optional_params: Any) -> dict[str, Any]:
    """Pick the chat parameters g4f's client understands."""
    keys = (
        "temperature",
        "max_tokens",
        "top_p",
        "stop",
        "tools",
        "tool_choice",
        "response_format",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
    )
    params = {
        key: optional_params[key]
        for key in keys
        if isinstance(optional_params, dict) and optional_params.get(key) is not None
    }
    # `stream` travels in optional_params too; it is passed explicitly.
    params.pop("stream", None)
    return params


async def _g4f_create(model: str, messages: Any, stream: bool = False, **kwargs: Any) -> Any:
    """Run one chat completion through g4f's in-process async client."""
    from ..client import AsyncClient

    result = AsyncClient().chat.completions.create(
        messages=list(messages or []),
        model=_g4f_model_name(model),
        stream=stream,
        **_completion_kwargs(kwargs),
    )
    if stream:
        return result
    return await result


def _g4f_create_sync(model: str, messages: Any, stream: bool = False, **kwargs: Any) -> Any:
    """Run one chat completion through g4f's in-process sync client."""
    from ..client import Client

    return Client().chat.completions.create(
        messages=list(messages or []),
        model=_g4f_model_name(model),
        stream=stream,
        **_completion_kwargs(kwargs),
    )


def _to_model_response(model: str, response: Any) -> Any:
    """Build a LiteLLM ``ModelResponse`` from a finished g4f completion."""
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    parts = _chunk_parts(response)
    message: dict[str, Any] = {"role": "assistant", "content": parts.content}
    if parts.tool_calls:
        message["tool_calls"] = parts.tool_calls
        message["content"] = parts.content or None
    if parts.reasoning:
        message["reasoning_content"] = parts.reasoning
    result: dict[str, Any] = {}
    if parts.usage is not None:
        result["usage"] = Usage(**parts.usage)
    # LiteLLM generates these two itself when they are left out.
    for key in ("id", "created"):
        value = _get(response, key)
        if value:
            result[key] = value
    return ModelResponse(
        model=model,
        object="chat.completion",
        choices=[
            Choices(
                finish_reason=parts.finish or "stop",
                index=0,
                message=Message(**message),
            )
        ],
        **result,
    )


def build_g4f_custom_llm() -> Any:
    """Create the LiteLLM ``CustomLLM`` handler that routes into g4f.

    Built against the installed LiteLLM's ``CustomLLM`` base; returns
    ``None`` when that class is unavailable (older LiteLLM, test fakes).
    """
    import litellm

    base = getattr(litellm, "CustomLLM", None)
    if base is None:
        try:
            from litellm.llms.custom_llm import CustomLLM as imported_base

            base = imported_base
        except Exception:  # noqa: BLE001
            return None

    class G4fCustomLLM(base):  # type: ignore[valid-type, misc]
        """LiteLLM provider ``g4f``: every call lands in g4f's client."""

        async def acompletion(self, model: Any = None, messages: Any = None, **kwargs: Any) -> Any:
            optional = kwargs.get("optional_params") or {}
            response = await _g4f_create(
                str(model or ""), messages, False, **_completion_kwargs(optional)
            )
            return _to_model_response(str(model or ""), response)

        async def astreaming(self, model: Any = None, messages: Any = None, **kwargs: Any) -> Any:
            optional = kwargs.get("optional_params") or {}
            stream = await _g4f_create(
                str(model or ""), messages, True, **_completion_kwargs(optional)
            )
            async for chunk in stream:
                for part in _stream_chunks(chunk):
                    yield part

        def completion(self, model: Any = None, messages: Any = None, **kwargs: Any) -> Any:
            optional = kwargs.get("optional_params") or {}
            response = _g4f_create_sync(
                str(model or ""), messages, False, **_completion_kwargs(optional)
            )
            return _to_model_response(str(model or ""), response)

        def streaming(self, model: Any = None, messages: Any = None, **kwargs: Any) -> Any:
            optional = kwargs.get("optional_params") or {}
            stream = _g4f_create_sync(
                str(model or ""), messages, True, **_completion_kwargs(optional)
            )
            for chunk in stream:
                yield from _stream_chunks(chunk)

    return G4fCustomLLM()


def register_g4f_provider() -> bool:
    """Register g4f as LiteLLM custom provider ``g4f`` (idempotent)."""
    try:
        import litellm

        custom_map = getattr(litellm, "custom_provider_map", None)
        if custom_map is None:
            return False
        if any(
            isinstance(item, dict) and item.get("provider") == G4F_PROVIDER
            for item in custom_map
        ):
            return True
        handler = build_g4f_custom_llm()
        if handler is None:
            logger.debug("LiteLLM CustomLLM unavailable; g4f provider not registered")
            return False
        custom_map.append({"provider": G4F_PROVIDER, "custom_handler": handler})
        # Make `g4f/...` models routable without a config entry.
        try:
            from litellm.utils import custom_llm_setup

            cast(Any, custom_llm_setup)()
        except Exception:  # noqa: BLE001
            provider_list = getattr(litellm, "provider_list", None)
            if provider_list is not None and G4F_PROVIDER not in provider_list:
                provider_list.append(G4F_PROVIDER)
        logger.info("Registered g4f as LiteLLM custom provider 'g4f/<model>'")
        return True
    except Exception as e:  # noqa: BLE001 - provider is an enhancement, not a requirement
        logger.debug("Could not register g4f LiteLLM provider: %s", e)
        return False


def _config_with_g4f_model(config: Optional[str]) -> Optional[str]:
    """Return a LiteLLM config path that also routes ``g4f/<model>``.

    LiteLLM's proxy only accepts model names present in its router,
    which is built once at initialize time from the config — so inject
    a ``g4f/*`` wildcard entry into a merged copy *before* initialize
    (unless the user's config already routes a ``g4f/`` model).  On any
    parse/write problem the original config is used unchanged.
    """
    try:
        import yaml

        data: dict[str, Any] = {}
        if config:
            with open(config, "r", encoding="utf-8") as file:
                loaded = yaml.safe_load(file)
            if isinstance(loaded, dict):
                data = loaded
        model_list = data.get("model_list") or []
        if not isinstance(model_list, list):
            return config

        def _routes_g4f(entry: Any) -> bool:
            if not isinstance(entry, dict):
                return False
            params = entry.get("litellm_params") or {}
            return str(entry.get("model_name", "")).startswith(
                f"{G4F_PROVIDER}/"
            ) or str(params.get("model", "")).startswith(f"{G4F_PROVIDER}/")

        if any(_routes_g4f(entry) for entry in model_list):
            return config
        model_list.append(
            {
                "model_name": f"{G4F_PROVIDER}/*",
                "litellm_params": {"model": f"{G4F_PROVIDER}/*"},
            }
        )
        data["model_list"] = model_list
        from ..config import get_cache_dir

        merged = os.path.join(get_cache_dir(), "litellm-g4f.yaml")
        with open(merged, "w", encoding="utf-8") as file:
            yaml.safe_dump(data, file, sort_keys=False)
        logger.info("LiteLLM config prepared at %s (with g4f/* model)", merged)
        return merged
    except Exception as e:  # noqa: BLE001 - fall back to the user's config as-is
        logger.debug("Could not prepare merged LiteLLM config (%s); using %s", e, config)
        return config


async def initialize_litellm() -> bool:
    """Initialize LiteLLM's proxy globals (router, model list) once.

    The standalone ``litellm`` CLI does this before serving; a mounted
    sub-app never runs that code, so do it here.  Returns ``False`` (and
    records the reason) instead of raising, so a bad config cannot take
    the g4f API down with it.
    """
    global _initialized, _init_error, _init_lock
    if _initialized:
        return _init_error is None
    if _init_lock is None:
        _init_lock = asyncio.Lock()
    async with _init_lock:
        if _initialized:
            return _init_error is None
        try:
            register_g4f_provider()
            module = _proxy_server_module()
            initialize = module.initialize
            config = _config_with_g4f_model(config_path())
            kwargs: dict[str, Any] = {}
            if config:
                kwargs["config"] = config
            try:
                await initialize(attach_coordination_redis=False, **kwargs)
            except TypeError:
                # Older LiteLLM without the coordination-Redis switch.
                await initialize(**kwargs)
            # A ``custom_provider_map`` in the config replaces the whole map.
            register_g4f_provider()
            _initialized = True
            logger.info(
                "LiteLLM proxy initialized%s (mounted at %s on the g4f port)",
                f" from {config}" if config else "",
                PREFIX,
            )
            return True
        except Exception as e:  # noqa: BLE001 - logged, service stays up without it
            _initialized = True
            _init_error = f"{type(e).__name__}: {e}"
            logger.warning(
                "LiteLLM proxy initialization failed (%s); "
                "/litellm will answer 503. Fix the config and restart.",
                _init_error,
            )
            return False


def _database_url(module: Any) -> Optional[str]:
    """Return the configured PostgreSQL URL and export it as LiteLLM reads it.

    ``DATABASE_URL`` wins over ``general_settings.database_url``, which may
    name a variable as ``os.environ/NAME``.
    """
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        settings = getattr(module, "general_settings", None) or {}
        url = str(settings.get("database_url") or "").strip()
        if url.startswith("os.environ/"):
            url = os.environ.get(url.partition("/")[2], "").strip()
    if not url:
        return None
    if not url.startswith(("postgresql://", "postgres://")):
        raise ValueError("the LiteLLM database must be a postgresql:// URL")
    os.environ["DATABASE_URL"] = url
    return url


#: Run in a child process: LiteLLM changes the working directory meanwhile.
_MIGRATE = """
import sys
from litellm.proxy.db.prisma_client import PrismaManager, should_update_prisma_schema
if should_update_prisma_schema():
    if not PrismaManager.setup_database(use_migrate=True, use_v2_resolver=True):
        sys.exit("LiteLLM database migration failed")
"""


def _run_python(*args: str) -> None:
    """Run this Python with ``args``; raise with its output when it fails."""
    env = dict(os.environ)
    # Prisma starts its generator by name, also when the virtualenv's
    # python was run without activating it.
    env["PATH"] = os.pathsep.join(
        [os.path.dirname(sys.executable), env.get("PATH", os.defpath)]
    )
    result = subprocess.run(
        [sys.executable, *args],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode:
        output = result.stdout.strip()[-2000:]
        password = urlsplit(env.get("DATABASE_URL", "")).password
        if password:
            output = output.replace(password, "***")
        raise RuntimeError(f"LiteLLM database setup failed: {output}")


def _generate_prisma_client() -> None:
    """Generate the Prisma client for LiteLLM's schema, if there is none.

    To be called before LiteLLM is imported: that imports ``prisma``, which
    then stays without a client until the next start.
    """
    prisma = importlib.util.find_spec("prisma")
    litellm = importlib.util.find_spec("litellm")
    if prisma is None or prisma.origin is None or litellm is None:
        return  # reported by _prepare_database()
    if Path(prisma.origin).with_name("client.py").exists() or not litellm.origin:
        return
    logger.info("Generating the Prisma client for LiteLLM (only once)")
    schema = Path(litellm.origin).parent / "proxy" / "schema.prisma"
    _run_python("-m", "prisma", "generate", "--schema", str(schema))
    importlib.invalidate_caches()


def _wants_database() -> bool:
    """Return whether a database is configured, without importing LiteLLM."""
    if os.environ.get("DATABASE_URL", "").strip():
        return True
    path = config_path()
    if not path:
        return False
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        return bool((config.get("general_settings") or {}).get("database_url"))
    except Exception:  # noqa: BLE001 - LiteLLM reports a broken config itself
        return False


def _prepare_database() -> None:
    """Create or update LiteLLM's tables."""
    if importlib.util.find_spec("prisma") is None:
        raise RuntimeError(
            'a database needs the prisma package: pip install "g4f[litellm]"'
        )
    logger.info("Migrating the LiteLLM database (the first time takes a while)")
    _run_python("-c", _MIGRATE)


@asynccontextmanager
async def litellm_lifespan() -> AsyncIterator[None]:
    """Run the LiteLLM proxy for the lifetime of the g4f app.

    Without a database initializing it is enough.  With one, LiteLLM's own
    lifespan has to run: it connects the database and starts the jobs that
    write spend and reset budgets, none of which a mounted app gets.  A
    configured database that does not work makes LiteLLM answer 503 rather
    than run without its keys and budgets.
    """
    global _init_error, _litellm_state
    if not litellm_enabled() or not litellm_installed():
        yield
        return
    if not await initialize_litellm():
        yield
        return
    context: Any = None
    try:
        module = _proxy_server_module()
        if _database_url(module) is not None:
            await asyncio.to_thread(_prepare_database)
            context = module.app.router.lifespan_context(module.app)
            # LiteLLM's startup loads the config again, from this variable.
            previous = os.environ.get("CONFIG_FILE_PATH")
            config = _config_with_g4f_model(config_path())
            if config:
                os.environ["CONFIG_FILE_PATH"] = config
            try:
                _litellm_state = dict(await context.__aenter__() or {})
            finally:
                if previous is None:
                    os.environ.pop("CONFIG_FILE_PATH", None)
                else:
                    os.environ["CONFIG_FILE_PATH"] = previous
            register_g4f_provider()
            logger.info("LiteLLM database connected")
    except (Exception, SystemExit) as e:  # noqa: BLE001 - g4f stays up without it
        context = None
        _init_error = f"{type(e).__name__}: {e}"
        logger.error("LiteLLM is not available: %s", _init_error)
    try:
        yield
    finally:
        _litellm_state = {}
        if context is not None:
            try:
                await context.__aexit__(None, None, None)
            except Exception as e:  # noqa: BLE001 - shutdown goes on
                logger.warning("LiteLLM shutdown failed: %s", e)


class _InitializeOnce:
    """ASGI wrapper: initialize LiteLLM before its first request.

    Covers apps served without a lifespan run (sync test clients,
    ``--factory`` setups); the lifespan hook in ``create_app`` normally
    initializes at startup already.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            if not await initialize_litellm():
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1011})
                    return
                body = (
                    b'{"error":{"message":"LiteLLM proxy failed to initialize",'
                    b'"type":"litellm_unavailable"}}'
                )
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode()),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
            if _litellm_state:
                scope = dict(scope)
                scope["state"] = {**(scope.get("state") or {}), **_litellm_state}
        await self.app(scope, receive, send)


def get_litellm_asgi() -> Any:
    """Return the shared (initialize-once) LiteLLM ASGI app, or ``None``."""
    global _litellm_asgi
    if _litellm_asgi is None:
        _litellm_asgi = _InitializeOnce(_proxy_server_module().app)
    return _litellm_asgi


def _route_paths(routes: Any, prefix: str = "") -> list[str]:
    """Flatten route paths, descending into mounts and included routers."""
    paths: list[str] = []
    for route in routes or []:
        path = getattr(route, "path", None)
        sub_routes = getattr(route, "routes", None)
        # The GUI is a WSGI (Flask) app mounted at "/": its paths are only
        # in its URL map, and must not be taken over by LiteLLM's.
        url_map = getattr(
            getattr(getattr(route, "app", None), "app", None), "url_map", None
        )
        if url_map is not None:
            paths.extend(
                f"{prefix}{path or ''}{rule.rule}" for rule in url_map.iter_rules()
            )
        elif sub_routes is not None and path is not None and hasattr(route, "app"):
            # The mount itself too: static files have no routes of their own.
            paths.append(prefix + path)
            paths.extend(_route_paths(sub_routes, prefix + path))
        elif path:
            paths.append(prefix + path)
        else:
            original = getattr(route, "original_router", None)
            context = getattr(route, "include_context", None)
            included_prefix = getattr(context, "_prefix", "") if context else ""
            if original is not None:
                paths.extend(
                    _route_paths(original.routes, prefix + included_prefix)
                )
    return paths


def _first_segments(routes: Any) -> set[str]:
    """Return the static first path segments of a route list."""
    segments: set[str] = set()
    for path in _route_paths(routes):
        segment = path.strip("/").split("/", 1)[0]
        if segment and not segment.startswith(("{", "<")):
            segments.add(segment)
    return segments


class LiteLLMRoutes:
    """Decide which request paths of the g4f app LiteLLM serves.

    Shared by the routing (``SameRouteFallbackMiddleware``) and the
    authorization (``litellm_authenticates``), so that a request can only
    skip g4f's API-key check when LiteLLM is what answers it.
    """

    def __init__(self, litellm_app: Any, g4f_routes: Any) -> None:
        # ``litellm_app`` is the initialize-once wrapper; its routes live on
        # the wrapped LiteLLM FastAPI app.
        self._litellm = getattr(litellm_app, "app", litellm_app)
        self._g4f_routes = g4f_routes
        self._exclusive: Optional[set[str]] = None

    @property
    def exclusive(self) -> set[str]:
        """First path segments served by LiteLLM at the root.

        Computed on first use: g4f registers most routes after LiteLLM.
        """
        if self._exclusive is None:
            self._exclusive = (
                _first_segments(getattr(self._litellm, "routes", []))
                - _first_segments(self._g4f_routes)
                - {PREFIX.lstrip("/")}
            ) | {"v1"}
            logger.info(
                "LiteLLM serves at the root: %s", ", ".join(sorted(self._exclusive))
            )
        return self._exclusive

    def at_root(self, path: str) -> bool:
        """Return whether LiteLLM serves ``path`` without the prefix."""
        return path.strip("/").split("/", 1)[0] in self.exclusive

    def serves(self, path: str) -> bool:
        """Return whether LiteLLM serves ``path``, at the root or the prefix."""
        return path.startswith(PREFIX + "/") or self.at_root(path)


class SameRouteFallbackMiddleware:
    """Serve LiteLLM's routes at the root, on the same port and routes.

    ``/v1/*`` is LiteLLM's public namespace when the proxy is enabled
    (g4f answers behind it as provider ``g4f/<model>``), and paths only
    LiteLLM owns (``/key/*``, ``/model/info``, ``/spend/*``, …) go there
    too.  Everything else (GUI, ``/api/*``, ``/media/*``) always reaches
    the g4f app untouched, including streaming responses.  The
    ``litellm.<suffix>`` hostname bypasses this and reaches LiteLLM
    directly (see ``domain_router``).
    """

    def __init__(self, app: Any, litellm_app: Any, routes: LiteLLMRoutes) -> None:
        self.app = app
        self.litellm_app = litellm_app
        self.routes = routes

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] in ("http", "websocket"):
            if self.routes.at_root(scope.get("path") or "/"):
                await self.litellm_app(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _has_master_key() -> bool:
    """Return whether the running LiteLLM proxy checks keys itself."""
    if not _initialized or _init_error is not None:
        return False
    return bool(getattr(_proxy_server_module(), "master_key", None))


async def litellm_authenticates(scope: Any) -> bool:
    """Return whether LiteLLM, and not g4f, authenticates this request.

    True only for a request that LiteLLM serves while it has a master key.
    Everything else keeps g4f's own check: a LiteLLM without a master key
    accepts anyone, and a ``<app>.g4f.local`` host sends the same paths
    (``/v1/...``) to another app.
    """
    routes = getattr(
        getattr(scope.get("app"), "state", None), "litellm_routes", None
    )
    if routes is None:
        return False
    from .domain_router import match_host

    route = match_host(scope)
    if route is not None and route.inprocess_litellm:
        served = True
    elif route is not None and route.prefix != "":
        served = False
    else:
        served = routes.serves(scope.get("path") or "/")
    # The key is only known once the config is loaded (no-op afterwards).
    return served and await initialize_litellm() and _has_master_key()


def register_litellm_proxy(app: Any) -> bool:
    """Mount LiteLLM at ``/litellm`` plus its same-route fallback.

    Returns whether the proxy was mounted.  Never raises.
    """
    if not litellm_enabled():
        return False
    if not litellm_installed():
        logger.warning(
            "G4F_LITELLM is enabled but the 'litellm' package is not installed; "
            "install it with: pip install \"g4f[litellm]\""
        )
        return False
    try:
        if _wants_database():
            _generate_prisma_client()
        litellm_asgi = get_litellm_asgi()
    except Exception as e:  # noqa: BLE001 - optional service must not break the API
        logger.warning("LiteLLM proxy not available (%s: %s)", type(e).__name__, e)
        return False
    app.mount(PREFIX, litellm_asgi)
    app.state.litellm_routes = LiteLLMRoutes(litellm_asgi, app.routes)
    app.add_middleware(
        SameRouteFallbackMiddleware,
        litellm_app=litellm_asgi,
        routes=app.state.litellm_routes,
    )
    logger.info("LiteLLM proxy mounted at %s (same port as the g4f API)", PREFIX)
    return True
