from __future__ import annotations

import asyncio
import inspect
import os
import threading
import time
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Type, Union

from .. import debug
from ..tools.auth import AuthManager, ProviderAuthStatus
from .provider_health import ProviderHealth
from .retry_provider import ProviderCircuitBreaker

# Provider model lists are discovered lazily.  The cache keeps a request for an
# unknown model from hitting every gateway on every call.
import json
from pathlib import Path

_MODELS_CACHE_FILE = os.environ.get(
    "G4F_PROVIDER_MODELS_CACHE_FILE",
    str(Path.home() / ".g4f" / "cache" / "provider_models_cache.json"),
)
_LATELY_USED_FILE = os.environ.get(
    "G4F_LATELY_USED_FILE",
    str(Path.home() / ".g4f" / "cache" / "lately_used.json"),
)
DEFAULT_PROBE_TIMEOUT = 4.0
MODELS_TTL = float(os.environ.get("G4F_PROVIDER_MODELS_TTL", "300"))
FAILURE_TTL = 60.0

# Provider classes that are routing plumbing rather than network backends.
_SKIP_PROVIDERS = {"AnyProvider", "DefaultProvider", "AgentTools"}

_AUTH_SCORES = {
    "request": 5,
    "env": 4,
    "provider": 4,
    "cache": 4,
    "cookie": 3,
    "free": 2,
    "unknown": 0,
}


def _ignored_set(ignored: Iterable[str] = ()) -> set[str]:
    """Ignored provider names, whitespace-tolerant (?ignored=Foo, Bar)."""
    if isinstance(ignored, str):
        ignored = [ignored]
    return {
        name.strip()
        for name in (ignored or ())
        if isinstance(name, str) and name.strip()
    }


def _normalize_model(name: str) -> str:
    """Loose comparison key: vendor prefix, tag and punctuation insensitive."""
    if not name:
        return ""
    return (
        str(name)
        .split("/")[-1]
        .split(":")[0]
        .lower()
        .replace("-", "")
        .replace("_", "")
        .replace(".", "")
    )


def _as_model_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, dict):
        value = list(value.keys())
    if isinstance(value, str):
        value = [value]
    return [model for model in value if isinstance(model, str) and model]


def _static_models(provider: Type[Any]) -> list[str]:
    """Models a provider advertises without doing network I/O."""
    result: list[str] = []
    for value in (
        getattr(provider, "models", None),
        getattr(provider, "fallback_models", None),
        getattr(provider, "default_model", None),
    ):
        for model in _as_model_list(value):
            if model not in result:
                result.append(model)
    return result


def _is_media_only(provider: Type[Any]) -> bool:
    """True for providers that should not be auto-selected for text."""
    name = getattr(provider, "__name__", "").lower()
    module = getattr(provider, "__module__", "").lower()
    if any(f".{kind}." in module for kind in ("audio", "image", "video")):
        return True
    return name.endswith(("image", "images", "audio", "tts", "voice", "video"))


class ProviderRouter:
    """Rank and discover providers for a model request.

    The router is deliberately side-effect-light: it only reads provider
    metadata and a small cache of model lists.  Network calls happen during
    discovery, with a timeout and a cache, so the common path stays fast.
    """

    # Model ids (tuple, or a list when loaded from the JSON cache file) or
    # model details keyed by id.
    _models_cache: dict[str, Any] = {}
    # Monotonic-ish (wall clock) fetch time per cache key; entries older
    # than MODELS_TTL are revalidated in the background (stale-while-
    # revalidate) instead of being served forever or refetched per request.
    _models_cache_time: dict[str, float] = {}
    _models_refresh_tasks: dict[
        str, "asyncio.Task[Union[tuple[str, ...], dict[str, dict[str, Any]]]]"
    ] = {}
    _lately_used: list[dict[str, Any]] = []

    @classmethod
    def _store_models(cls, cache_key: str, models: Any, ttl: float = MODELS_TTL) -> None:
        cls._models_cache[cache_key] = models
        # Back-date by the shortfall so a failure entry (FAILURE_TTL)
        # expires sooner than a successful fetch.
        cls._models_cache_time[cache_key] = time.time() - max(0.0, MODELS_TTL - ttl)

    @classmethod
    def _ensure_dir(cls, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load_caches(cls) -> None:
        for attr, path in (
            ("_models_cache", _MODELS_CACHE_FILE),
            ("_lately_used", _LATELY_USED_FILE),
        ):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                setattr(cls, attr, data if isinstance(data, (dict, list)) else getattr(cls, attr))
                if attr == "_models_cache" and isinstance(data, dict):
                    # On-disk entries carry no timestamp; age them from
                    # process start so they expire within one TTL instead
                    # of triggering a revalidation stampede at startup.
                    now = time.time()
                    cls._models_cache_time = {key: now for key in data}
            except FileNotFoundError:
                cls._ensure_dir(path)
            except Exception as e:
                debug.log(f"ProviderRouter: cache load failed {path}: {e}")

    @classmethod
    def reset_cache(cls) -> None:
        cls._models_cache = {}
        cls._models_cache_time = {}
        cls._lately_used = []
        cls.save_caches()

    @classmethod
    def _save(cls, path: str, data: Any) -> None:
        """Replace *path* in one step: other processes read it at any time."""
        temporary = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            cls._ensure_dir(path)
            with open(temporary, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(temporary, path)
        except Exception as e:
            debug.log(f"ProviderRouter: cache save failed: {e}")
            try:
                os.remove(temporary)
            except OSError:
                pass

    @classmethod
    def save_caches(cls) -> None:
        # Copies: other threads add entries while they are written.
        cls._save(_MODELS_CACHE_FILE, dict(cls._models_cache))
        cls._save(_LATELY_USED_FILE, list(cls._lately_used))

    @classmethod
    def record_used(cls, model: str, provider: str) -> None:
        entry = {"model": model, "provider": provider, "ts": time.time()}
        cls._lately_used = [e for e in cls._lately_used if not (e.get("model") == model and e.get("provider") == provider)]
        cls._lately_used.insert(0, entry)
        cls._lately_used = cls._lately_used[:50]
        # Runs after every answer: the model lists have not changed.
        cls._save(_LATELY_USED_FILE, cls._lately_used)

    @classmethod
    def lately_used(cls) -> list[dict[str, Any]]:
        return list(cls._lately_used)


    @classmethod
    def is_ignored(cls, provider: Type[Any], ignored: Iterable[str] = ()) -> bool:
        ignored = _ignored_set(ignored)
        name = getattr(provider, "__name__", "")
        parent = provider.get_parent() if hasattr(provider, "get_parent") else name
        return name in ignored or parent in ignored

    @classmethod
    def all_providers(cls) -> list[Type[Any]]:
        """Load every provider known to ProviderLoader (names + extra APIs)."""
        from ..Provider import ProviderLoader

        providers: list[Type[Any]] = []
        seen: set[str] = set()
        for name in list(ProviderLoader.names) + list(ProviderLoader.extra):
            if name in ProviderLoader.ignored:
                continue
            try:
                provider: Any = ProviderLoader.from_name(name)
            except Exception as e:
                debug.log(f"ProviderRouter: could not load {name}: {e}")
                continue
            name = getattr(provider, "__name__", name)
            if not provider or name in seen or name in _SKIP_PROVIDERS:
                continue
            seen.add(name)
            providers.append(provider)
        return providers

    @classmethod
    def match_model(
        cls,
        provider: Type[Any],
        model: str,
        provider_models: Optional[Sequence[str]] = None,
    ) -> Optional[str]:
        """Return the provider's model id for *model*, or None if unsupported."""
        if not model:
            default: Optional[str] = getattr(provider, "default_model", None)
            if default:
                return default
            return provider_models[0] if provider_models else None

        models = list(provider_models or _static_models(provider))
        aliases = getattr(provider, "model_aliases", None) or getattr(
            provider, "models_aliases", None
        ) or {}
        alias = aliases.get(model)
        if alias is None:
            normalized = _normalize_model(model)
            for alias_key, alias_value in aliases.items():
                if _normalize_model(alias_key) == normalized:
                    alias = alias_value
                    break
        if alias is not None:
            targets = alias if isinstance(alias, list) else [alias]
            for target in targets:
                if target == "":
                    default = getattr(provider, "default_model", None)
                    if default:
                        return str(default)
                    continue
                if (
                    isinstance(target, str)
                    and target
                    and (not models or target in models)
                ):
                    return target
            # The alias names a model this provider does not advertise.  This
            # happens for media-only subclasses (e.g. image endpoints inherit
            # text aliases); fall through and match the requested id directly.

        if model in models:
            return model

        normalized = _normalize_model(model)
        matches = [
            candidate
            for candidate in models
            if _normalize_model(candidate) == normalized
        ]
        if len(matches) == 1:
            return matches[0]

        # Some gateways take a bare model name but list a vendor-qualified id
        # (or vice versa).  Only accept an unambiguous suffix match.
        suffix = [
            candidate
            for candidate in models
            if candidate.lower().endswith(model.lower())
            or model.lower().endswith(candidate.lower())
        ]
        if len(suffix) == 1:
            return suffix[0]
        return None

    @classmethod
    def _get_models_kwargs(cls, provider: Type[Any], api_key: Optional[str]) -> dict[str, Any]:
        method = provider.get_models
        parameters: Mapping[str, inspect.Parameter]
        try:
            parameters = inspect.signature(method).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_kwargs = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
        api_key_param = parameters.get("api_key")
        if accepts_kwargs or (
            api_key_param is not None
            and api_key_param.kind is not inspect.Parameter.POSITIONAL_ONLY
        ):
            return {"api_key": api_key}
        return {}

    @classmethod
    async def get_provider_models(
        cls,
        provider: Type[Any],
        api_key: Optional[str | dict[str, Any]] = None,
        timeout: float = DEFAULT_PROBE_TIMEOUT,
        refresh: bool = False,
    ) -> Union[tuple[str, ...], dict[str, dict[str, Any]]]:
        name = getattr(provider, "__name__", str(provider))
        static = tuple(_static_models(provider))
        status: ProviderAuthStatus = AuthManager.get_auth_status(provider, api_key)
        cache_key = (
            f"{name}:{'authenticated' if status.api_key else 'anonymous'}"
            if getattr(provider, "models_cache_by_auth", False)
            else name
        )
        models_needs_auth = bool(getattr(provider, "models_needs_auth", False))

        # Never probe a gateway we have no credentials for.  Static metadata
        # (including aliases/default_model) is still useful for matching.
        if models_needs_auth and not status.configured:
            cls._store_models(cache_key, static)
            return static

        async def _load() -> Union[tuple[str, ...], dict[str, dict[str, Any]]]:
            models: Union[tuple[str, ...], dict[str, dict[str, Any]]]
            try:
                method = provider.get_models
                kwargs = cls._get_models_kwargs(provider, status.api_key)
                if inspect.iscoroutinefunction(method):
                    result = await asyncio.wait_for(method(**kwargs), timeout=timeout)
                else:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(method, **kwargs), timeout=timeout
                    )
                if isinstance(result, dict):
                    models = {
                        model_id: {**entry, "id": model_id}
                        for model_id, entry in result.items()
                        if isinstance(model_id, str)
                        and model_id
                        and isinstance(entry, dict)
                    }
                else:
                    models = tuple(dict.fromkeys(_as_model_list(result)))
                cls._store_models(cache_key, models)
                cls.save_caches()
                return models
            except Exception as e:
                debug.log(f"ProviderRouter: model discovery failed for {name}: {e}")
                cls._store_models(cache_key, static, ttl=FAILURE_TTL)
                return static

        def _refresh_task() -> "asyncio.Task[Union[tuple[str, ...], dict[str, dict[str, Any]]]]":
            # Dedupe concurrent revalidations of the same key: N requests
            # past expiry (or with refresh=True) share one upstream fetch.
            task = cls._models_refresh_tasks.get(cache_key)
            if (
                task is None
                or task.done()
                # A task of another thread's event loop cannot be awaited here.
                or task.get_loop() is not asyncio.get_running_loop()
            ):
                task = asyncio.create_task(_load())
                cls._models_refresh_tasks[cache_key] = task

                def _forget(
                    done: "asyncio.Task[Union[tuple[str, ...], dict[str, dict[str, Any]]]]",
                    key: str = cache_key,
                ) -> None:
                    if cls._models_refresh_tasks.get(key) is done:
                        cls._models_refresh_tasks.pop(key, None)

                task.add_done_callback(_forget)
            return task

        cached = cls._models_cache.get(cache_key)
        if cached is not None:
            if refresh:
                # Explicit refresh: caller wants fresh data, await it.
                return await _refresh_task()
            fetched_at = cls._models_cache_time.get(cache_key)
            if fetched_at is None or (time.time() - fetched_at) >= MODELS_TTL:
                # Expired: serve stale now, revalidate once in background.
                _refresh_task()
            result: Union[tuple[str, ...], dict[str, dict[str, Any]]] = cached
            return result

        get_models = getattr(provider, "get_models", None)
        if not callable(get_models):
            cls._store_models(cache_key, static)
            return static

        return await _refresh_task()

    @classmethod
    async def _probe(
        cls,
        provider: Type[Any],
        model: str,
        api_key: Optional[str | dict[str, Any]],
        timeout: float,
    ) -> Optional[Tuple[Type[Any], str]]:
        try:
            models = await cls.get_provider_models(provider, api_key, timeout)
            alias = cls.match_model(provider, model,  list(models))
            if alias is None:
                return None
            if model and alias != model:
                aliases = getattr(provider, "model_aliases", None) or getattr(
                    provider, "models_aliases", None
                )
                aliases = dict(aliases) if aliases else {}
                aliases.setdefault(model, alias)
                provider.model_aliases = aliases
            return provider, alias
        except Exception as e:
            debug.log(
                f"ProviderRouter: skipping {getattr(provider, '__name__', provider)}: {e}"
            )
            return None

    @classmethod
    async def discover(
        cls,
        model: str,
        api_key: Optional[str | dict[str, Any]] = None,
        providers: Optional[Sequence[Type[Any]]] = None,
        exclude: Iterable[str] = (),
        ignored: Iterable[str] = (),
        broad: bool = False,
        timeout: float = DEFAULT_PROBE_TIMEOUT,
    ) -> list[Type[Any]]:
        """Find providers that expose *model* but are not in the static map.

        ``broad=False`` only checks providers that are either configured
        (API key / cached auth) or advertise a static model list.  ``broad``
        additionally lets free providers fetch their catalogue, which is the
        last-resort path for a model missing from the static map.
        """
        from ..Provider import ProviderLoader

        excluded = set(exclude or ())
        ignored_names = _ignored_set(ignored) | _ignored_set(ProviderLoader.ignored)
        candidates = providers if providers is not None else cls.all_providers()

        tasks = []
        for provider in candidates:
            if not getattr(provider, "working", False):
                continue
            name = getattr(provider, "__name__", "")
            if name in excluded or name in _SKIP_PROVIDERS:
                continue
            if cls.is_ignored(provider, ignored_names):
                continue

            status = AuthManager.get_auth_status(provider, api_key)
            static = _static_models(provider)
            if not broad:
                if getattr(provider, "needs_auth", False) and not status.configured:
                    continue
                if not status.configured and not static:
                    continue
            elif status.source == "unknown" and not static:
                # It would only raise MissingAuthError.
                continue
            tasks.append(cls._probe(provider, model, api_key, timeout))

        if not tasks:
            return []

        results = await asyncio.gather(*tasks, return_exceptions=True)
        found: list[Type[Any]] = []
        for result in results:
            if isinstance(result, tuple):
                found.append(result[0])
            elif isinstance(result, Exception):
                debug.log(f"ProviderRouter: discovery error: {result}")
        return found

    @classmethod
    def authed_providers(
        cls,
        api_key: Optional[str | dict[str, Any]] = None,
        providers: Optional[Sequence[Type[Any]]] = None,
    ) -> list[Type[Any]]:
        """Configured providers that can serve their default model (for auto)."""
        candidates = providers if providers is not None else cls.all_providers()
        from ..Provider import ProviderLoader

        ignored_names = _ignored_set(ProviderLoader.ignored)
        result = []
        for provider in candidates:
            if not getattr(provider, "working", False):
                continue
            if cls.is_ignored(provider, ignored_names):
                continue
            if _is_media_only(provider):
                continue
            default_model = getattr(provider, "default_model", None)
            if not isinstance(default_model, str) or not default_model:
                continue
            if AuthManager.get_auth_status(provider, api_key).configured:
                result.append(provider)
        return result

    @classmethod
    def _ranked_entries(
        cls,
        providers: Sequence[Type[Any]],
        model: str = "",
        has_tools: bool = False,
        api_key: Optional[str | dict[str, Any]] = None,
        ignored: Iterable[str] = (),
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Ranked candidate entries plus skipped ones, with reasons.

        Single source of truth for :meth:`rank` ordering and
        :meth:`explain` output, so the explanation can never drift from
        the order a request would actually try.
        """
        from ..Provider import ProviderLoader

        ignored_names = _ignored_set(ignored) | _ignored_set(ProviderLoader.ignored)
        unique: list[Type[Any]] = []
        skipped: list[dict[str, Any]] = []
        seen: set[str] = set()
        for provider in providers:
            name = getattr(provider, "__name__", str(provider))
            if not getattr(provider, "working", False):
                skipped.append(
                    {"provider": name, "status": "skipped",
                     "reasons": ["provider is marked not working"]}
                )
                continue
            if cls.is_ignored(provider, ignored_names):
                skipped.append(
                    {"provider": name, "status": "skipped",
                     "reasons": ["provider is on the ignored list"]}
                )
                continue
            if name in seen:
                skipped.append(
                    {"provider": name, "status": "skipped",
                     "reasons": ["duplicate candidate"]}
                )
                continue
            seen.add(name)
            unique.append(provider)

        if has_tools:
            native = [
                provider
                for provider in unique
                if getattr(provider, "supports_native_tools", False)
            ]
            if native:
                debug.log(
                    "ProviderRouter: prioritizing native tool providers: "
                    f"{[getattr(p, '__name__', str(p)) for p in native]}"
                )
            elif unique:
                debug.log(
                    "ProviderRouter: no native tool provider available; "
                    "falling back to the full candidate list"
                )

        entries: list[dict[str, Any]] = []
        for provider in unique:
            name = getattr(provider, "__name__", str(provider))
            status = AuthManager.get_auth_status(provider, api_key)
            breaker = ProviderCircuitBreaker.snapshot(name)
            health = ProviderHealth.stats(name)
            live = int(getattr(provider, "live", 0) or 0)
            needs_auth = bool(getattr(provider, "needs_auth", False))
            native_tools = bool(
                getattr(provider, "supports_native_tools", False)
            )
            # Same tuple rank() has always sorted by: availability, tool
            # support, coarse health bucket (0..10, so auth/active order
            # still matters between similarly healthy providers), auth
            # readiness, free-before-keyed, active-by-default, live count.
            score_tuple = (
                1 if breaker["available"] else 0,
                1 if has_tools and native_tools else 0,
                int(float(health["score"]) // 10),
                _AUTH_SCORES.get(status.source, 0),
                1 if not needs_auth else 0,
                1 if getattr(provider, "active_by_default", False) else 0,
                max(-10, min(live, 10)),
            )
            reasons: list[str] = []
            if breaker["available"]:
                reasons.append("circuit breaker closed (available now)")
            else:
                reasons.append(
                    "circuit breaker cooldown "
                    f"({breaker['cooldown_remaining_s']}s remaining, "
                    f"{breaker['consecutive_failures']} consecutive "
                    "failures) — tried only after available providers"
                )
            if health["measured"]:
                latency = health["latency_ms"]
                latency_text = (
                    f", EWMA latency {latency}ms" if latency is not None else ""
                )
                reasons.append(
                    f"health score {health['score']}/100 "
                    f"(success rate {round(float(health['success_rate']) * 100, 1)}% "
                    f"over {health['attempts']} attempts{latency_text})"
                )
            else:
                reasons.append(
                    "no health samples yet (neutral score "
                    f"{health['score']}/100)"
                )
            if status.configured:
                reasons.append(f"auth configured via {status.source}")
            elif status.source == "free":
                reasons.append("free provider, no auth needed")
            elif needs_auth:
                reasons.append(
                    "needs auth and none is configured "
                    "(may fail with MissingAuthError)"
                )
            else:
                reasons.append("no auth configured")
            if has_tools:
                reasons.append(
                    "supports native tools"
                    if native_tools
                    else "no native tool support"
                )
            entries.append(
                {
                    "provider_cls": provider,
                    "provider": name,
                    "score_tuple": score_tuple,
                    "reasons": reasons,
                    "health": health,
                    "circuit_breaker": breaker,
                    "auth_source": status.source,
                    "needs_auth": needs_auth,
                    "supports_native_tools": native_tools,
                    "live": live,
                }
            )

        # sorted() is stable, so providers with equal scores keep the order
        # supplied by the caller (model map order / discovery order).
        entries.sort(key=lambda entry: entry["score_tuple"], reverse=True)
        return entries, skipped

    @classmethod
    def rank(
        cls,
        providers: Sequence[Type[Any]],
        model: str = "",
        has_tools: bool = False,
        api_key: Optional[str | dict[str, Any]] = None,
        ignored: Iterable[str] = (),
    ) -> list[Type[Any]]:
        """Order providers by availability, tool support and auth readiness."""
        entries, _skipped = cls._ranked_entries(
            providers, model=model, has_tools=has_tools,
            api_key=api_key, ignored=ignored,
        )
        return [entry["provider_cls"] for entry in entries]

    @classmethod
    def explain(
        cls,
        providers: Sequence[Type[Any]],
        model: str = "",
        has_tools: bool = False,
        api_key: Optional[str | dict[str, Any]] = None,
        ignored: Iterable[str] = (),
        skipped: Optional[Sequence[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """JSON-serializable fallback chain for *providers*, with reasons.

        ``chain[0]`` is the provider a request tries first
        (``status="selected"``); the rest are fallbacks in try order.
        Providers filtered out before ranking (not working, ignored,
        duplicates, plus caller-supplied *skipped* such as load failures)
        are listed separately with why they were skipped.  Cooling-down
        providers stay in the chain, last, exactly as the retry provider
        would still try them after the available ones.
        """
        entries, filtered = cls._ranked_entries(
            providers, model=model, has_tools=has_tools,
            api_key=api_key, ignored=ignored,
        )
        chain: list[dict[str, Any]] = []
        for position, entry in enumerate(entries, start=1):
            chain.append(
                {
                    "position": position,
                    "provider": entry["provider"],
                    "status": "selected" if position == 1 else "fallback",
                    "reasons": entry["reasons"],
                    "health": entry["health"],
                    "circuit_breaker": entry["circuit_breaker"],
                    "auth_source": entry["auth_source"],
                    "needs_auth": entry["needs_auth"],
                    "supports_native_tools": entry["supports_native_tools"],
                    "live": entry["live"],
                }
            )
        all_skipped = list(skipped or ()) + filtered
        if chain:
            summary = (
                f"{chain[0]['provider']} is tried first; "
                f"{len(chain) - 1} fallback(s) follow in order"
                + (f"; {len(all_skipped)} candidate(s) skipped" if all_skipped else "")
                + "."
            )
        else:
            summary = "No usable provider candidate for this model."
        return {
            "model": model,
            "chain": chain,
            "skipped": all_skipped,
            "summary": summary,
        }

    @classmethod
    def fallback_chain(
        cls,
        model: str = "auto",
        has_tools: bool = False,
        api_key: Optional[str | dict[str, Any]] = None,
        ignored: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Explain the static fallback chain for *model* (no network I/O).

        Candidates come from the generated model map (the same static
        list AnyProvider starts from), resolved through model aliases;
        ``auto``/``default``/empty use the default provider set.  Live
        catalogue discovery at request time may append further providers,
        which is noted in the result instead of probing here.
        """
        from ..Provider import ProviderLoader
        from .any_model_map import model_aliases, model_map

        requested = model or "auto"
        resolved = requested
        if resolved in ("default",):
            resolved = "auto"
        alias_target = model_aliases.get(resolved)
        if resolved not in model_map and isinstance(alias_target, str):
            resolved = alias_target
        result: dict[str, Any] = {
            "object": "fallback_chain",
            "model": requested,
            "resolved_model": resolved,
            "found": resolved in model_map,
            "discovery": (
                "static model map only; request-time catalogue discovery "
                "may append more providers"
            ),
        }
        if resolved not in model_map:
            result.update(
                chain=[],
                skipped=[],
                summary=(
                    f"Model {requested!r} is not in the static model map; "
                    "a request may still find providers via live discovery."
                ),
            )
            return result

        providers: list[Type[Any]] = []
        provider_models: dict[str, Any] = {}
        load_skipped: list[dict[str, Any]] = []
        for provider_name, provider_model in model_map[resolved].items():
            try:
                provider: Any = ProviderLoader.from_name(provider_name)
                if provider is None:
                    raise ImportError("provider loader returned None")
            except Exception as e:
                load_skipped.append(
                    {
                        "provider": provider_name,
                        "status": "skipped",
                        "reasons": [f"provider could not be loaded: {e}"],
                    }
                )
                continue
            providers.append(provider)
            provider_models[getattr(provider, "__name__", provider_name)] = (
                provider_model
            )
        explained = cls.explain(
            providers, model=resolved, has_tools=has_tools,
            api_key=api_key, ignored=ignored, skipped=load_skipped,
        )
        for entry in explained["chain"]:
            entry["provider_model"] = provider_models.get(entry["provider"], "")
        result.update(explained)
        result["model"] = requested
        return result

ProviderRouter.load_caches()
