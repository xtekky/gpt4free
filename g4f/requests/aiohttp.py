from __future__ import annotations

import json
import asyncio
import os
import ssl
import weakref
from pathlib import Path
from urllib.parse import urlparse

from aiohttp import (
    ClientSession,
    ClientResponse,
    ClientTimeout,
    BaseConnector,
    TCPConnector,
    FormData as FormData,
    TraceConfig,
)
from typing import AsyncIterator, Any, Callable, Optional, Union, cast

from .defaults import DEFAULT_HEADERS, has_brotli
from .tracking import start_request
from .pass_hop import add_pass_hop
from ..errors import MissingRequirementsError

_loop_connectors: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[Optional[str], TCPConnector]
] = weakref.WeakKeyDictionary()

_ssl_contexts: dict[str, ssl.SSLContext] = {}

#: Environment variables checked for a custom CA bundle, in order.
CA_BUNDLE_ENV_VARS = ("G4F_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")


def resolve_ca_bundle(ca_bundle: Optional[str] = None) -> Optional[str]:
    """Return the custom CA bundle path to use, or None for system roots.

    An explicit ``ca_bundle`` wins; otherwise ``G4F_CA_BUNDLE``,
    ``SSL_CERT_FILE`` and ``REQUESTS_CA_BUNDLE`` are checked in that order.
    Empty values count as unset.
    """
    candidates = [ca_bundle]
    candidates.extend(os.environ.get(name) for name in CA_BUNDLE_ENV_VARS)
    for candidate in candidates:
        if candidate and str(candidate).strip():
            return str(candidate).strip()
    return None


def get_ssl_context(ca_bundle: Optional[str] = None) -> Optional[ssl.SSLContext]:
    """Build (and cache) an SSL context trusting the given CA bundle.

    Returns None when no custom bundle is configured, meaning aiohttp's
    default verification against the system roots applies. A configured
    bundle replaces the system roots, matching ``requests``/curl
    ``--cacert`` semantics, so pass a complete bundle.
    """
    bundle = resolve_ca_bundle(ca_bundle)
    if bundle is None:
        return None
    context = _ssl_contexts.get(bundle)
    if context is None:
        if not Path(bundle).is_file():
            raise ValueError(f"CA bundle not found: {bundle}")
        context = ssl.create_default_context(cafile=bundle)
        _ssl_contexts[bundle] = context
    return context


async def _on_request_start(session: ClientSession, trace_config_ctx: Any, params: Any) -> None:
    # aiohttp builds the request from this same headers object afterwards.
    add_pass_hop(params.url, params.headers)
    trace_config_ctx.tracker = start_request(
        params.method, params.url, params.headers
    )


async def _on_request_end(session: ClientSession, trace_config_ctx: Any, params: Any) -> None:
    tracker = getattr(trace_config_ctx, "tracker", None)
    if tracker is not None:
        response = params.response
        tracker.finish(
            status=response.status,
            headers=response.headers,
            url=response.url,
        )


async def _on_request_headers_sent(session: ClientSession, trace_config_ctx: Any, params: Any) -> None:
    tracker = getattr(trace_config_ctx, "tracker", None)
    if tracker is not None:
        tracker.headers = dict(params.headers)


async def _on_request_chunk_sent(session: ClientSession, trace_config_ctx: Any, params: Any) -> None:
    tracker = getattr(trace_config_ctx, "tracker", None)
    if tracker is not None:
        content_type = next((str(value) for key, value in tracker.headers.items()
                             if key.lower() == "content-type"), "")
        if not content_type.lower().startswith(("multipart/", "application/octet-stream")):
            tracker.add_body_chunk(params.chunk)


async def _on_request_exception(session: ClientSession, trace_config_ctx: Any, params: Any) -> None:
    tracker = getattr(trace_config_ctx, "tracker", None)
    if tracker is not None:
        tracker.finish(error=params.exception)


def _outgoing_trace_config() -> TraceConfig:
    trace_config = TraceConfig()
    trace_config.on_request_start.append(_on_request_start)
    trace_config.on_request_headers_sent.append(_on_request_headers_sent)
    trace_config.on_request_chunk_sent.append(_on_request_chunk_sent)
    trace_config.on_request_end.append(_on_request_end)
    trace_config.on_request_exception.append(_on_request_exception)
    return trace_config


def get_shared_connector(ca_bundle: Optional[str] = None) -> Optional[TCPConnector]:
    """Retrieve or create a loop-bound TCPConnector with keep-alive and DNS caching.

    Connectors are shared per event loop and per CA bundle, so sessions
    using a custom bundle never reuse connections verified against
    different roots.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    bundle = resolve_ca_bundle(ca_bundle)
    connectors = _loop_connectors.setdefault(loop, {})
    connector = connectors.get(bundle)
    if connector is None or connector.closed:
        ssl_context = get_ssl_context(bundle)
        connector = TCPConnector(
            limit=100,
            limit_per_host=20,
            keepalive_timeout=30,
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
            ssl=ssl_context if ssl_context is not None else True,
        )
        connectors[bundle] = connector
    return connector


async def close_shared_connectors() -> None:
    """Close all open shared connectors."""
    for connectors in list(_loop_connectors.values()):
        for connector in list(connectors.values()):
            if not connector.closed:
                await connector.close()
    _loop_connectors.clear()


class HttpProxyConnector(TCPConnector):
    """TCPConnector routing every request through an http(s) proxy.

    aiohttp supports http(s) proxies natively, but only per request
    (``session.get(url, proxy=...)``). Injecting the proxy into the
    request here, before the connection pool key is computed, gives
    connector-level proxying like ``aiohttp_socks.ProxyConnector``
    without needing that extra package. A proxy passed explicitly on a
    request still takes precedence. Credentials in the proxy URL are
    turned into the ``Proxy-Authorization`` header by aiohttp itself.
    """

    def __init__(self, proxy: str, **kwargs: Any) -> None:
        from yarl import URL

        self._proxy_url = URL(proxy)
        super().__init__(**kwargs)

    async def connect(self, req: Any, traces: Any, timeout: Any) -> Any:
        if req.proxy is None:
            req.update_proxy(self._proxy_url, None, None)
        return await super().connect(req, traces, timeout)


# Bound here: inside StreamResponse the name "json" is also its method.
_json_loads: Callable[[str], Any] = json.loads


class StreamResponse(ClientResponse):
    async def iter_lines(self) -> AsyncIterator[bytes]:
        async for line in self.content:
            yield line.rstrip(b"\r\n")

    async def iter_content(self) -> AsyncIterator[bytes]:
        async for chunk in self.content.iter_any():
            yield chunk

    async def json(
        self,
        *,
        encoding: Optional[str] = None,
        loads: Callable[[str], Any] = _json_loads,
        content_type: Optional[str] = None,
    ) -> Any:
        return await super().json(
            encoding=encoding, loads=loads, content_type=content_type
        )

    async def sse(self) -> AsyncIterator[dict[str, Any]]:
        """Asynchronously iterate over the Server-Sent Events of the response."""
        async for line in self.content:
            if line.startswith(b"data:"):  # The space after it is optional.
                chunk = line[5:].strip()
                if chunk.startswith(b"[DONE]"):
                    break
                try:
                    yield json.loads(chunk)
                except json.JSONDecodeError:
                    continue


class StreamSession:
    def __init__(
        self,
        headers: Any = None,
        timeout: Union[float, tuple[float, float], None] = 0,
        connector: Optional[BaseConnector] = None,
        proxy: Optional[str] = None,
        proxies: Any = None,
        ca_bundle: Optional[str] = None,
        impersonate: Any = None,
        connector_owner: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        if proxies is None:
            proxies = {}
        if headers is None:
            headers = {}
        if impersonate:
            headers = {**DEFAULT_HEADERS, **headers}
        if not has_brotli and "br" in headers.get("accept-encoding", ""):
            headers = {**headers, "accept-encoding": "gzip, deflate"}
        client_timeout: Optional[ClientTimeout]
        if isinstance(timeout, tuple):
            # (connect, read) like in requests and curl_cffi, not a total time.
            client_timeout = ClientTimeout(sock_connect=timeout[0], sock_read=timeout[1])
        elif timeout is not None:
            client_timeout = ClientTimeout(timeout)
        else:
            client_timeout = None
        if proxy is None:
            proxy = proxies.get("all", proxies.get("https"))

        actual_connector = get_connector(connector, proxy, ca_bundle=ca_bundle)
        if actual_connector is None and not proxy:
            actual_connector = get_shared_connector(ca_bundle)
            if connector_owner is None and actual_connector is not None:
                connector_owner = False
        if connector_owner is None:
            connector_owner = True

        trace_configs = list(kwargs.pop("trace_configs", None) or [])
        trace_configs.append(_outgoing_trace_config())

        self.inner = ClientSession(
            **kwargs,
            timeout=client_timeout,
            response_class=StreamResponse,
            connector=actual_connector,
            connector_owner=connector_owner,
            headers=headers,
            trace_configs=trace_configs,
        )

    async def __aenter__(self) -> ClientSession:
        return self.inner

    async def __aexit__(self, *args: Any, **kwargs: Any) -> None:
        await self.inner.close()


def get_connector(
    connector: Optional[BaseConnector] = None,
    proxy: Optional[str] = None,
    rdns: bool = False,
    ca_bundle: Optional[str] = None,
) -> Optional[BaseConnector]:
    """Return a connector for ``proxy`` and/or a custom CA bundle.

    http/https proxies use aiohttp's native proxy support via
    :class:`HttpProxyConnector`, no extra package needed. Only
    socks4/socks5 (incl. ``socks5h://`` for remote DNS) still require
    ``aiohttp_socks``. A caller-supplied ``connector`` is returned
    unchanged, as before.
    """
    if connector:
        return connector
    ssl_context = get_ssl_context(ca_bundle)
    ssl_arg = ssl_context if ssl_context is not None else True
    if not proxy:
        if ssl_context is not None:
            return TCPConnector(ssl=ssl_context)
        return None
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    scheme = urlparse(proxy).scheme.lower()
    if scheme in ("http", "https"):
        return HttpProxyConnector(proxy, ssl=ssl_arg)
    if scheme in ("socks4", "socks5", "socks5h"):
        try:
            from aiohttp_socks import ProxyConnector
        except ImportError:
            raise MissingRequirementsError(
                'Install "aiohttp_socks" package for SOCKS proxy support'
            )
        if scheme == "socks5h":
            proxy = "socks5://" + proxy.split("://", 1)[1]
            rdns = True
        return cast(BaseConnector, ProxyConnector.from_url(proxy, rdns=rdns, ssl=ssl_arg))
    raise ValueError(f"Unsupported proxy scheme: {scheme}")
