"""Reusable reverse proxy for locally running OpenAI-compatible gateways.

Several local AI tools (OmniRoute, Ollama, LM Studio, llama.cpp, ...) expose an
HTTP API on localhost. Proxying them through the g4f API lets a browser reach
them on the same origin (and port) as g4f itself, which avoids CORS setup and
mixed-content problems:

    /<prefix>/v1/models  ->  http://localhost:<port>/v1/models

Only the configured local instance is proxied; arbitrary target URLs are never
accepted, so the route cannot be used as an open proxy.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any, AsyncIterator, Callable, Iterable, Optional
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import aiohttp
from yarl import URL
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .sandbox_apps import ensure_app_running, is_starting, starting_response

logger = logging.getLogger(__name__)

_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]
_MAX_BODY_SIZE = 64 * 1024 * 1024  # 64 MB
_CHUNK_SIZE = 64 * 1024
_DROP_REQUEST_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "g4f-api-key",
}
#: Handshake headers aiohttp generates itself; forwarding them would conflict.
_DROP_WEBSOCKET_HEADERS = {
    "sec-websocket-key",
    "sec-websocket-version",
    "sec-websocket-extensions",
    "sec-websocket-protocol",
    "sec-websocket-accept",
}
_DROP_RESPONSE_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    # The g4f CORS middleware owns these for the browser-facing response.
    "access-control-allow-origin",
    "access-control-allow-methods",
    "access-control-allow-headers",
    "access-control-expose-headers",
    "access-control-allow-credentials",
    # Re-added from getall() below so multiple Set-Cookie headers survive.
    "set-cookie",
}


def _encoded_path(scope: Any, path: str, prefix: str = "") -> str:
    """Return *path* as the client sent it: "a%2Fb", "%3F" and "%23" matter."""
    raw = (scope.get("raw_path") or b"").decode("latin-1").split("?", 1)[0]
    for start in (f"{prefix}/", "/"):
        if raw.startswith(start) and unquote(raw[len(start) :]) == path:
            return raw[len(start) :]
    return quote(path, safe="/:@!$&'()*+,;=~")


def raw_query(scope: Any) -> str:
    """Return the query as the client sent it.

    Starlette rebuilds ``request.url`` from the decoded path, so a "%3F" or
    "%23" in the path ends up in (or cuts off) ``request.url.query``.
    """
    return (scope.get("query_string") or b"").decode("latin-1")


def websocket_url(root_url: str, path: str, query: str = "") -> str:
    """Turn an HTTP root URL plus path into the matching WebSocket URL."""
    parsed = urlsplit(root_url)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    base = parsed.path.rstrip("/")
    target = f"{base}/{path.lstrip('/')}" if path else (base or "/")
    return urlunsplit((scheme, parsed.netloc, target, query, ""))


def env_root_url(
    base_url_var: str,
    host_var: str,
    port_var: str,
    default_host: str,
    default_port: str,
    strip_v1: bool = True,
) -> str:
    """Build a gateway root URL from ``<base_url_var>`` or host/port variables.

    ``<base_url_var>`` wins when set. A trailing ``/v1`` is stripped from it
    (unless ``strip_v1`` is false) because the proxy forwards the full path
    itself, so the prefix must not be baked into the target.
    """
    base_url = os.environ.get(base_url_var)
    if base_url:
        parsed = urlsplit(base_url)
        path = parsed.path.rstrip("/")
        if strip_v1 and path.endswith("/v1"):
            path = path[:-3]
        return urlunsplit(
            (parsed.scheme or "http", parsed.netloc, path, "", "")
        ).rstrip("/")
    host = os.environ.get(host_var) or default_host
    port = os.environ.get(port_var) or default_port
    return f"http://{host}:{port}"


class LocalGatewayProxy:
    """Forward ``/<prefix>/*`` requests to a local gateway instance."""

    def __init__(
        self,
        prefix: str,
        root_url: Callable[[], str],
        label: Optional[str] = None,
        target_prefix: str = "",
        app: Optional[str] = None,
    ) -> None:
        # An empty prefix means "serve the target at the root of this server":
        # used by the host-based router (see g4f/api/domain_router.py), which
        # forwards requests itself and only needs forward()/target_prefix.
        self.prefix = "/" + prefix.strip("/") if prefix.strip("/") else ""
        self.root_url = root_url
        self.label = label or prefix.strip("/")
        #: Name of the sandbox app behind this proxy, used to install and start
        #: it on demand (see g4f/api/sandbox_apps.py). ``None`` disables that.
        self.app = app
        #: Path the target serves the same content under. Empty means the
        #: target's root corresponds to the proxy prefix.
        self.target_prefix = "/" + target_prefix.strip("/") if target_prefix.strip("/") else ""

    def _rewrite_location(self, location: str, root_url: str) -> str:
        """Keep redirects inside the proxy prefix."""
        if not self.prefix:
            # Root-mounted proxy: the target's own paths are already correct.
            return location
        if location == self.prefix or location.startswith((f"{self.prefix}/", f"{self.prefix}?")):
            return location
        if location.startswith("/"):
            return f"{self.prefix}{location}"
        parsed = urlsplit(location)
        root = urlsplit(root_url)
        if parsed.scheme in ("http", "https") and parsed.netloc == root.netloc:
            path = parsed.path or "/"
            return urlunsplit(
                ("", "", f"{self.prefix}{path}", parsed.query, parsed.fragment)
            )
        return location

    async def forward(self, request: Request, path: str, retry: bool = True) -> Response:
        root_url = self.root_url()
        encoded_path = _encoded_path(request.scope, path, self.prefix)
        target_path = f"{self.target_prefix}/{encoded_path}" if path else (self.target_prefix or "")
        target_url = f"{root_url}{target_path}" if target_path else f"{root_url}/"
        query = raw_query(request.scope)
        if query:
            target_url = f"{target_url}?{query}"

        body = await request.body()
        if len(body) > _MAX_BODY_SIZE:
            return JSONResponse(
                {"error": {"message": "Request body too large"}},
                status_code=413,
            )

        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in _DROP_REQUEST_HEADERS
        }
        # Standard reverse-proxy headers: the target may need the origin the
        # browser actually used, e.g. to build share links that stay reachable.
        headers["x-forwarded-host"] = request.headers.get("host", "")
        headers["x-forwarded-proto"] = request.url.scheme
        timeout = aiohttp.ClientTimeout(total=None, connect=5, sock_read=None)
        session = aiohttp.ClientSession(timeout=timeout, auto_decompress=False)
        try:
            upstream = await session.request(
                request.method,
                URL(target_url, encoded=True),
                headers=headers,
                data=body if body else None,
                allow_redirects=False,
                # Without them the client gets compressed answers that it did
                # not ask for.
                skip_auto_headers=("Accept", "Accept-Encoding", "Content-Type", "User-Agent"),
            )
        except (aiohttp.ClientError, OSError) as e:
            await session.close()
            logger.warning("%s proxy: %s is not reachable: %s", self.label, root_url, e)
            if self.app and retry and await ensure_app_running(
                self.app, self.label, self.root_url
            ):
                # The app came up while we waited: serve the request after all.
                return await self.forward(request, path, retry=False)
            if self.app and is_starting(self.app):
                return starting_response(self.app, self.label)
            return JSONResponse(
                {
                    "error": {
                        "message": f"{self.label} is not running at {root_url}",
                        "type": f"{self.label.lower()}_unavailable",
                        "detail": str(e),
                    }
                },
                status_code=502,
            )
        except BaseException:  # Also when the client has left.
            await session.close()
            raise

        response_headers = {
            key: value
            for key, value in upstream.headers.items()
            if key.lower() not in _DROP_RESPONSE_HEADERS
        }
        if "location" in upstream.headers:
            # Header names are case-insensitive; drop any original spelling
            # before adding the rewritten Location.
            response_headers = {
                key: value
                for key, value in response_headers.items()
                if key.lower() != "location"
            }
            response_headers["location"] = self._rewrite_location(
                upstream.headers["location"], root_url
            )

        async def stream_response() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.content.iter_chunked(_CHUNK_SIZE):
                    yield chunk
            finally:
                upstream.release()
                await session.close()

        response = StreamingResponse(
            stream_response(),
            status_code=upstream.status,
            headers=response_headers,
        )
        for cookie in upstream.headers.getall("Set-Cookie", []):
            response.raw_headers.append((b"set-cookie", cookie.encode("latin-1")))
        return response

    async def forward_websocket(self, websocket: WebSocket, path: str, retry: bool = True) -> None:
        """Relay a WebSocket connection to the gateway's matching endpoint."""
        root_url = self.root_url()
        encoded_path = _encoded_path(websocket.scope, path, self.prefix)
        target_path = f"{self.target_prefix}/{encoded_path}" if path else (self.target_prefix or "")
        target_url = websocket_url(root_url, target_path, raw_query(websocket.scope))

        subprotocols = [
            value.strip()
            for value in websocket.headers.get("sec-websocket-protocol", "").split(",")
            if value.strip()
        ]
        # Carry the browser's credentials (cookies, Authorization) to the
        # target, the same way the HTTP path does; the handshake headers
        # themselves are generated by aiohttp.
        headers = {
            key: value
            for key, value in websocket.headers.items()
            if key.lower() not in _DROP_REQUEST_HEADERS
            and key.lower() not in _DROP_WEBSOCKET_HEADERS
        }
        headers["x-forwarded-host"] = websocket.headers.get("host", "")
        headers["x-forwarded-proto"] = "wss" if websocket.url.scheme == "wss" else "ws"
        session = aiohttp.ClientSession()
        try:
            upstream = await session.ws_connect(
                URL(target_url, encoded=True),
                max_msg_size=0,
                protocols=subprotocols or (),
                headers=headers,
            )
        except (aiohttp.ClientError, OSError) as e:
            logger.warning("%s proxy: %s is not reachable: %s", self.label, target_url, e)
            await session.close()
            if self.app and retry:
                # Start the app and give it a moment, then retry the handshake
                # once; a browser that reconnects after the "starting" close
                # finds the app up.
                if await ensure_app_running(self.app, self.label, self.root_url):
                    await self.forward_websocket(websocket, path, retry=False)
                    return
            # Accept first: a close frame can only follow a completed handshake.
            await websocket.accept()
            await websocket.close(code=1011)
            return
        except Exception:
            await session.close()
            raise
        # Echo the subprotocol the target picked, not the one the browser
        # offered first, so both ends agree on the framing.
        await websocket.accept(subprotocol=upstream.protocol or None)

        async def browser_to_upstream() -> None:
            try:
                while True:
                    message = await websocket.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    data = message.get("bytes")
                    if data is not None:
                        await upstream.send_bytes(data)
                        continue
                    text = message.get("text")
                    if text is not None:
                        await upstream.send_str(text)
            except (WebSocketDisconnect, RuntimeError):
                pass

        async def upstream_to_browser() -> None:
            try:
                async for message in upstream:
                    if message.type == aiohttp.WSMsgType.TEXT:
                        await websocket.send_text(message.data)
                    elif message.type == aiohttp.WSMsgType.BINARY:
                        await websocket.send_bytes(message.data)
                    elif message.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        break
            except (WebSocketDisconnect, RuntimeError):
                pass

        tasks = [
            asyncio.create_task(browser_to_upstream()),
            asyncio.create_task(upstream_to_browser()),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await upstream.close()
            await session.close()
        # The browser gets the reason of the target: without a close frame it
        # sees a broken connection.
        code = upstream.close_code
        try:
            await websocket.close(code if code and (code == 1000 or 3000 <= code < 5000) else 1000)
        except (RuntimeError, WebSocketDisconnect, OSError):  # The browser has closed it.
            pass

    def register(self, app: FastAPI) -> None:
        """Register ``<prefix>`` and ``<prefix>/{path}`` on ``app``."""
        prefix = self.prefix

        @app.api_route(prefix, methods=_METHODS, include_in_schema=False)
        async def gateway_root(request: Request) -> Response:
            return await self.forward(request, "")

        @app.api_route(
            f"{prefix}/{{path:path}}", methods=_METHODS, include_in_schema=False
        )
        async def gateway_path(path: str, request: Request) -> Response:
            return await self.forward(request, path)

    def register_extra_routes(
        self,
        app: FastAPI,
        routes: Iterable[tuple[str, Iterable[str], str]],
    ) -> None:
        """Register gateway web-UI routes that live outside the prefix.

        ``routes`` holds ``(route_path, methods, target_path)`` tuples; the
        target path is forwarded relative to the gateway root. Used for the
        OmniRoute dashboard, whose assets are requested from ``/``. Path
        parameters in ``route_path`` (e.g. ``{path:path}``) are substituted
        into ``target_path``.
        """
        for route_path, methods, target_path in routes:

            def make_handler(target: str) -> Callable[[Request], Any]:
                async def handler(request: Request) -> Response:
                    path = target
                    for name, value in request.path_params.items():
                        path = path.replace(f"{{{name}}}", str(value))
                    return await self.forward(request, path)

                return handler

            app.api_route(
                route_path,
                methods=list(methods),
                include_in_schema=False,
            )(make_handler(target_path))