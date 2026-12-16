"""One WebSocket for the chat UI's backend API (``/backend-api/v2/ws``).

The chat makes many small backend-api requests (version, models, providers,
quota, ...) and streams conversations, each with its login/credit headers
(x-user, x-secret, authorization). Over this socket it sends those headers
once, in a ``hello``, and gets the server version back; every later request
is multiplexed over the same connection and served in-process by this app,
so each request skips the HTTP round trip, the CORS preflight and the edge
rate limits of a proxy in front of the server.

Protocol (JSON text frames):

client → server
  {"type": "hello", "headers": {...}}                       first message
  {"type": "request", "id": "1", "method": "POST",
   "path": "/backend-api/v2/conversation?x=1",
   "headers": {...}, "body": "..." | "body_b64": "..."}
  {"type": "cancel", "id": "1"}
  {"type": "ping"}

server → client
  {"type": "hello", "version": {...}, "user": "..."}
  {"type": "response", "id": "1", "status": 200, "headers": {...}}
  {"type": "data", "id": "1", "data": "..."}         text bodies
  {"type": "data", "id": "1", "data_b64": "..."}     binary bodies
  {"type": "end", "id": "1"}
  {"type": "error", "id": "1", "message": "..."}     (id absent: fatal;
                                    "retry": true: never ran, resend it)
  {"type": "pong"}

The hello's x-secret is checked once (demo mode, as for HTTP requests);
requests on the socket then carry an internal trust header instead.
"""
from __future__ import annotations

import asyncio
import base64
import codecs
import json
import logging
from typing import Any, Awaitable, Callable, Dict, Literal, Optional, cast, overload

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from ..config import AppConfig, INTERNAL_TRUST_HEADER, INTERNAL_TRUST_TOKEN

logger = logging.getLogger(__name__)

ROUTE = "/backend-api/v2/ws"
ALLOWED_PREFIX = "/backend-api/"
# Non-backend-api paths that are also callable over the socket, e.g. the
# MCP JSON-RPC endpoint (POST /mcp) so browser MCP clients share the socket.
ALLOWED_EXACT = {"/mcp"}
HELLO_TIMEOUT = 30
MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_PARALLEL_REQUESTS = 32
# Headers the socket never forwards from the client: they describe the
# WebSocket connection itself, or are reserved for the server.
_DROPPED_HEADERS = {
    "host", "connection", "upgrade", "content-length", "transfer-encoding",
    # Bodies go out as WebSocket frames, which nothing would decompress.
    "accept-encoding",
    "sec-websocket-key", "sec-websocket-version", "sec-websocket-extensions",
    "sec-websocket-protocol", INTERNAL_TRUST_HEADER,
}
_TEXT_TYPES = ("text/", "application/json", "application/javascript", "application/xml",
               "application/x-ndjson", "+json", "+xml")


def _clean_headers(headers: Any) -> Dict[str, str]:
    if not isinstance(headers, dict):
        return {}
    cleaned = {}
    for key, value in headers.items():
        if not isinstance(key, str) or value is None:
            continue
        name = key.strip().lower()
        if not name or name in _DROPPED_HEADERS:
            continue
        cleaned[name] = str(value)
    return cleaned


def _is_text(content_type: str) -> bool:
    content_type = (content_type or "").lower()
    return any(marker in content_type for marker in _TEXT_TYPES)


def _validate_hello_secret(headers: Dict[str, str]) -> bool:
    """Demo mode checks the x-secret once, here, like the HTTP route does."""
    if not AppConfig.demo:
        return True
    try:
        from ..gui.server import backend_api
    except ImportError:
        return True
    validator = getattr(backend_api, "secret_validator", None)
    if validator is None:  # no crypto support: HTTP does not check either
        return True
    secret = headers.get("x-secret") or headers.get("x_secret")
    return bool(secret) and bool(validator(secret))


class _Connection:
    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        # Starlette puts the ASGI app in the scope; its type is untyped there.
        self.app = cast(
            Callable[[Dict[str, Any], Callable[[], Awaitable[Dict[str, Any]]],
                      Callable[[Dict[str, Any]], Awaitable[None]]], Awaitable[None]],
            websocket.scope.get("app"),
        )
        self.session_headers: Dict[str, str] = {}
        self.tasks: Dict[str, asyncio.Task[Any]] = {}
        self.send_lock = asyncio.Lock()

    async def send(self, message: dict[str, Any]) -> None:
        async with self.send_lock:
            await self.websocket.send_text(json.dumps(message, ensure_ascii=False))

    def _scope(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> dict[str, Any]:
        path, _, query = path.partition("?")
        ws_scope = self.websocket.scope
        merged = {**self.session_headers, **headers}
        host = dict(self.websocket.headers).get("host")
        if host:
            merged["host"] = host
        merged["content-length"] = str(len(body))
        merged[INTERNAL_TRUST_HEADER] = INTERNAL_TRUST_TOKEN
        return {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": method,
            "scheme": "https" if ws_scope.get("scheme") == "wss" else "http",
            "path": path,
            "raw_path": path.encode("latin-1", "replace"),
            "query_string": query.encode("latin-1", "replace"),
            "root_path": "",
            "headers": [(k.encode("latin-1", "replace"), v.encode("latin-1", "replace"))
                        for k, v in merged.items()],
            "client": ws_scope.get("client"),
            "server": ws_scope.get("server"),
        }

    @overload
    async def call(self, request_id: Optional[str], method: str, path: str,
                   headers: Dict[str, str], body: bytes, collect: Literal[False] = False) -> None: ...
    @overload
    async def call(self, request_id: Optional[str], method: str, path: str,
                   headers: Dict[str, str], body: bytes, collect: Literal[True]) -> tuple[int, bytes]: ...
    async def call(self, request_id: Optional[str], method: str, path: str,
                   headers: Dict[str, str], body: bytes, collect: bool = False) -> Any:
        """Run one request through the app. Streams it to the client, or
        with ``collect`` returns (status, body) instead."""
        scope = self._scope(method, path, headers, body)
        disconnected = asyncio.Event()
        body_sent = False
        state: dict[str, Any] = {"status": 500, "decoder": None, "chunks": []}

        async def receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            kind = message["type"]
            if kind == "http.response.start":
                state["status"] = message["status"]
                response_headers = {}
                for key, value in message.get("headers", []):
                    response_headers[key.decode("latin-1").lower()] = value.decode("latin-1")
                if _is_text(response_headers.get("content-type", "")):
                    state["decoder"] = codecs.getincrementaldecoder("utf-8")(errors="replace")
                if not collect:
                    await self.send({"type": "response", "id": request_id,
                                     "status": message["status"], "headers": response_headers})
            elif kind == "http.response.body":
                chunk = message.get("body", b"")
                if collect:
                    state["chunks"].append(chunk)
                elif chunk:
                    decoder = state["decoder"]
                    if decoder is not None:
                        text = decoder.decode(chunk)
                        if text:
                            await self.send({"type": "data", "id": request_id, "data": text})
                    else:
                        await self.send({"type": "data", "id": request_id,
                                         "data_b64": base64.b64encode(chunk).decode()})
                if not message.get("more_body", False) and not collect:
                    decoder = state["decoder"]
                    tail = decoder.decode(b"", final=True) if decoder is not None else ""
                    if tail:
                        await self.send({"type": "data", "id": request_id, "data": tail})

        try:
            await self.app(scope, receive, send)
        finally:
            disconnected.set()
        if collect:
            return state["status"], b"".join(state["chunks"])
        await self.send({"type": "end", "id": request_id})
        return None

    async def hello(self, message: dict[str, Any]) -> bool:
        headers = _clean_headers(message.get("headers"))
        if not _validate_hello_secret(headers):
            await self.send({"type": "error", "message": "Invalid or missing secret"})
            await self.websocket.close(code=1008)
            return False
        # The secret was single-use proof; later requests carry the trust header.
        headers.pop("x-secret", None)
        headers.pop("x_secret", None)
        # Headers of the handshake itself win: a proxy in front of the server
        # (g4f.space) sets the caller's identity (x-user, tier, API key) there,
        # which the client's hello must not override.
        handshake = _clean_headers(dict(self.websocket.headers))
        self.session_headers = {**headers, **handshake}
        version: Any = None
        try:
            status, body = await self.call(None, "GET", "/backend-api/v2/version?cache=true",
                                           {}, b"", collect=True)
            if status == 200:
                version = json.loads(body)
        except Exception as error:  # the hello still works without a version
            logger.debug("backend ws: version lookup failed: %s", error)
        await self.send({"type": "hello", "version": version,
                         "user": self.session_headers.get("x-user")})
        return True

    async def run_request(self, message: dict[str, Any]) -> None:
        request_id = str(message.get("id", ""))
        try:
            method = str(message.get("method") or "GET").upper()
            path = str(message.get("path") or "")
            route_path = path.split("?", 1)[0]
            if route_path == ROUTE or (
                not path.startswith(ALLOWED_PREFIX) and route_path not in ALLOWED_EXACT
            ):
                raise ValueError(f"path not allowed on the backend socket: {path}")
            if "body_b64" in message:
                body = base64.b64decode(message["body_b64"] or "")
            else:
                body = str(message.get("body") or "").encode("utf-8")
            if len(body) > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            await self.call(request_id, method, path, _clean_headers(message.get("headers")), body)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.debug("backend ws request %s failed", request_id, exc_info=True)
            try:
                await self.send({"type": "error", "id": request_id, "message": str(error)})
            except Exception:
                pass
        finally:
            self.tasks.pop(request_id, None)

    async def serve(self) -> None:
        try:
            first = await asyncio.wait_for(self.websocket.receive_json(), HELLO_TIMEOUT)
        except (asyncio.TimeoutError, ValueError, WebSocketDisconnect):
            await self._close(1008)
            return
        if not isinstance(first, dict) or first.get("type") != "hello":
            await self.send({"type": "error", "message": "expected a hello message first"})
            await self._close(1008)
            return
        if not await self.hello(first):
            return
        try:
            while True:
                message = await self.websocket.receive_json()
                if not isinstance(message, dict):
                    continue
                kind = message.get("type")
                if kind == "request":
                    request_id = str(message.get("id", ""))
                    if not request_id or request_id in self.tasks:
                        await self.send({"type": "error", "id": request_id,
                                         "message": "a request needs a new, unique id"})
                    elif len(self.tasks) >= MAX_PARALLEL_REQUESTS:
                        # retry: the request never ran; the client resends it.
                        await self.send({"type": "error", "id": request_id, "retry": True,
                                         "message": "too many parallel requests"})
                    else:
                        self.tasks[request_id] = asyncio.create_task(self.run_request(message))
                elif kind == "cancel":
                    task = self.tasks.get(str(message.get("id", "")))
                    if task is not None:
                        task.cancel()
                elif kind == "ping":
                    await self.send({"type": "pong"})
                elif kind == "hello":
                    # New login/credit headers (e.g. after logging in).
                    if not await self.hello(message):
                        return
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for task in list(self.tasks.values()):
                task.cancel()

    async def _close(self, code: int) -> None:
        try:
            await self.websocket.close(code=code)
        except RuntimeError:
            pass


def register_backend_ws(app: FastAPI) -> None:
    """Add the backend WebSocket. Call before the GUI is mounted at "/"."""

    @app.websocket(ROUTE)
    async def backend_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            await _Connection(websocket).serve()
        except (WebSocketDisconnect, RuntimeError):
            # The client went away mid-send (closing a tab, a dropped network).
            pass
