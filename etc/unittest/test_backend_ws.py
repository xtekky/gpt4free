"""The chat's backend API over one WebSocket (/backend-api/v2/ws)."""
from __future__ import annotations

import base64
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from g4f.api import backend_ws, create_app
from g4f.config import AppConfig, INTERNAL_TRUST_HEADER, INTERNAL_TRUST_TOKEN, is_internal_trusted

# Most tests here only need the FastAPI app, but the demo-mode, real-GUI
# and public-key tests build/import the Flask GUI backend. This module
# imports fine without Flask, so the ImportError guard around the import
# in etc.unittest.__main__ would not skip it on an API-only install
# (fastapi present, flask absent); gate those tests explicitly instead,
# like etc.unittest.test_gui_version does for its route tests.
try:
    import flask  # noqa: F401

    has_flask = True
except ImportError:
    has_flask = False

__all__ = [
    "TestBackendSocket",
    "TestBackendSocketWithGui",
    "TestPublicKeyOnlyInDemoMode",
]

seen_headers: list = []


async def fake_backend(scope, receive, send):
    """A tiny ASGI app standing in for the GUI's backend-api routes."""
    if scope["type"] != "http":
        return
    headers = {k.decode(): v.decode() for k, v in scope["headers"]}
    seen_headers.append(headers)
    path = scope["path"]
    message = await receive()
    body = message.get("body", b"")
    if path == "/backend-api/v2/version":
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": b'{"version": "9.9.9"}'})
    elif path == "/backend-api/v2/conversation":
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/event-stream")]})
        # A multi-byte character split across two chunks must arrive intact.
        euro = "€".encode()
        await send({"type": "http.response.body", "body": b"data: echo " + body + b" " + euro[:1],
                    "more_body": True})
        await send({"type": "http.response.body", "body": euro[1:] + b"\n\n", "more_body": False})
    elif path == "/backend-api/v2/files/b/image":
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"image/png")]})
        await send({"type": "http.response.body", "body": b"\x89PNG\x00\xff"})
    elif path == "/backend-api/v2/slow":
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"first", "more_body": True})
        await receive()  # waits until the request is cancelled
    elif path == "/mcp":
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body",
                    "body": b'{"jsonrpc":"2.0","id":1,"result":{}}'})
    else:
        await send({"type": "http.response.start", "status": 404,
                    "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"missing"})


def make_app() -> FastAPI:
    app = FastAPI()
    backend_ws.register_backend_ws(app)
    app.mount("/", fake_backend)
    return app


def collect(ws, request_id):
    response, data, error = None, [], None
    while True:
        message = ws.receive_json()
        if message.get("id") != request_id:
            continue
        if message["type"] == "response":
            response = message
        elif message["type"] == "data":
            data.append(message.get("data") if "data" in message
                        else base64.b64decode(message["data_b64"]))
        elif message["type"] == "error":
            error = message["message"]
            return response, data, error
        elif message["type"] == "end":
            return response, data, error


class TestBackendSocket(unittest.TestCase):
    def setUp(self):
        seen_headers.clear()
        self.client = TestClient(make_app())

    def hello(self, ws, headers=None):
        ws.send_json({"type": "hello", "headers": headers or {"x-user": "alice",
                                                              "authorization": "Bearer gfs_1"}})
        return ws.receive_json()

    def test_hello_returns_version_and_user(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            hello = self.hello(ws)
        self.assertEqual(hello, {"type": "hello", "version": {"version": "9.9.9"}, "user": "alice"})

    def test_streaming_request_keeps_session_headers(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws)
            ws.send_json({"type": "request", "id": "1", "method": "POST",
                          "path": "/backend-api/v2/conversation", "body": "hi",
                          "headers": {"content-type": "application/json"}})
            response, data, error = collect(ws, "1")
        self.assertIsNone(error)
        self.assertEqual(response["status"], 200)
        self.assertEqual(response["headers"]["content-type"], "text/event-stream")
        self.assertEqual("".join(data), "data: echo hi €\n\n")
        sent = seen_headers[-1]
        self.assertEqual(sent["x-user"], "alice")
        self.assertEqual(sent["authorization"], "Bearer gfs_1")
        self.assertEqual(sent["content-type"], "application/json")
        self.assertTrue(is_internal_trusted(sent))

    def test_proxy_identity_wins_over_hello(self):
        with self.client.websocket_connect("/backend-api/v2/ws",
                                           headers={"x-user": "DE:alice", "x-user-tier": "pro"}) as ws:
            hello = self.hello(ws, {"x-user": "mallory", "x-user-tier": "admin"})
            ws.send_json({"type": "request", "id": "1", "path": "/backend-api/v2/x"})
            collect(ws, "1")
        self.assertEqual(hello["user"], "DE:alice")
        self.assertEqual(seen_headers[-1]["x-user"], "DE:alice")
        self.assertEqual(seen_headers[-1]["x-user-tier"], "pro")

    def test_binary_body_is_base64(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws)
            ws.send_json({"type": "request", "id": "img", "path": "/backend-api/v2/files/b/image"})
            response, data, error = collect(ws, "img")
        self.assertEqual(b"".join(data), b"\x89PNG\x00\xff")

    def test_client_cannot_send_the_trust_header(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws, {INTERNAL_TRUST_HEADER: "forged"})
            ws.send_json({"type": "request", "id": "1", "path": "/backend-api/v2/x",
                          "headers": {INTERNAL_TRUST_HEADER: "forged"}})
            collect(ws, "1")
        self.assertEqual(seen_headers[-1][INTERNAL_TRUST_HEADER], INTERNAL_TRUST_TOKEN)

    def test_mcp_endpoint_is_callable_over_the_socket(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws)
            ws.send_json({"type": "request", "id": "mcp", "method": "POST",
                          "path": "/mcp", "body": '{"jsonrpc":"2.0","id":1,"method":"ping"}',
                          "headers": {"content-type": "application/json"}})
            response, data, error = collect(ws, "mcp")
        self.assertIsNone(error)
        self.assertEqual(response["status"], 200)
        self.assertIn('"id":1', "".join(data))

    def test_other_paths_are_refused(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws)
            for request_id, path in (("a", "/v1/models"), ("b", "/backend-api/v2/ws")):
                ws.send_json({"type": "request", "id": request_id, "path": path})
                response, data, error = collect(ws, request_id)
                self.assertIn("not allowed", error)

    def test_cancel_stops_a_request(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            self.hello(ws)
            ws.send_json({"type": "request", "id": "slow", "path": "/backend-api/v2/slow"})
            self.assertEqual(ws.receive_json()["type"], "response")
            self.assertEqual(ws.receive_json()["data"], "first")
            ws.send_json({"type": "cancel", "id": "slow"})
            ws.send_json({"type": "ping"})
            self.assertEqual(ws.receive_json(), {"type": "pong"})

    def test_hello_is_required_first(self):
        with self.client.websocket_connect("/backend-api/v2/ws") as ws:
            ws.send_json({"type": "request", "id": "1", "path": "/backend-api/v2/x"})
            self.assertEqual(ws.receive_json()["type"], "error")

    @unittest.skipUnless(has_flask, "flask is not installed")
    def test_demo_mode_checks_the_secret_once(self):
        from g4f.gui.server import backend_api
        with patch.object(AppConfig, "demo", True), \
                patch.object(backend_api, "secret_validator", lambda secret: secret == "good"):
            with self.client.websocket_connect("/backend-api/v2/ws") as ws:
                ws.send_json({"type": "hello", "headers": {"x-secret": "bad"}})
                self.assertEqual(ws.receive_json()["message"], "Invalid or missing secret")
            with self.client.websocket_connect("/backend-api/v2/ws") as ws:
                hello = self.hello(ws, {"x-secret": "good"})
                self.assertEqual(hello["type"], "hello")
                ws.send_json({"type": "request", "id": "1", "path": "/backend-api/v2/x"})
                collect(ws, "1")
        # The one-time secret is not replayed on later requests.
        self.assertNotIn("x-secret", seen_headers[-1])


@unittest.skipUnless(has_flask, "flask is not installed")
class TestBackendSocketWithGui(unittest.TestCase):
    """The real app: the route wins over the GUI mount, API keys apply."""

    def test_real_backend_api_over_the_socket(self):
        with patch.object(AppConfig, "gui", True), \
                patch.object(AppConfig, "g4f_api_key", "secret-key"):
            client = TestClient(create_app())
            with client.websocket_connect("/backend-api/v2/ws",
                                          headers={"Authorization": "Bearer secret-key"}) as ws:
                ws.send_json({"type": "hello", "headers": {}})
                hello = ws.receive_json()
                self.assertEqual(hello["type"], "hello")
                self.assertIn("version", hello["version"])
                ws.send_json({"type": "request", "id": "p", "path": "/backend-api/v2/providers"})
                response, data, error = collect(ws, "p")
            self.assertIsNone(error)
            self.assertEqual(response["status"], 200)
            self.assertIn("name", "".join(data))
            # Plain HTTP still needs the key.
            self.assertEqual(client.get("/backend-api/v2/providers").status_code, 401)


@unittest.skipUnless(has_flask, "flask is not installed")
class TestPublicKeyOnlyInDemoMode(unittest.TestCase):
    """The RSA keys exist only for demo mode's x-secret check."""

    def test_public_key_route(self):
        from g4f.gui.server import backend_api
        if not backend_api.has_crypto:
            self.skipTest("cryptography is not installed")
        from g4f.gui import get_gui_app
        with patch.object(backend_api, "get_session_key",
                          side_effect=AssertionError("key created outside demo mode")):
            client = get_gui_app(demo=False).test_client()
            self.assertEqual(client.get("/backend-api/v2/public-key").status_code, 404)
        response = get_gui_app(demo=True).test_client().get("/backend-api/v2/public-key")
        self.assertEqual(response.status_code, 200)
        self.assertIn("BEGIN PUBLIC KEY", response.get_json()["public_key"])


if __name__ == "__main__":
    unittest.main()
