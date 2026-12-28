from __future__ import annotations

import os
import socket
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from g4f.api import create_app
from g4f.api.domain_router import routes
from g4f.config import AppConfig
from g4f.cookies import read_cookie_files


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]



def setUpModule():
    # A litellm.yaml in the user's config directory would enable the proxy.
    env = patch.dict(os.environ, {"G4F_LITELLM": "0"})
    env.start()
    unittest.addModuleCleanup(env.stop)


class TestApiKeyAuthentication(unittest.TestCase):
    def setUp(self):
        self.key_patch = patch.object(AppConfig, "g4f_api_key", "secret-key")
        self.key_patch.start()
        self.addCleanup(self.key_patch.stop)
        self.client = TestClient(create_app())

    def test_missing_key_is_rejected(self):
        response = self.client.get("/v1/models")
        self.assertEqual(response.status_code, 401)

    def test_bearer_key_is_accepted(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Bearer secret-key"}
        )
        self.assertEqual(response.status_code, 200)

    def test_api_key_header_is_accepted(self):
        response = self.client.get(
            "/v1/models", headers={"g4f-api-key": "secret-key"}
        )
        self.assertEqual(response.status_code, 200)

    def test_basic_password_is_accepted(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Basic YWRtaW46c2VjcmV0LWtleQ=="}
        )
        self.assertEqual(response.status_code, 200)

    def test_wrong_key_is_rejected(self):
        response = self.client.get(
            "/v1/models", headers={"Authorization": "Bearer wrong-key"}
        )
        self.assertEqual(response.status_code, 401)

    def test_empty_key_disables_authentication(self):
        with patch.object(AppConfig, "g4f_api_key", ""):
            client = TestClient(create_app())
            self.assertEqual(client.get("/v1/models").status_code, 200)
            # An empty Basic password must not be treated as a valid key.
            self.assertEqual(
                client.get(
                    "/v1/models", headers={"Authorization": "Basic YWRtaW46"}
                ).status_code,
                200,
            )


class TestRoutedAppsRequireApiKey(unittest.TestCase):
    def setUp(self):
        autostart = patch.dict(os.environ, {"G4F_DOMAIN_AUTOSTART": "0"})
        autostart.start()
        self.addCleanup(autostart.stop)
        key_patch = patch.object(AppConfig, "g4f_api_key", "secret-key")
        key_patch.start()
        self.addCleanup(key_patch.stop)

    def _unreachable(self, name: str):
        registry = routes()
        registry[name] = replace(
            registry[name],
            root_url=lambda: f"http://127.0.0.1:{_closed_port()}",
        )
        return patch("g4f.api.domain_router.routes", return_value=registry)

    def test_gateway_host_requires_api_key(self):
        with self._unreachable("litellm"):
            client = TestClient(create_app())
            response = client.get(
                "/v1/models", headers={"host": "litellm.g4f.local"}
            )
            self.assertEqual(response.status_code, 401)

            response = client.get(
                "/v1/models",
                headers={
                    "host": "litellm.g4f.local",
                    "Authorization": "Bearer secret-key",
                },
            )
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["error"]["type"], "litellm_unavailable")

    def test_gateway_websocket_requires_api_key(self):
        with self._unreachable("litellm"):
            client = TestClient(create_app())
            with self.assertRaises(WebSocketDisconnect) as context:
                with client.websocket_connect(
                    "/ws", headers={"host": "litellm.g4f.local"}
                ):
                    pass
            self.assertEqual(context.exception.code, 1008)

            with client.websocket_connect(
                "/ws",
                headers={
                    "host": "litellm.g4f.local",
                    "Authorization": "Bearer secret-key",
                },
            ) as websocket:
                message = websocket.receive()
            self.assertEqual(message["type"], "websocket.close")
            self.assertEqual(message["code"], 1011)

    def test_prefix_route_websocket_requires_api_key(self):
        client = TestClient(create_app())
        with self.assertRaises(WebSocketDisconnect) as context:
            with client.websocket_connect(
                "/ws", headers={"host": "remote-desktop.g4f.local"}
            ):
                pass
        self.assertEqual(context.exception.code, 1008)


class TestEnvironmentApiKeyLoading(unittest.TestCase):
    def test_key_is_loaded_when_cookie_directory_is_unreadable(self):
        original = AppConfig.g4f_api_key
        try:
            AppConfig.g4f_api_key = None
            with tempfile.TemporaryDirectory() as tmp:
                with patch.dict(os.environ, {"G4F_API_KEY": "from-env"}), patch(
                    "g4f.cookies.os.access", return_value=False
                ):
                    read_cookie_files(tmp)
            self.assertEqual(AppConfig.g4f_api_key, "from-env")
        finally:
            AppConfig.g4f_api_key = original


if __name__ == "__main__":
    unittest.main()
