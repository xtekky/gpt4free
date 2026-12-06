from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from g4f.api import create_app
from g4f.config import AppConfig


class TestApiCors(unittest.TestCase):
    """CORS must survive middleware that answers before the route runs."""

    @classmethod
    def setUpClass(cls):
        # Force the authorization middleware to reject requests so the test
        # exercises its early return path.
        cls.api_key_patch = patch.object(AppConfig, "g4f_api_key", "test-cors-key")
        cls.api_key_patch.start()
        cls.client = TestClient(create_app())

    @classmethod
    def tearDownClass(cls):
        cls.api_key_patch.stop()

    def test_preflight_allows_g4f_dev(self):
        response = self.client.options(
            "/v1/models",
            headers={
                "Origin": "https://g4f.dev",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization",
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"), "https://g4f.dev"
        )
        self.assertEqual(
            response.headers.get("access-control-allow-credentials"), "true"
        )

    def test_unauthorized_response_keeps_cors_headers(self):
        response = self.client.get(
            "/v1/models",
            headers={
                "Origin": "https://g4f.dev",
                "Authorization": "Bearer wrong-key",
            },
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(
            response.headers.get("access-control-allow-origin"), "https://g4f.dev"
        )
        self.assertEqual(
            response.headers.get("access-control-allow-credentials"), "true"
        )


class TestApiCorsProxy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app())

    @patch("aiohttp.ClientSession")
    @patch("g4f.api.is_safe_url", return_value=True)
    def test_allowed_hosts_are_forwarded(self, safe_url, session_type):
        async def chunks():
            yield b'{"ok":true}'

        upstream = MagicMock(status=200, headers={"content-type": "application/json"})
        upstream.content.iter_any.side_effect = chunks
        session = session_type.return_value
        session.request = AsyncMock(return_value=upstream)
        session.close = AsyncMock()
        with patch.dict("os.environ", {"G4F_PROXY_ALLOWED_HOSTS": ""}):
            for host in (
                "api.kilo.ai", "api.openai.com", "generativelanguage.googleapis.com",
            ):
                with self.subTest(host=host):
                    response = self.client.post(
                        f"/api/https://{host}/v1/chat?stream=true", json={"model": "test"}
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), {"ok": True})
                    safe_url.assert_called_with(f"https://{host}/v1/chat")
                    self.assertEqual(session.request.call_args.args[:2], (
                        "POST", f"https://{host}/v1/chat?stream=true"
                    ))
                    self.assertFalse(session.request.call_args.kwargs["allow_redirects"])

        with patch.dict("os.environ", {"G4F_PROXY_ALLOWED_HOSTS": " EXTRA.example.com "}):
            response = self.client.get("/api/https://extra.example.com/v1")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(session.request.call_args.args[:2], (
                "GET", "https://extra.example.com/v1"
            ))

    @patch("aiohttp.ClientSession")
    @patch("g4f.api.is_safe_url", return_value=True)
    def test_unrelated_hosts_are_rejected(self, safe_url, session_type):
        with patch.dict("os.environ", {"G4F_PROXY_ALLOWED_HOSTS": ""}):
            for host in ("kilo.ai", "api.kilo.ai.example.com", "notapi.kilo.ai", "extra.example.com"):
                with self.subTest(host=host):
                    response = self.client.get(f"/api/https://{host}/v1")
                    self.assertEqual(response.status_code, 400)
        session_type.assert_not_called()

    @patch("aiohttp.ClientSession")
    @patch("g4f.api.is_safe_url", return_value=False)
    def test_allowed_host_still_requires_safe_url(self, safe_url, session_type):
        response = self.client.get("/api/https://api.kilo.ai/v1")
        self.assertEqual(response.status_code, 400)
        safe_url.assert_called_once_with("https://api.kilo.ai/v1")
        session_type.assert_not_called()


if __name__ == "__main__":
    unittest.main()
