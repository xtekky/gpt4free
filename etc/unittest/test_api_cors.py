from __future__ import annotations

import unittest
from unittest.mock import patch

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


if __name__ == "__main__":
    unittest.main()
