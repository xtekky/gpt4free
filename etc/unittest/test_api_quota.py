from __future__ import annotations

import asyncio
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

import g4f.api
from g4f.errors import MissingAuthError


class _DummyProvider:
    def __init__(self, quota=None, health=None, quota_error=None, health_error=None):
        self._quota = quota
        self._health = health
        self._quota_error = quota_error
        self._health_error = health_error

    async def get_quota(self, api_key=None):
        if self._quota_error:
            raise self._quota_error
        return self._quota

    async def get_health(self, api_key=None):
        if self._health_error:
            raise self._health_error
        return self._health


class _NoHealthProvider:
    async def get_quota(self, api_key=None):
        return {"foo": "bar"}


class TestApiQuota(unittest.TestCase):
    def setUp(self):
        # create fresh FastAPI app instance for each test
        self.app = g4f.api.create_app()
        self.client = TestClient(self.app)

    def test_nonexistent_provider_returns_404(self):
        resp = self.client.get("/api/NoSuchProvider/quota")
        self.assertEqual(resp.status_code, 404)

    def test_dummy_provider_quota_route(self):
        # monkeypatch the provider factory with a fake provider
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=_DummyProvider(quota={"foo": "bar"}),
        ):
            resp = self.client.get("/api/dummy/quota")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"foo": "bar"})


class TestApiHealth(unittest.TestCase):
    def setUp(self):
        # create fresh FastAPI app instance for each test
        self.app = g4f.api.create_app()
        self.client = TestClient(self.app)

    def test_nonexistent_provider_returns_404(self):
        resp = self.client.get("/api/NoSuchProvider/health")
        self.assertEqual(resp.status_code, 404)

    def test_dummy_provider_health_route(self):
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=_DummyProvider(health={"ok": True, "status": 200}),
        ):
            resp = self.client.get("/api/dummy/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"ok": True, "status": 200})

    def test_quota_provider_health_route_serializes_quota(self):
        from g4f.client.factory import create_custom_provider

        provider = create_custom_provider(
            base_url="https://upstream.example/v1",
            quota_url="https://upstream.example/quota",
        )
        with patch("g4f.api.AbstractClientFactory.create_provider", return_value=provider), \
             patch.object(provider, "get_quota", return_value={"remaining": 42}):
            resp = self.client.get("/api/dummy/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["quota"], {"remaining": 42})

    def test_provider_without_health_returns_500(self):
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=_NoHealthProvider(),
        ):
            resp = self.client.get("/api/dummy/health")
        self.assertEqual(resp.status_code, 500)

    def test_missing_auth_returns_401(self):
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=_DummyProvider(health_error=MissingAuthError("API key is required.")),
        ):
            resp = self.client.get("/api/dummy/health")
        self.assertEqual(resp.status_code, 401)

    def test_not_implemented_returns_501(self):
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=_DummyProvider(health_error=NotImplementedError("no health url")),
        ):
            resp = self.client.get("/api/dummy/health")
        self.assertEqual(resp.status_code, 501)

class TestOpenaiTemplateHealth(unittest.TestCase):
    """The /models fallback must never issue a chat completion request."""

    def _provider(self, **kwargs):
        from g4f.client.factory import create_custom_provider

        return create_custom_provider(
            base_url="https://upstream.example/v1",
            backup_url="https://proxy.example/v1",
            **kwargs,
        )

    def test_quota_health_serializes_awaited_result(self):
        provider = self._provider(quota_url="https://upstream.example/quota")

        async def fake_quota(api_key=None):
            return {"remaining": 42, "key": api_key}

        with patch.object(provider, "get_quota", side_effect=fake_quota):
            result = asyncio.run(provider.get_health(api_key="test-key"))

        self.assertEqual(result["quota"], {"remaining": 42, "key": "test-key"})

    def test_probes_backup_url_models_first(self):
        provider = self._provider()
        probed = []

        async def fake_probe(url, api_key=None):
            probed.append(url)
            return {"url": url, "status": 200, "ok": True, "quota": None}

        with patch.object(provider, "probe_health", staticmethod(fake_probe)):
            result = asyncio.run(provider.get_health())

        self.assertEqual(probed, ["https://proxy.example/v1/models"])
        self.assertTrue(result["ok"])

    def test_falls_back_to_base_url_models(self):
        provider = self._provider()
        probed = []

        async def fake_probe(url, api_key=None):
            probed.append(url)
            ok = url.startswith("https://upstream.example")
            return {"url": url, "status": 200 if ok else 402, "ok": ok, "quota": None}

        with patch.object(provider, "probe_health", staticmethod(fake_probe)):
            result = asyncio.run(provider.get_health())

        self.assertEqual(
            probed,
            ["https://proxy.example/v1/models", "https://upstream.example/v1/models"],
        )
        self.assertTrue(result["ok"])

    def test_health_url_wins_over_models_fallback(self):
        provider = self._provider(health_url="https://health.example/status")
        probed = []

        async def fake_probe(url, api_key=None):
            probed.append(url)
            return {"url": url, "status": 200, "ok": True, "quota": None}

        with patch.object(provider, "probe_health", staticmethod(fake_probe)):
            asyncio.run(provider.get_health())

        self.assertEqual(probed, ["https://health.example/status"])

    def test_health_url_probed_even_with_quota_url(self):
        # Pollinations shape: dedicated health_url (model catalog) plus
        # a quota_url. The health URL must be probed as given; the old
        # probe short-circuited to get_quota() and fabricated ok=True.
        provider = self._provider(
            health_url="https://upstream.example/v1/models",
            quota_url="https://upstream.example/quota",
        )
        probed = []

        class FakeResponse:
            status = 200
            ok = True

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, url, headers=None):
                probed.append(url)
                return FakeResponse()

        async def quota_must_not_be_called(api_key=None):
            raise AssertionError("get_quota called instead of probing health_url")

        with patch("aiohttp.ClientSession", FakeSession), \
                patch.object(provider, "get_quota", side_effect=quota_must_not_be_called):
            result = asyncio.run(provider.get_health())

        self.assertEqual(probed, ["https://upstream.example/v1/models"])
        self.assertEqual(result["status"], 200)
        self.assertTrue(result["ok"])
        self.assertIsNone(result["quota"])

    def test_quota_failure_reported_not_raised(self):
        provider = self._provider(quota_url="https://upstream.example/quota")

        async def quota_down(api_key=None):
            raise RuntimeError("HTTP 503 from quota")

        with patch.object(provider, "get_quota", side_effect=quota_down):
            result = asyncio.run(provider.get_health())

        self.assertFalse(result["ok"])
        self.assertIsNone(result["quota"])
        self.assertIn("503", result["error"])

    def test_quota_missing_auth_propagates(self):
        provider = self._provider(quota_url="https://upstream.example/quota")

        async def quota_no_auth(api_key=None):
            raise MissingAuthError("API key is required.")

        with patch.object(provider, "get_quota", side_effect=quota_no_auth):
            with self.assertRaises(MissingAuthError):
                asyncio.run(provider.get_health())

    def test_no_urls_raises_not_implemented(self):
        from g4f.client.factory import create_custom_provider

        provider = create_custom_provider(base_url="")
        provider.base_url = ""
        provider.backup_url = None
        with self.assertRaises(NotImplementedError):
            asyncio.run(provider.get_health())
