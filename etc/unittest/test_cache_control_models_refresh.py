"""Cache-control, provider-models refresh, DeepSeek parallel tool calls.

All providers here are fakes (labeled ``Fake*``): no network, no real
account. Quota/health payloads are per-api-key, so they must never be
``public``/shared-cacheable; ``/api/{provider}/models`` must serve the
keyed expiring cache instead of refetching upstream per request; DeepSeek
DSML parallel invokes streamed in awkward chunks must parse into distinct
tool calls.
"""

from __future__ import annotations

import asyncio
import json
import time
import unittest
from unittest.mock import patch

from g4f.providers.base_provider import AsyncGeneratorProvider
from g4f.providers.provider_router import ProviderRouter
from g4f.providers.response import FinishReason, ToolCalls
from g4f.providers.tool_support import ToolSupportProvider
from g4f.tools.tool_support import parse_tool_calls_from_text


class FakeQuotaProvider:
    """Fake (offline) provider with per-key quota/health payloads."""

    async def get_quota(self, api_key=None):
        return {"remaining": 42, "for_key": bool(api_key)}

    async def get_health(self, api_key=None):
        return {"ok": True, "for_key": bool(api_key)}


class FakeCountingModelsProvider(AsyncGeneratorProvider):
    """Fake (offline) provider counting upstream model-list fetches."""

    working = True
    needs_auth = False
    models_needs_auth = False
    models_cache_by_auth = True
    default_model = "fake-model-0"
    models = ["fake-model-0"]
    fetch_count = 0

    @classmethod
    def get_parent(cls) -> str:
        return cls.__name__

    @classmethod
    async def create_async_generator(cls, model, messages, **kwargs):
        yield "ok"

    @classmethod
    def get_models(cls, api_key=None):
        cls.fetch_count += 1
        return [f"fake-model-{cls.fetch_count}"]


class TestGuiQuotaHealthCacheControl(unittest.TestCase):
    def setUp(self):
        try:
            from flask import Flask

            from g4f.gui.server.backend_api import Backend_Api
        except Exception:
            self.skipTest("gui is not installed")
        app = Flask(__name__)
        app.testing = True
        app.url_map.merge_slashes = False
        with patch("g4f.gui.server.backend_api.has_crypto", False), patch(
            "g4f.gui.server.backend_api._get_webmcp_server"
        ):
            Backend_Api(app)
        self.client = app.test_client()

    def test_quota_and_health_are_private_no_store(self):
        with patch(
            "g4f.gui.server.backend_api.AbstractClientFactory.create_provider",
            return_value=FakeQuotaProvider(),
        ):
            for path in (
                "/backend-api/v2/quota/FakeQuotaProvider",
                "/backend-api/v2/health/FakeQuotaProvider",
            ):
                with self.subTest(path=path):
                    response = self.client.get(
                        path, headers={"Authorization": "Bearer fake-key"}
                    )
                    self.assertEqual(response.status_code, 200)
                    cache_control = response.headers.get("Cache-Control", "")
                    self.assertIn("private", cache_control)
                    self.assertIn("no-store", cache_control)
                    self.assertNotIn("public", cache_control)


class TestApiQuotaHealthCacheControl(unittest.TestCase):
    def test_quota_and_health_are_private_no_store(self):
        try:
            import g4f.api
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("api extras (fastapi/uvicorn) not installed")

        client = TestClient(g4f.api.create_app())
        with patch(
            "g4f.api.AbstractClientFactory.create_provider",
            return_value=FakeQuotaProvider(),
        ):
            for path in ("/api/FakeQuotaProvider/quota", "/api/FakeQuotaProvider/health"):
                with self.subTest(path=path):
                    response = client.get(
                        path, headers={"Authorization": "Bearer fake-key"}
                    )
                    self.assertEqual(response.status_code, 200)
                    cache_control = response.headers.get("cache-control", "")
                    self.assertIn("private", cache_control)
                    self.assertIn("no-store", cache_control)
                    self.assertNotIn("public", cache_control)


class TestProviderModelsCache(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._saved_cache = dict(ProviderRouter._models_cache)
        self._saved_time = dict(ProviderRouter._models_cache_time)
        ProviderRouter._models_cache = {}
        ProviderRouter._models_cache_time = {}
        FakeCountingModelsProvider.fetch_count = 0
        save = patch.object(ProviderRouter, "save_caches", lambda: None)
        save.start()
        self.addCleanup(save.stop)

    def tearDown(self):
        ProviderRouter._models_cache = self._saved_cache
        ProviderRouter._models_cache_time = self._saved_time

    async def test_repeated_requests_fetch_once_until_expiry(self):
        for _ in range(3):
            models = await ProviderRouter.get_provider_models(
                FakeCountingModelsProvider
            )
        self.assertEqual(list(models), ["fake-model-1"])
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 1)

        # Expire the entry: stale is served, one background revalidation.
        key = next(iter(ProviderRouter._models_cache_time))
        ProviderRouter._models_cache_time[key] = time.time() - 10_000
        models = await ProviderRouter.get_provider_models(
            FakeCountingModelsProvider
        )
        self.assertEqual(list(models), ["fake-model-1"])
        await asyncio.sleep(0.05)
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)
        models = await ProviderRouter.get_provider_models(
            FakeCountingModelsProvider
        )
        self.assertEqual(list(models), ["fake-model-2"])
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)

    async def test_explicit_refresh_fetches_fresh_and_dedupes(self):
        await ProviderRouter.get_provider_models(FakeCountingModelsProvider)
        results = await asyncio.gather(
            ProviderRouter.get_provider_models(
                FakeCountingModelsProvider, refresh=True
            ),
            ProviderRouter.get_provider_models(
                FakeCountingModelsProvider, refresh=True
            ),
        )
        self.assertEqual([list(r) for r in results], [["fake-model-2"]] * 2)
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)

    async def test_cache_is_keyed_by_auth(self):
        await ProviderRouter.get_provider_models(FakeCountingModelsProvider)
        await ProviderRouter.get_provider_models(
            FakeCountingModelsProvider, api_key="fake-key"
        )
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)
        await ProviderRouter.get_provider_models(
            FakeCountingModelsProvider, api_key="fake-key"
        )
        self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)

    def test_api_endpoint_uses_cache_unless_refresh_param(self):
        try:
            import g4f.api
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("api extras (fastapi/uvicorn) not installed")

        client = TestClient(g4f.api.create_app())
        with patch.object(
            g4f.api.AbstractClientFactory,
            "create_provider",
            return_value=FakeCountingModelsProvider,
        ):
            for _ in range(3):
                response = client.get("/api/FakeCountingModelsProvider/models")
                self.assertEqual(response.status_code, 200)
            self.assertEqual(FakeCountingModelsProvider.fetch_count, 1)
            self.assertEqual(
                [m["id"] for m in response.json()["data"]], ["fake-model-1"]
            )

            response = client.get(
                "/api/FakeCountingModelsProvider/models?refresh=true"
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(FakeCountingModelsProvider.fetch_count, 2)
            self.assertEqual(
                [m["id"] for m in response.json()["data"]], ["fake-model-2"]
            )


# Fake DeepSeek-style stream: three parallel DSML invokes (same tool twice),
# split mid-tag / mid-parameter as SSE fragments would arrive.
FAKE_DEEPSEEK_DSML_CHUNKS = [
    "<|DSML|tool_ca",
    "lls>\n<|DSML|invoke name=\"get_weather\">\n<|DSML|parameter name=\"loc",
    "ation\" string=\"true\">Tokyo</|DSML|parameter>\n</|DSML|invoke>\n",
    "<|DSML|invoke name=\"get_weather\"><|DSML|parameter name=\"location\" "
    "string=\"true\">Berlin</|DSML|parameter></|DSML|invoke>\n",
    "<|DSML|invoke name=\"calc\"><|DSML|parameter name=\"options\" "
    "string=\"false\">{\"note\": \"</|DSML|parameter>\", \"precision\": 2}"
    "</|DSML|parameter></|DSML|invoke>\n</|DSML|tool_calls>",
]


class FakeDeepSeekStreamProvider(AsyncGeneratorProvider):
    """Fake (offline) DeepSeek-like provider streaming DSML text chunks."""

    working = True

    @staticmethod
    async def create_async_generator(model, messages, stream=True, **kwargs):
        for chunk in FAKE_DEEPSEEK_DSML_CHUNKS:
            yield chunk
        yield FinishReason("stop")


def get_weather(location: str) -> str:
    """Get weather for a location."""
    return location


def calc(options: dict) -> str:
    """Calculate with options."""
    return str(options)


class TestDeepSeekParallelToolCalls(unittest.TestCase):
    def test_parallel_dsml_fixture_parses_all_invokes(self):
        calls = parse_tool_calls_from_text("".join(FAKE_DEEPSEEK_DSML_CHUNKS))
        self.assertEqual(
            [c["name"] for c in calls], ["get_weather", "get_weather", "calc"]
        )
        self.assertEqual(calls[0]["arguments"], {"location": "Tokyo"})
        self.assertEqual(calls[1]["arguments"], {"location": "Berlin"})
        # JSON string value containing a literal DSML close tag is data.
        self.assertEqual(
            calls[2]["arguments"],
            {"options": {"note": "</|DSML|parameter>", "precision": 2}},
        )

    def test_streamed_parallel_dsml_becomes_distinct_tool_calls(self):
        async def run():
            out = []
            async for chunk in ToolSupportProvider.create_async_generator(
                model="deepseek-v3",
                messages=[{"role": "user", "content": "weather and calc"}],
                stream=True,
                tools=[get_weather, calc],
                provider=FakeDeepSeekStreamProvider,
            ):
                out.append(chunk)
            return out

        out = asyncio.run(run())
        tool_chunks = [x for x in out if isinstance(x, ToolCalls)]
        self.assertEqual(len(tool_chunks), 1)
        calls = tool_chunks[0].get_list()
        self.assertEqual(
            [c["function"]["name"] for c in calls],
            ["get_weather", "get_weather", "calc"],
        )
        self.assertEqual([c["index"] for c in calls], [0, 1, 2])
        self.assertEqual(len({c["id"] for c in calls}), 3)
        self.assertEqual(
            [json.loads(c["function"]["arguments"]) for c in calls],
            [
                {"location": "Tokyo"},
                {"location": "Berlin"},
                {"options": {"note": "</|DSML|parameter>", "precision": 2}},
            ],
        )
        self.assertEqual(
            [c.reason for c in out if isinstance(c, FinishReason)],
            ["tool_calls"],
        )
        # Raw DSML text must not leak as assistant content.
        self.assertEqual([x for x in out if isinstance(x, str)], [])


if __name__ == "__main__":
    unittest.main()
