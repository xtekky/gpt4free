"""Model-list refresh regressions (live catalogs probed 2026-12-16).

All tests here are offline: live responses are faked with the shapes
seen in the probes (Pollinations Classic/gen/worker, LLM7, Duck.ai,
chat.z.ai guest catalog, Gemini API backup catalog).
"""

from __future__ import annotations

import importlib
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

glm_module = importlib.import_module("g4f.Provider.glm")
duck_module = importlib.import_module("g4f.Provider.free.DuckDuckGo")

from g4f.Provider.free.DuckDuckGo import DuckDuckGo
from g4f.Provider.free.Pollinations import Pollinations
from g4f.Provider.glm import GLM
from g4f.errors import MissingAuthError
from g4f.Provider.needs_auth.GeminiPro import GeminiPro


class TestGLMModels(unittest.TestCase):
    def setUp(self):
        self._saved = (
            list(GLM.models),
            dict(GLM.model_aliases),
            GLM.models_loaded,
            GLM.api_key,
            GLM.auth_user_id,
            GLM.auth_user_name,
        )

    def tearDown(self):
        (
            GLM.models,
            GLM.model_aliases,
            GLM.models_loaded,
            GLM.api_key,
            GLM.auth_user_id,
            GLM.auth_user_name,
        ) = self._saved

    def test_default_is_free_flash_from_live_catalog(self):
        self.assertEqual(GLM.default_model, "GLM-5.3-Flash")
        self.assertIn(GLM.default_model, GLM.models)
        self.assertIn("GLM-5.4", GLM.models)
        self.assertEqual(GLM.model_aliases["GLM-5.4"], "glm-5.4")
        self.assertEqual(GLM.model_aliases["GLM-5.3-Flash"], "glm-5.3-flash")
        self.assertNotIn("GLM-4.7", GLM.models)

    def test_flash_id_counts_as_glm5_for_thinking(self):
        self.assertTrue(GLM._is_glm5("x-preview-l"))
        self.assertTrue(GLM._is_glm5("glm-5.4"))
        self.assertFalse(GLM._is_glm5("glm-4.7"))

    def test_get_models_uses_live_catalog(self):
        GLM.models_loaded = False
        GLM.api_key = None
        auth = MagicMock()
        auth.json.return_value = {"token": "guest", "id": "1", "name": "Guest"}
        catalog = MagicMock()
        catalog.json.return_value = {
            "data": [
                {"id": "glm-5.4", "name": "GLM-5.4"},
                {"id": "x-preview-l", "name": "GLM-5.3-Flash"},
            ]
        }
        with patch.object(
            glm_module.requests, "get", side_effect=[auth, catalog]
        ) as get:
            self.assertEqual(GLM.get_models(), ["GLM-5.4", "GLM-5.3-Flash"])
        self.assertEqual(get.call_count, 2)
        self.assertTrue(GLM.models_loaded)
        # Second call is served from the loaded catalog, no refetch.
        with patch.object(glm_module.requests, "get") as get:
            self.assertEqual(GLM.get_models(), ["GLM-5.4", "GLM-5.3-Flash"])
        get.assert_not_called()

    def test_get_models_falls_back_when_catalog_unreachable(self):
        GLM.models_loaded = False
        GLM.api_key = None
        with patch.object(
            glm_module.requests, "get", side_effect=OSError("offline")
        ):
            models = GLM.get_models()
        self.assertEqual(models, ["GLM-5.4", "GLM-5.3-Flash", "GLM-5.3"])
        self.assertFalse(GLM.models_loaded)


class TestGLMRequests(unittest.IsolatedAsyncioTestCase):
    MESSAGES = [{"role": "user", "content": "hi"}]

    async def collect(self, **kwargs):
        return [c async for c in GLM.create_async_generator("GLM-5.3-Flash", self.MESSAGES, **kwargs)]

    async def test_api_key_uses_the_official_api(self):
        calls = []

        async def official(model, messages, **kwargs):
            calls.append((model, kwargs["api_key"]))
            yield "ok"

        with patch.object(glm_module.GLMApi, "create_async_generator", official), \
             patch.object(glm_module.requests, "get", side_effect=AssertionError("web chat used")):
            self.assertEqual(await self.collect(api_key="id.secret"), ["ok"])
            with patch.dict(os.environ, {"GLM_API_KEY": "env.secret"}):
                self.assertEqual(await self.collect(), ["ok"])
        self.assertEqual(calls, [("glm-5.3-flash", "id.secret"), ("glm-5.3-flash", "env.secret")])

    def test_web_and_g4f_tokens_are_not_official_keys(self):
        for key in (None, "", "g4f_x", "gfs_x", "eyJ.eyJ.sig"):
            self.assertFalse(GLM._is_official_key(key), key)
        self.assertTrue(GLM._is_official_key("id.secret"))

    async def test_captcha_demand_names_the_api_key(self):
        class Response:
            status = 200
            ok = True

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def json(self):
                return {"id": "1"}

            async def sse(self):
                yield {"type": "chat:completion", "data": {
                    "done": True, "error": {"code": "FRONTEND_CAPTCHA_REQUIRED"}}}

        session = MagicMock()
        session.get.return_value = session.post.return_value = Response()
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=session)
        context.__aexit__ = AsyncMock(return_value=False)
        with patch.object(GLM, "models_loaded", True), \
             patch.object(GLM, "api_key", "eyJ.eyJ.sig"), \
             patch.dict(os.environ), \
             patch.object(GLM, "_get_captcha_verify_param", AsyncMock(return_value="")), \
             patch.object(glm_module, "raise_for_status", AsyncMock()), \
             patch.object(glm_module, "StreamSession", return_value=context):
            os.environ.pop("GLM_API_KEY", None)
            with self.assertRaisesRegex(MissingAuthError, "GLM_API_KEY"):
                await self.collect()
        # One chat creation and one completion: no pointless retries.
        self.assertEqual(session.post.call_count, 2)


class TestDuckDuckGoModels(unittest.TestCase):
    def setUp(self):
        self._saved = (
            DuckDuckGo._live_models,
            list(DuckDuckGo.vision_models),
        )
        DuckDuckGo._live_models = None

    def tearDown(self):
        DuckDuckGo._live_models, DuckDuckGo.vision_models = self._saved

    def test_live_catalog_filters_inaccessible_models(self):
        response = MagicMock()
        response.status_code = 200
        response.json.return_value = {
            "models": [
                {
                    "id": "gpt-6.1-terra",
                    "accessTier": ["plus", "pro", "internal"],
                    "entityHasAccess": False,
                    "supportsImageUpload": True,
                },
                {
                    "id": "gpt-6-luna",
                    "accessTier": ["internal", "free", "plus", "pro"],
                    "entityHasAccess": True,
                    "supportsImageUpload": True,
                },
                {
                    "id": "gpt-5.4-mini",
                    "accessTier": ["free", "plus", "pro", "internal"],
                    "entityHasAccess": True,
                    "supportsImageUpload": True,
                },
                {"id": "mistral-small-2603"},
            ]
        }
        fake_requests = MagicMock()
        fake_requests.get.return_value = response
        with patch.object(duck_module, "has_curl_cffi", True), patch.object(
            duck_module, "sync_requests", fake_requests
        ):
            models = DuckDuckGo.get_models()
        self.assertEqual(models, ["gpt-6-luna", "gpt-5.4-mini", "mistral-small-2603"])
        self.assertEqual(DuckDuckGo.vision_models, ["gpt-6-luna", "gpt-5.4-mini"])
        self.assertEqual(DuckDuckGo.default_model, "gpt-6-luna")
        self.assertIn(DuckDuckGo.default_model, models)


class TestGeminiProAliases(unittest.TestCase):
    def test_legacy_25_names_resolve_to_reroute_targets(self):
        self.assertEqual(
            GeminiPro.model_aliases["gemini-2.5-pro"], "models/gemini-3.8-flash"
        )
        self.assertEqual(
            GeminiPro.model_aliases["gemini-2.5-flash"],
            "models/gemini-3.5-flash-lite",
        )
        self.assertEqual(
            GeminiPro.model_aliases["gemini-3.8-flash"], "models/gemini-3.8-flash"
        )
        self.assertEqual(
            GeminiPro.model_aliases["gemini-3.5-flash-lite"],
            "models/gemini-3.5-flash-lite",
        )
        # Not deprecated: no alias shim for the Flash-Lite 2.5 model.
        self.assertNotIn("gemini-2.5-flash-lite", GeminiPro.model_aliases)


class TestLLM7Disabled(unittest.TestCase):
    def test_llm7_stays_disabled_without_free_tier(self):
        from g4f.Provider import ProviderLoader

        class Dummy:
            pass

        with patch.dict(ProviderLoader.loaded, {}, clear=True), patch(
            "g4f.client.factory.AbstractClientFactory.create_provider",
            return_value=Dummy,
        ):
            provider = ProviderLoader.from_name("LLM7")
        self.assertFalse(provider.working)
        self.assertFalse(provider.active_by_default)
        self.assertEqual(provider.models, ["default"])
        self.assertEqual(provider.default_model, "default")


class TestPollinationsEndpoints(unittest.TestCase):
    def test_text_does_not_use_classic_legacy_endpoint(self):
        for endpoint in (
            Pollinations.gen_text_models_endpoint,
            Pollinations.gen_text_api_endpoint,
            Pollinations.worker_models_endpoint,
            Pollinations.worker_api_endpoint,
        ):
            self.assertNotIn("text.pollinations.ai", endpoint)
        self.assertIn("gen.pollinations.ai", Pollinations.gen_text_models_endpoint)
        self.assertIn("pollinations.g4f.space", Pollinations.worker_models_endpoint)


__all__ = [
    "TestGLMRequests",
    "TestGLMModels",
    "TestDuckDuckGoModels",
    "TestGeminiProAliases",
    "TestLLM7Disabled",
    "TestPollinationsEndpoints",
]
