"""Providers added for issue #3547 ("New providers").

AIHorde is anonymous (documented ``0000000000`` key); Requesty,
BlazeAPI, AIHubMix, VoidAI and ZenMux are OpenAI-compatible gateways that need a
user API key but publish their model catalogue without auth.
All transport is faked; no network access.
"""

from __future__ import annotations

import asyncio
import importlib
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from g4f.Provider import ProviderLoader
from g4f.errors import MissingAuthError
from g4f.tools.auth import AuthManager

OPENAI_TEMPLATE_MODULE = importlib.import_module("g4f.Provider.template.OpenaiTemplate")

AIHorde = ProviderLoader.from_name("AIHorde")
AIHubMix = ProviderLoader.from_name("AIHubMix")
BlazeAPI = ProviderLoader.from_name("BlazeAPI")
Requesty = ProviderLoader.from_name("Requesty")
VoidAI = ProviderLoader.from_name("VoidAI")
ZenMux = ProviderLoader.from_name("ZenMux")

EXTRA_PROVIDERS = {
    "AIHubMix": (AIHubMix, "https://aihubmix.com/v1", "AIHUBMIX_API_KEY"),
    "BlazeAPI": (BlazeAPI, "https://api.blazeapi.org/free/v1", "BLAZEAPI_API_KEY"),
    "Requesty": (Requesty, "https://router.requesty.ai/v1", "REQUESTY_API_KEY"),
    "VoidAI": (VoidAI, "https://api.voidai.app/v1", "VOIDAI_API_KEY"),
    "ZenMux": (ZenMux, "https://zenmux.ai/api/v1", "ZENMUX_API_KEY"),
}


class TestIssue3547Providers(unittest.TestCase):
    def setUp(self):
        self._models_patches = []
        for provider in (AIHorde, AIHubMix, BlazeAPI, Requesty, VoidAI, ZenMux):
            patcher = patch.object(provider, "models", {})
            patcher.start()
            self._models_patches.append(patcher)
            self.addCleanup(patcher.stop)
        cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(cache_dir.cleanup)
        env = patch.dict(
            os.environ,
            {"G4F_MODELS_CACHE_FILE": os.path.join(cache_dir.name, "models.json")},
        )
        env.start()
        self.addCleanup(env.stop)
        OPENAI_TEMPLATE_MODULE.clear_models_cache()
        self.addCleanup(OPENAI_TEMPLATE_MODULE.clear_models_cache)

    def test_registration(self):
        self.assertIn("AIHorde", ProviderLoader.names)
        self.assertFalse(AIHorde.active_by_default)
        self.assertFalse(AIHorde.needs_auth)
        for name, (provider, base_url, _env_var) in EXTRA_PROVIDERS.items():
            self.assertIn(name, ProviderLoader.extra)
            self.assertIs(ProviderLoader.from_name(name), provider)
            self.assertEqual(provider.base_url, base_url)
            self.assertTrue(provider.needs_auth)
            self.assertTrue(provider.default_model)

    def test_environment_keys(self):
        for _name, (provider, _base_url, env_var) in EXTRA_PROVIDERS.items():
            with patch.dict(os.environ, {env_var: "sk-test-value"}, clear=True):
                self.assertEqual(AuthManager.load_api_key(provider), "sk-test-value")

    @patch.object(OPENAI_TEMPLATE_MODULE.requests, "get")
    def test_public_catalogues(self, get):
        get.return_value.json.return_value = {"data": [{"id": "some-model"}]}
        for _name, (provider, base_url, _env_var) in EXTRA_PROVIDERS.items():
            OPENAI_TEMPLATE_MODULE.clear_models_cache()
            models = provider.get_models(timeout=10)
            self.assertEqual(list(models), ["some-model"])
            self.assertEqual(get.call_args.args[0], f"{base_url}/models")

    @patch.object(OPENAI_TEMPLATE_MODULE.requests, "get")
    def test_aihorde_catalogue_uses_anonymous_key(self, get):
        get.return_value.json.return_value = {
            "data": [{"id": "koboldcpp/Llama-3.2-3B-Instruct"}]
        }
        models = AIHorde.get_models(timeout=10)
        self.assertEqual(list(models), ["koboldcpp/Llama-3.2-3B-Instruct"])
        self.assertEqual(
            get.call_args.args[0], "https://oai.aihorde.net/v1/models"
        )
        self.assertEqual(
            get.call_args.kwargs["headers"]["Authorization"], "Bearer 0000000000"
        )

    def test_extra_providers_require_a_key_for_generation(self):
        async def collect(provider):
            return [
                chunk
                async for chunk in provider.create_async_generator(
                    provider.default_model,
                    [{"role": "user", "content": "hi"}],
                )
            ]

        for _name, (provider, _base_url, _env_var) in EXTRA_PROVIDERS.items():
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(MissingAuthError):
                    asyncio.run(collect(provider))

    @patch.object(OPENAI_TEMPLATE_MODULE, "StreamSession")
    @patch.object(OPENAI_TEMPLATE_MODULE.requests, "get")
    def test_aihorde_clamps_max_tokens_to_horde_minimum(self, get, session_type):
        get.return_value.json.return_value = {
            "data": [{"id": "koboldcpp/Llama-3.2-3B-Instruct"}]
        }
        session = MagicMock()
        session.__aenter__ = AsyncMock(return_value=session)
        session.__aexit__ = AsyncMock(return_value=False)
        response = MagicMock(status=200, headers={"content-type": "application/json"})
        response.__aenter__ = AsyncMock(return_value=response)
        response.__aexit__ = AsyncMock(return_value=False)
        response.json = AsyncMock(
            return_value={
                "model": "koboldcpp/Llama-3.2-3B-Instruct",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                    }
                ],
            }
        )
        session.post.return_value = response
        session_type.return_value = session

        async def collect():
            return [
                chunk
                async for chunk in AIHorde.create_async_generator(
                    AIHorde.default_model,
                    [{"role": "user", "content": "Reply OK"}],
                    stream=False,
                    max_tokens=8,
                )
            ]

        chunks = asyncio.run(collect())
        self.assertTrue(chunks)
        self.assertEqual(
            session.post.call_args.args[0],
            "https://oai.aihorde.net/v1/chat/completions",
        )
        # The Horde rejects max_tokens below 16 with a 400.
        self.assertEqual(session.post.call_args.kwargs["json"]["max_tokens"], 16)
        self.assertEqual(
            session_type.call_args.kwargs["headers"]["Authorization"],
            "Bearer 0000000000",
        )
