"""Regressions found while typing the providers."""
from __future__ import annotations

import importlib
import unittest
from unittest.mock import MagicMock, patch

from g4f.providers.response import RawResponse


class TestRawResponse(unittest.TestCase):
    def test_str_is_empty(self):
        response = RawResponse(type="usage", total_tokens=3)
        self.assertEqual(str(response), "")
        self.assertEqual(response.get_dict(), {"type": "usage", "total_tokens": 3})


class TestCohereModels(unittest.TestCase):
    def test_get_models_loads_stored_api_key(self):
        from g4f.Provider.needs_auth.Cohere import Cohere

        reply = MagicMock()
        reply.json.return_value = {
            "models": [{"name": "command-a", "endpoints": ["chat"], "supports_vision": True}]
        }
        with patch.object(Cohere, "models", []), \
             patch.object(Cohere, "vision_models", []), \
             patch("g4f.Provider.needs_auth.Cohere.AuthManager.load_api_key", return_value="stored") as load, \
             patch("g4f.Provider.needs_auth.Cohere.requests.get", return_value=reply) as get:
            self.assertEqual(Cohere.get_models(), ["command-a"])
            self.assertEqual(Cohere.vision_models, ["command-a"])
        load.assert_called_once()
        self.assertEqual(get.call_args.kwargs["headers"], {"Authorization": "Bearer stored"})


class TestAzureMissingKey(unittest.IsolatedAsyncioTestCase):
    async def test_missing_key_names_the_support_server(self):
        from g4f.Provider.needs_auth.Azure import Azure

        with patch.object(Azure, "routes", {"gpt-x": "https://example.invalid/chat"}), \
             patch.object(Azure, "api_keys", {"other-model": "key"}):
            with self.assertRaises(ValueError) as caught:
                async for _ in Azure.create_async_generator("gpt-x", [{"role": "user", "content": "hi"}]):
                    pass
        self.assertIn("discord.gg", str(caught.exception))


class TestPollinationsAudioLink(unittest.IsolatedAsyncioTestCase):
    async def test_link_without_download_defines_headers(self):
        from g4f.Provider.audio.PollinationsAudio import PollinationsAudio
        from g4f.providers.response import AudioResponse

        chunks = [
            chunk
            async for chunk in PollinationsAudio._create_speech(
                model="openai-audio",
                messages=[{"role": "user", "content": "hello"}],
                prompt=None,
                api_key="pk_test",
                proxy=None,
                audio={"voice": "alloy"},
                download_media=False,
            )
        ]
        self.assertEqual(len(chunks), 1)
        self.assertIsInstance(chunks[0], AudioResponse)
        self.assertIn("key=pk_test", chunks[0].data)


class TestBlackboxProPremiumModels(unittest.TestCase):
    def test_premium_account_gets_full_model_list(self):
        from g4f.Provider.needs_auth.BlackboxPro import BlackboxPro

        with patch.object(BlackboxPro, "_find_session_in_har_files", return_value={"user": {}}), \
             patch.object(BlackboxPro, "_check_premium_access", return_value=True):
            self.assertEqual(BlackboxPro.get_models(), BlackboxPro.models)


class TestAgentToolsDefaultModel(unittest.TestCase):
    def test_default_model_matches_models(self):
        from g4f.Provider.free.AgentTools import AgentTools

        self.assertEqual(AgentTools.default_model, AgentTools.models[0])


class TestOpenaiTemplateReadResponse(unittest.IsolatedAsyncioTestCase):
    async def test_empty_choices_does_not_crash(self):
        from g4f.Provider.template.OpenaiTemplate import read_response

        class Response:
            ok = True
            status = 200
            headers = {"content-type": "application/json"}

            async def json(self):
                return {"choices": []}

        chunks = [
            chunk
            async for chunk in read_response(Response(), False, "hi", {}, False, yield_request=False)
        ]
        self.assertEqual(chunks, [])

    async def test_media_response_does_not_reference_undefined_model(self):
        from g4f.Provider.template.OpenaiTemplate import read_response

        class Response:
            ok = True
            status = 200
            headers = {"content-type": "image/png"}

        async def fake_save(response, prompt, tags):
            self.assertEqual(tags, [])
            yield "media"

        # patch.object on the module itself: g4f.Provider.template exports
        # the OpenaiTemplate class under the submodule's name, and
        # mock.patch's dotted lookup traverses attributes on Python 3.10,
        # resolving to the class instead of the module.
        module = importlib.import_module("g4f.Provider.template.OpenaiTemplate")
        with patch.object(module, "save_response_media", fake_save):
            chunks = [
                chunk
                async for chunk in read_response(Response(), False, "hi", {}, False, yield_request=False)
            ]
        self.assertEqual(chunks, ["media"])
