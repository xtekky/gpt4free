"""Outgoing ``/models`` request caching and client identification."""

from __future__ import annotations

import importlib
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from g4f.Provider.template import OpenaiTemplate
from g4f.version import get_user_agent

OPENAI_TEMPLATE_MODULE = importlib.import_module(
    "g4f.Provider.template.OpenaiTemplate"
)


class ModelsProvider(OpenaiTemplate):
    base_url = "https://models-cache.example/v1"
    backup_url = None
    working = True
    needs_auth = False
    models_needs_auth = False
    default_model = None
    ssl = None


def _response(payload):
    response = MagicMock()
    response.json.return_value = payload
    return response


class TestModelsCache(unittest.TestCase):
    def setUp(self):
        self._cache_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._cache_dir.cleanup)
        env = patch.dict(
            os.environ,
            {
                "G4F_MODELS_CACHE_FILE": os.path.join(
                    self._cache_dir.name, "models_cache.json"
                )
            },
        )
        env.start()
        self.addCleanup(env.stop)
        ModelsProvider.models = {}
        ModelsProvider.image_models = []
        ModelsProvider.vision_models = []
        ModelsProvider.models_count = {}
        OPENAI_TEMPLATE_MODULE.clear_models_cache()

    def test_user_agent_contains_package_and_version(self):
        user_agent = get_user_agent()
        self.assertTrue(user_agent.startswith("g4f/"))
        self.assertNotIn("g4f/v", user_agent)

    def test_models_request_sends_user_agent(self):
        response = _response({"data": [{"id": "cached-model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            models = ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(models, {"cached-model": {"id": "cached-model"}})
        headers = get.call_args.kwargs["headers"]
        self.assertEqual(headers["User-Agent"], get_user_agent())

    def test_empty_model_list_is_cached(self):
        response = _response({"data": []})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            self.assertEqual(ModelsProvider.get_models(api_key="sk-test"), {})
            self.assertEqual(ModelsProvider.get_models(api_key="sk-test"), {})

        self.assertEqual(get.call_count, 1)

    def test_cache_is_keyed_by_api_key(self):
        response = _response({"data": []})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            ModelsProvider.get_models(api_key="sk-first")
            ModelsProvider.get_models(api_key="sk-second")

        self.assertEqual(get.call_count, 2)

    def test_expired_cache_is_refetched(self):
        response = _response({"data": []})
        with patch.object(
            OPENAI_TEMPLATE_MODULE, "_MODELS_CACHE_TTL", 0
        ), patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            ModelsProvider.get_models(api_key="sk-test")
            ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(get.call_count, 2)

    def test_models_cache_persists_to_file(self):
        cache_file = os.path.join(self._cache_dir.name, "persisted.json")
        response = _response({"data": [{"id": "disk-model"}]})
        with patch.dict(
            os.environ, {"G4F_MODELS_CACHE_FILE": cache_file}
        ), patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            self.assertEqual(
                ModelsProvider.get_models(api_key="sk-test"),
                {"disk-model": {"id": "disk-model"}},
            )
            self.assertTrue(os.path.exists(cache_file))

            # Simulate a restart: drop in-memory state, keep the file.
            with OPENAI_TEMPLATE_MODULE._models_cache_lock:
                OPENAI_TEMPLATE_MODULE._models_cache.clear()
            OPENAI_TEMPLATE_MODULE._models_cache_loaded = False
            ModelsProvider.models = {}

            models = ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(models, {"disk-model": {"id": "disk-model"}})
        self.assertEqual(get.call_count, 1)

    def test_clear_models_cache_removes_file(self):
        response = _response({"data": []})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ):
            ModelsProvider.get_models(api_key="sk-test")
        cache_file = OPENAI_TEMPLATE_MODULE._models_cache_file()
        self.assertTrue(os.path.exists(cache_file))

        OPENAI_TEMPLATE_MODULE.clear_models_cache()

        self.assertFalse(os.path.exists(cache_file))

    def test_cache_is_keyed_by_base_url(self):
        response = _response({"data": [{"id": "model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            ModelsProvider.get_models(
                api_key="sk-test", base_url="https://one.example/v1"
            )
            ModelsProvider.get_models(
                api_key="sk-test", base_url="https://two.example/v1"
            )
            ModelsProvider.get_models(
                api_key="sk-test", base_url="https://one.example/v1"
            )

        self.assertEqual(get.call_count, 2)

    def test_cache_is_not_shared_between_providers(self):
        class OtherProvider(ModelsProvider):
            pass

        OtherProvider.models = {}
        response = _response({"data": [{"id": "model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            ModelsProvider.get_models(api_key="sk-test")
            OtherProvider.get_models(api_key="sk-test")

        self.assertEqual(get.call_count, 2)

    def test_api_key_and_base_url_are_not_stored_on_disk(self):
        response = _response({"data": [{"id": "model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ):
            ModelsProvider.get_models(api_key="sk-secret-value")

        with open(OPENAI_TEMPLATE_MODULE._models_cache_file()) as file:
            contents = file.read()
        self.assertNotIn("sk-secret-value", contents)
        self.assertNotIn("models-cache.example", contents)

    def test_corrupt_cache_file_is_ignored(self):
        cache_file = OPENAI_TEMPLATE_MODULE._models_cache_file()
        with open(cache_file, "w") as file:
            file.write("not json {")
        response = _response({"data": [{"id": "model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            models = ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(models, {"model": {"id": "model"}})
        self.assertEqual(get.call_count, 1)

    def test_disk_cache_can_be_disabled(self):
        response = _response({"data": [{"id": "model"}]})
        with patch.dict(
            os.environ, {"G4F_MODELS_CACHE_FILE": ""}
        ), patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            self.assertIsNone(OPENAI_TEMPLATE_MODULE._models_cache_file())
            ModelsProvider.get_models(api_key="sk-test")
            ModelsProvider.get_models(api_key="sk-test")

        # In-memory caching still applies, nothing was written.
        self.assertEqual(get.call_count, 1)
        self.assertFalse(
            os.path.exists(os.path.join(self._cache_dir.name, "models_cache.json"))
        )

    def test_failed_fetch_is_not_cached(self):
        response = _response({"data": [{"id": "model"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests,
            "get",
            side_effect=[OSError("connection refused"), response],
        ) as get:
            with self.assertRaises(OSError):
                ModelsProvider.get_models(api_key="sk-test")
            models = ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(models, {"model": {"id": "model"}})
        self.assertEqual(get.call_count, 2)

    def test_returned_models_can_be_pruned_without_corrupting_cache(self):
        response = _response({"data": [{"id": "keep"}, {"id": "drop"}]})
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ) as get:
            models = ModelsProvider.get_models(api_key="sk-test")
            del models["drop"]
            again = ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(get.call_count, 1)
        self.assertEqual(sorted(again), ["drop", "keep"])
        self.assertEqual(sorted(ModelsProvider.models), ["drop", "keep"])

    def test_image_and_vision_models_are_not_duplicated(self):
        ModelsProvider.vision_models = ["static-vision"]
        response = _response(
            {
                "data": [
                    {"id": "chat", "vision": True},
                    {"id": "pic", "image": True, "vision": True},
                ]
            }
        )
        with patch.object(
            OPENAI_TEMPLATE_MODULE.requests, "get", return_value=response
        ):
            ModelsProvider.get_models(api_key="sk-test")
            OPENAI_TEMPLATE_MODULE.clear_models_cache()
            ModelsProvider.get_models(api_key="sk-test")

        self.assertEqual(ModelsProvider.image_models, ["pic"])
        self.assertEqual(
            ModelsProvider.vision_models, ["static-vision", "chat", "pic"]
        )

    def test_static_models_never_fetch(self):
        class StaticProvider(OpenaiTemplate):
            base_url = ""
            backup_url = None
            models = ["static-model"]

        with patch.object(OPENAI_TEMPLATE_MODULE.requests, "get") as get:
            self.assertEqual(StaticProvider.get_models(), ["static-model"])

        get.assert_not_called()
