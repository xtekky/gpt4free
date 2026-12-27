from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from g4f.gui.server.api import Api
from g4f.providers.base_provider import ProviderModelMixin, get_model_tags


class DummyProvider(ProviderModelMixin):
    default_model = "gpt-4o"
    default_image_model = "flux"
    default_vision_model = "gpt-4o"
    models = ["gpt-4o", "flux", "tts", "other"]
    image_models = ["flux"]
    vision_models = ["gpt-4o"]
    audio_models = ["tts"]
    video_models = ["video"]
    models_tags = {"gpt-4o": ["custom"]}


class TestModelTags(unittest.TestCase):
    def test_capabilities_are_tags(self):
        self.assertEqual(get_model_tags(DummyProvider, "flux"), ["image"])
        self.assertEqual(get_model_tags(DummyProvider, "gpt-4o"), ["vision", "custom"])
        self.assertEqual(get_model_tags(DummyProvider, "tts"), ["audio"])
        self.assertEqual(get_model_tags(DummyProvider, "video"), ["video"])
        self.assertEqual(get_model_tags(DummyProvider, "unknown"), [])

    def test_defaults_are_not_swapped(self):
        # image = generation, vision = understanding
        self.assertEqual(DummyProvider.default_image_model, "flux")
        self.assertEqual(DummyProvider.default_vision_model, "gpt-4o")
        self.assertIn("image", get_model_tags(DummyProvider, "flux"))
        self.assertNotIn("vision", get_model_tags(DummyProvider, "flux"))
        self.assertIn("vision", get_model_tags(DummyProvider, "gpt-4o"))
        self.assertNotIn("image", get_model_tags(DummyProvider, "gpt-4o"))

    def test_upstream_flags_and_tags_are_merged(self):
        model = {"tags": ["custom", "vision"], "image": True}
        self.assertEqual(
            get_model_tags(DummyProvider, "other", model),
            ["custom", "vision", "image"],
        )

    def test_missing_capability_lists_are_ignored(self):
        class MinimalProvider:
            pass

        self.assertEqual(get_model_tags(MinimalProvider, "model"), [])

    def test_gui_model_list_uses_tags_instead_of_booleans(self):
        with patch(
            "g4f.gui.server.api.ProviderLoader.from_name", return_value=DummyProvider
        ):
            models = asyncio.run(Api.get_provider_models("DummyProvider"))
        by_id = {model["id"]: model for model in models}
        self.assertEqual(by_id["flux"]["tags"], ["image"])
        self.assertEqual(by_id["gpt-4o"]["tags"], ["vision", "custom"])
        for model in by_id.values():
            self.assertNotIn("image", model)
            self.assertNotIn("vision", model)
            self.assertNotIn("audio", model)
            self.assertNotIn("video", model)

    def test_v1_models_uses_tags_instead_of_booleans(self):
        import g4f.api
        from fastapi.testclient import TestClient

        app = g4f.api.create_app()
        with patch.object(
            g4f.api.AnyProvider,
            "get_models",
            new=AsyncMock(return_value=["flux", "gpt-4o"]),
        ), patch(
            "g4f.providers.provider_router.ProviderRouter.get_provider_models",
            new=AsyncMock(return_value=[]),
        ):
            response = TestClient(app).get("/v1/models")
        self.assertEqual(response.status_code, 200)
        models = {model["id"]: model for model in response.json()["data"]}
        self.assertEqual(models["flux"]["tags"], ["image"])
        self.assertEqual(models["gpt-4o"]["tags"], ["vision"])
        for model in models.values():
            self.assertNotIn("image", model)
            self.assertNotIn("vision", model)

    def test_provider_models_uses_tags_instead_of_booleans(self):
        import g4f.api
        from fastapi.testclient import TestClient

        app = g4f.api.create_app()
        with patch.object(
            g4f.api.AbstractClientFactory,
            "create_provider",
            return_value=DummyProvider,
        ), patch(
            "g4f.providers.provider_router.ProviderRouter.get_provider_models",
            new=AsyncMock(
                return_value=["flux", {"id": "gpt-4o", "vision": True}, "other"]
            ),
        ):
            response = TestClient(app).get("/api/DummyProvider/models")
        self.assertEqual(response.status_code, 200)
        models = {model["id"]: model for model in response.json()["data"]}
        self.assertEqual(models["flux"]["tags"], ["image"])
        self.assertEqual(models["gpt-4o"]["tags"], ["vision", "custom"])
        self.assertEqual(models["other"]["tags"], [])
        for model in models.values():
            self.assertNotIn("image", model)
            self.assertNotIn("vision", model)
            self.assertNotIn("audio", model)
            self.assertNotIn("video", model)


if __name__ == "__main__":
    unittest.main()
