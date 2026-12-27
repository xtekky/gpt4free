from __future__ import annotations

import unittest

from g4f.client.service import get_model_and_provider, resolve_provider_default_model
from g4f.providers.base_provider import ProviderModelMixin


def _provider(default_model, models):
    class Dummy(ProviderModelMixin):
        working = True
        supports_stream = True

    Dummy.default_model = default_model
    Dummy.models = models
    Dummy.models_loaded = True
    return Dummy


class TestEmptyModelDefault(unittest.TestCase):
    def test_get_model_empty_falls_back_to_first_model(self):
        provider = _provider(None, ["model-a", "model-b"])
        self.assertEqual(provider.get_model(""), "model-a")
        self.assertEqual(provider.get_model("  "), "model-a")

    def test_get_model_empty_prefers_default_then_free(self):
        self.assertEqual(_provider("d", ["a"]).get_model(""), "d")
        self.assertEqual(_provider(None, ["a", "b/free"]).get_model("auto"), "b/free")

    def test_get_model_explicit_unchanged(self):
        provider = _provider(None, ["model-a"])
        self.assertEqual(provider.get_model("other"), "other")
        self.assertEqual(provider.get_model("model-a"), "model-a")

    def test_resolve_provider_default_model(self):
        provider = _provider(None, ["model-a", "model-b"])
        self.assertEqual(resolve_provider_default_model(provider, ""), "model-a")
        self.assertEqual(resolve_provider_default_model(provider, "auto"), "model-a")
        self.assertEqual(resolve_provider_default_model(provider, "x"), "x")
        self.assertEqual(
            resolve_provider_default_model(_provider("d", ["a"]), ""), "d"
        )

    def test_get_model_and_provider_explicit_provider_empty_model(self):
        provider = _provider(None, ["model-a"])
        model, resolved = get_model_and_provider("", provider, logging=False)
        self.assertEqual(model, "model-a")
        self.assertIs(resolved, provider)


if __name__ == "__main__":
    unittest.main()
