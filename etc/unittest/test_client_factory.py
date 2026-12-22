from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlparse

import requests

from g4f.client.factory import AbstractClientFactory


class TestLiveProviderRegistry(unittest.TestCase):
    """The live provider list is fetched while ``g4f.Provider`` is imported.

    It used to be an unbounded ``requests.get`` and an exception escaped from
    ``import g4f.gui``, so offline devices either hung on the splash screen
    or crashed on startup.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "providers.json"
        self._saved = AbstractClientFactory._live_providers
        AbstractClientFactory._live_providers = {}

    def tearDown(self):
        AbstractClientFactory._live_providers = self._saved
        self.tmp.cleanup()

    def test_offline_uses_fallback_without_raising(self):
        with patch(
            "g4f.client.factory.requests.get",
            side_effect=requests.ConnectionError("offline"),
        ) as get:
            data = AbstractClientFactory._load_live_providers(self.path)
        self.assertIn("default", data["providers"])
        self.assertEqual(data["defaultModels"]["default"], "auto")
        self.assertEqual(get.call_args.kwargs.get("timeout"), 10)
        self.assertFalse(self.path.exists())

    def test_cached_registry_skips_network(self):
        self.path.write_text(
            json.dumps({"providers": {"cached": {}}, "defaultModels": {}})
        )
        with patch("g4f.client.factory.requests.get") as get:
            data = AbstractClientFactory._load_live_providers(self.path)
        self.assertEqual(list(data["providers"]), ["cached"])
        get.assert_not_called()

    def test_downloaded_registry_is_cached(self):
        payload = {"providers": {"live": {"label": "live"}}, "defaultModels": {}}
        response = Mock()
        response.json.return_value = payload
        with patch("g4f.client.factory.requests.get", return_value=response):
            data = AbstractClientFactory._load_live_providers(self.path)
        self.assertEqual(data, payload)
        self.assertEqual(json.loads(self.path.read_text()), payload)

    def test_default_provider_resolves_offline(self):
        # Force the live-registry branch: while g4f.Provider is still being
        # imported its lazy ``convert`` map cannot resolve "default", which is
        # exactly the path that reached the network during ``import g4f.gui``.
        with patch(
            "g4f.client.factory.requests.get",
            side_effect=requests.ConnectionError("offline"),
        ), patch("g4f.client.factory.ProviderUtils") as utils:
            utils.convert = {}
            utils.get_by_label.side_effect = ValueError("not a label")
            provider = AbstractClientFactory.create_provider(None, "default")
        self.assertEqual(
            (urlparse(provider.base_url).scheme, urlparse(provider.base_url).hostname),
            ("https", "g4f.space"),
        )
        self.assertEqual(provider.default_model, "auto")

    def test_url_less_registry_entry_resolves_provider_label(self):
        from g4f.Provider.free.KiloCode import KiloCode

        AbstractClientFactory._live_providers = {
            "providers": {"kilo": {"provider": "Kilo"}},
            "defaultModels": {},
        }
        self.assertIs(AbstractClientFactory.create_provider(None, "kilo"), KiloCode)

    def test_unknown_url_less_registry_entry_still_fails(self):
        AbstractClientFactory._live_providers = {
            "providers": {"missing": {"provider": "not-a-provider"}},
            "defaultModels": {},
        }
        with self.assertRaisesRegex(ValueError, "No valid base URL"):
            AbstractClientFactory.create_provider(None, "missing")


if __name__ == "__main__":
    unittest.main()
