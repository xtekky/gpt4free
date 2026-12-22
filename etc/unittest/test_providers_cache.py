import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from g4f.config import AppConfig
    from g4f.gui.server import api as api_module
    from g4f.gui.server.api import Api

    has_requirements = True
except Exception:
    has_requirements = False


@unittest.skipUnless(has_requirements, "gui server requirements missing")
class TestProvidersCacheStaleness(unittest.TestCase):
    """providers.json must not be trusted outside dev mode when stale.

    Regression: the only staleness check was an mtime TTL gated on
    AppConfig.dev, so a packaged providers.json missing newly added
    (working) providers was served forever in normal/demo installs.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache_file = Path(self.tmp.name) / "providers.json"
        patcher = patch.object(
            Api, "_providers_cache_file", staticmethod(lambda: self.cache_file)
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        # Isolate the in-memory cache and the writable flag.
        self._saved_memory = (
            Api._providers_memory_cache,
            Api._providers_memory_key,
            Api._providers_memory_at,
        )
        self._saved_writable = api_module._providers_cache_writable
        self._saved_dev, self._saved_demo = AppConfig.dev, AppConfig.demo
        Api._providers_memory_cache = None
        api_module._providers_cache_writable = True
        AppConfig.dev = False
        AppConfig.demo = False

        def restore():
            (
                Api._providers_memory_cache,
                Api._providers_memory_key,
                Api._providers_memory_at,
            ) = self._saved_memory
            api_module._providers_cache_writable = self._saved_writable
            AppConfig.dev, AppConfig.demo = self._saved_dev, self._saved_demo

        self.addCleanup(restore)

    def write_cache(self, providers):
        self.cache_file.write_text(json.dumps(providers), encoding="utf-8")

    def test_stale_cache_rejected_without_dev_mode(self):
        self.write_cache([{"name": "AnyProvider"}, {"name": "NoLongerWorking"}])
        self.assertIsNone(Api._read_providers_cache())

    def test_stale_cache_rejected_in_demo_mode(self):
        AppConfig.demo = True
        self.write_cache([{"name": "AnyProvider"}])
        self.assertIsNone(Api._read_providers_cache())

    def test_current_cache_is_used_without_dev_mode(self):
        current = Api._with_any_provider(
            [
                Api._provider_info(provider)
                for provider in api_module.Provider.__providers__
                if provider.working
            ]
        )
        self.write_cache(current)
        self.assertEqual(Api._read_providers_cache(), current)

    def test_get_providers_rebuilds_and_rewrites_stale_cache(self):
        self.write_cache([{"name": "AnyProvider"}])
        with patch.object(api_module, "storage") as storage:
            storage.get.return_value = None
            result = Api.get_providers()
        names = {provider["name"] for provider in result}
        expected = {"AnyProvider"} | {
            provider.__name__
            for provider in api_module.Provider.__providers__
            if provider.working
        }
        self.assertEqual(names, expected)
        rewritten = json.loads(self.cache_file.read_text(encoding="utf-8"))
        self.assertEqual({provider["name"] for provider in rewritten}, expected)

    def test_malformed_cache_is_rejected(self):
        for payload in ({"name": "AnyProvider"}, [{"label": "no name"}], ["x"]):
            with self.subTest(payload=payload):
                self.write_cache(payload)
                self.assertIsNone(Api._read_providers_cache())


if __name__ == "__main__":
    unittest.main()
