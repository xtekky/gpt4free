"""The static provider table (g4f/Provider/provider_modules.py) and its loader."""

import re
import unittest
from pathlib import Path
from unittest.mock import patch

import g4f.Provider
from g4f.Provider import ProviderLoader
from g4f.Provider.provider_modules import (
    ALIASES, NORMALIZED_ALIASES, PROVIDER_MODULES, REMOTE, REMOTE_PROVIDERS,
)

ROOT = Path(g4f.Provider.__file__).parent
FOLDERS = ("audio", "extra", "free", "hf_space", "local", "needs_auth", "search")


class TestProviderTable(unittest.TestCase):
    def test_every_provider_file_is_listed(self):
        missing = [
            f"{path.parent.name}.{path.stem}"
            for folder in FOLDERS
            for path in sorted((ROOT / folder).glob("*.py"))
            if re.search(rf"^class {path.stem}\b", path.read_text(encoding="utf-8"), re.M)
            and path.stem not in {**PROVIDER_MODULES, **ALIASES}
        ]
        self.assertEqual(missing, [], "add them to g4f/Provider/provider_modules.py")

    def test_every_module_exists(self):
        for name, module in PROVIDER_MODULES.items():
            with self.subTest(name=name):
                if module == REMOTE:
                    self.assertIn(name, REMOTE_PROVIDERS)
                    continue
                path = ROOT.joinpath(*module.split("."))
                self.assertTrue(path.with_suffix(".py").is_file()
                                or (path / "__init__.py").is_file(), module)

    def test_aliases_point_to_providers(self):
        for target in {*ALIASES.values(), *NORMALIZED_ALIASES.values()} - {"AnyProvider"}:
            self.assertIn(target, PROVIDER_MODULES)


class TestProviderLoader(unittest.TestCase):
    def test_resolve_does_not_import(self):
        with patch.object(ProviderLoader, "_load", side_effect=AssertionError):
            for name, expected in {
                "Gemini": "Gemini", "gemini": "Gemini", "gemini-cli": "GeminiCLI",
                "agent_tools": "AgentTools", "Agent": "AgentTools", "WebGPU": "LlamaCpp",
                "OpenaiChat": "ChatGPT", "default": "AnyProvider", "OpenRouter": "OpenRouter",
                "Nope": None,
            }.items():
                with self.subTest(name=name):
                    self.assertEqual(ProviderLoader.resolve(name), expected)

    def test_lookup_does_not_depend_on_what_was_loaded(self):
        # "openrouter" belongs to the live registry. It used to be this
        # provider as soon as anything had loaded "OpenRouter".
        with patch.dict(ProviderLoader.loaded):
            self.assertIsNotNone(ProviderLoader.from_name("OpenRouter"))
            with self.assertRaises(ImportError):
                ProviderLoader.from_name("openrouter")

    def test_names_share_one_class(self):
        self.assertIs(ProviderLoader.from_name("chatgpt"), ProviderLoader.from_name("OpenaiChat"))

    def test_a_missing_dependency_is_named(self):
        # Every ImportError used to end up as "Provider not found".
        error = ModuleNotFoundError("No module named 'some_dependency'")
        with patch.dict(ProviderLoader.loaded, clear=True), \
                patch("g4f.Provider.importlib.import_module", side_effect=error):
            with self.assertRaisesRegex(ImportError, "some_dependency"):
                ProviderLoader.from_name("Gemini")


if __name__ == "__main__":
    unittest.main()
