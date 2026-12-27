"""Native-binary (pyaot) regression tests.

Heiner's binary log (2026-12-23): ``[g4f v-None]``, /backend-api/v2/status
raised ``TypeError: expected str, got 'list' (Any conversion check in
pyaot)``, /chat/ raised ``NoneType is not async iterable`` and then
segfaulted, and debug logging/colors were missing. CPython tolerates
all of these shapes; the tests below simulate the strict conversion
and pin the normalized boundaries.
"""

import inspect
import os
import unittest
from unittest.mock import patch

try:
    import flask  # noqa: F401

    has_flask = True
except ImportError:
    has_flask = False


def strict_str_list(values):
    """Simulate pyaot's Any -> list[str] conversion check."""
    result = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError(
                f"expected str, got '{type(value).__name__}' "
                "(Any conversion check in pyaot)"
            )
        result.append(value)
    return result


class TestNormalizeModelNames(unittest.TestCase):
    def test_provider_return_shapes(self):
        from g4f.providers.provider_info import normalize_model_names

        cases = [
            (["a", "b"], ["a", "b"]),
            ({"a": {"id": "a"}, "b": {}}, ["a", "b"]),  # OpenaiTemplate dict
            ([{"id": "a"}, {"name": "b"}, {"id": ["x"]}], ["a", "b"]),
            ([["a", "b"], "c"], ["a", "b", "c"]),  # nested/grouped
            ([{"group": "g", "models": ["a"]}], ["a"]),
            ("a", ["a"]),
            (None, []),
            ([None, 1], ["1"]),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(
                    strict_str_list(normalize_model_names(raw)), expected
                )

    def test_normalize_version_never_returns_list(self):
        from g4f.providers.provider_info import normalize_version as _normalize_version

        self.assertEqual(_normalize_version("v9.2.8"), "9.2.8")
        self.assertIsNone(_normalize_version(None))
        self.assertIsNone(_normalize_version(["9.2.8"]))
        self.assertIsNone(_normalize_version(""))


class TestProviderInfoShapes(unittest.TestCase):
    def test_list_attributes_are_coerced(self):
        from g4f.providers.provider_info import provider_info, with_any_provider

        class Fake:
            __name__ = "Fake"
            label = ["not", "a", "string"]
            parent = ["Parent"]
            login_url = ["https://example.com"]
            image_models = "not-a-list"
            active_by_default = None
            needs_auth = 1
            live = ["yes"]

        info = provider_info(Fake)
        for key in ("name", "label", "parent", "login_url"):
            self.assertIsInstance(info[key], str, key)
        self.assertEqual(info["live"], 1)
        self.assertIs(info["auth"], True)
        # Non-dict cache entries are dropped, not crashed on.
        self.assertEqual(
            [p["name"] for p in with_any_provider(["junk", info])],
            ["AnyProvider", "Fake"],
        )


class TestModelMapAnnotation(unittest.TestCase):
    def test_list_alias_values_are_not_annotated_str(self):
        # command-r7b maps to a list of alias targets; the class
        # annotation must admit that or pyaot raises on access.
        from g4f.providers.any_provider import AnyModelProviderMixin

        annotation = AnyModelProviderMixin.__annotations__["model_map"]
        self.assertIn("Any", str(annotation))
        values = [
            value
            for providers in AnyModelProviderMixin.model_map.values()
            for value in providers.values()
        ]
        self.assertTrue(any(isinstance(v, list) for v in values))


@unittest.skipUnless(has_flask, "flask missing")
class TestStatusEndpoint(unittest.TestCase):
    def test_status_does_not_probe_providers_live(self):
        from g4f.gui import get_gui_app
        from g4f.gui.server.api import Api

        app = get_gui_app()
        client = app.test_client()
        with patch.object(
            Api, "get_all_models", side_effect=AssertionError("live probe")
        ), patch.object(
            Api,
            "get_providers",
            return_value=[
                {"name": "AnyProvider"},
                {"name": "Fake", "working": True},
                "junk-entry",
            ],
        ), patch.object(
            Api,
            "get_version",
            return_value={"version": None, "latest_version": ["x"]},
        ):
            response = client.get("/backend-api/v2/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["total_providers"], 2)
        self.assertEqual(data["working_providers"], 1)
        self.assertGreater(data["total_models"], 0)
        self.assertIsNone(data["version"])

    def test_backend_views_are_sync(self):
        # Async Flask views need the asgiref bridge, which in the
        # native binary returned None where an async iterable was
        # expected. Views must be plain sync callables.
        from g4f.gui import get_gui_app

        app = get_gui_app()
        for rule in app.url_map.iter_rules():
            view = app.view_functions[rule.endpoint]
            self.assertFalse(
                inspect.iscoroutinefunction(view),
                f"{rule.rule} view is async",
            )


class TestDebugAndColors(unittest.TestCase):
    def test_resolve_use_colors(self):
        from g4f.debug import resolve_use_colors

        with patch.dict(os.environ, {}, clear=True):
            with patch("sys.stderr") as stderr, patch("sys.stdout") as stdout:
                stderr.isatty.return_value = True
                stdout.isatty.return_value = False
                self.assertTrue(resolve_use_colors(None))
                stderr.isatty.return_value = False
                self.assertFalse(resolve_use_colors(None))
        with patch.dict(os.environ, {"NO_COLOR": "1", "FORCE_COLOR": "1"}):
            self.assertFalse(resolve_use_colors(None))
        with patch.dict(os.environ, {"FORCE_COLOR": "1"}, clear=True):
            self.assertTrue(resolve_use_colors(None))
        self.assertFalse(resolve_use_colors(False))
        self.assertTrue(resolve_use_colors(True))

    def test_env_flag(self):
        from g4f.debug import env_flag as _env_flag

        with patch.dict(os.environ, {"G4F_DEBUG": "1"}):
            self.assertTrue(_env_flag("G4F_DEBUG"))
        with patch.dict(os.environ, {"G4F_DEBUG": "0"}):
            self.assertFalse(_env_flag("G4F_DEBUG"))


class TestNativeVersionStamp(unittest.TestCase):
    def test_build_stamps_g4f_version_into_entry(self):
        import importlib.util
        import pathlib
        import tempfile

        build_py = (
            pathlib.Path(__file__).resolve().parents[2]
            / "etc"
            / "native"
            / "build.py"
        )
        spec = importlib.util.spec_from_file_location("native_build", build_py)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(module, "g4f_version", return_value="9.9.9"):
                entry, _ = module.stage(
                    "ffi-only", [], pathlib.Path(tmp), pathlib.Path(tmp)
                )
            text = entry.read_text()
        self.assertIn("setdefault('G4F_VERSION', '9.9.9')", text)


if __name__ == "__main__":
    unittest.main()
