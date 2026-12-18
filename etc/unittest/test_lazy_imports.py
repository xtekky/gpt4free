from __future__ import annotations

import asyncio
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import g4f.requests as requests_module
from g4f.errors import MissingRequirementsError

__all__ = ["TestLazyImports"]


class TestLazyImports(unittest.TestCase):
    """``import g4f`` must not load the heavy optional backends.

    It used to drag in aiohttp, curl_cffi, the CDP browser stack and
    the MCP server (via ``g4f.requests``' eager imports and the client
    factory's provider-template import) before any user code ran, and
    then requests/Pillow (via ``g4f.image``) and pydantic (via the
    client stub models) as well. ``g4f.__version__`` also used to be
    resolved eagerly, dragging in ``importlib.metadata`` (and with it
    ``email``/``zipfile``) plus ``subprocess`` (via ``g4f.version``);
    the version now resolves on first access.
    """

    def run_in_subprocess(self, code: str) -> None:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_import_g4f_loads_no_heavy_backends(self) -> None:
        self.run_in_subprocess(
            "import sys\n"
            "import g4f\n"
            "heavy = [m for m in ('aiohttp', 'curl_cffi', 'g4f.mcp',"
            " 'g4f.requests.cdp', 'g4f.requests.cdp_browser', 'webview',"
            " 'requests', 'urllib3', 'PIL', 'pydantic',"
            " 'g4f.client.stubs', 'importlib.metadata', 'email',"
            " 'zipfile', 'shutil', 'platformdirs', 'browser_cookie3')"
            " if m in sys.modules]\n"
            "assert not heavy, f'heavy modules loaded on import g4f: {heavy}'\n"
        )

    def test_cookie_browsers_load_on_first_access(self) -> None:
        # g4f.cookies used to import platformdirs and browser_cookie3
        # eagerly; both drag in tempfile/shutil, so with the full
        # optional dependencies installed `import g4f` loaded shutil
        # and the test above failed outside CI's minimum-requirements
        # environment. The browser loaders now resolve on first access
        # with the same names and missing-dependency fallbacks, and a
        # BROWSERS list assigned before first access (cli/gui filter it
        # in place) is not overwritten by the lazy load.
        self.run_in_subprocess(
            "import sys\n"
            "import g4f.cookies as cookies\n"
            "assert 'platformdirs' not in sys.modules\n"
            "assert 'browser_cookie3' not in sys.modules\n"
            "assert 'shutil' not in sys.modules\n"
            "assert 'BROWSERS' in dir(cookies)\n"
            "names = [browser.__name__ for browser in cookies.BROWSERS]\n"
            "if cookies.has_browser_cookie3:\n"
            "    assert names[0] == 'g4f', names\n"
            "    assert 'chrome' in names and 'firefox' in names, names\n"
            "    assert 'browser_cookie3' in sys.modules\n"
            "else:\n"
            "    assert names == [], names\n"
            "assert cookies.has_platformdirs == ('platformdirs' in sys.modules)\n"
            "try:\n"
            "    cookies.no_such_attribute\n"
            "except AttributeError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected AttributeError')\n"
        )
        self.run_in_subprocess(
            "import g4f.cookies as cookies\n"
            "cookies.BROWSERS = []\n"
            "assert isinstance(cookies.has_browser_cookie3, bool)\n"
            "assert cookies.BROWSERS == []\n"
            "assert cookies.load_cookies_from_browsers(\n"
            "    'example.com', raise_requirements_error=False) == {}\n"
        )

    def test_version_resolves_on_first_access(self) -> None:
        # __version__ is lazy (PEP 562) on both g4f and g4f.version,
        # but must keep behaving like the eager attribute: same value
        # everywhere, from-importable, listed by dir(), cached, and
        # unknown attributes still raise AttributeError.
        self.run_in_subprocess(
            "import sys\n"
            "import g4f\n"
            "import g4f.version\n"
            "assert 'importlib.metadata' not in sys.modules\n"
            "assert '__version__' in dir(g4f)\n"
            "assert '__version__' in dir(g4f.version)\n"
            "version = g4f.__version__\n"
            "assert version is None or isinstance(version, str), version\n"
            "assert version == g4f.version.__version__\n"
            "assert version == g4f.version.utils.current_version\n"
            "from g4f import __version__ as from_imported\n"
            "assert from_imported == version\n"
            "assert g4f.__dict__['__version__'] == version  # cached\n"
            "try:\n"
            "    g4f.no_such_attribute\n"
            "except AttributeError:\n"
            "    pass\n"
            "else:\n"
            "    raise AssertionError('expected AttributeError')\n"
        )

    def test_stubs_load_on_first_response(self) -> None:
        # Constructing a Client stays light; the stub models (and
        # pydantic, when installed) load when a response is built, and
        # the built response is the real stub type.
        self.run_in_subprocess(
            "import sys\n"
            "import g4f\n"
            "client = g4f.Client()\n"
            "heavy = [m for m in ('requests', 'PIL', 'pydantic',"
            " 'g4f.client.stubs') if m in sys.modules]\n"
            "assert not heavy, f'loaded before first response: {heavy}'\n"
            "from g4f.client.response import iter_response\n"
            "from g4f.client.stubs import ChatCompletion\n"
            "out = list(iter_response(iter(['hi ', 'there']), False))\n"
            "assert isinstance(out[0], ChatCompletion), out\n"
            "assert out[0].choices[0].message.content == 'hi there'\n"
        )

    def test_image_without_pil(self) -> None:
        # Simulate Pillow being absent (it is installed on the full CI
        # leg): g4f.image must import without requests/PIL/urllib3, the
        # Pillow-only entry points must raise MissingRequirementsError
        # (they used to raise NameError: the failed PIL import left
        # Image/ImageOps undefined), and the paths that need no Pillow
        # must keep working.
        self.run_in_subprocess(
            "import sys\n"
            "class Blocker:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name == 'PIL' or name.startswith('PIL.'):\n"
            "            raise ImportError('PIL blocked by test')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Blocker())\n"
            "import io\n"
            "from pathlib import Path\n"
            "import g4f.image as image\n"
            "from g4f.errors import MissingRequirementsError\n"
            "heavy = [m for m in ('requests', 'PIL', 'urllib3')"
            " if m in sys.modules]\n"
            "assert not heavy, f'loaded on import g4f.image: {heavy}'\n"
            "assert image.has_requirements is False\n"
            "for call in (lambda: image.process_image(object()),\n"
            "             lambda: image.to_image(b'\\x89PNG\\r\\n\\x1a\\n')):\n"
            "    try:\n"
            "        call()\n"
            "    except MissingRequirementsError:\n"
            "        pass\n"
            "    else:\n"
            "        raise AssertionError('expected MissingRequirementsError')\n"
            "assert image.to_bytes(b'abc') == b'abc'\n"
            "assert image.to_bytes(io.BytesIO(b'x')) == b'x'\n"
            "assert image.to_bytes(Path('README.md')).startswith(b'# ')\n"
            "uri = image.to_data_uri(io.BytesIO(b'\\x89PNG\\r\\n\\x1a\\n'))\n"
            "assert uri.startswith('data:image/png;base64,'), uri\n"
            "assert 'requests' not in sys.modules\n"
        )

    def test_requests_names_resolve_on_demand(self) -> None:
        self.assertIsInstance(requests_module.has_curl_cffi, bool)
        self.assertIsInstance(requests_module.has_cdp, bool)
        self.assertTrue(callable(requests_module.StreamSession))
        self.assertTrue(callable(requests_module.raise_for_status))
        self.assertIn("accept", requests_module.DEFAULT_HEADERS)
        self.assertIs(requests_module.Browser, requests_module.CDPBrowser)
        self.assertIn("StreamSession", dir(requests_module))
        with self.assertRaises(AttributeError):
            requests_module.no_such_attribute  # type: ignore[attr-defined]

    def test_patched_has_cdp_is_honoured(self) -> None:
        with patch.object(requests_module, "has_cdp", False):
            with self.assertRaises(MissingRequirementsError):
                asyncio.run(requests_module.get_nodriver())

    def test_cookie_helpers_still_work(self) -> None:
        params = requests_module.get_cookie_params_from_dict(
            {"session": "abc"}, url="https://example.com"
        )
        self.assertEqual(len(params), 1)
        self.assertEqual(params[0].name, "session")

    def test_factory_lazy_names(self) -> None:
        import requests

        import g4f.client.factory as factory
        from g4f import create_custom_provider

        self.assertIs(factory.requests, requests)
        provider = create_custom_provider(
            base_url="https://example.com/v1", name="LazyImportTest"
        )
        self.assertEqual(provider.base_url, "https://example.com/v1")
        self.assertTrue(issubclass(provider, factory.OpenaiTemplate))


if __name__ == "__main__":
    unittest.main()
