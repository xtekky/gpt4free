"""MCP tools that search, edit and convert files."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from typing import Any, Awaitable
from unittest.mock import patch

from g4f.mcp import tools
from g4f.mcp.server import caller_authorized

PATCH = """--- a/pkg/one.txt
+++ b/pkg/one.txt
@@ -1,2 +1,2 @@
-one
+ONE
 two
"""


class WorkspaceCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        patcher = patch.dict(os.environ, {"G4F_DIR": str(self.dir)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def write(self, name: str, content: bytes) -> Path:
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    async def longest_pause(self, work: Awaitable[Any]) -> tuple[Any, float]:
        """The result of *work* and how long it kept the event loop busy."""
        longest = 0.0

        async def watch() -> None:
            nonlocal longest
            while True:
                start = time.monotonic()
                await asyncio.sleep(0.01)
                longest = max(longest, time.monotonic() - start)

        watcher = asyncio.ensure_future(watch())
        await asyncio.sleep(0)
        result = await work
        await asyncio.sleep(0.03)
        watcher.cancel()
        return result, longest


class SearchTest(WorkspaceCase):
    async def glob(self, query: str, **kwargs: Any) -> list[str]:
        result = await tools.FileSearchGlobTool().execute({"query": query, **kwargs})
        return sorted(result["matches"])

    async def test_two_stars_include_the_top_folder(self) -> None:
        for name in ("a.py", "src/b.py", "src/x/c.py", "src/x/d.txt"):
            self.write(name, b"")
        self.assertEqual(await self.glob("**/*.py"), ["a.py", "src/b.py", "src/x/c.py"])
        self.assertEqual(await self.glob("src/**/*.py"), ["src/b.py", "src/x/c.py"])
        self.assertEqual(await self.glob("src/**"), ["src/b.py", "src/x/c.py", "src/x/d.txt"])
        self.assertEqual(await self.glob("*.txt"), ["src/x/d.txt"])
        self.assertEqual(await self.glob("**/x/[cd].*"), ["src/x/c.py", "src/x/d.txt"])

    async def grep(self, **kwargs: Any) -> list[tuple[str, int]]:
        result = await tools.GrepSearchTool().execute({"isRegexp": False, **kwargs})
        self.assertNotIn("error", result)
        return [(match["path"], match["line"]) for match in result["matches"]]

    async def test_grep_with_a_file_pattern(self) -> None:
        self.write("a.py", b"x\nneedle\n")
        self.write("src/b.py", b"needle\n")
        self.write("src/b.txt", b"needle\n")
        found = await self.grep(query="NEEDLE", includePattern="**/*.py")
        self.assertEqual(found, [("a.py", 2), ("src/b.py", 1)])
        self.assertEqual(await self.grep(query="needle", maxResults=1), [("a.py", 2)])

    async def test_grep_skips_dependencies_and_binary_files(self) -> None:
        self.write("a.txt", b"needle\n")
        self.write("node_modules/lib/index.js", b"needle\n")
        self.write(".git/config", b"needle\n")
        self.write("photo.bin", b"\0\1\2needle\n")
        self.assertEqual(await self.grep(query="needle"), [("a.txt", 1)])

    async def test_grep_does_not_block(self) -> None:
        for number in range(40):
            self.write(f"{number}.txt", b"some words here\n" * 20000)
        result, pause = await self.longest_pause(self.grep(query="needle"))
        self.assertEqual(result, [])
        self.assertLess(pause, 0.15)

    async def test_bad_limit(self) -> None:
        result = await tools.GrepSearchTool().execute({"query": "a", "maxResults": "many"})
        self.assertIn("maxResults", result["error"])


class EditTest(WorkspaceCase):
    async def replace(self, old: str, new: str) -> dict[str, Any]:
        return await tools.ReplaceStringInFileTool().execute(
            {"filePath": "a.txt", "oldString": old, "newString": new}
        )

    async def test_windows_line_endings_are_kept(self) -> None:
        path = self.write("a.txt", b"one\r\ntwo\r\nthree\r\n")
        self.assertTrue((await self.replace("one\ntwo", "1\n2")).get("replaced"))
        self.assertEqual(path.read_bytes(), b"1\r\n2\r\nthree\r\n")
        self.assertTrue((await self.replace("three", "3")).get("replaced"))
        self.assertEqual(path.read_bytes(), b"1\r\n2\r\n3\r\n")

    async def test_patching_keeps_windows_line_endings(self) -> None:
        path = self.write("one.txt", b"one\r\ntwo\r\n")
        result = await self.apply("one.txt", PATCH)
        self.assertTrue(result["success"], result)
        self.assertEqual(path.read_bytes(), b"ONE\r\ntwo\r\n")

    async def test_empty_text_is_refused(self) -> None:
        path = self.write("a.txt", b"one")
        self.assertIn("error", await self.replace("", "x"))
        self.assertEqual(path.read_bytes(), b"one")

    async def apply(self, target: str, content: str, **kwargs: Any) -> dict[str, Any]:
        return await tools.ApplyPatchTool().execute(
            {"target_path": target, "patch_content": content, **kwargs}
        )

    @unittest.skipUnless(tools.shutil.which("patch"), "patch is not installed")
    async def test_git_patch_for_a_folder(self) -> None:
        path = self.write("pkg/one.txt", b"one\ntwo\n")
        result = await self.apply(".", PATCH)
        self.assertTrue(result["success"], result)
        self.assertEqual(path.read_bytes(), b"ONE\ntwo\n")
        plain = PATCH.replace("a/pkg", "pkg").replace("b/pkg", "pkg").replace("ONE", "1").replace("-one", "-ONE")
        result = await self.apply(".", plain, strip=0)
        self.assertTrue(result["success"], result)
        self.assertEqual(path.read_bytes(), b"1\ntwo\n")

    async def test_a_patch_that_fails_changes_nothing(self) -> None:
        lines = [f"line {n}\n" for n in range(1, 41)]
        path = self.write("a.txt", "".join(lines).encode())
        content = (
            "--- a/a.txt\n+++ b/a.txt\n"
            "@@ -1,3 +1,3 @@\n-line 1\n+LINE 1\n line 2\n line 3\n"
            "@@ -30,3 +30,3 @@\n-not there\n+LINE 30\n nor this\n nor that\n"
        )
        result = await self.apply("a.txt", content)
        self.assertFalse(result["success"])
        self.assertEqual(path.read_text(), "".join(lines))
        self.assertEqual([p.name for p in self.dir.iterdir()], ["a.txt"])


class ConvertTest(WorkspaceCase):
    async def test_page_as_markdown(self) -> None:
        class Converter:
            def __init__(self, **options: Any) -> None:
                pass

            def convert_url(self, url: str) -> Any:
                # Like markitdown's DocumentConverterResult: no length.
                time.sleep(0.2)
                return types.SimpleNamespace(text_content="word " * 10, title="T")

        module = types.ModuleType("g4f.integration.markitdown")
        setattr(module, "MarkItDown", Converter)
        with patch.dict(sys.modules, {module.__name__: module}):
            tool = tools.MarkItDownTool()
            result, pause = await self.longest_pause(
                tool.execute({"url": "https://example.com"})
            )
            self.assertEqual(result.get("markdown_content"), "word " * 10)
            self.assertFalse(result["truncated"])
            self.assertLess(pause, 0.15)
            result = await tool.execute({"url": "https://example.com", "max_content_length": 5})
            self.assertTrue(result["truncated"])
            self.assertTrue(result["markdown_content"].startswith("word \n"))

    async def test_python_code_does_not_block(self) -> None:
        code = "import time\ntime.sleep(0.3)\nresult = 2 + 3"
        result, pause = await self.longest_pause(
            tools.PythonExecuteTool().execute({"code": code})
        )
        self.assertEqual(result.get("result"), 5, result)
        self.assertLess(pause, 0.15)


class KeyTest(unittest.TestCase):
    def test_key_with_other_letters(self) -> None:
        self.assertFalse(caller_authorized("10.0.0.1", {"x-api-key": "ключ"}, "secret"))
        self.assertTrue(caller_authorized("10.0.0.1", {"x-api-key": "ключ"}, "ключ"))


if __name__ == "__main__":
    unittest.main()
