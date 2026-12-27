"""Reading uploaded files, following links and saving generated media."""
from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import patch

from g4f.image import copy_images
from g4f.tools import files

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class Site(BaseHTTPRequestHandler):
    """A small site: /a links to /b, /b links to /c, plus files."""

    hits: list[str] = []

    def do_GET(self) -> None:
        path = self.path
        Site.hits.append(path)
        headers: dict[str, str] = {"Content-Type": "text/html"}
        body = b""
        links = {"/a": "/b", "/b": "/c", "/c": "/a"}
        if path in links:
            body = f'<html><head></head><a href="{links[path]}">x</a> page {path}</html>'.encode()
        elif path == "/report":
            headers = {
                "Content-Type": "text/plain",
                "Content-Disposition": 'attachment; filename="report.txt"; size=4',
            }
            body = b"text"
        elif path == "/unicode":
            headers = {
                "Content-Type": "application/octet-stream",
                "Content-Disposition": "attachment; filename*=UTF-8''%D0%B7%D0%B2%D1%96%D1%82.txt",
            }
            body = b"text"
        elif path.startswith("/image"):
            headers = {"Content-Type": "image/png; charset=binary"}
            body = PNG
        self.send_response_only(200)
        if path != "/image-no-date":
            self.send_header("Date", "Thu, 01 Jan 2026 00:00:00 GMT")
        for key, value in headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


class SiteCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        Site.hits = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        # No proxy for the local site.
        patcher = patch.dict(os.environ, {"NO_PROXY": "*", "no_proxy": "*"})
        patcher.start()
        self.addCleanup(patcher.stop)


class DownloadTest(SiteCase):
    async def download(self, *paths: str, **kwargs: Any) -> list[str]:
        with patch.object(files, "has_markitdown", False):
            return [
                name
                async for name in files.download_urls(
                    self.dir, [self.base + path for path in paths], delay=0, **kwargs
                )
            ]

    async def test_name_from_the_header(self) -> None:
        names = await self.download("/report", "/unicode")
        self.assertEqual(names, ["report.txt", "звіт.txt"])
        self.assertEqual((self.dir / "report.txt").read_bytes(), b"text")

    @unittest.skipUnless(files.has_beautifulsoup4, "beautifulsoup4 is not installed")
    async def test_every_page_is_loaded_once(self) -> None:
        real = files.read_links

        def read_links(html: str, base: str) -> set[str]:
            return real(html.replace('href="/', f'href="https://site/'), base)

        def to_local(html: str, base: str) -> set[str]:
            return {url.replace("https://site", self.base) for url in read_links(html, base)}

        with patch.object(files, "read_links", to_local):
            for depth, expected in ((0, ["/a"]), (1, ["/a", "/b"]), (3, ["/a", "/b", "/c"])):
                with self.subTest(depth):
                    Site.hits = []
                    names = await self.download("/a", max_depth=depth)
                    self.assertEqual(Site.hits, expected)
                    self.assertEqual(len(names), len(expected))

    async def test_pages_are_converted_without_blocking(self) -> None:
        running = 0
        most = 0
        lock = threading.Lock()

        class Slow:
            def __init__(self, **options: Any) -> None:
                pass

            def convert_url(self, url: str) -> Any:
                nonlocal running, most
                import time

                with lock:
                    running += 1
                    most = max(most, running)
                time.sleep(0.2)
                with lock:
                    running -= 1
                return type("Result", (), {"text_content": f"text of {url}"})()

        ticks = 0

        async def tick() -> None:
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker = asyncio.ensure_future(tick())
        with patch.object(files, "has_markitdown", True), patch.object(
            files, "MarkItDown", Slow, create=True
        ):
            names = [
                name
                async for name in files.download_urls(
                    self.dir, [f"{self.base}/{n}" for n in range(3)], delay=0
                )
            ]
        ticker.cancel()
        self.assertEqual(len(names), 3)
        self.assertGreater(most, 1)
        self.assertGreater(ticks, 5)


class ReadTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, name: str, content: bytes) -> None:
        (self.dir / name).write_bytes(content)
        with (self.dir / "files.txt").open("a", encoding="utf-8") as f:
            f.write(f"{name}\n")

    def test_plain_text_has_no_events_in_it(self) -> None:
        self.write("a.txt", b"hello")
        self.write("b.png", PNG)
        text = "".join(files.get_streaming(str(self.dir)))
        self.assertIn("hello", text)
        self.assertNotIn("data: {", text)

    def test_events_still_announce_media(self) -> None:
        self.write("b.png", PNG)
        events = [
            json.loads(line[6:])
            for line in "".join(files.get_streaming(str(self.dir), event_stream=True)).split("\n\n")
            if line
        ]
        self.assertIn({"action": "media", "filename": "b.png"}, events)

    def test_pdf_text_appears_once(self) -> None:
        class Page:
            def extract_text(self) -> str:
                return "PDF TEXT"

        class Pdf:
            pages = [Page()]

            def __enter__(self) -> Any:
                return self

            def __exit__(self, *args: Any) -> None:
                pass

        plumber = type("plumber", (), {"open": staticmethod(lambda path: Pdf())})
        self.write("a.pdf", b"%PDF")
        with patch.multiple(
            files, create=True, has_pypdf2=False, has_pdfplumber=True, has_pdfminer=True,
            pdfplumber=plumber, extract_text=lambda path: "PDF TEXT",
        ):
            text = "".join(files.get_streaming(str(self.dir)))
        self.assertEqual(text.count("PDF TEXT"), 1)

    def test_stopping_early_leaves_no_partial_cache(self) -> None:
        self.write("a.txt", b"one")
        self.write("b.txt", b"two")
        stream = files.get_streaming(str(self.dir))
        next(stream)
        stream.close()
        self.assertEqual(list(self.dir.glob("*.tmp")), [])
        self.assertIn("two", "".join(files.get_streaming(str(self.dir))))


class SaveMediaTest(SiteCase):
    async def test_type_with_parameters_and_missing_date(self) -> None:
        with patch.object(copy_images, "get_media_dir", lambda: str(self.dir)), patch.object(
            copy_images, "is_safe_url", lambda url: True
        ):
            for path in ("/image", "/image-no-date"):
                with self.subTest(path):
                    [url] = await copy_images.copy_media([self.base + path], alt="cat", add_url=False)
                    self.assertRegex(url, r"^/media/\d+_cat_[0-9a-f]+\.png$")
                    self.assertEqual((self.dir / url[7:]).read_bytes(), PNG)

    async def test_date_is_read_as_utc(self) -> None:
        import time

        response = type("Response", (), {"headers": {"date": "Thu, 01 Jan 2026 00:00:00 GMT"}})
        old = os.environ.get("TZ")
        try:
            for zone in ("UTC", "Asia/Tokyo"):
                os.environ["TZ"] = zone
                if hasattr(time, "tzset"):
                    time.tzset()
                self.assertEqual(
                    copy_images.update_filename(response, "1_cat.png"), "1767225600_cat.png"
                )
        finally:
            if old is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = old
            if hasattr(time, "tzset"):
                time.tzset()


if __name__ == "__main__":
    unittest.main()
