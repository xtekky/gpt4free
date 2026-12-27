"""GUI backend routes: usage statistics, uploads, shared chats and pages."""
from __future__ import annotations

import datetime
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from g4f import debug
from g4f.gui import get_gui_app
from g4f.gui.server import backend_api, website
from g4f.gui.server.api import Api
from g4f.providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin


class Waiting(AsyncGeneratorProvider, ProviderModelMixin):
    """Streams until the reader leaves."""

    working = True
    default_model = "waiting"
    closed = 0

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        try:
            while True:
                yield "more "
        finally:
            cls.closed += 1


class GuiCase(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.app = get_gui_app()
        self.client = self.app.test_client()

    def cache_path(self, *parts: str) -> str:
        return os.path.join(self.dir.name, *parts)


class StatsTest(GuiCase):
    def stats(self, *lines: str) -> Any:
        usage = Path(self.dir.name) / ".usage"
        usage.mkdir(exist_ok=True)
        (usage / f"{datetime.date.today()}.jsonl").write_text("\n".join(lines))
        with patch.object(backend_api, "get_cache_path", self.cache_path):
            return self.client.get("/backend-api/v2/stats")

    def test_requests_with_and_without_a_user(self) -> None:
        # API requests are logged with "user": null, GUI requests with a name.
        response = self.stats(
            json.dumps({"user": None, "model": "a", "provider": None, "total_tokens": 1}),
            json.dumps({"user": "me", "model": "a", "provider": "P", "total_tokens": 2}),
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["totals"]["total_tokens"], 3)
        self.assertEqual(set(response.json["users"]), {"me", "unknown"})

    def test_unreadable_lines_are_skipped(self) -> None:
        response = self.stats(
            "[]", "{", json.dumps({"prompt_tokens": "many"}),
            json.dumps({"model": ["x"], "prompt_tokens": 2, "completion_tokens": "3"}),
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["totals"]["requests"], 2)
        self.assertEqual(response.json["totals"]["total_tokens"], 5)


class ModelsTest(GuiCase):
    def test_model_list_is_refreshed(self) -> None:
        lists = iter([{"P": ["one"]}, {"P": ["two"]}])
        with patch.object(Api, "get_all_models", lambda self: next(lists)):
            first = self.client.get("/backend-api/v2/models").json
            second = self.client.get("/backend-api/v2/models").json
        self.assertEqual((first, second), ({"P": ["one"]}, {"P": ["two"]}))


class ConversationTest(GuiCase):
    def setUp(self) -> None:
        super().setUp()
        Waiting.closed = 0
        self.uploads: list[str] = []

        def get_tempfile(file: Any, suffix: Any = None) -> str:
            path = os.path.join(self.dir.name, f"upload{len(self.uploads)}")
            file.save(path)
            self.uploads.append(path)
            return path

        patcher = patch.object(backend_api, "get_tempfile", get_tempfile)
        patcher.start()
        self.addCleanup(patcher.stop)

    def post(self, **data: Any) -> Any:
        data = {"model": "", "messages": [{"role": "user", "content": "Hi"}], **data}
        return self.client.post(
            "/backend-api/v2/conversation",
            data={"json": json.dumps(data), "files": (io.BytesIO(b"x"), "a.png")},
            buffered=False,
        )

    def test_leaving_removes_uploads_and_closes_the_provider(self) -> None:
        with patch.object(
            backend_api.AbstractClientFactory, "create_provider", return_value=Waiting
        ), patch.object(debug, "logs", ["pending line"]):
            response = self.post(provider="Waiting")
            chunks = response.iter_encoded()
            for chunk in chunks:
                if b"more" in chunk:
                    break
            response.close()
        self.assertEqual([p for p in self.uploads if os.path.exists(p)], [])
        self.assertEqual(Waiting.closed, 1)

    def test_unknown_provider_removes_uploads(self) -> None:
        response = self.post(provider="NoSuchProvider")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(len(self.uploads), 1)
        self.assertEqual([p for p in self.uploads if os.path.exists(p)], [])

    def test_body_must_be_an_object(self) -> None:
        response = self.client.post("/backend-api/v2/conversation", data="[1]")
        self.assertEqual(response.status_code, 400)


class BucketTest(GuiCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = patch.object(backend_api, "get_bucket_dir", self.bucket_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def bucket_dir(self, *parts: str) -> str:
        return os.path.join(self.dir.name, *[p for p in parts if p])

    def upload(self, *files: tuple[str, bytes]) -> Any:
        return self.client.post(
            "/backend-api/v2/files/b",
            data={"files": [(io.BytesIO(data), name) for name, data in files]},
        )

    def test_files_can_be_kept(self) -> None:
        path = Path(self.bucket_dir("b", "note.txt"))
        for value, kept in (("false", True), ("0", True), ("true", False)):
            with self.subTest(value):
                Path(self.bucket_dir("b")).mkdir(exist_ok=True)
                for old in Path(self.bucket_dir("b")).glob("*"):
                    old.unlink()
                path.write_text("hello")
                Path(self.bucket_dir("b", "files.txt")).write_text("note.txt\n")
                response = self.client.get(f"/backend-api/v2/files/b?delete_files={value}")
                self.assertIn("hello", response.get_data(as_text=True))
                self.assertEqual(path.exists(), kept)

    def test_two_files_with_one_name(self) -> None:
        # Pasted images are all called "image.png".
        with patch.object(backend_api, "has_markitdown", False):
            response = self.upload(("image.png", b"first"), ("image.png", b"second"))
        names = [item["name"] for item in response.json["media"]]
        self.assertEqual(len(set(names)), 2)
        saved = [Path(self.bucket_dir("b", "media", name)).read_bytes() for name in names]
        self.assertEqual(saved, [b"first", b"second"])

    def test_a_second_upload_keeps_the_first(self) -> None:
        with patch.object(backend_api, "has_markitdown", False):
            self.upload(("a.txt", b"text a"))
            self.upload(("b.txt", b"text b"))
        text = self.client.get("/backend-api/v2/files/b").get_data(as_text=True)
        self.assertIn("text a", text)
        self.assertIn("text b", text)

    def test_shared_chat_without_a_timestamp_is_saved(self) -> None:
        self.client.post("/backend-api/v2/chat/share", json={"title": "Mine"})
        response = self.client.get("/backend-api/v2/chat/share")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["title"], "Mine")

    def test_shared_chat_with_a_foreign_etag(self) -> None:
        self.client.post("/backend-api/v2/chat/share", json={"title": "Mine", "updated": 5})
        for etag, status in (('"abc"', 200), ("4", 200), ("5", 304)):
            with self.subTest(etag):
                response = self.client.get(
                    "/backend-api/v2/chat/share", headers={"if-none-match": etag}
                )
                self.assertEqual(response.status_code, status)


class MediaSearchTest(GuiCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = patch.object(backend_api, "get_media_dir", lambda: self.dir.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def add(self, *names: str) -> None:
        for name in names:
            Path(self.dir.name, name).write_bytes(b"x")

    def test_new_files_are_found(self) -> None:
        self.assertEqual(self.client.get("/search/cat").status_code, 404)
        self.add("1_cat.png")
        response = self.client.get("/search/cat")
        self.assertEqual(response.headers["location"], "/media/1_cat.png")

    def test_a_seed_does_not_change_other_random_numbers(self) -> None:
        import random

        self.add("1_cat.png", "2_cat.png")
        picks = set()
        numbers = set()
        for _ in range(3):
            picks.add(self.client.get("/search/cat?random=7").headers["location"])
            numbers.add(random.random())
        self.assertEqual((len(picks), len(numbers)), (1, 3))

    def test_bad_numbers(self) -> None:
        self.add("1_cat.png")
        self.assertEqual(self.client.get("/search/cat?skip=x").status_code, 302)
        with patch.object(backend_api, "get_cache_path", self.cache_path):
            self.assertEqual(self.client.get("/backend-api/v2/log?limit=x").status_code, 200)


class ProxyTest(GuiCase):
    def test_the_proxy_can_be_reached(self) -> None:
        response = self.client.get("/api/https://not-allowed.example/v1/models")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json["error"]["message"], "Disallowed proxy host")


class PagesTest(GuiCase):
    PROVIDERS = [
        {"name": n, "url": None, "models": [], "needs_auth": False, "working": w,
         "supports_stream": True, "supports_message_history": True,
         "supports_system_message": True, "params": p}
        for n, w, p in (
            ("Alpha", False, {}), ("Beta", True, {"pattern": r"\d+\1"}),
            ("Gamma", False, {}), ("Delta", True, {}), ("Omega", True, {}),
        )
    ]

    def detail(self, name: str) -> str:
        with patch.object(website.Website, "_get_providers", lambda self: PagesTest.PROVIDERS):
            response = self.client.get(f"/providers/{name}")
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    def test_provider_with_a_backslash(self) -> None:
        self.assertIn(r"\\d+\\1", self.detail("Beta"))

    def test_previous_and_next_provider(self) -> None:
        for name, previous, following in (
            ("Beta", "Omega", "Delta"), ("Delta", "Beta", "Omega"), ("Omega", "Delta", "Beta"),
        ):
            with self.subTest(name):
                html = self.detail(name)
                nav = html.split('class="nav-prev-next')[1]
                links = [part.split('"')[0] for part in nav.split('href="/providers/')[1:4]]
                self.assertEqual(links, [previous, "", following])

    def test_cached_pages_are_checked_for_updates(self) -> None:
        class Page:
            text = "<html>one</html>"
            headers = {"Content-Type": "text/html"}

            def raise_for_status(self) -> None:
                pass

        with patch.object(website, "get_cache_path", self.cache_path), patch.object(
            website, "_latest_version", lambda: "1"
        ), patch.object(website, "DIST_DIR", self.cache_path("missing")), patch.object(
            website._gui_session, "get", lambda *a, **k: Page()
        ):
            for attempt in ("download", "cache"):
                with self.subTest(attempt):
                    response = self.client.get("/chat/")
                    self.assertEqual(response.get_data(as_text=True), "<html>one</html>")
                    self.assertIn("must-revalidate", response.headers["Cache-Control"])

    def test_yesterdays_page_is_used_offline(self) -> None:
        import requests

        def offline(*args: Any, **kwargs: Any) -> Any:
            raise requests.ConnectionError("offline")

        old = Path(self.cache_path(".gui_cache", "2020-01-01"))
        old.mkdir(parents=True)
        (old / "0.0-1.chat_index.html").write_text("<html>old</html>")
        with patch.object(website, "get_cache_path", self.cache_path), patch.object(
            website, "_latest_version", lambda: "1"
        ), patch.object(website, "DIST_DIR", self.cache_path("missing")), patch.object(
            website._gui_session, "get", offline
        ):
            response = self.client.get("/chat/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_data(as_text=True), "<html>old</html>")


if __name__ == "__main__":
    unittest.main()
