"""Regression tests for bugs found while making g4f.browsing.browse strict."""

from __future__ import annotations

import asyncio
import sys
import unittest
from typing import Any, AsyncIterator
from unittest import mock

import g4f.browsing.browse  # noqa: F401  (registers the submodule)
from g4f.providers.response import SearchResults

# ``g4f.browsing.browse`` is shadowed by the package's ``browse`` function.
browse = sys.modules["g4f.browsing.browse"]

# Items as GoogleSearch._read_search_results produces them.
_ITEMS = [
    {"title": "First", "link": "https://example.com/1", "snippet": "one"},
    {"title": "Second", "link": "https://example.com/2", "snippet": "two"},
]


def _fake_generator(*chunks: Any) -> Any:
    async def create_async_generator(model: str, messages: Any, **kwargs: Any) -> AsyncIterator[Any]:
        for chunk in chunks:
            yield chunk

    return create_async_generator


class TestGoogleSearchResults(unittest.TestCase):
    def test_google_reads_search_results_list(self) -> None:
        from g4f.Provider.search.GoogleSearch import GoogleSearch

        fake = _fake_generator(SearchResults(list(_ITEMS)), "\n\nSource: ...")
        with mock.patch.object(GoogleSearch, "create_async_generator", fake):
            rows = asyncio.run(browse._search_google(None, "query", 10))
        self.assertEqual([row["url"] for row in rows], ["https://example.com/1", "https://example.com/2"])
        self.assertEqual(rows[0]["title"], "First")
        self.assertEqual(rows[0]["snippet"], "one")
        self.assertEqual(rows[0]["api"], "google")

    def test_google_respects_limit_and_url_fallback(self) -> None:
        from g4f.Provider.search.GoogleSearch import GoogleSearch

        items = [{"title": "Url only", "url": "https://example.org/", "snippet": ""}, *_ITEMS]
        fake = _fake_generator(SearchResults(items))
        with mock.patch.object(GoogleSearch, "create_async_generator", fake):
            rows = asyncio.run(browse._search_google(None, "query", 1))
        self.assertEqual([row["url"] for row in rows], ["https://example.org/"])

    def test_google_ai_reads_search_results_list(self) -> None:
        from g4f.Provider.search.GoogleAiMode import GoogleAiMode

        fake = _fake_generator(SearchResults(list(_ITEMS)), "AI summary")
        with mock.patch.object(GoogleAiMode, "create_async_generator", fake):
            rows = asyncio.run(browse._search_google_ai(None, "query", 10))
        self.assertEqual([row["url"] for row in rows], ["https://example.com/1", "https://example.com/2"])
        self.assertEqual(rows[1]["api"], "google_ai")


class TestYouTubeSearch(unittest.TestCase):
    def test_youtube_uses_youtube_provider_search(self) -> None:
        from g4f.Provider.search.YouTube import YouTubeProvider

        async def fake_search(self: Any, query: str, max_results: int = 5) -> list[dict[str, Any]]:
            return [{"title": "Video", "url": "https://www.youtube.com/watch?v=abc", "id": "abc", "duration": 42}]

        with mock.patch.object(YouTubeProvider, "search", fake_search):
            rows = asyncio.run(browse._search_youtube(None, "query", 5))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["url"], "https://www.youtube.com/watch?v=abc")
        self.assertEqual(rows[0]["id"], "abc")
        self.assertEqual(rows[0]["snippet"], "YouTube video (42s)")


if __name__ == "__main__":
    unittest.main()
