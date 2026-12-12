from __future__ import annotations

import hashlib
import importlib
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.parse import quote_plus

from aiohttp import ClientSession, InvalidURL

try:
    from ddgs import DDGS, DDGSError
    from bs4 import BeautifulSoup

    has_requirements = True
except ImportError:
    has_requirements = False

from g4f.client import AsyncClient
from g4f.errors import MissingRequirementsError
from .mocks import YieldProviderMock

DEFAULT_MESSAGES = [{"role": "user", "content": "Hello"}]


class TestScrapeCacheUrls(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_urls_do_not_crash_cache_name_generation(self):
        for module_name in ("g4f.Provider.search.DDGS", "g4f.tools.fetch_and_scrape"):
            module = importlib.import_module(module_name)
            for url in ("/relative/path", "example.com/path", "mailto:user@example.com"):
                with (
                    self.subTest(module=module_name, url=url),
                    TemporaryDirectory() as cache_dir,
                ):
                    session = Mock()
                    session.get.side_effect = InvalidURL(url)
                    with patch.object(module, "get_cache_dir", return_value=cache_dir):
                        self.assertEqual(await module.fetch_and_scrape(session, url), "")
                    session.get.assert_called_once_with(url, proxy=None)

    async def test_invalid_urls_with_aiohttp(self):
        async with ClientSession() as session:
            for module_name in ("g4f.Provider.search.DDGS", "g4f.tools.fetch_and_scrape"):
                module = importlib.import_module(module_name)
                for url in ("/relative/path", "example.com/path", "mailto:user@example.com"):
                    with (
                        self.subTest(module=module_name, url=url),
                        TemporaryDirectory() as cache_dir,
                        patch.object(module, "get_cache_dir", return_value=cache_dir),
                    ):
                        self.assertEqual(await module.fetch_and_scrape(session, url), "")

    async def test_existing_cache_file_is_reused(self):
        url = "https://example.com/path?query=test"
        for module_name in ("g4f.Provider.search.DDGS", "g4f.tools.fetch_and_scrape"):
            module = importlib.import_module(module_name)
            with self.subTest(module=module_name), TemporaryDirectory() as cache_dir:
                hash_input = url.encode()
                if module_name == "g4f.tools.fetch_and_scrape":
                    hash_input += str([None, False, False]).encode()
                digest = hashlib.md5(hash_input).hexdigest()[:16]
                name = quote_plus("example.com path")
                cache_file = (
                    Path(cache_dir) / ".scrape_cache" / "fetch_and_scrape"
                    / f"{name}.{date.today()}.{digest}.cache"
                )
                cache_file.parent.mkdir(parents=True)
                cache_file.write_text("cached content")
                session = Mock()
                with patch.object(module, "get_cache_dir", return_value=cache_dir):
                    self.assertEqual(
                        await module.fetch_and_scrape(session, url), "cached content"
                    )
                session.get.assert_not_called()


class TestIterListProvider(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        if not has_requirements:
            self.skipTest("web search requirements not passed")

    async def test_search(self):
        client = AsyncClient(provider=YieldProviderMock)
        tool_calls = [
            {
                "function": {
                    "arguments": {
                        "query": "search query",  # content of last message: messages[-1]["content"]
                        "max_results": 5,  # maximum number of search results
                        "max_words": 500,  # maximum number of used words from search results for generating the response
                        "backend": "html",  # or "lite", "api": change it to pypass rate limits
                        "add_text": True,  # do scraping websites
                        "timeout": 5,  # in seconds for scraping websites
                        "region": "wt-wt",
                        "instructions": "Using the provided web search results, to write a comprehensive reply to the user request.\n"
                        "Make sure to add the sources of cites using [[Number]](Url) notation after the reference. Example: [[0]](http://google.com)",
                    },
                    "name": "search_tool",
                },
                "type": "function",
            }
        ]
        try:
            response = await client.chat.completions.create(
                [{"content": "", "role": "user"}], "", tool_calls=tool_calls
            )
            self.assertIn(
                "Using the provided web search results",
                response.choices[0].message.content,
            )
        except (DDGSError, MissingRequirementsError) as e:
            self.skipTest(f"Search error: {e}")

    async def test_search2(self):
        client = AsyncClient(provider=YieldProviderMock)
        tool_calls = [
            {
                "function": {
                    "arguments": {
                        "query": "search query",
                    },
                    "name": "search_tool",
                },
                "type": "function",
            }
        ]
        try:
            response = await client.chat.completions.create(
                [{"content": "", "role": "user"}], "", tool_calls=tool_calls
            )
            self.assertIn(
                "Using the provided web search results",
                response.choices[0].message.content,
            )
        except (DDGSError, MissingRequirementsError) as e:
            self.skipTest(f"Search error: {e}")

    async def test_search3(self):
        client = AsyncClient(provider=YieldProviderMock)
        tool_calls = [
            {
                "function": {
                    "arguments": json.dumps(
                        {
                            "query": "search query",  # content of last message: messages[-1]["content"]
                            "max_results": 5,  # maximum number of search results
                            "max_words": 500,  # maximum number of used words from search results for generating the response
                        }
                    ),
                    "name": "search_tool",
                },
                "type": "function",
            }
        ]
        try:
            response = await client.chat.completions.create(
                [{"content": "", "role": "user"}], "", tool_calls=tool_calls
            )
            self.assertIn(
                "Using the provided web search results",
                response.choices[0].message.content,
            )
        except (DDGSError, MissingRequirementsError) as e:
            self.skipTest(f"Search error: {e}")
