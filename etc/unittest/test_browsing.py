"""Tests for the browsing APIs, live feeds, triggers and notifications."""

import json
import os
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from g4f.browsing import (
    NotificationStore,
    list_apis,
    parse_feed,
    parse_trigger_prompt,
    feed_to_conversation,
    search,
)
from g4f.browsing import triggers as trigger_module
from g4f.browsing.browse import extract_text, parse_exa_text
from g4f.browsing.browse import _parse_mcp_response
from g4f.browsing.feeds import clean_text

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Example News</title>
    <link>https://example.com/</link>
    <description>An example feed</description>
    <item>
      <guid>post-2</guid>
      <title>Second post</title>
      <link>https://example.com/second</link>
      <description>&lt;p&gt;Newer &amp;amp; better&lt;/p&gt;</description>
      <pubDate>Tue, 02 Jan 2024 12:00:00 GMT</pubDate>
    </item>
    <item>
      <guid>post-1</guid>
      <title>First post</title>
      <link>https://example.com/first</link>
      <description>Older post</description>
      <pubDate>Mon, 01 Jan 2024 12:00:00 GMT</pubDate>
    </item>
  </channel>
</rss>
"""

ATOM = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Atom Example</title>
  <entry>
    <id>tag:example.com,2024:1</id>
    <title>Atom entry</title>
    <link href="https://example.com/atom-entry"/>
    <summary>Atom summary</summary>
    <updated>2024-03-01T10:00:00Z</updated>
    <author><name>Ada</name></author>
  </entry>
</feed>
"""

# Blogger-style entry: comment and edit links come before the page link.
ATOM_MANY_LINKS = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Blog</title>
  <link rel="self" type="application/atom+xml" href="https://blog.example.com/feeds/posts/default"/>
  <link rel="alternate" type="text/html" href="https://blog.example.com/"/>
  <entry>
    <id>tag:blog.example.com,2024:post-1</id>
    <title>Post</title>
    <link rel="replies" type="application/atom+xml" href="https://blog.example.com/feeds/1/comments/default"/>
    <link rel="edit" type="application/atom+xml" href="https://blog.example.com/feeds/posts/default/1"/>
    <link rel="alternate" type="text/html" href="https://blog.example.com/2024/03/post.html"/>
    <updated>2024-03-01T10:00:00Z</updated>
  </entry>
  <entry>
    <id>tag:blog.example.com,2024:post-2</id>
    <title>Only a comments link</title>
    <link rel="replies" href="https://blog.example.com/feeds/2/comments/default"/>
    <updated>2024-02-01T10:00:00Z</updated>
  </entry>
</feed>
"""

# WordPress-style channel: <atom:link rel="self"> comes before <link>.
RSS_ATOM_SELF_LINK = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:atom="http://www.w3.org/2005/Atom">
  <channel>
    <title>WordPress Blog</title>
    <atom:link href="https://wp.example.com/feed/" rel="self" type="application/rss+xml"/>
    <link>https://wp.example.com</link>
    <item>
      <title>Hello</title>
      <link>https://wp.example.com/hello/</link>
    </item>
  </channel>
</rss>
"""


class TestCatalog(unittest.TestCase):
    def test_free_apis_are_available_without_keys(self):
        apis = {api["id"]: api for api in list_apis()}
        self.assertTrue(apis["rss"]["available"])
        self.assertTrue(apis["wikipedia"]["available"])
        self.assertTrue(apis["parallel"]["available"])
        self.assertTrue(apis["tinyfish"]["available"])
        self.assertFalse(apis["brave"]["available"])
        self.assertEqual(apis["tavily"]["pricing"], "free-tier")
        self.assertEqual(apis["exa"]["pricing"], "free-tier")

    def test_credentials_are_never_serialized(self):
        with patch.dict(os.environ, {"TAVILY_API_KEY": "super-secret"}, clear=False):
            apis = {api["id"]: api for api in list_apis()}
        tavily = apis["tavily"]
        self.assertTrue(tavily["available"])
        self.assertTrue(tavily["credential_set"])
        self.assertNotIn("super-secret", json.dumps(tavily))

    def test_searxng_requires_instance_url(self):
        with patch.dict(os.environ, {"G4F_SEARXNG_URL": ""}, clear=False):
            apis = {api["id"]: api for api in list_apis()}
        self.assertFalse(apis["searxng"]["available"])


class TestFeeds(unittest.TestCase):
    def test_clean_text_markup_and_malformed_delimiters(self):
        cases = (
            (None, ""),
            ("  &lt;p&gt;Hello &amp; goodbye&lt;/p&gt;  ", "Hello & goodbye"),
            ("one<b>two</b><br>three", "one two three"),
            ("before <> after <unfinished", "before <> after <unfinished"),
            ("before <<tag> after", "before after"),
            ("2 < 3 and 4 > 1", "2 1"),
            ('<a title="a > b">text</a>', 'b">text'),
        )
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(clean_text(value), expected)

    def test_clean_text_many_unterminated_opening_delimiters(self):
        value = "<" * 200_000
        self.assertEqual(clean_text(value), value)
        self.assertEqual(clean_text(value + ">tail"), "tail")

    def test_parse_rss_and_normalise_items(self):
        feed = parse_feed(RSS, "https://example.com/feed.xml")
        self.assertEqual(feed["title"], "Example News")
        self.assertEqual([item["title"] for item in feed["items"]], ["Second post", "First post"])
        self.assertEqual(feed["items"][0]["summary"], "Newer & better")
        self.assertEqual(feed["items"][0]["published"], "2024-01-02T12:00:00+00:00")

    def test_parse_atom(self):
        feed = parse_feed(ATOM, "https://example.com/atom.xml")
        item = feed["items"][0]
        self.assertEqual(item["title"], "Atom entry")
        self.assertEqual(item["link"], "https://example.com/atom-entry")
        self.assertEqual(item["author"], "Ada")
        self.assertTrue(item["published"].startswith("2024-03-01T10:00:00"))

    def test_atom_uses_alternate_link(self):
        feed = parse_feed(ATOM_MANY_LINKS, "https://blog.example.com/feeds/posts/default")
        self.assertEqual(feed["link"], "https://blog.example.com/")
        self.assertEqual(
            [item["link"] for item in feed["items"]],
            [
                "https://blog.example.com/2024/03/post.html",
                # No page link: keep the first link as before.
                "https://blog.example.com/feeds/2/comments/default",
            ],
        )

    def test_rss_channel_link_skips_atom_self_link(self):
        feed = parse_feed(RSS_ATOM_SELF_LINK, "https://wp.example.com/feed/")
        self.assertEqual(feed["link"], "https://wp.example.com")
        self.assertEqual(feed["items"][0]["link"], "https://wp.example.com/hello/")

    def test_feed_becomes_live_conversation_in_chronological_order(self):
        conversation = feed_to_conversation(parse_feed(RSS, "https://example.com/feed.xml"))
        self.assertEqual(conversation["type"], "feed")
        self.assertEqual(conversation["feedUrl"], "https://example.com/feed.xml")
        self.assertEqual(len(conversation["items"]), 2)
        # Oldest first so the newest item is at the bottom of a chat.
        self.assertIn("First post", conversation["items"][0]["content"])
        self.assertIn("Second post", conversation["items"][1]["content"])
        self.assertEqual(len(conversation["feedSeen"]), 2)

    def test_invalid_feed_raises(self):
        with self.assertRaises(ValueError):
            parse_feed("<html>not a feed</html>")


class TestBrowse(unittest.TestCase):
    def test_extract_text_strips_scripts_and_tags(self):
        text = extract_text("<html><script>bad()</script><h1>Hi</h1><p>there</p></html>", max_words=20)
        self.assertIn("Hi", text)
        self.assertIn("there", text)
        self.assertNotIn("bad()", text)

    def test_exa_mcp_text_parser(self):
        text = (
            "URL: https://example.com/a\n"
            "Title: Example A\n"
            "Published: 2025-01-01T00:00:00Z\n"
            "Highlights:\nFirst snippet\n\n---\n\n"
            "URL: https://example.com/b\n"
            "Title: Example B\n"
            "Published: N/A\n"
            "Text:\nSecond snippet"
        )
        results = parse_exa_text(text, limit=5)
        self.assertEqual([row["url"] for row in results], ["https://example.com/a", "https://example.com/b"])
        self.assertEqual(results[0]["title"], "Example A")
        self.assertEqual(results[1]["published"], "")
        self.assertIn("Second snippet", results[1]["snippet"])

    def test_mcp_sse_response_parser(self):
        body = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}\n\n'
        parsed = _parse_mcp_response(body)
        self.assertEqual(parsed["result"]["content"][0]["text"], "ok")

    def test_keyless_opencode_providers_are_in_catalog(self):
        apis = {api["id"]: api for api in list_apis(capability="search")}
        for api_id in ("exa", "parallel", "tavily", "firecrawl", "tinyfish"):
            self.assertIn(api_id, apis)
            self.assertTrue(apis[api_id]["available"])

    def test_default_search_uses_keyless_opencode_providers(self):
        from g4f.browsing import resolve_apis

        ids = [api["id"] for api in resolve_apis()]
        for api_id in ("exa", "parallel", "tavily", "firecrawl", "tinyfish"):
            self.assertIn(api_id, ids)

    def test_default_search_can_be_overridden(self):
        from g4f.browsing import resolve_apis

        with patch.dict(os.environ, {"G4F_SEARCH_APIS": "wikipedia,exa"}, clear=False):
            ids = [api["id"] for api in resolve_apis()]
        self.assertEqual(ids, ["wikipedia", "exa"])


class _FakeResponse:
    def __init__(self, payload, status=200):
        self.status = status
        self._payload = payload

    async def json(self, content_type=None):
        return self._payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    def __init__(self, payload, status=200):
        self.calls = []
        self._payload = payload
        self._status = status

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return _FakeResponse(self._payload, self._status)

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return _FakeResponse(self._payload, self._status)


class TestKeenable(unittest.IsolatedAsyncioTestCase):
    def test_keenable_is_keyless_in_catalog(self):
        apis = {api["id"]: api for api in list_apis(capability="search")}
        self.assertIn("keenable", apis)
        self.assertTrue(apis["keenable"]["available"])
        self.assertIn("fetch", apis["keenable"]["capabilities"])

    async def test_search_keyless_uses_public_endpoint(self):
        from g4f.browsing.browse import _search_keenable

        session = _FakeSession({"results": [
            {"title": "A", "url": "https://a.example", "description": "desc"},
            {"title": "no url"},
            {"title": "B", "url": "https://b.example", "snippet": "snip"},
        ]})
        with patch.dict(os.environ, {"KEENABLE_API_KEY": ""}, clear=False):
            rows = await _search_keenable(session, "q", 5)
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("POST", "https://api.keenable.ai/v1/search/public"))
        self.assertEqual(kwargs["headers"]["X-Keenable-Title"], "g4f")
        self.assertNotIn("X-API-Key", kwargs["headers"])
        self.assertEqual(kwargs["json"], {"query": "q", "max_results": 5})
        self.assertEqual([row["url"] for row in rows], ["https://a.example", "https://b.example"])
        self.assertEqual(rows[1]["snippet"], "snip")

    async def test_search_with_key_uses_keyed_endpoint(self):
        from g4f.browsing.browse import _search_keenable

        session = _FakeSession({"results": []})
        with patch.dict(os.environ, {"KEENABLE_API_KEY": "kn-secret"}, clear=False):
            await _search_keenable(session, "q", 3)
        _, url, kwargs = session.calls[0]
        self.assertEqual(url, "https://api.keenable.ai/v1/search")
        self.assertEqual(kwargs["headers"]["X-API-Key"], "kn-secret")
        self.assertNotIn("X-Keenable-Title", kwargs["headers"])

    async def test_search_http_error_raises(self):
        from g4f.browsing.browse import _search_keenable

        with self.assertRaises(ValueError):
            await _search_keenable(_FakeSession({}, status=429), "q", 3)

    async def test_fetch_keyless_uses_public_endpoint(self):
        from g4f.browsing.browse import _fetch_keenable

        session = _FakeSession({"url": "https://example.com/", "title": "Example", "content": "# Hi"})
        with patch.dict(os.environ, {"KEENABLE_API_KEY": ""}, clear=False):
            data = await _fetch_keenable(session, "https://example.com", max_chars=500)
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("GET", "https://api.keenable.ai/v1/fetch/public"))
        self.assertEqual(kwargs["params"], {"url": "https://example.com", "max_chars": 500})
        self.assertEqual(data["content"], "# Hi")


class TestSpecStream(unittest.IsolatedAsyncioTestCase):
    def test_specstream_requires_key_in_catalog(self):
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": ""}, clear=False):
            apis = {api["id"]: api for api in list_apis(capability="search")}
        self.assertIn("specstream", apis)
        self.assertFalse(apis["specstream"]["available"])
        self.assertTrue(apis["specstream"]["requires_key"])
        self.assertIn("fetch", apis["specstream"]["capabilities"])

        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False):
            apis = {api["id"]: api for api in list_apis(capability="search")}
        self.assertTrue(apis["specstream"]["available"])
        self.assertTrue(apis["specstream"]["credential_set"])
        self.assertNotIn("ss-test-key", json.dumps(apis["specstream"]))

    async def test_search_request_and_data_envelope(self):
        from g4f.browsing.browse import _search_specstream

        session = _FakeSession({"data": {"query": "q", "sources": [
            {"url": "https://a.example", "title": "A", "snippet": "snip", "published": "2026-11-30"},
            {"title": "no url", "snippet": "skipped"},
            {"url": "https://b.example", "title": "B", "snippet": "", "highlights": ["one", "two"], "published": None},
        ]}})
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False):
            rows = await _search_specstream(session, "q", 5)
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("GET", "https://api.specstream.ai/v1/web-search"))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer ss-test-key")
        self.assertEqual(kwargs["params"], {"q": "q", "num": 5, "speed": "fast"})
        self.assertEqual([row["url"] for row in rows], ["https://a.example", "https://b.example"])
        self.assertEqual(rows[0]["api"], "specstream")
        self.assertEqual(rows[0]["snippet"], "snip")
        self.assertEqual(rows[0]["published"], "2026-11-30")
        self.assertEqual(rows[1]["snippet"], "one two")
        self.assertEqual(rows[1]["published"], "")

    async def test_search_error_message_is_surfaced(self):
        from g4f.browsing.browse import _search_specstream

        session = _FakeSession({"error": {"code": "unauthorized", "message": "Invalid API key."}}, status=401)
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                await _search_specstream(session, "q", 3)
        self.assertIn("401", str(ctx.exception))
        self.assertIn("Invalid API key.", str(ctx.exception))

    async def test_missing_key_raises_without_request(self):
        from g4f.browsing.browse import _fetch_specstream, _search_specstream

        session = _FakeSession({"data": {}})
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                await _search_specstream(session, "q", 3)
            self.assertEqual(str(ctx.exception), "SPECSTREAM_API_KEY is not configured")
            with self.assertRaises(ValueError):
                await _fetch_specstream(session, ["https://example.com"])
        self.assertEqual(session.calls, [])

    async def test_extract_request_keeps_only_ok_results(self):
        from g4f.browsing.browse import _fetch_specstream

        session = _FakeSession({"data": {"results": [
            {"url": "https://example.com", "status": "ok", "title": "Example", "text": "# Hi", "final_url": "https://example.com/"},
            {"url": "https://bad.example", "status": "failed", "reason": "timeout", "text": ""},
        ]}})
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False):
            pages = await _fetch_specstream(session, ["https://example.com", "https://bad.example"])
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("POST", "https://api.specstream.ai/v1/extract"))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer ss-test-key")
        self.assertEqual(kwargs["json"], {"urls": ["https://example.com", "https://bad.example"], "format": "markdown"})
        self.assertEqual([page["url"] for page in pages], ["https://example.com"])

        session = _FakeSession({"data": {"results": [
            {"url": "https://bad.example", "status": "blocked", "reason": "robots", "text": ""},
        ]}})
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                await _fetch_specstream(session, ["https://bad.example"])
        self.assertIn("robots", str(ctx.exception))

    def test_not_in_default_search_set(self):
        from g4f.browsing import resolve_apis

        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key", "G4F_SEARCH_APIS": ""}, clear=False):
            ids = [spec["id"] for spec in resolve_apis(None)]
            self.assertNotIn("specstream", ids)
            self.assertEqual([spec["id"] for spec in resolve_apis(["specstream"])], ["specstream"])

    async def test_execute_api_fetch_maps_extract_result(self):
        import importlib
        browse_mod = importlib.import_module("g4f.browsing.browse")

        fetch = AsyncMock(return_value=[
            {"url": "https://example.com", "status": "ok", "title": "Example", "text": "# Hi", "final_url": "https://example.com/"},
        ])
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False), \
                patch.object(browse_mod, "_fetch_specstream", fetch):
            data = await browse_mod.execute_api("specstream", {"url": "https://example.com"})
        self.assertEqual(fetch.await_args.args[1], ["https://example.com"])
        self.assertEqual(data, {
            "api": "specstream",
            "url": "https://example.com/",
            "title": "Example",
            "content": "# Hi",
        })

        fetch = AsyncMock(return_value=[])
        with patch.dict(os.environ, {"SPECSTREAM_API_KEY": "ss-test-key"}, clear=False), \
                patch.object(browse_mod, "_fetch_specstream", fetch):
            with self.assertRaises(ValueError):
                await browse_mod.execute_api("specstream", {"url": "https://example.com"})


class TestSearchApi(unittest.IsolatedAsyncioTestCase):
    def test_searchapi_requires_key_in_catalog(self):
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": ""}, clear=False):
            apis = {api["id"]: api for api in list_apis(capability="search")}
        self.assertIn("searchapi", apis)
        self.assertFalse(apis["searchapi"]["available"])
        self.assertTrue(apis["searchapi"]["requires_key"])
        self.assertEqual(apis["searchapi"]["capabilities"], ["search"])

        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key"}, clear=False):
            apis = {api["id"]: api for api in list_apis(capability="search")}
        self.assertTrue(apis["searchapi"]["available"])
        self.assertTrue(apis["searchapi"]["credential_set"])
        self.assertNotIn("sa-test-key", json.dumps(apis["searchapi"]))

    async def test_search_request_and_mapping(self):
        from g4f.browsing.browse import _search_searchapi

        session = _FakeSession({
            "search_metadata": {"status": "Success"},
            "organic_results": [
                {"title": "A", "link": "https://a.example/page", "snippet": "snip", "domain": "a.example", "date": "Mar 4, 2025"},
                {"title": "no link", "snippet": "skipped"},
                {"title": "B", "link": "https://www.google.com/goto?url=CAES", "snippet": "", "domain": "b.example"},
                {"title": "C", "link": "https://c.example", "snippet": "three"},
            ],
        })
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key"}, clear=False):
            rows = await _search_searchapi(session, "q", 2)
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("GET", "https://www.searchapi.io/api/v1/search"))
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer sa-test-key")
        self.assertEqual(kwargs["params"], {"engine": "google", "q": "q"})
        self.assertEqual([row["url"] for row in rows], ["https://a.example/page", "https://www.google.com/goto?url=CAES"])
        self.assertEqual(rows[0]["api"], "searchapi")
        self.assertEqual(rows[0]["snippet"], "snip")
        self.assertEqual(rows[0]["published"], "Mar 4, 2025")
        self.assertEqual(rows[0]["domain"], "a.example")
        self.assertEqual(rows[1]["published"], "")
        self.assertEqual(rows[1]["domain"], "b.example")

    async def test_zero_results_is_empty(self):
        from g4f.browsing.browse import _search_searchapi

        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key"}, clear=False):
            session = _FakeSession({"search_metadata": {"status": "Success"}, "error": "Google didn't return any results."})
            self.assertEqual(await _search_searchapi(session, "q", 5), [])
            session = _FakeSession({"search_metadata": {"status": "Success"}})
            self.assertEqual(await _search_searchapi(session, "q", 5), [])

    async def test_error_messages_are_surfaced(self):
        from g4f.browsing.browse import _search_searchapi

        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key"}, clear=False):
            session = _FakeSession({"error": "Invalid API key."}, status=401)
            with self.assertRaises(ValueError) as ctx:
                await _search_searchapi(session, "q", 3)
            self.assertEqual(str(ctx.exception), "HTTP 401 from SearchApi: Invalid API key.")

            session = _FakeSession({"search_metadata": {"status": "Error"}, "error": "Something went wrong."})
            with self.assertRaises(ValueError) as ctx:
                await _search_searchapi(session, "q", 3)
            self.assertEqual(str(ctx.exception), "SearchApi: Something went wrong.")

    async def test_missing_key_raises_without_request(self):
        from g4f.browsing.browse import _search_searchapi

        session = _FakeSession({})
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": ""}, clear=False):
            with self.assertRaises(ValueError) as ctx:
                await _search_searchapi(session, "q", 3)
        self.assertEqual(str(ctx.exception), "SEARCHAPI_API_KEY is not configured")
        self.assertEqual(session.calls, [])

    def test_not_in_default_search_set(self):
        from g4f.browsing import resolve_apis

        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key", "G4F_SEARCH_APIS": ""}, clear=False):
            ids = [spec["id"] for spec in resolve_apis(None)]
            self.assertNotIn("searchapi", ids)
            self.assertEqual([spec["id"] for spec in resolve_apis(["searchapi"])], ["searchapi"])

    async def test_search_routes_to_searchapi(self):
        import importlib
        browse_mod = importlib.import_module("g4f.browsing.browse")

        searcher = AsyncMock(return_value=[
            {"api": "searchapi", "title": "A", "url": "https://a.example", "snippet": "", "published": ""},
        ])
        with patch.dict(os.environ, {"SEARCHAPI_API_KEY": "sa-test-key"}, clear=False), \
                patch.dict(browse_mod._SEARCHERS, {"searchapi": searcher}):
            data = await search("q", apis=["searchapi"], limit=3)
        self.assertEqual(data["apis"], ["searchapi"])
        self.assertEqual(data["errors"], {})
        self.assertEqual([row["url"] for row in data["results"]], ["https://a.example"])
        self.assertEqual(searcher.await_args.args[1:], ("q", 3))


class TestTriggers(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(
            os.environ, {"G4F_BROWSING_STORE": os.path.join(self.tmp.name, "triggers.json")}
        )
        self.env.start()
        # The store is disabled in production; exercise it here.
        self.store = patch.object(trigger_module, "_LOAD_FROM_STORE", True)
        self.store.start()
        self.addCleanup(self.store.stop)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_parse_prompt_detects_feed_keywords_and_interval(self):
        draft = parse_trigger_prompt(
            'Notify me when the "OpenAI" launch is mentioned, every 10 minutes',
            {"url": "https://example.com/feed.xml"},
        )
        self.assertEqual(draft["source"]["type"], "rss")
        self.assertEqual(draft["source"]["url"], "https://example.com/feed.xml")
        self.assertEqual(draft["condition"]["keywords"], ["OpenAI"])
        self.assertEqual(draft["interval"], 600)
        self.assertTrue(draft["enabled"])

    def test_create_and_delete_trigger(self):
        trigger = trigger_module.create_trigger(
            {
                "prompt": "Watch https://example.com/feed.xml and tell me about AI",
                "source": {"url": "https://example.com/feed.xml"},
            }
        )
        self.assertEqual(len(trigger_module.list_triggers()), 1)
        self.assertIsNotNone(trigger_module.get_trigger(trigger["id"]))
        self.assertTrue(trigger_module.delete_trigger(trigger["id"]))
        self.assertEqual(trigger_module.list_triggers(), [])

    async def test_run_trigger_emits_once_and_deduplicates(self):
        trigger = trigger_module.create_trigger(
            {
                "prompt": "Watch https://example.com/feed.xml for AI",
                "source": {"url": "https://example.com/feed.xml"},
                "condition": {"keywords": []},
            }
        )
        items = [
            {
                "id": "item-1",
                "title": "AI news",
                "summary": "Something happened",
                "link": "https://example.com/1",
            }
        ]
        with patch.object(
            trigger_module, "_source_items", new=AsyncMock(return_value=items)
        ):
            first = await trigger_module.run_trigger(trigger["id"])
            second = await trigger_module.run_trigger(trigger["id"])

        self.assertEqual(len(first["new_items"]), 1)
        self.assertEqual(len(first["notifications"]), 1)
        self.assertEqual(second["new_items"], [])
        self.assertEqual(second["notifications"], [])
        self.assertEqual(first["notifications"][0]["kind"], "trigger")

    async def test_run_trigger_records_source_errors(self):
        trigger = trigger_module.create_trigger({"prompt": "Watch AI news"})
        with patch.object(
            trigger_module, "_source_items", new=AsyncMock(side_effect=ValueError("boom"))
        ):
            result = await trigger_module.run_trigger(trigger["id"])
        self.assertIn("boom", result["error"])
        self.assertEqual(trigger_module.get_trigger(trigger["id"])["last_error"], "ValueError: boom")


class TestNotifications(unittest.TestCase):
    def test_add_list_and_mark_read(self):
        store = NotificationStore(max_items=2)
        first = store.add("One", body="first")
        store.add("Two")
        store.add("Three")
        self.assertEqual(store.unread_count(), 2)
        # Oldest entries are evicted.
        self.assertEqual([item["title"] for item in store.list()], ["Three", "Two"])
        self.assertEqual(store.mark_read(first["id"]), 0)
        self.assertEqual(store.mark_read(), 2)
        self.assertEqual(store.unread_count(), 0)

    def test_trigger_notifications_are_available_to_endpoints(self):
        from g4f.browsing import notifications

        notifications.clear()
        item = notifications.add("Finished", body="Your message is ready", kind="chat")
        self.assertEqual(notifications.list()[0]["id"], item["id"])
        notifications.clear()


class TestCoreSearchProviders(unittest.IsolatedAsyncioTestCase):
    def test_core_search_providers_registered(self):
        from g4f.browsing.browse import _SEARCHERS
        from g4f.browsing.catalog import get_api

        for provider_id in ("google", "google_ai", "youtube"):
            self.assertIn(provider_id, _SEARCHERS)
            spec = get_api(provider_id)
            self.assertIsNotNone(spec)
            self.assertIn("search", spec["capabilities"])

    async def test_search_dispatches_to_youtube_and_google(self):
        import importlib
        browse_mod = importlib.import_module("g4f.browsing.browse")

        with patch.dict(
            browse_mod._SEARCHERS,
            {
                "youtube": AsyncMock(return_value=[{"source": "youtube", "title": "YT Hit", "url": "https://www.youtube.com/watch?v=123", "snippet": "Video"}]),
                "google": AsyncMock(return_value=[{"source": "google", "title": "Google Hit", "url": "https://example.com", "snippet": "Web"}]),
            },
        ):
            res = await browse_mod.search("test query", apis=["youtube", "google"], limit=5)

        self.assertEqual(len(res["results"]), 2)
        sources = {r["source"] for r in res["results"]}
        self.assertEqual(sources, {"youtube", "google"})


if __name__ == "__main__":
    unittest.main()
