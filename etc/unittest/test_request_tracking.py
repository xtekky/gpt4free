"""Tests for outgoing request tracking used by the API request log."""

import os
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web

import g4f.debug
from g4f.requests.tracking import (
    MAX_REQUEST_BODY_BYTES,
    RequestTracker,
    add_request_sink,
    remove_request_sink,
)

try:
    import fastapi  # noqa: F401
    import uvicorn  # noqa: F401

    has_api_deps = True
except ImportError:
    has_api_deps = False


class RequestTrackerTest(unittest.TestCase):
    def setUp(self):
        self.entries = []
        self.sink = self.entries.append
        add_request_sink(self.sink)

    def tearDown(self):
        remove_request_sink(self.sink)

    def test_finish_emits_metadata_and_optional_body(self):
        tracker = RequestTracker(
            "post",
            "https://example.com/v1/chat",
            {"Authorization": "secret"},
            '{"model":"auto"}',
        )
        tracker.finish(
            status=200,
            headers={"content-type": "application/json"},
            url="https://example.com/v1/chat?stream=true",
        )

        self.assertEqual(len(self.entries), 1)
        entry = self.entries[0]
        self.assertEqual(entry["method"], "POST")
        self.assertEqual(entry["url"], "https://example.com/v1/chat?stream=true")
        self.assertEqual(entry["status"], 200)
        self.assertEqual(entry["request_headers"], {"Authorization": "secret"})
        self.assertEqual(entry["response_headers"], {"content-type": "application/json"})
        self.assertEqual(entry["request_body"], '{"model":"auto"}')
        self.assertIsInstance(entry["duration_ms"], int)
        self.assertTrue(entry["timestamp"].endswith("Z"))
        self.assertIsNone(entry["error"])
        self.assertNotIn("response_body", entry)

    def test_finish_only_emits_once(self):
        tracker = RequestTracker("GET", "https://example.com/")
        tracker.finish(status=200)
        tracker.finish(status=500)

        self.assertEqual([entry["status"] for entry in self.entries], [200])

    def test_error_is_captured(self):
        tracker = RequestTracker("GET", "https://example.com/")
        tracker.finish(error=ConnectionError("connection refused"))

        self.assertEqual(self.entries[0]["error"], "connection refused")
        self.assertIsNone(self.entries[0]["status"])

    def test_chunk_capture_is_bounded(self):
        tracker = RequestTracker("POST", "https://example.com/")
        tracker.add_body_chunk(b"a" * MAX_REQUEST_BODY_BYTES)
        tracker.add_body_chunk(b"b")
        tracker.finish(status=200)
        self.assertEqual(
            self.entries[0]["request_body"],
            f"<request body exceeds {MAX_REQUEST_BODY_BYTES} bytes>",
        )


class AiohttpRequestTrackingTest(unittest.IsolatedAsyncioTestCase):
    async def test_post_body_is_captured_without_changing_request(self):
        from g4f.requests.aiohttp import StreamSession, close_shared_connectors

        entries = []
        add_request_sink(entries.append)
        self.addCleanup(remove_request_sink, entries.append)
        app = web.Application()

        async def echo(request):
            return web.Response(body=await request.read(), content_type="application/json")

        app.router.add_post("/", echo)
        runner = web.AppRunner(app)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        self.addAsyncCleanup(close_shared_connectors)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        async with StreamSession() as session:
            async with session.post(f"http://127.0.0.1:{port}/", json={"model": "auto"}) as response:
                self.assertEqual(await response.json(), {"model": "auto"})
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["request_body"], '{"model": "auto"}')

        from g4f.requests import curl_cffi
        if curl_cffi.has_curl_cffi:
            async with curl_cffi.StreamSession() as session:
                async with session.post(f"http://127.0.0.1:{port}/", json={"model": "auto"}) as response:
                    self.assertEqual(await response.json(), {"model": "auto"})
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[1]["request_body"], '{"model": "auto"}')


@unittest.skipUnless(has_api_deps, "uvicorn/fastapi not installed")
class ApiOutgoingEntryTest(unittest.TestCase):
    def test_outgoing_entry_matches_api_log_shape(self):
        from g4f.api import _record_outgoing_request, _request_log

        _record_outgoing_request(
            {
                "method": "get",
                "url": "https://example.com/v1/models?limit=1",
                "status": 200,
                "duration_ms": 15,
                "timestamp": "2026-01-01T00:00:00Z",
                "request_headers": {"Authorization": "secret", "X-Test": "1"},
                "response_headers": {"content-type": "application/json"},
            }
        )
        entry = _request_log[-1]
        _request_log.pop()

        self.assertEqual(entry["direction"], "outgoing")
        self.assertEqual(entry["method"], "GET")
        self.assertEqual(entry["path"], "/v1/models")
        self.assertEqual(entry["host"], "example.com")
        self.assertEqual(entry["query"], "limit=1")
        self.assertEqual(entry["status"], 200)
        self.assertIsNone(entry["request_body"])
        self.assertIsNone(entry["response_body"])
        self.assertEqual(entry["request_headers"]["Authorization"], "***")
        self.assertEqual(entry["request_headers"]["X-Test"], "1")

    def test_outgoing_body_is_captured_and_redacted_without_audit(self):
        from g4f.api import _record_outgoing_request, _request_log

        with patch.object(g4f.debug, "logging", False):
            _record_outgoing_request({
                "method": "POST",
                "url": "https://example.com/",
                "status": 200,
                "request_headers": {"Content-Type": "application/json"},
                "request_body": '{"messages":["hello"],"api_key":"secret"}',
            })
        entry = _request_log.pop()
        self.assertEqual(entry["request_body"], {"messages": ["hello"], "api_key": "***"})

    def test_form_body_redacts_credentials(self):
        from g4f.api import _record_outgoing_request, _request_log

        with patch.object(g4f.debug, "logging", False):
            _record_outgoing_request({
                "method": "POST",
                "url": "https://example.com/",
                "status": 200,
                "request_headers": {"Content-Type": "application/x-www-form-urlencoded"},
                "request_body": "prompt=hello&password=secret",
            })
        entry = _request_log.pop()
        self.assertEqual(entry["request_body"], "prompt=hello&password=%2A%2A%2A")

    def test_invalid_json_and_oversized_bodies_are_not_stored(self):
        from g4f.api import _record_outgoing_request, _request_log

        with patch.object(g4f.debug, "logging", False):
            for body in ('{"api_key":"secret"', "a" * (MAX_REQUEST_BODY_BYTES + 1)):
                _record_outgoing_request({
                    "method": "POST",
                    "url": "https://example.com/",
                    "status": 200,
                    "request_headers": {"Content-Type": "application/json"},
                    "request_body": body,
                })
        oversized = _request_log.pop()
        invalid = _request_log.pop()
        self.assertEqual(invalid["request_body"], "<unparseable JSON request body>")
        self.assertEqual(
            oversized["request_body"],
            f"<request body exceeds {MAX_REQUEST_BODY_BYTES} bytes>",
        )

    def test_outgoing_body_is_written_to_har_and_can_be_loaded(self):
        from g4f.api import (
            _read_har_request_body,
            _record_outgoing_request,
            _request_log,
        )

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"G4F_HAR_LOG_DIR": directory}), patch.object(
                g4f.debug, "logging", True
            ):
                _record_outgoing_request(
                    {
                        "method": "POST",
                        "url": "https://example.com/v1/chat",
                        "status": 200,
                        "duration_ms": 10,
                        "timestamp": "2026-01-01T00:00:00Z",
                        "request_headers": {"content-type": "application/json"},
                        "response_headers": {"content-type": "application/json"},
                        "request_body": '{"model":"auto","messages":[]}',
                    }
                )
                entry = _request_log[-1]
                har_path = entry.get("_har_path")
                body = _read_har_request_body(har_path)
                _request_log.pop()

            self.assertIsNotNone(har_path)
            self.assertTrue(har_path.startswith(directory))
            self.assertEqual(body, {"model": "auto", "messages": []})
            self.assertEqual(entry["request_body"], {"model": "auto", "messages": []})


if __name__ == "__main__":
    unittest.main()
