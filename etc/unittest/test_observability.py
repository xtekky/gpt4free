"""Tracing buffer (g4f.observability) + health endpoints."""

from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import patch

from g4f.observability import TraceBuffer, aspan, record_event, span


class TestTraceBuffer(unittest.TestCase):
    def setUp(self):
        TraceBuffer.reset()

    def tearDown(self):
        TraceBuffer.reset()

    def test_record_and_snapshot_newest_first(self):
        record_event("provider", "Fast", ok=True, latency=0.2)
        record_event("provider", "Down", ok=False, latency=0.1,
                     error="TimeoutError")
        events = TraceBuffer.snapshot()
        self.assertEqual([e["name"] for e in events], ["Down", "Fast"])
        self.assertEqual(events[1]["latency_ms"], 200.0)
        self.assertFalse(events[0]["ok"])
        self.assertEqual(
            [e["name"] for e in TraceBuffer.snapshot(kind="sandbox")], [])

    def test_attrs_sanitized(self):
        event = record_event(
            "sandbox", "shell_execute", ok=True, latency=0.01,
            attrs={"exit_code": 0, "api_key": "nope", "command": "rm -rf /",
                   "note": "x" * 500})
        self.assertEqual(event["attrs"]["exit_code"], 0)
        self.assertNotIn("api_key", event["attrs"])
        self.assertNotIn("command", event["attrs"])
        self.assertLessEqual(len(event["attrs"]["note"]), 200)

    def test_span_records_success_and_failure(self):
        with span("provider", "Ok"):
            pass
        with self.assertRaises(ValueError):
            with span("sandbox", "python_execute"):
                raise ValueError("boom")
        events = {e["name"]: e for e in TraceBuffer.snapshot()}
        self.assertTrue(events["Ok"]["ok"])
        self.assertIsNotNone(events["Ok"]["latency_ms"])
        self.assertFalse(events["python_execute"]["ok"])
        self.assertEqual(events["python_execute"]["error"], "ValueError")

    def test_aspan(self):
        async def run():
            async with aspan("provider", "AsyncOk"):
                await asyncio.sleep(0)
            with self.assertRaises(RuntimeError):
                async with aspan("provider", "AsyncBad"):
                    raise RuntimeError("no")

        asyncio.run(run())
        events = {e["name"]: e for e in TraceBuffer.snapshot()}
        self.assertTrue(events["AsyncOk"]["ok"])
        self.assertEqual(events["AsyncBad"]["error"], "RuntimeError")

    def test_summary_aggregates(self):
        for latency in (0.1, 0.3):
            record_event("provider", "P", ok=True, latency=latency)
        record_event("provider", "P", ok=False, latency=0.2, error="E")
        entry = TraceBuffer.summary()["provider:P"]
        self.assertEqual(entry["count"], 3)
        self.assertEqual(entry["errors"], 1)
        self.assertAlmostEqual(entry["latency_ms_avg"], 200.0)
        self.assertEqual(entry["latency_ms_max"], 300.0)
        self.assertFalse(entry["last_ok"])

    def test_disabled_and_buffer_cap(self):
        with patch.dict(os.environ, {"G4F_DISABLE_TRACING": "1"}):
            self.assertIsNone(record_event("provider", "Off"))
        self.assertEqual(TraceBuffer.snapshot(), [])
        with patch.dict(os.environ, {"G4F_TRACE_BUFFER": "10"}):
            for i in range(15):
                record_event("tool", f"t{i}")
        events = TraceBuffer.snapshot(limit=50)
        self.assertEqual(len(events), 10)
        self.assertEqual(events[0]["name"], "t14")


class TestHealthRoutes(unittest.TestCase):
    def setUp(self):
        TraceBuffer.reset()
        try:
            from fastapi import FastAPI
            from fastapi.testclient import TestClient
        except Exception as exc:  # pragma: no cover - env without fastapi
            self.skipTest(f"FastAPI TestClient unavailable: {exc}")
        from g4f.api.health_routes import register_health_routes
        from g4f.providers.provider_health import ProviderHealth

        ProviderHealth.reset()
        ProviderHealth.record_success("Fast", 0.2)
        ProviderHealth.record_failure("Down", 0.1)
        self.ProviderHealth = ProviderHealth
        app = FastAPI()
        register_health_routes(app)

        @app.get("/v1/models")
        async def models():
            return {"data": []}

        # Loopback client: admin-gated details allowed without a key.
        self.client = TestClient(app, client=("127.0.0.1", 50000))
        self.remote = TestClient(app, client=("203.0.113.9", 50000))

    def tearDown(self):
        TraceBuffer.reset()
        self.ProviderHealth.reset()

    def test_health_public_aggregates_only(self):
        response = self.remote.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["providers_measured"], 2)
        self.assertIn("safe_mode", payload["sandbox"])
        self.assertNotIn("Fast", response.text)

    def test_providers_sorted_and_gated(self):
        response = self.client.get("/v1/health/providers")
        self.assertEqual(response.status_code, 200)
        names = list(response.json()["providers"].keys())
        self.assertEqual(names, ["Fast", "Down"])
        self.assertEqual(
            self.remote.get("/v1/health/providers").status_code, 403)
        self.assertEqual(
            self.remote.get("/v1/health/traces").status_code, 403)

    def test_traces_and_http_middleware(self):
        self.assertEqual(self.client.get("/v1/models").status_code, 200)
        self.client.get("/health")  # excluded from tracing
        payload = self.client.get("/v1/health/traces").json()
        http = [e for e in payload["events"] if e["kind"] == "http"]
        self.assertEqual(len(http), 1)
        self.assertEqual(http[0]["name"], "GET /v1/models")
        self.assertEqual(http[0]["attrs"]["status"], 200)
        self.assertIn("http:GET /v1/models", payload["summary"])


if __name__ == "__main__":
    unittest.main()
