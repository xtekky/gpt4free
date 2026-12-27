from __future__ import annotations

import json
import os
import unittest
from unittest.mock import patch

from g4f.providers.provider_health import NEUTRAL_SCORE, ProviderHealth
from g4f.providers.provider_router import ProviderRouter
from g4f.providers.retry_provider import ProviderCircuitBreaker, RotatedProvider
from .test_provider_routing import FailingProvider, FreeProvider, ToolProvider


class TestProviderHealth(unittest.TestCase):
    def setUp(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def tearDown(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def test_unknown_provider_is_neutral(self):
        self.assertEqual(ProviderHealth.score("Nope"), NEUTRAL_SCORE)
        self.assertEqual(ProviderHealth.snapshot(), {})

    def test_fast_reliable_beats_slow_and_failing(self):
        for _ in range(5):
            ProviderHealth.record_success("Fast", 0.2)
            ProviderHealth.record_success("Slow", 5.0)
            ProviderHealth.record_failure("Down", 0.1)
        self.assertGreater(ProviderHealth.score("Fast"), 90)
        self.assertGreater(ProviderHealth.score("Fast"), ProviderHealth.score("Slow"))
        self.assertLess(ProviderHealth.score("Down"), 20)
        self.assertEqual(
            ProviderHealth.order(["Down", "Slow", "Fast"]), ["Fast", "Slow", "Down"]
        )

    def test_ewma_recent_failure_hurts_and_recovery_helps(self):
        for _ in range(10):
            ProviderHealth.record_success("P", 0.3)
        good = ProviderHealth.score("P")
        ProviderHealth.record_failure("P", 0.3)
        self.assertLess(ProviderHealth.score("P"), good)
        hurt = ProviderHealth.score("P")
        for _ in range(10):
            ProviderHealth.record_success("P", 0.3)
        self.assertGreater(ProviderHealth.score("P"), hurt)
        stats = ProviderHealth.snapshot()["P"]
        self.assertEqual(stats["successes"], 20)
        self.assertEqual(stats["failures"], 1)
        self.assertIn("score", stats)
        self.assertGreater(stats["latency_ms"], 0)

    def test_latency_ewma_tracks_recent_samples(self):
        ProviderHealth.record_success("P", 0.1)
        ProviderHealth.record_success("P", 1.0)
        latency = ProviderHealth.snapshot()["P"]["latency_ms"]
        self.assertGreater(latency, 100)
        self.assertLess(latency, 1000)

    def test_disabled_scoring_is_neutral(self):
        for value in ("1", "true", "yes", "on", "TRUE", "YES", "ON"):
            with self.subTest(value=value):
                ProviderHealth.reset()
                with patch.dict(os.environ, {"G4F_DISABLE_HEALTH_SCORING": "0"}):
                    ProviderHealth.record_failure("Existing", 0.1)
                    self.assertLess(ProviderHealth.score("Existing"), NEUTRAL_SCORE)
                with patch.dict(os.environ, {"G4F_DISABLE_HEALTH_SCORING": value}):
                    ProviderHealth.record_failure("New", 0.1)
                    self.assertEqual(ProviderHealth.score("Existing"), NEUTRAL_SCORE)
                    self.assertNotIn("New", ProviderHealth.snapshot())

    def test_other_values_keep_scoring_enabled(self):
        for value in ("", "0", "false", "no", "off"):
            with self.subTest(value=value):
                ProviderHealth.reset()
                with patch.dict(os.environ, {"G4F_DISABLE_HEALTH_SCORING": value}):
                    ProviderHealth.record_failure("P", 0.1)
                    self.assertLess(ProviderHealth.score("P"), NEUTRAL_SCORE)
                    self.assertIn("P", ProviderHealth.snapshot())

    def test_non_finite_latency_and_alpha_are_ignored(self):
        ProviderHealth.record_success("P", float("inf"))
        ProviderHealth.record_success("P", float("nan"))
        stats = ProviderHealth.stats("P")
        self.assertIsNone(stats["latency_ms"])
        self.assertEqual(stats["attempts"], 2)
        json.dumps(stats, allow_nan=False)  # strict-JSON safe payload
        with patch.dict(os.environ, {"G4F_HEALTH_ALPHA": "nan"}):
            ProviderHealth.record_failure("P", 0.1)
        self.assertLess(ProviderHealth.score("P"), 100)

    def test_router_ranks_healthy_provider_first(self):
        for _ in range(5):
            ProviderHealth.record_failure("ToolProvider", 2.0)
            ProviderHealth.record_success("FreeProvider", 0.2)
        ranked = ProviderRouter.rank([ToolProvider, FreeProvider], api_key=None)
        self.assertEqual(ranked[0].__name__, "FreeProvider")

    def test_router_unknown_health_keeps_existing_order(self):
        ranked = ProviderRouter.rank([FreeProvider, ToolProvider], api_key=None)
        self.assertEqual(
            [p.__name__ for p in ranked], ["FreeProvider", "ToolProvider"]
        )


class TestHealthRecordingInRetry(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def tearDown(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    async def test_rotated_provider_records_success_and_failure(self):
        provider = RotatedProvider([FailingProvider, FreeProvider], shuffle=False)
        chunks = [
            chunk
            async for chunk in provider.create_async_generator(
                "test-model", [{"role": "user", "content": "hi"}]
            )
        ]
        self.assertIn("ok", chunks)
        stats = ProviderHealth.snapshot()
        self.assertEqual(stats["FailingProvider"]["failures"], 1)
        self.assertEqual(stats["FreeProvider"]["successes"], 1)
        self.assertGreater(
            ProviderHealth.score("FreeProvider"),
            ProviderHealth.score("FailingProvider"),
        )


class _BrokenProvider(FreeProvider):
    working = False


class TestHealthStatsAndFallbackChain(unittest.TestCase):
    def setUp(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def tearDown(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def test_stats_success_rate_attempts_and_unmeasured_shape(self):
        for _ in range(3):
            ProviderHealth.record_success("P", 0.2)
        ProviderHealth.record_failure("P", 0.4)
        stats = ProviderHealth.stats("P")
        self.assertTrue(stats["measured"])
        self.assertEqual(stats["attempts"], 4)
        self.assertEqual(stats["success_rate"], 0.75)
        self.assertGreater(stats["latency_ms"], 0)
        unmeasured = ProviderHealth.stats("Nope")
        self.assertFalse(unmeasured["measured"])
        self.assertIsNone(unmeasured["success_rate"])
        self.assertEqual(unmeasured["score"], NEUTRAL_SCORE)
        rows = ProviderHealth.stats_list()
        self.assertEqual([row["provider"] for row in rows], ["P"])

    def test_circuit_breaker_snapshot(self):
        self.assertTrue(ProviderCircuitBreaker.snapshot("P")["available"])
        for _ in range(ProviderCircuitBreaker.MAX_CONSECUTIVE_FAILURES):
            ProviderCircuitBreaker.record_failure("P")
        snap = ProviderCircuitBreaker.snapshot("P")
        self.assertFalse(snap["available"])
        self.assertGreater(snap["cooldown_remaining_s"], 0)
        self.assertIn("P", ProviderCircuitBreaker.snapshot())

    def test_explain_orders_chain_and_names_skipped(self):
        for _ in range(5):
            ProviderHealth.record_success("FreeProvider", 0.2)
            ProviderHealth.record_failure("ToolProvider", 2.0)
        result = ProviderRouter.explain(
            [ToolProvider, FreeProvider, _BrokenProvider, FreeProvider],
            model="test-model",
            ignored=["ToolProvider"],
        )
        # ToolProvider is ignored here, so FreeProvider leads; the broken
        # and duplicate candidates are explained, not silently dropped.
        self.assertEqual(result["chain"][0]["provider"], "FreeProvider")
        self.assertEqual(result["chain"][0]["status"], "selected")
        self.assertTrue(
            any("health score" in reason for reason in result["chain"][0]["reasons"])
        )
        skipped_reasons = [
            reason
            for entry in result["skipped"]
            for reason in entry["reasons"]
        ]
        self.assertTrue(any("ignored" in r for r in skipped_reasons))
        self.assertTrue(any("not working" in r for r in skipped_reasons))
        self.assertTrue(any("duplicate" in r for r in skipped_reasons))
        # Explanation order must match the order rank() would try.
        ranked = ProviderRouter.rank(
            [ToolProvider, FreeProvider], ignored=["ToolProvider"]
        )
        self.assertEqual(
            [entry["provider"] for entry in result["chain"]],
            [provider.__name__ for provider in ranked],
        )

    def test_explain_cooling_down_provider_is_last_with_reason(self):
        for _ in range(ProviderCircuitBreaker.MAX_CONSECUTIVE_FAILURES):
            ProviderCircuitBreaker.record_failure("FreeProvider")
        result = ProviderRouter.explain([FreeProvider, ToolProvider])
        self.assertEqual(result["chain"][0]["provider"], "ToolProvider")
        last = result["chain"][-1]
        self.assertEqual(last["provider"], "FreeProvider")
        self.assertEqual(last["status"], "fallback")
        self.assertTrue(any("cooldown" in r for r in last["reasons"]))

    def test_explain_ignored_names_are_whitespace_tolerant(self):
        # ?ignored=FreeProvider, ToolProvider arrives with the space.
        result = ProviderRouter.explain(
            [FreeProvider, ToolProvider], ignored=[" FreeProvider "]
        )
        self.assertEqual(
            [entry["provider"] for entry in result["chain"]], ["ToolProvider"]
        )
        self.assertEqual(result["skipped"][0]["provider"], "FreeProvider")

    def test_fallback_chain_static_model_and_unknown_model(self):
        result = ProviderRouter.fallback_chain("auto")
        self.assertTrue(result["found"])
        self.assertTrue(result["chain"])
        self.assertEqual(result["chain"][0]["status"], "selected")
        self.assertIn("provider_model", result["chain"][0])
        unknown = ProviderRouter.fallback_chain("no-such-model-xyz")
        self.assertFalse(unknown["found"])
        self.assertEqual(unknown["chain"], [])
        self.assertIn("live discovery", unknown["summary"])


class TestHealthFallbackApi(unittest.TestCase):
    def setUp(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()
        try:
            from fastapi.testclient import TestClient

            import g4f.api
        except ImportError as exc:  # min-requirements CI has no FastAPI
            self.skipTest(f"FastAPI unavailable: {exc}")
        self.client = TestClient(g4f.api.create_app())

    def tearDown(self):
        ProviderHealth.reset()
        ProviderCircuitBreaker.reset()

    def test_providers_health_endpoint(self):
        ProviderHealth.record_success("Pollinations", 0.2)
        ProviderHealth.record_failure("Pollinations", 0.2)
        for _ in range(ProviderCircuitBreaker.MAX_CONSECUTIVE_FAILURES):
            ProviderCircuitBreaker.record_failure("ChatGPT")
        response = self.client.get("/v1/providers/health")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["measured_providers"], 1)
        by_name = {row["provider"]: row for row in payload["data"]}
        self.assertEqual(by_name["Pollinations"]["success_rate"], 0.5)
        self.assertEqual(by_name["Pollinations"]["attempts"], 2)
        # Breaker-only provider is included, unmeasured but cooling down.
        self.assertFalse(by_name["ChatGPT"]["measured"])
        self.assertFalse(by_name["ChatGPT"]["circuit_breaker"]["available"])

    def test_model_fallback_endpoint_and_unknown_model(self):
        response = self.client.get("/v1/models/auto/fallback")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["found"])
        self.assertEqual(payload["chain"][0]["status"], "selected")
        self.assertTrue(payload["chain"][0]["reasons"])
        missing = self.client.get("/v1/models/no-such-model-xyz/fallback")
        self.assertEqual(missing.status_code, 404)
        self.assertFalse(missing.json()["found"])
        # The plain model route must keep working next to /fallback.
        self.assertEqual(self.client.get("/v1/models/gpt-4o").status_code, 200)


__all__ = [
    "TestProviderHealth",
    "TestHealthRecordingInRetry",
    "TestHealthStatsAndFallbackChain",
    "TestHealthFallbackApi",
]
