from __future__ import annotations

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


__all__ = ["TestProviderHealth", "TestHealthRecordingInRetry"]
