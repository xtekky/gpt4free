"""Retry-After parsing, provider cooldowns and fail-fast for repeated failures."""

import unittest

from g4f.errors import MissingAuthError, RateLimitError, ResponseStatusError
from g4f.providers.retry_after import (
    FailedRequests,
    parse_retry_after,
    retry_after_header,
)
from g4f.providers.retry_provider import ProviderCircuitBreaker


class TestParseRetryAfter(unittest.TestCase):
    def test_seconds_ms_and_date(self):
        self.assertEqual(parse_retry_after({"retry-after": "30"}), 30.0)
        self.assertEqual(parse_retry_after({"retry-after-ms": "1500"}), 1.5)
        self.assertEqual(parse_retry_after({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}), 0.0)
        self.assertIsNone(parse_retry_after({"retry-after": "soon"}))
        self.assertIsNone(parse_retry_after({}))
        self.assertIsNone(parse_retry_after(None))

    def test_header_value_rounds_up(self):
        self.assertEqual(retry_after_header(RateLimitError("x", retry_after=1.2)), "2")
        self.assertIsNone(retry_after_header(RateLimitError("x")))


class TestFailedRequests(unittest.TestCase):
    def setUp(self):
        FailedRequests.clear()
        self.key = FailedRequests.key("P", "m", [{"role": "user", "content": "hi"}], {})

    def tearDown(self):
        FailedRequests.clear()

    def test_rate_limit_is_not_resent(self):
        FailedRequests.record(self.key, RateLimitError("Error 429: slow", retry_after=30))
        with self.assertRaises(RateLimitError) as ctx:
            FailedRequests.check(self.key)
        self.assertLessEqual(ctx.exception.retry_after, 30)

    def test_other_requests_pass(self):
        FailedRequests.record(self.key, MissingAuthError("no key"))
        other = FailedRequests.key("P", "m", [{"role": "user", "content": "other"}], {})
        FailedRequests.check(other)  # no raise

    def test_transient_errors_are_not_remembered(self):
        FailedRequests.record(self.key, ResponseStatusError("Response 502: Bad Gateway", status_code=502))
        FailedRequests.record(self.key, TimeoutError("slow"))
        FailedRequests.check(self.key)  # no raise


class TestCircuitBreakerRetryAfter(unittest.TestCase):
    def tearDown(self):
        ProviderCircuitBreaker.reset()

    def test_retry_after_cools_down_at_once(self):
        ProviderCircuitBreaker.record_failure("RetryAfterProvider", 30)
        self.assertFalse(ProviderCircuitBreaker.is_available("RetryAfterProvider"))

    def test_plain_failure_needs_several(self):
        ProviderCircuitBreaker.record_failure("PlainProvider")
        self.assertTrue(ProviderCircuitBreaker.is_available("PlainProvider"))
