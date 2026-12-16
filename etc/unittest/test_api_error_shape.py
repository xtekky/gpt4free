"""OpenAI-compatible error shape on the main /v1 API routes.

Regression coverage for the audit finding that only the harness routes
(/v1/messages, /v1/responses, Gemini) emitted error.type/code/param,
while the main routes sent a bare message, swallowed explicit
from_message() text into "Request execution failed" outside dev mode,
mapped RateLimitError to 429 only on chat completions (500 on images /
transcriptions / speech), answered invalid JSON with 500 on two secret
routes, and left validation/404/405 in FastAPI's {"detail": ...} shape
that OpenAI clients cannot parse as an error.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

import g4f.api as api_module
from g4f.api import (
    ErrorResponse,
    error_type_and_code,
    exception_status_code,
    format_exception,
)
from g4f.api.browsing import _error as browsing_error
from g4f.config import AppConfig
from g4f.errors import (
    BadRequestError,
    CloudflareError,
    MissingAuthError,
    ModelNotAllowedError,
    ModelNotFoundError,
    NoValidHarFileError,
    PaymentRequiredError,
    ProviderNotFoundError,
    ProviderNotWorkingError,
    RateLimitError,
    RetryNoProviderError,
)
from g4f.errors import TimeoutError as G4FTimeoutError


class TestExceptionStatusCode(unittest.TestCase):
    def test_mapping(self):
        cases = [
            (ModelNotFoundError(), 404),
            (ProviderNotFoundError(), 404),
            (MissingAuthError(), 401),
            (NoValidHarFileError(), 401),
            (RateLimitError(), 429),
            (PaymentRequiredError(), 402),
            (BadRequestError(), 400),
            (ModelNotAllowedError(), 403),
            (G4FTimeoutError(), 504),
            (ProviderNotWorkingError(), 503),
            (RetryNoProviderError(), 503),
            (CloudflareError(), 503),
            # Negative check: unknown errors stay 500.
            (ValueError("boom"), 500),
            (RuntimeError("boom"), 500),
        ]
        for exc, expected in cases:
            with self.subTest(exc=type(exc).__name__):
                self.assertEqual(exception_status_code(exc), expected)

    def test_type_and_code(self):
        self.assertEqual(
            error_type_and_code(ModelNotFoundError(), 404),
            ("invalid_request_error", "model_not_found"),
        )
        self.assertEqual(
            error_type_and_code(RateLimitError(), 429),
            ("rate_limit_error", "rate_limit_exceeded"),
        )
        self.assertEqual(
            error_type_and_code(MissingAuthError(), 401),
            ("authentication_error", "authentication_error"),
        )
        self.assertEqual(
            error_type_and_code(None, 404),
            ("invalid_request_error", "invalid_request_error"),
        )
        self.assertEqual(
            error_type_and_code(None, 500), ("server_error", "server_error")
        )


class TestFormatException(unittest.TestCase):
    def setUp(self):
        dev_patch = patch.object(AppConfig, "dev", False)
        dev_patch.start()
        self.addCleanup(dev_patch.stop)

    def test_explicit_message_passes_through_outside_dev(self):
        body = json.loads(format_exception("Provider not found: Foo", status_code=404))
        self.assertEqual(body["error"]["message"], "Provider not found: Foo")
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertIsNone(body["error"]["param"])
        self.assertIn("code", body["error"])

    def test_exception_detail_hidden_outside_dev(self):
        body = json.loads(
            format_exception(RateLimitError("slow down https://internal.example/x"))
        )
        self.assertEqual(body["error"]["message"], "RateLimitError: Rate limit exceeded")
        self.assertNotIn("internal.example", body["error"]["message"])
        self.assertEqual(body["error"]["type"], "rate_limit_error")
        self.assertEqual(body["error"]["code"], "rate_limit_exceeded")

    def test_exception_detail_shown_in_dev(self):
        with patch.object(AppConfig, "dev", True):
            body = json.loads(format_exception(ValueError("boom detail")))
        self.assertEqual(body["error"]["message"], "ValueError: boom detail")
        self.assertEqual(body["error"]["type"], "server_error")

    def test_error_response_status_and_retry_after(self):
        response = ErrorResponse.from_exception(
            RateLimitError("slow", retry_after=30), None, 429
        )
        self.assertEqual(response.status_code, 429)
        self.assertEqual(response.headers["retry-after"], "30")
        body = json.loads(response.body)
        self.assertEqual(body["error"]["code"], "rate_limit_exceeded")

    def test_browsing_error_shape(self):
        response = browsing_error("nope", 404)
        body = json.loads(response.body)
        self.assertEqual(body["error"]["message"], "nope")
        self.assertEqual(body["error"]["type"], "invalid_request_error")
        self.assertIsNone(body["error"]["param"])


class TestApiErrorShapeRoutes(unittest.TestCase):
    def setUp(self):
        for attr, value in (("dev", False), ("gui", False), ("demo", False)):
            p = patch.object(AppConfig, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.mock_client = MagicMock()
        client_patch = patch.object(
            api_module, "AsyncClient", return_value=self.mock_client
        )
        client_patch.start()
        self.addCleanup(client_patch.stop)
        self.client = TestClient(api_module.create_app(), raise_server_exceptions=False)

    def assert_error_shape(self, response, status, error_type):
        self.assertEqual(response.status_code, status, response.text)
        error = response.json()["error"]
        self.assertTrue(error["message"])
        self.assertEqual(error["type"], error_type)
        self.assertIn("param", error)
        self.assertIn("code", error)
        return error

    def test_validation_error_has_openai_shape_and_detail(self):
        response = self.client.post(
            "/v1/chat/completions", json={"model": 123, "messages": "x"}
        )
        error = self.assert_error_shape(response, 422, "invalid_request_error")
        self.assertEqual(error["param"], "model")
        # FastAPI-style detail list is kept for existing clients.
        self.assertTrue(response.json()["detail"])

    def test_unknown_route_and_method(self):
        response = self.client.get("/v1/nope")
        self.assert_error_shape(response, 404, "invalid_request_error")
        self.assertEqual(response.json()["detail"], "Not Found")
        response = self.client.delete("/v1/models")
        self.assert_error_shape(response, 405, "invalid_request_error")

    def test_provider_not_found_message_reaches_client(self):
        response = self.client.get("/v1/providers/NoSuchProviderXYZ")
        error = self.assert_error_shape(response, 404, "invalid_request_error")
        self.assertEqual(error["message"], "Provider not found: NoSuchProviderXYZ")

    def test_invalid_json_body_is_400_not_500(self):
        response = self.client.post(
            "/v1/secret/conversations",
            content="{bad",
            headers={"x-user-id": "u1", "content-type": "application/json"},
        )
        error = self.assert_error_shape(response, 400, "invalid_request_error")
        self.assertEqual(error["message"], "Invalid JSON body")

    def test_images_rate_limit_is_429_with_retry_after(self):
        self.mock_client.images.generate = AsyncMock(
            side_effect=RateLimitError("slow", retry_after=30)
        )
        response = self.client.post(
            "/v1/images/generations",
            json={"prompt": "cat", "provider": "Pollinations"},
        )
        error = self.assert_error_shape(response, 429, "rate_limit_error")
        self.assertEqual(error["code"], "rate_limit_exceeded")
        self.assertEqual(response.headers.get("retry-after"), "30")

    def test_speech_and_chat_payment_required_is_402(self):
        self.mock_client.chat.completions.create = AsyncMock(
            side_effect=PaymentRequiredError("pay up")
        )
        response = self.client.post(
            "/v1/audio/speech", json={"input": "hi", "provider": "Pollinations"}
        )
        self.assert_error_shape(response, 402, "payment_required")
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o-mini",
                "provider": "Pollinations",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assert_error_shape(response, 402, "payment_required")


if __name__ == "__main__":
    unittest.main()
