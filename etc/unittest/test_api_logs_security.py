"""Issue #3654: /api/logs must not disclose secrets or bodies remotely."""

from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import g4f.api
import g4f.debug
from g4f.config import AppConfig

LOOPBACK = ("127.0.0.1", 50000)
REMOTE = ("203.0.113.10", 50000)
MARKER = "issue3654-marker"
SECRETS = {
    "x-workspace-secret": "dummy-workspace-secret",
    "x-secret": "dummy-x-secret",
    "x-goog-api-key": "dummy-goog-key",
    "x-custom-token": "dummy-custom-token",
    "Authorization": "Bearer dummy-bearer",
}


def _client(api_key=None, audit=False, client=LOOPBACK) -> TestClient:
    env = {"G4F_ENABLE_AUDIT_LOG": "1"} if audit else {}
    with (
        patch.object(AppConfig, "gui", False),
        patch.object(AppConfig, "g4f_api_key", api_key),
        patch.object(g4f.debug, "logging", False),
        patch.dict(os.environ, env, clear=False),
    ):
        if not audit:
            os.environ.pop("G4F_ENABLE_AUDIT_LOG", None)
        app = g4f.api.create_app()

    @app.post("/_test/echo")
    async def echo(payload: dict) -> dict:
        return {"ok": True}

    @app.get("/_test/ping")
    async def ping() -> dict:
        return {"ok": True}

    return TestClient(app, client=client)


class TestRedactionHelpers(unittest.TestCase):
    def test_header_pattern_redaction(self):
        sanitized = g4f.api._sanitize_headers(
            {**SECRETS, "x-api-key": "k", "cookie": "c", "x-normal": "v"}
        )
        for name in SECRETS:
            self.assertEqual(sanitized[name], "***", name)
        self.assertEqual(sanitized["x-api-key"], "***")
        self.assertEqual(sanitized["cookie"], "***")
        self.assertEqual(sanitized["x-normal"], "v")

    def test_body_and_query_redaction(self):
        body = g4f.api._redact_sensitive_body(
            {"api_key": "k", "nested": [{"workspace_secret": "s", "keep": 1}]}
        )
        self.assertEqual(body["api_key"], "***")
        self.assertEqual(body["nested"][0]["workspace_secret"], "***")
        self.assertEqual(body["nested"][0]["keep"], 1)
        self.assertEqual(
            g4f.api._redact_query_string("key=abc&model=x&access_token=t"),
            "key=***&model=x&access_token=***",
        )


class _LogsTestCase(unittest.TestCase):
    def setUp(self):
        g4f.api._request_log.clear()
        # Middleware/gate read AppConfig at request time, not creation time.
        for patcher in (
            patch.object(AppConfig, "g4f_api_key", None),
            patch.object(g4f.debug, "logging", False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("G4F_ENABLE_AUDIT_LOG", None)


class TestLogsAccessGate(_LogsTestCase):

    def test_remote_without_api_key_is_denied(self):
        client = _client(client=REMOTE)
        self.assertEqual(client.get("/api/logs").status_code, 403)
        self.assertEqual(client.get("/api/logs/1/request-body").status_code, 403)
        self.assertEqual(client.delete("/api/logs").status_code, 403)
        self.assertEqual(client.get("/logs").status_code, 403)

    def test_loopback_without_api_key_is_allowed(self):
        client = _client(client=LOOPBACK)
        self.assertEqual(client.get("/api/logs").status_code, 200)
        self.assertEqual(client.delete("/api/logs").status_code, 200)
        self.assertEqual(client.get("/logs").status_code, 200)

    def test_api_key_required_and_accepted_remotely(self):
        with patch.object(AppConfig, "g4f_api_key", "secret-key"):
            client = _client(api_key="secret-key", client=REMOTE)
            self.assertEqual(client.get("/api/logs").status_code, 401)
            self.assertEqual(
                client.get(
                    "/api/logs", headers={"Authorization": "Bearer wrong"}
                ).status_code,
                401,
            )
            self.assertEqual(
                client.get(
                    "/api/logs", headers={"Authorization": "Bearer secret-key"}
                ).status_code,
                200,
            )
            self.assertEqual(
                client.get(
                    "/api/logs", headers={"g4f-api-key": "secret-key"}
                ).status_code,
                200,
            )
            self.assertEqual(
                client.delete(
                    "/api/logs", headers={"x-api-key": "secret-key"}
                ).status_code,
                200,
            )


class TestLogContents(_LogsTestCase):

    def test_outgoing_body_is_visible_with_secrets_redacted(self):
        client = _client(audit=False)
        g4f.api._record_outgoing_request({
            "method": "POST",
            "url": "https://example.com/",
            "status": 200,
            "request_headers": {"Content-Type": "application/json"},
            "request_body": '{"prompt":"hello","api_key":"dummy-body-key"}',
        })
        response = client.get("/api/logs")
        entries = [e for e in response.json()["entries"] if e["direction"] == "outgoing"]
        self.assertEqual(entries[0]["request_body"], {"prompt": "hello", "api_key": "***"})
        self.assertNotIn("dummy-body-key", response.text)

    def test_secret_route_bodies_and_headers_never_logged(self):
        with patch.dict(os.environ, {"G4F_ENABLE_AUDIT_LOG": "1"}):
            client = _client(audit=True)
            response = client.post(
                "/v1/secret/conversations",
                headers={**SECRETS, "Content-Type": "application/json"},
                json={"marker": MARKER, "api_key": "dummy-body-key"},
            )
            self.assertEqual(response.status_code, 401)  # no x-user-id
            logs = client.get("/api/logs")
            self.assertEqual(logs.status_code, 200)
            text = logs.text
            for value in (*SECRETS.values(), MARKER, "dummy-body-key"):
                self.assertNotIn(value, text)
            entries = [
                e for e in logs.json()["entries"]
                if e["path"] == "/v1/secret/conversations"
            ]
            self.assertEqual(len(entries), 1)
            self.assertIsNone(entries[0]["request_body"])
            body = client.get(f"/api/logs/{entries[0]['id']}/request-body")
            self.assertIsNone(body.json()["body"])

    def test_audit_opt_in_redacts_secret_fields(self):
        with patch.dict(os.environ, {"G4F_ENABLE_AUDIT_LOG": "1"}):
            client = _client(audit=True)
            client.post(
                "/_test/echo?key=dummy-query-key&model=x",
                headers=SECRETS,
                json={"marker": MARKER, "api_key": "dummy-body-key"},
            )
            text = client.get("/api/logs").text
            for value in (*SECRETS.values(), "dummy-body-key", "dummy-query-key"):
                self.assertNotIn(value, text)
            # Audit opt-in still shows non-secret body content locally.
            self.assertIn(MARKER, text)

    def test_no_bodies_without_audit_opt_in(self):
        client = _client(audit=False)
        client.post("/_test/echo", headers=SECRETS, json={"marker": MARKER})
        text = client.get("/api/logs").text
        self.assertNotIn(MARKER, text)
        for value in SECRETS.values():
            self.assertNotIn(value, text)


class TestAuditNotAutoEnabled(unittest.TestCase):
    def test_gui_debug_factory_does_not_enable_audit(self):
        gui, dev, logging = AppConfig.gui, AppConfig.dev, g4f.debug.logging
        try:
            with (
                patch.dict(os.environ, {}, clear=False),
                patch.object(g4f.api, "create_app", return_value="app"),
            ):
                os.environ.pop("G4F_ENABLE_AUDIT_LOG", None)
                self.assertEqual(
                    g4f.api.create_app_with_gui_and_debug(), "app"
                )
                self.assertNotIn("G4F_ENABLE_AUDIT_LOG", os.environ)
        finally:
            AppConfig.gui, AppConfig.dev = gui, dev
            g4f.debug.logging = logging


if __name__ == "__main__":
    unittest.main()
