"""Credits from the API worker in /logs, and the pass server loop guard."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import g4f.api
from g4f.config import AppConfig
from g4f.requests.pass_hop import (
    PASS_HOP_HEADER,
    add_pass_hop,
    reset_pass_hop,
    set_pass_hop,
)


class TestAddPassHop(unittest.TestCase):
    def test_nothing_added_without_incoming_marker(self):
        self.assertIsNone(add_pass_hop("https://g4f.space/api/groq", None))
        self.assertEqual(add_pass_hop("https://g4f.space/api/groq", {"a": "1"}), {"a": "1"})

    def test_added_only_for_g4f_space_hosts(self):
        token = set_pass_hop("1")
        try:
            for url in ("https://g4f.space/api/groq", "https://api.g4f.space/v1/models"):
                self.assertEqual(add_pass_hop(url, {}), {PASS_HOP_HEADER: "1"}, url)
            for url in ("https://api.groq.com/openai/v1", "https://notg4f.space/x", "https://g4f.space.evil.com/"):
                self.assertEqual(add_pass_hop(url, {}), {}, url)
        finally:
            reset_pass_hop(token)


def _app_with_probe() -> TestClient:
    # No GUI: it mounts at "/" inside create_app and would shadow the probe
    # route registered below (another test may have enabled it globally).
    with patch.object(AppConfig, "gui", False):
        app = g4f.api.create_app()

    @app.get("/_test/pass-hop")
    async def probe() -> dict:
        # What a provider call to g4f.space would send from inside a request.
        return {"headers": add_pass_hop("https://g4f.space/api/groq", {})}

    # /api/logs is loopback-only without an API key (issue #3654).
    return TestClient(app, client=("127.0.0.1", 50000))


class TestPassServerRequest(unittest.TestCase):
    def test_incoming_marker_reaches_outgoing_g4f_space_calls(self):
        client = _app_with_probe()
        marked = client.get("/_test/pass-hop", headers={PASS_HOP_HEADER: "1"}).json()
        self.assertEqual(marked["headers"], {PASS_HOP_HEADER: "1"})
        plain = client.get("/_test/pass-hop").json()
        self.assertEqual(plain["headers"], {})

    def test_credits_are_shown_in_logs(self):
        client = _app_with_probe()
        client.delete("/api/logs")
        client.get(
            "/_test/pass-hop",
            headers={"x-credits": "4.25", "x-credits-used": "0.012", "x-credits-unit": "cents"},
        )
        client.get("/_test/pass-hop")
        entries = client.get("/api/logs").json()["entries"]
        probes = [e for e in entries if e["path"] == "/_test/pass-hop"]
        self.assertEqual(len(probes), 2)
        # Newest first: the plain request has no credits.
        self.assertIsNone(probes[0]["credits"])
        self.assertEqual(
            probes[1]["credits"], {"current": 4.25, "used": 0.012, "unit": "cents"}
        )
        self.assertIn("Credits", client.get("/logs").text)


if __name__ == "__main__":
    unittest.main()
