from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

try:
    from flask import Flask

    from g4f.gui.server.backend_api import Backend_Api

    has_requirements = True
except Exception:
    has_requirements = False


class TestFindMediaMinParameter(unittest.TestCase):
    """/search/<search>?min=N compared an int count with the str query value."""

    def setUp(self) -> None:
        if not has_requirements:
            self.skipTest("gui is not installed")
        self.tmp = tempfile.TemporaryDirectory()
        for name in ("cat_one.png", "cat_two.png"):
            with open(os.path.join(self.tmp.name, name), "wb") as f:
                f.write(b"x")
        app = Flask(__name__)
        app.testing = True
        with patch("g4f.gui.server.backend_api.has_crypto", False), patch(
            "g4f.gui.server.backend_api._get_webmcp_server"
        ):
            Backend_Api(app)
        self.client = app.test_client()
        self.media_dir = patch(
            "g4f.gui.server.backend_api.get_media_dir", return_value=self.tmp.name
        )
        self.media_dir.start()

    def tearDown(self) -> None:
        self.media_dir.stop()
        self.tmp.cleanup()

    def test_min_query_parameter(self) -> None:
        response = self.client.get("/search/cat?min=1")
        self.assertEqual(response.status_code, 302)
        self.assertTrue(response.headers["Location"].startswith("/media/cat_"))

    def test_min_above_count_is_not_found(self) -> None:
        response = self.client.get("/search/cat?min=5")
        self.assertEqual(response.status_code, 404)

    def test_invalid_min_uses_default(self) -> None:
        response = self.client.get("/search/cat?min=abc")
        self.assertEqual(response.status_code, 302)


if __name__ == "__main__":
    unittest.main()
