"""Cookie files that cannot be read do not stop the others."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from g4f import cookies


class CookieFilesTest(unittest.TestCase):
    def test_damaged_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            good = [
                {"domain": "a.example", "name": "x", "value": "1"},
                {"domain": "a.example"}, "text", {"name": "y", "value": "2"},
            ]
            (folder / "1.json").write_bytes(b"\xff\xfe\x00")
            (folder / "2.json").write_text(json.dumps(good))
            (folder / "3.har").write_text('{"log": {"entries": [{"request": {"headers": [{}]}}]}}')
            (folder / "4.har").write_text("[1]")
            (folder / "5.json").write_text(
                json.dumps([{"domain": "b.example", "name": "z", "value": "3"}])
            )
            for number, name in enumerate(sorted(os.listdir(folder))):
                os.utime(folder / name, (number, number))
            with patch.object(cookies.CookiesConfig, "cookies", {}):
                cookies.read_cookie_files(tmp)
                self.assertEqual(
                    cookies.CookiesConfig.cookies, {"a.example": {"x": "1"}, "b.example": {"z": "3"}}
                )

    def test_read_har_cookies_supports_netscape_json_and_har(self) -> None:
        future = int(time.time()) + 3600
        past = int(time.time()) - 3600
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            # Netscape cookies.txt with #HttpOnly_, session (0), expired, comment, and short line
            netscape = "\n".join([
                "# Netscape HTTP Cookie File",
                "",
                "malformed\tline",
                f"#HttpOnly_.copilot.com\tTRUE\t/\tTRUE\t{future}\thttp_only_tok\tabc",
                ".copilot.com\tTRUE\t/\tFALSE\t0\tsess_tok\txyz",
                f".copilot.com\tTRUE\t/\tTRUE\t{past}\texpired_txt\told",
            ])
            (folder / "cookies.txt").write_text(netscape, encoding="utf-8")

            # Cookie-Editor JSON array + non-array JSON file (should be ignored)
            json_cookies = [
                {
                    "name": "json_tok",
                    "value": "val1",
                    "domain": ".copilot.com",
                    "path": "/",
                    "secure": True,
                    "httpOnly": True,
                    "sameSite": "no_restriction",
                    "expirationDate": future,
                },
                {
                    "name": "lax_tok",
                    "value": "val2",
                    "domain": "copilot.com",
                    "path": "/chat",
                    "sameSite": "lax",
                },
                {
                    "name": "expired_json",
                    "value": "stale",
                    "domain": ".copilot.com",
                    "path": "/",
                    "expirationDate": past,
                },
            ]
            (folder / "cookies.json").write_text(json.dumps(json_cookies), encoding="utf-8")
            (folder / "ignored.json").write_text(json.dumps({"not": "a list"}), encoding="utf-8")

            # Existing HAR format continues to work
            har = {
                "log": {
                    "entries": [
                        {
                            "request": {
                                "url": "https://copilot.com/",
                                "cookies": [
                                    {"name": "har_tok", "value": "h1", "domain": ".copilot.com", "path": "/"}
                                ],
                            }
                        }
                    ]
                }
            }
            (folder / "session.har").write_text(json.dumps(har), encoding="utf-8")

            result = cookies.read_har_cookies(tmp)
            by_name = {c["name"]: c for c in result}

            self.assertEqual(
                set(by_name.keys()),
                {"http_only_tok", "sess_tok", "json_tok", "lax_tok", "har_tok"},
            )
            self.assertTrue(by_name["http_only_tok"]["httpOnly"])
            self.assertTrue(by_name["http_only_tok"]["secure"])
            self.assertEqual(by_name["http_only_tok"]["expires"], float(future))

            self.assertFalse(by_name["sess_tok"]["httpOnly"])
            self.assertNotIn("expires", by_name["sess_tok"])

            self.assertEqual(by_name["json_tok"]["sameSite"], "None")
            self.assertTrue(by_name["json_tok"]["httpOnly"])
            self.assertEqual(by_name["json_tok"]["expires"], float(future))

            self.assertEqual(by_name["lax_tok"]["sameSite"], "Lax")
            self.assertEqual(by_name["lax_tok"]["path"], "/chat")
            self.assertEqual(by_name["har_tok"]["value"], "h1")


if __name__ == "__main__":
    unittest.main()
