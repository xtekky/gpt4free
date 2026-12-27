"""Cookie files that cannot be read do not stop the others."""
from __future__ import annotations

import json
import os
import tempfile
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


if __name__ == "__main__":
    unittest.main()
