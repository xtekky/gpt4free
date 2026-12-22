import os
import unittest
from unittest.mock import patch

from g4f.cookies import BrowserConfig
from g4f.requests.cdp import OFFSCREEN_POSITION, window_args


class BrowserWindowTest(unittest.TestCase):
    def setUp(self):
        self.saved = BrowserConfig.window

    def tearDown(self):
        BrowserConfig.window = self.saved

    def test_headless_wins(self):
        self.assertEqual(window_args(True, "offscreen"), ["--headless=new"])

    def test_normal_window_adds_nothing(self):
        self.assertEqual(window_args(False, "normal"), [])

    def test_offscreen_window_is_placed_outside_the_screen(self):
        self.assertEqual(window_args(False, "offscreen"), [f"--window-position={OFFSCREEN_POSITION}"])
        x, y = (int(v) for v in OFFSCREEN_POSITION.split(","))
        self.assertLess(x, -1920)
        self.assertLess(y, -1080)

    def test_env_sets_the_window_mode(self):
        with patch.dict(os.environ, {"G4F_BROWSER_WINDOW": " Offscreen "}):
            BrowserConfig.load_from_env()
        self.assertEqual(BrowserConfig.window, "offscreen")

    def test_unknown_env_value_keeps_the_current_mode(self):
        BrowserConfig.window = "normal"
        with patch.dict(os.environ, {"G4F_BROWSER_WINDOW": "minimised"}):
            BrowserConfig.load_from_env()
        self.assertEqual(BrowserConfig.window, "normal")
