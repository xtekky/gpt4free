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


class OffscreenFocusTest(unittest.IsolatedAsyncioTestCase):
    """#3639: offscreen must not steal OS focus."""

    def setUp(self):
        self.saved = (BrowserConfig.window, BrowserConfig.headless)

    def tearDown(self):
        BrowserConfig.window, BrowserConfig.headless = self.saved

    def _session(self):
        from g4f.requests.cdp import CDPSession

        session = object.__new__(CDPSession)
        session.target_id = "target-1"
        calls = []

        async def call(method, **params):
            calls.append((method, params))
            return {}

        async def noop(*args, **kwargs):
            return True

        session.call = call
        session.mouse_move = noop
        session.click_turnstile_checkbox = noop
        session.click = noop
        session.evaluate_js = noop
        return session, calls

    async def test_bypass_turnstile_skips_activation_offscreen(self):
        BrowserConfig.window, BrowserConfig.headless = "offscreen", False
        session, calls = self._session()
        await session.bypass_turnstile()
        methods = [m for m, _ in calls]
        self.assertNotIn("Target.activateTarget", methods)
        self.assertIn(
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}), calls
        )

    async def test_bypass_turnstile_activates_normally(self):
        BrowserConfig.window, BrowserConfig.headless = "normal", False
        session, calls = self._session()
        await session.bypass_turnstile()
        self.assertIn(
            ("Target.activateTarget", {"targetId": "target-1"}), calls
        )

    def test_create_target_background_offscreen(self):
        from g4f.requests.cdp import create_target_params

        BrowserConfig.window, BrowserConfig.headless = "offscreen", False
        # Processing target: own new window, in the background.
        self.assertEqual(
            create_target_params(),
            {"url": "about:blank", "newWindow": True, "background": True},
        )
        BrowserConfig.window = "normal"
        self.assertEqual(create_target_params(), {"url": "about:blank"})

    async def test_bypass_turnstile_skips_activation_for_offscreen_session(self):
        # Per-session window="offscreen" (ChatGPT/GLM/DeepInfra) must win
        # over the global "normal" mode used by login flows.
        BrowserConfig.window, BrowserConfig.headless = "normal", False
        session, calls = self._session()
        session.window = "offscreen"
        session.headless = False
        await session.bypass_turnstile()
        methods = [m for m, _ in calls]
        self.assertNotIn("Target.activateTarget", methods)
        self.assertIn(
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}), calls
        )

    def test_create_target_params_per_session_offscreen(self):
        from g4f.requests.cdp import create_target_params

        BrowserConfig.window, BrowserConfig.headless = "normal", False
        self.assertEqual(
            create_target_params(window="offscreen"),
            {"url": "about:blank", "newWindow": True, "background": True},
        )
        self.assertEqual(
            create_target_params(window="normal"), {"url": "about:blank"}
        )

    def test_session_window_defaults_to_global_config(self):
        from g4f.requests.cdp import CDPSession

        BrowserConfig.window = "normal"
        self.assertEqual(CDPSession(headless=False).window, "normal")
        self.assertEqual(
            CDPSession(headless=False, window="offscreen").window, "offscreen"
        )
        # Unknown values fall back to the global mode.
        self.assertEqual(
            CDPSession(headless=False, window="minimised").window, "normal"
        )

    async def test_bypass_turnstile_skips_activation_in_webview(self):
        # Android: the target processes in a background window; activating
        # it would surface it over the chat UI.
        BrowserConfig.window, BrowserConfig.headless = "normal", False
        session, calls = self._session()
        session._via_webview = True
        await session.bypass_turnstile()
        methods = [m for m, _ in calls]
        self.assertNotIn("Target.activateTarget", methods)
        self.assertIn(
            ("Emulation.setFocusEmulationEnabled", {"enabled": True}), calls
        )
