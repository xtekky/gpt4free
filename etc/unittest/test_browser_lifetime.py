"""Shared browser lifetime (#3604) and OpenaiChat login detection."""
from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from g4f.requests import cdp as cdp_module
from g4f.Provider.needs_auth.OpenaiChat import OpenaiChat


class TestOwnProfile(unittest.TestCase):
    def test_matches_own_profile_dir(self):
        profile = os.path.join(os.sep, "home", "u", ".config", "g4f-cdp")
        self.assertTrue(cdp_module._uses_profile(
            ["chrome", "--remote-debugging-port=9222", f"--user-data-dir={profile}"],
            profile,
        ))
        self.assertTrue(cdp_module._uses_profile(
            [f'--user-data-dir="{profile}{os.sep}"'], profile,
        ))
        self.assertFalse(cdp_module._uses_profile(
            ["--user-data-dir=/home/u/.config/google-chrome"], profile,
        ))
        self.assertFalse(cdp_module._uses_profile(["chrome"], None))


class TestCloseReleasesReference(unittest.IsolatedAsyncioTestCase):
    async def test_release_even_when_closing_the_tab_fails(self):
        session = cdp_module.CDPSession.__new__(cdp_module.CDPSession)
        session._shared_browser_ref_acquired = True
        with patch.object(
            cdp_module.CDPSession, "_close_tab",
            new_callable=AsyncMock, side_effect=RuntimeError("socket gone"),
        ), patch.object(cdp_module, "release_shared_browser_ref") as release:
            with self.assertRaises(RuntimeError):
                await session.close()
        release.assert_called_once()
        self.assertFalse(session._shared_browser_ref_acquired)


class TestVisibleLogin(unittest.TestCase):
    def setUp(self):
        self.saved = (cdp_module._shared_browser_process, cdp_module._shared_browser_port,
                      cdp_module._shared_browser_adopted, cdp_module._shared_browser_refcount)

    def tearDown(self):
        (cdp_module._shared_browser_process, cdp_module._shared_browser_port,
         cdp_module._shared_browser_adopted, cdp_module._shared_browser_refcount) = self.saved

    def _state(self, adopted=False, refcount=1):
        cdp_module._shared_browser_process = None
        cdp_module._shared_browser_port = 9555
        cdp_module._shared_browser_adopted = adopted
        cdp_module._shared_browser_refcount = refcount

    def test_headless_browser_is_closed_for_a_visible_login(self):
        self._state()
        with patch.object(cdp_module, "_is_headless_browser", return_value=True), \
                patch.object(cdp_module, "_close_browser_via_cdp", return_value=True) as close:
            self.assertTrue(cdp_module._replace_headless_browser("127.0.0.1", 9555))
        close.assert_called_once()
        self.assertIsNone(cdp_module._shared_browser_port)

    def test_visible_browser_is_kept(self):
        self._state()
        with patch.object(cdp_module, "_is_headless_browser", return_value=False), \
                patch.object(cdp_module, "_close_browser_via_cdp") as close:
            self.assertFalse(cdp_module._replace_headless_browser("127.0.0.1", 9555))
        close.assert_not_called()

    def test_busy_or_external_headless_browser_is_kept(self):
        for adopted, refcount in ((False, 2), (True, 1)):
            self._state(adopted, refcount)
            with patch.object(cdp_module, "_is_headless_browser", return_value=True), \
                    patch.object(cdp_module, "_close_browser_via_cdp") as close:
                self.assertFalse(cdp_module._replace_headless_browser("127.0.0.1", 9555))
            close.assert_not_called()
            self.assertEqual(cdp_module._shared_browser_port, 9555)


class TestSharedWrapperHeadless(unittest.IsolatedAsyncioTestCase):
    async def test_visible_request_overrides_headless_wrapper(self):
        import g4f.requests as requests_module
        with patch.object(requests_module, "has_cdp", True):
            first, stop_first = await requests_module.get_nodriver(
                user_data_dir="test-visible-login", headless=True)
            second, stop_second = await requests_module.get_nodriver(
                user_data_dir="test-visible-login", headless=False)
            try:
                self.assertIs(first, second)
                self.assertFalse(second.headless)
            finally:
                await stop_first()
                await stop_second()


class FakePage:
    def __init__(self, tokens, profile_button=False):
        self.tokens = list(tokens)
        self.profile_button = profile_button

    async def evaluate(self, expression, return_by_value=True, await_promise=False):
        if "/api/auth/session" in expression:
            return self.tokens.pop(0) if self.tokens else None
        return ""

    async def select(self, selector, timeout=30):
        return object() if self.profile_button else None


class TestOpenaiChatLogin(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._api_key = OpenaiChat._api_key
        self.addCleanup(setattr, OpenaiChat, "_api_key", self._api_key)

    async def test_session_endpoint_token_counts_as_login(self):
        OpenaiChat._api_key = "stale"
        with patch("asyncio.sleep", new_callable=AsyncMock):
            self.assertTrue(await OpenaiChat._wait_for_login(FakePage([None, "tok"])))
        self.assertEqual(OpenaiChat._api_key, "tok")

    async def test_profile_button_counts_as_login(self):
        self.assertTrue(await OpenaiChat._wait_for_login(FakePage([], profile_button=True)))

    async def test_gives_up_after_login_timeout(self):
        with patch.dict(os.environ, {"G4F_LOGIN_TIMEOUT": "0"}):
            self.assertFalse(await OpenaiChat._wait_for_login(FakePage([])))
        self.assertIsNone(OpenaiChat._api_key)


class TestWrapperStopClosesTabs(unittest.IsolatedAsyncioTestCase):
    """Fake tab (no real Chrome): stop_browser() must release tab refs.

    Several providers (Gemini/Arena/ElevenLabs login) only call
    stop_browser() and never close the page. If the wrapper does not close
    its tabs at the last reference, the CDPSession refcount never reaches
    zero, the idle timer never starts and the window stays open forever
    (#3604), whatever G4F_BROWSER_IDLE_TIMEOUT says.
    """

    async def test_last_stop_closes_forgotten_tab_once(self):
        import g4f.requests as requests_module

        with patch.object(requests_module, "has_cdp", True):
            browser, stop_first = await requests_module.get_nodriver(
                user_data_dir="test-stop-closes-tabs", headless=True)
            _, stop_second = await requests_module.get_nodriver(
                user_data_dir="test-stop-closes-tabs", headless=True)
            tab = MagicMock()
            tab.close = AsyncMock()
            browser._tabs.append(tab)
            try:
                await stop_first()
                tab.close.assert_not_called()  # second holder still active
                await stop_first()  # double stop must not steal the other ref
                tab.close.assert_not_called()
                await stop_second()
                tab.close.assert_awaited_once()
                await stop_second()  # idempotent
                tab.close.assert_awaited_once()
            finally:
                requests_module._shared_cdp_browsers.pop(
                    "test-stop-closes-tabs", None)


class TestFindRunningBrowser(unittest.TestCase):
    def test_own_profile_preferred_over_external(self):
        # Fake psutil + fake /json probe (no real Chrome): an external
        # Chrome enumerated first must not shadow g4f's own leftover,
        # which would then never be closed by the idle timer.
        profile = os.path.join(os.sep, "home", "u", ".config", "g4f-cdp")

        def proc(port, user_data_dir):
            info = {"name": "chrome", "cmdline": [
                "chrome", f"--remote-debugging-port={port}",
                f"--user-data-dir={user_data_dir}"]}
            return types.SimpleNamespace(info=info)

        fake_psutil = types.SimpleNamespace(process_iter=lambda attrs: [
            proc(1111, "/home/u/.config/google-chrome"),
            proc(2222, profile),
        ])
        response = MagicMock(status=200)
        response.__enter__ = MagicMock(return_value=response)
        response.__exit__ = MagicMock(return_value=False)
        with patch.dict(sys.modules, {"psutil": fake_psutil}), \
                patch.object(cdp_module, "_own_profile_dir",
                             return_value=profile), \
                patch.object(cdp_module.urllib.request, "urlopen",
                             return_value=response):
            self.assertEqual(
                cdp_module.find_running_cdp_browser("127.0.0.1"), (2222, True))

    def test_space_form_user_data_dir(self):
        profile = os.path.join(os.sep, "home", "u", ".config", "g4f-cdp")
        self.assertTrue(cdp_module._uses_profile(
            ["chrome", "--user-data-dir", profile], profile))


class TestIdleCloseFailureRetry(unittest.TestCase):
    """Fake close/probe (no real Chrome): a failed idle close of g4f's own
    browser must be retried, not forgotten with the window left open."""

    def setUp(self):
        self.saved = (cdp_module._shared_browser_process,
                      cdp_module._shared_browser_port,
                      cdp_module._shared_browser_adopted,
                      cdp_module._shared_browser_refcount,
                      cdp_module._shared_browser_idle_timer)
        cdp_module._shared_browser_process = None
        cdp_module._shared_browser_port = 9555
        cdp_module._shared_browser_adopted = False
        cdp_module._shared_browser_refcount = 0

    def tearDown(self):
        (cdp_module._shared_browser_process, cdp_module._shared_browser_port,
         cdp_module._shared_browser_adopted,
         cdp_module._shared_browser_refcount,
         cdp_module._shared_browser_idle_timer) = self.saved

    def _fire_idle(self, close_result, alive):
        timer = MagicMock()
        cdp_module._shared_browser_idle_timer = timer
        with patch.object(cdp_module.threading, "current_thread",
                          return_value=timer), \
                patch.object(cdp_module, "_close_browser_via_cdp",
                             return_value=close_result), \
                patch.object(cdp_module, "_browser_port_alive",
                             return_value=alive, create=True), \
                patch.object(cdp_module.threading, "Timer") as timer_cls:
            cdp_module._close_shared_browser_idle()
        return timer_cls

    def test_failed_close_is_retried_not_forgotten(self):
        timer_cls = self._fire_idle(close_result=False, alive=True)
        self.assertEqual(cdp_module._shared_browser_port, 9555)
        timer_cls.assert_called_once()

    def test_reported_close_but_still_alive_is_retried(self):
        timer_cls = self._fire_idle(close_result=True, alive=True)
        self.assertEqual(cdp_module._shared_browser_port, 9555)
        timer_cls.assert_called_once()

    def test_retries_are_bounded(self):
        for _ in range(10):
            if cdp_module._shared_browser_port is None:
                break
            self._fire_idle(close_result=False, alive=True)
        self.assertIsNone(cdp_module._shared_browser_port)

    def test_successful_close_clears_state(self):
        self._fire_idle(close_result=True, alive=False)
        self.assertIsNone(cdp_module._shared_browser_port)


class TestTimeoutEnvParsing(unittest.IsolatedAsyncioTestCase):
    async def test_login_timeout_invalid_falls_back(self):
        # Negative/nan/inf must not end the wait instantly or forever;
        # the token arriving on the second poll still counts as login.
        for value in ("-5", "nan", "inf", ""):
            with self.subTest(value=value), \
                    patch.dict(os.environ, {"G4F_LOGIN_TIMEOUT": value}), \
                    patch("asyncio.sleep", new_callable=AsyncMock):
                self.assertTrue(
                    await OpenaiChat._wait_for_login(FakePage([None, "tok"])))

    def test_config_timeouts_empty_or_invalid_keep_default(self):
        from g4f.config import AppConfig

        saved = (AppConfig.timeout, AppConfig.stream_timeout)
        try:
            AppConfig.timeout, AppConfig.stream_timeout = 600, 600
            with patch.dict(os.environ, {"G4F_TIMEOUT": "",
                                         "G4F_STREAM_TIMEOUT": "bogus"}):
                AppConfig.load_from_env()
            self.assertEqual((AppConfig.timeout, AppConfig.stream_timeout),
                             (600, 600))
            with patch.dict(os.environ, {"G4F_TIMEOUT": "-1",
                                         "G4F_STREAM_TIMEOUT": "0"}):
                AppConfig.load_from_env()
            self.assertEqual(AppConfig.timeout, 600)
            self.assertEqual(AppConfig.stream_timeout, 0)
        finally:
            AppConfig.timeout, AppConfig.stream_timeout = saved

    def test_browser_connection_timeout_invalid_keeps_default(self):
        from g4f.cookies import BrowserConfig

        saved = BrowserConfig.connection_timeout
        try:
            for value in ("", "bogus", "0", "-1", "nan", "inf"):
                with self.subTest(value=value):
                    BrowserConfig.connection_timeout = 0.25
                    with patch.dict(
                            os.environ,
                            {"G4F_BROWSER_CONNECTION_TIMEOUT": value}):
                        BrowserConfig.load_from_env()
                    self.assertEqual(BrowserConfig.connection_timeout, 0.25)
        finally:
            BrowserConfig.connection_timeout = saved

    def test_mcp_idle_timeout_invalid_keeps_default_zero_disables(self):
        from g4f.mcp.tools import _SharedCDPSession

        for value, expected in (("", 300.0), ("bogus", 300.0),
                                ("-1", 300.0), ("nan", 300.0),
                                ("inf", 300.0), ("0", 0.0), ("5", 5.0)):
            with self.subTest(value=value), \
                    patch.dict(os.environ,
                               {"G4F_MCP_BROWSER_IDLE_TIMEOUT": value}):
                self.assertEqual(_SharedCDPSession().idle_timeout, expected)


if __name__ == "__main__":
    unittest.main()
