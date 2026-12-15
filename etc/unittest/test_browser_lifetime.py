"""Shared browser lifetime (#3604) and OpenaiChat login detection."""
from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, patch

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


if __name__ == "__main__":
    unittest.main()
