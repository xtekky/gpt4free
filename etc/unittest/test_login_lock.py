"""Browser logins: one at a time per provider, released when the window closes."""
from __future__ import annotations

import asyncio
import threading
import unittest
from unittest.mock import patch

from g4f.errors import MissingAuthError
from g4f.Provider.free import Copilot as copilot_module
from g4f.Provider.free.Copilot import Copilot
from g4f.requests import login_lock as lock_module
from g4f.requests.login_lock import browser_login, login_lock


class Recorder:
    open_windows = 0
    most_windows = 0

    @classmethod
    @browser_login
    async def login(cls, error=None):
        Recorder.open_windows += 1
        Recorder.most_windows = max(Recorder.most_windows, Recorder.open_windows)
        try:
            await asyncio.sleep(0.02)
            if error:
                raise error
        finally:
            Recorder.open_windows -= 1


class Other(Recorder):
    pass


class ClosedSession:
    """A CDPSession whose window the user has closed."""

    is_alive = False

    def __init__(self, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def navigate(self, _url):
        pass

    async def evaluate_js(self, _expression):
        raise ConnectionError("CDPSession connection lost (browser closed?)")


class TestLoginLock(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        Recorder.open_windows = Recorder.most_windows = 0
        for patcher in (patch.object(lock_module, "POLL_INTERVAL", 0.005),
                        patch.dict(lock_module._locks, clear=True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_same_provider_waits(self):
        await asyncio.gather(*(Recorder.login() for _ in range(3)))
        self.assertEqual(Recorder.most_windows, 1)

    async def test_other_provider_is_not_blocked(self):
        await asyncio.gather(Recorder.login(), Other.login())
        self.assertEqual(Recorder.most_windows, 2)

    async def test_failed_login_releases(self):
        with self.assertRaises(ValueError):
            await Recorder.login(ValueError("failed"))
        await asyncio.wait_for(Recorder.login(), 1)

    async def test_cancelled_waiter_does_not_release_the_holder(self):
        async with login_lock("Recorder"):
            waiter = asyncio.create_task(Recorder.login())
            await asyncio.sleep(0.01)
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter
            self.assertTrue(lock_module._locks["Recorder"].locked())
        await asyncio.wait_for(Recorder.login(), 1)

    def test_event_loops_in_other_threads(self):
        # The web UI's login endpoint: asyncio.run() per request thread.
        errors = []

        def run():
            try:
                asyncio.run(Recorder.login())
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=run) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(Recorder.most_windows, 1)

    async def test_closed_window_ends_login_and_releases(self):
        with patch.object(copilot_module, "CDPSession", ClosedSession):
            with self.assertRaisesRegex(MissingAuthError, "window was closed"):
                await asyncio.wait_for(Copilot.login(), 1)
        self.assertFalse(lock_module._locks["Copilot"].locked())


if __name__ == "__main__":
    unittest.main()
