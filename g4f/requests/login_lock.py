"""One browser login at a time per provider.

A login holds its provider's lock from before the browser window opens until
the window is closed again. A second login for the same provider waits instead
of opening another window; other providers are not blocked.
"""
from __future__ import annotations

import asyncio
import functools
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Awaitable, Callable, TypeVar, cast

from .. import debug
from ..errors import MissingAuthError

LoginMethod = TypeVar("LoginMethod", bound=Callable[..., Awaitable[Any]])

#: Seconds between two attempts to take a lock that is held.
POLL_INTERVAL = 0.25

# Not asyncio.Lock: the web UI runs every login in its own thread and event
# loop, and a contended asyncio.Lock raises RuntimeError in a second loop.
_locks: dict[str, threading.Lock] = {}


@asynccontextmanager
async def login_lock(provider: str) -> AsyncGenerator[None, None]:
    """Hold *provider*'s login lock; waiting does not block the event loop."""
    lock = _locks.setdefault(provider, threading.Lock())
    if not lock.acquire(blocking=False):
        debug.log(f"{provider}: waiting for another login to finish")
        while not lock.acquire(blocking=False):
            await asyncio.sleep(POLL_INTERVAL)
    try:
        yield
    finally:
        lock.release()


def browser_login(method: LoginMethod) -> LoginMethod:
    """Run a provider's async classmethod under its login lock.

    Goes below ``@classmethod``, on the innermost method that opens and closes
    the browser: the lock is not reentrant.
    """

    @functools.wraps(method)
    async def wrapper(cls: Any, *args: Any, **kwargs: Any) -> Any:
        async with login_lock(cls.__name__):
            return await method(cls, *args, **kwargs)

    return cast(LoginMethod, wrapper)


def raise_if_closed(page: Any, provider: str) -> None:
    """End a login whose window (CDPSession or CDPTab) the user has closed.

    For wait loops that ignore page errors, which would otherwise keep the
    lock until their timeout.
    """
    if not getattr(page, "is_alive", True):
        raise MissingAuthError(f"{provider}: the browser window was closed before the login finished")
