"""Cancellation-proof cleanup for browser/tab shutdown (#3604).

Cleanup that releases a shared-browser reference must run to completion
even when the caller is being cancelled (client disconnect during a
login wait). A plain ``await`` in a ``finally`` block is interrupted by
that cancellation, the reference leaks, the idle timer
(``G4F_BROWSER_IDLE_TIMEOUT``) never starts and the Chrome window stays
open forever.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, TypeVar

T = TypeVar("T")


async def await_cleanup(cleanup: Awaitable[T]) -> T:
    """Run *cleanup* to completion, shielded from caller cancellation.

    Cancellation of the calling task is absorbed while the cleanup runs
    and re-raised afterwards, so callers still observe that they were
    cancelled. Repeated cancellation (disconnect handlers cancelling
    again) is absorbed too. An exception raised by the cleanup itself
    propagates unchanged.
    """
    task: asyncio.Task[T] = asyncio.ensure_future(cleanup)  # type: ignore[arg-type]
    cancelled = False
    while True:
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                # The cleanup itself was cancelled / raised CancelledError.
                raise
            cancelled = True
            continue
        break
    if cancelled:
        raise asyncio.CancelledError()
    return result
