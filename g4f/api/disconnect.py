"""Stop the provider when the client goes away.

``/v1`` routes are async: the provider runs in a task of its own, which gets
exactly one ``cancel()``. (Starlette cancels a dropped request through an
anyio scope, which interrupts every further ``await``, including the ones a
provider needs to close its connection.)

``/backend-api`` is a Flask app in a worker thread behind a2wsgi, which does
not notice a closed connection at all. ``AbortableWSGIMiddleware`` watches for
it and sets the request's ``AbortSignal``.
"""
from __future__ import annotations

import asyncio
import logging
from typing import MutableMapping, Any, AsyncIterator, Awaitable, Callable, Iterable, Optional, TypeVar

from starlette.requests import ClientDisconnect as ClientDisconnect, Request

from ..client.helper import safe_aclose
from ..providers.asyncio import AbortSignal, abort_signal

logger = logging.getLogger(__name__)

T = TypeVar("T")
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

# asyncio keeps only weak references to tasks.
_background: set[asyncio.Future[Any]] = set()


def _finish_in_background(task: asyncio.Future[Any]) -> None:
    """Let a task end on its own, without "exception was never retrieved"."""

    def done(finished: asyncio.Future[Any]) -> None:
        _background.discard(finished)
        if not finished.cancelled() and finished.exception() is not None:
            logger.debug("aborted request: %r", finished.exception())

    _background.add(task)
    task.add_done_callback(done)


async def _wait_for_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


async def run_until_disconnect(request: Request, awaitable: Awaitable[T]) -> T:
    """Await a result; cancel it and raise ClientDisconnect if the client leaves."""

    async def run() -> T:
        return await awaitable

    task = asyncio.ensure_future(run())
    watcher = asyncio.ensure_future(_wait_for_disconnect(request.receive))
    try:
        await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done() and watcher.exception() is None:
            raise ClientDisconnect()
        # Finished, or the server cannot report disconnects.
        return await task
    finally:
        for pending in (task, watcher):
            if not pending.done():
                pending.cancel()
            _finish_in_background(pending)


class TaskIterator(AsyncIterator[T]):
    """Iterate a provider response in its own task.

    ``aclose()`` waits until the response is closed. If the caller is being
    cancelled that wait is cut short, and the response is closed in the
    background.
    """

    def __init__(self, response: AsyncIterator[T]) -> None:
        self._response = response
        self._queue: asyncio.Queue[Callable[[], T]] = asyncio.Queue(1)
        self._task: Optional[asyncio.Future[None]] = None

    def __aiter__(self) -> TaskIterator[T]:
        return self

    async def __anext__(self) -> T:
        if self._task is None:
            self._task = asyncio.ensure_future(self._run())
        return (await self._queue.get())()

    async def _run(self) -> None:
        def raiser(error: Exception) -> Callable[[], T]:
            def fail() -> T:
                raise error
            return fail

        def value(item: T) -> Callable[[], T]:
            return lambda: item

        end: Exception = StopAsyncIteration()
        try:
            async for item in self._response:
                await self._queue.put(value(item))
        except Exception as error:
            end = error
        finally:
            await safe_aclose(self._response)
        await self._queue.put(raiser(end))

    async def aclose(self) -> None:
        if self._task is None:
            self._task = asyncio.ensure_future(safe_aclose(self._response))
        elif not self._task.done():
            self._task.cancel()
        _finish_in_background(self._task)
        # Unlike awaiting the task, this leaves it alone when cancelled.
        await asyncio.wait({self._task})


class AbortableWSGIMiddleware:
    """a2wsgi's WSGIMiddleware, plus an AbortSignal for each request.

    Once the client is gone the WSGI iterable is closed, and what it still
    sends is dropped. The bridge itself is never cancelled: that would stop
    the reader of its bounded queue and block the worker thread for good.
    """

    def __init__(self, app: Callable[..., Iterable[bytes]], **options: Any) -> None:
        from a2wsgi import WSGIMiddleware

        self.app = app
        self.bridge: Any = WSGIMiddleware(self._wsgi, **options)

    def _wsgi(self, environ: Any, start_response: Any) -> Iterable[bytes]:
        signal = abort_signal.get()
        iterable = self.app(environ, start_response)
        try:
            for chunk in iterable:
                if signal is not None and signal.is_set():
                    return
                yield chunk
        finally:
            close = getattr(iterable, "close", None)
            if close is not None:
                close()

    async def __call__(self, scope: Message, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.bridge(scope, receive, send)
            return
        signal = AbortSignal()
        watcher: Optional[asyncio.Future[None]] = None
        send_error: Optional[Exception] = None
        length: bytes = b""
        for key, value in scope.get("headers") or []:
            if key == b"content-length":
                length = value
        remaining = int(length) if length.isdigit() else None

        async def watch() -> None:
            try:
                await _wait_for_disconnect(receive)
            except Exception as error:
                logger.debug("cannot watch for a disconnect: %r", error)
                return
            signal.set()

        def start_watching() -> None:
            nonlocal watcher
            if watcher is None:
                watcher = asyncio.ensure_future(watch())

        async def watched_receive() -> Message:
            nonlocal remaining
            message = await receive()
            if remaining is not None:
                remaining -= len(message.get("body", b""))
            if message["type"] == "http.disconnect":
                signal.set()
            elif not message.get("more_body", False) or (remaining is not None and remaining <= 0):
                # Only now: before, watching would swallow the request body.
                # The app may stop reading at content-length, ahead of the
                # empty message that ends a large body.
                start_watching()
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal send_error
            if signal.is_set():
                return
            try:
                await send(message)
            except Exception as error:
                send_error = error
                signal.set()

        async def run() -> None:
            # Set in this task: a2wsgi copies its context to the thread.
            abort_signal.set(signal)
            try:
                await self.bridge(scope, watched_receive, guarded_send)
            finally:
                if watcher is not None:
                    watcher.cancel()

        task = asyncio.ensure_future(run())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            signal.set()
            _finish_in_background(task)
            raise
        if send_error is not None:
            raise send_error
