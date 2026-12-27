from __future__ import annotations

import asyncio
import functools
import inspect
import threading
from contextvars import ContextVar
from asyncio import AbstractEventLoop, runners
from typing import Any, AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Optional, TypeVar

T = TypeVar("T")

from ..errors import NestAsyncioError

try:
    import nest_asyncio2 as nest_asyncio

    has_nest_asyncio = True
except ImportError:
    has_nest_asyncio = False
try:
    import uvloop

    has_uvloop = True
except ImportError:
    has_uvloop = False


def get_running_loop(check_nested: bool) -> Optional[AbstractEventLoop]:
    try:
        loop = asyncio.get_running_loop()
        # Do not patch uvloop loop because its incompatible.
        if has_uvloop:
            if isinstance(loop, uvloop.Loop):
                return asyncio.get_running_loop()
        if not hasattr(loop.__class__, "_nest_patched"):
            if has_nest_asyncio:
                # run_close_loop=True: otherwise nest_asyncio2 patches
                # asyncio.run() to keep the loop it creates open forever
                # (ResourceWarning: unclosed event loop in later code).
                nest_asyncio.apply(loop, run_close_loop=True)
            elif check_nested:
                raise NestAsyncioError(
                    'Install "nest-asyncio2" package | pip install -U nest-asyncio2'
                )
        return loop
    except RuntimeError:
        return None


def is_coroutine(obj: object) -> bool:
    """True only for a real coroutine object that can be awaited.

    ``asyncio.iscoroutine`` also returns True for plain generators on
    Python 3.10 (legacy generator-based coroutines), so a sync generator
    took the ``await`` branch and raised ``TypeError: object generator
    can't be used in 'await' expression``. ``inspect.iscoroutine`` only
    matches ``async def`` coroutines; the explicit generator exclusion
    also covers ``types.coroutine``-wrapped generators.
    """
    return inspect.iscoroutine(obj) and not inspect.isgenerator(obj)


class AbortSignal:
    """Tells the thread that serves a request that its client is gone."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_set = False
        self._callbacks: list[Callable[[], object]] = []

    def is_set(self) -> bool:
        return self._is_set

    def set(self) -> None:
        with self._lock:
            self._is_set = True
            for callback in self._callbacks:
                callback()
            self._callbacks.clear()

    def add_callback(self, callback: Callable[[], object]) -> None:
        """Call back (from any thread) on abort, at once if already aborted."""
        with self._lock:
            if self._is_set:
                callback()
            else:
                self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[], object]) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)


# Set by the server for requests that run in a worker thread.
abort_signal: ContextVar[Optional[AbortSignal]] = ContextVar("g4f_abort_signal", default=None)


def _run_abortable(loop: AbstractEventLoop, coro: Coroutine[Any, Any, T]) -> T:
    """run_until_complete() that is cancelled when the client goes away."""
    signal = abort_signal.get()
    if signal is None:
        return loop.run_until_complete(coro)
    task = loop.create_task(coro)

    def cancel() -> None:
        loop.call_soon_threadsafe(task.cancel)

    signal.add_callback(cancel)
    try:
        return loop.run_until_complete(task)
    finally:
        # Under the signal's lock, so cancel() never meets a closed loop.
        signal.remove_callback(cancel)


# Fix for RuntimeError: async generator ignored GeneratorExit
def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from synchronous code and return its result.

    The one sync/async bridge for library code: with no running loop it
    behaves like ``asyncio.run``; inside a running loop (Jupyter, an async
    app calling the sync API) it runs on that loop via nest_asyncio
    instead of failing with "asyncio.run() cannot be called from a
    running event loop". Entry points (CLI, MCP server) keep plain
    ``asyncio.run`` at their boundary.
    """
    loop = get_running_loop(check_nested=False)
    if loop is None:
        return asyncio.run(coro)
    try:
        return loop.run_until_complete(coro)
    except RuntimeError as e:
        if is_coroutine(coro):
            try:
                coro.close()
            except Exception:
                pass
        raise NestAsyncioError(
            'Install "nest-asyncio2" package | pip install -U nest-asyncio2'
        ) from e


async def await_callback(callback: Callable[[], Awaitable[T]], timeout: Optional[float] = None) -> T:
    try:
        return (
            await asyncio.wait_for(callback(), timeout)
            if timeout is not None
            else await callback()
        )
    except (TimeoutError, asyncio.TimeoutError) as e:
        raise TimeoutError(
            "The operation timed out after {} seconds".format(timeout)
        ) from e


async def async_generator_to_list(generator: AsyncIterator[T]) -> list[T]:
    return [item async for item in generator]


def to_sync_generator(
    generator: Any, stream: bool = True, timeout: Optional[float] = None
) -> Iterator[Any]:
    loop = get_running_loop(check_nested=False)
    if is_coroutine(generator):
        yield run_async(generator)
        return
    if not hasattr(generator, "__aiter__"):
        # Plain sync generator/iterator: pass through unchanged. On
        # Python 3.10 asyncio.iscoroutine() claimed these were coroutines.
        yield from generator
        return
    if not stream:
        yield from run_async(async_generator_to_list(generator))
        return
    new_loop = False
    if loop is None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        new_loop = True
    gen = generator.__aiter__()
    try:
        while True:
            yield _run_abortable(loop, await_callback(gen.__anext__, timeout))
    except StopAsyncIteration:
        pass
    except BaseException:
        # A borrowed loop stays alive and will not run shutdown_asyncgens
        # here, so close only the iterator that this bridge owns. (A loop
        # we created is handled by shutdown_asyncgens in the finally.)
        # If that loop is already closed, aclose() can never run: close
        # the aclose coroutine itself so it does not warn "was never
        # awaited", and never let cleanup mask the original exit with
        # RuntimeError("Event loop is closed") from the finalizer.
        if not new_loop and hasattr(gen, "aclose"):
            aclose = gen.aclose()
            if loop.is_closed():
                aclose.close()
            else:
                try:
                    loop.run_until_complete(aclose)
                except Exception:
                    aclose.close()
        raise
    finally:
        if new_loop and not loop.is_closed():
            try:
                getattr(runners, "_cancel_all_tasks")(loop)
                loop.run_until_complete(loop.shutdown_asyncgens())
                if hasattr(loop, "shutdown_default_executor"):
                    loop.run_until_complete(loop.shutdown_default_executor())
            finally:
                asyncio.set_event_loop(None)
                loop.close()


# Helper function to convert a synchronous iterator to an async iterator
async def to_async_iterator(iterator: Any) -> AsyncIterator[Any]:
    if isinstance(iterator, (str, bytes)):
        yield iterator
        return
    if hasattr(iterator, "__aiter__"):
        try:
            async for item in iterator:
                yield item
        finally:
            # "async for" does not close the generator when it is left early.
            if hasattr(iterator, "aclose"):
                await iterator.aclose()
    elif is_coroutine(iterator):
        yield await iterator
    else:
        for item in iterator:
            yield item


async def iterate_in_thread(iterator: Any) -> AsyncIterator[Any]:
    """Yield from a blocking iterator without blocking the event loop."""
    iterator = iter(iterator)
    done = object()
    try:
        while True:
            item = await to_thread(next, iterator, done)
            if item is done:
                break
            yield item
    finally:
        if hasattr(iterator, "close"):
            try:
                iterator.close()
            except ValueError:
                pass  # Cancelled while the thread still waits for the next item.


async def to_thread(func: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Run a synchronous callable in a separate thread (Python 3.8+ compatible)."""
    if hasattr(asyncio, "to_thread"):
        return await asyncio.to_thread(func, *args, **kwargs)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, functools.partial(func, *args, **kwargs))

