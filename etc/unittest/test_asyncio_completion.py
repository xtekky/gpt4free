import asyncio

try:
    import nest_asyncio2 as nest_asyncio

    has_nest_asyncio = True
except Exception:
    has_nest_asyncio = False
import unittest

import g4f
from g4f import ChatCompletion
from g4f.client import AsyncClient, Client
from g4f.providers.asyncio import is_coroutine, to_async_iterator, to_sync_generator
from g4f.providers.response import JsonResponse
from .mocks import ProviderMock, AsyncProviderMock, AsyncGeneratorProviderMock

DEFAULT_MESSAGES = [{"role": "user", "content": "Hello"}]


class TestChatCompletion(unittest.TestCase):
    async def run_exception(self):
        return ChatCompletion.create(
            g4f.models.default, DEFAULT_MESSAGES, AsyncProviderMock
        )

    def test_exception(self):
        if has_nest_asyncio:
            self.skipTest("has nest_asyncio")
        self.assertRaises(
            g4f.errors.NestAsyncioError, asyncio.run, self.run_exception()
        )

    def test_create(self):
        result = ChatCompletion.create(
            g4f.models.default, DEFAULT_MESSAGES, AsyncProviderMock
        )
        self.assertEqual("Mock", result)

    def test_create_generator(self):
        result = ChatCompletion.create(
            g4f.models.default, DEFAULT_MESSAGES, AsyncGeneratorProviderMock
        )
        self.assertEqual("Mock", result)

    def test_await_callback(self):
        client = Client(provider=AsyncGeneratorProviderMock)
        response = client.chat.completions.create(DEFAULT_MESSAGES, "", max_tokens=0)
        if not response.choices or response.choices[0].message is None:
            self.fail("LLM returned empty or filtered response")
        self.assertEqual("Mock", response.choices[0].message.content)


class TestChatCompletionAsync(unittest.IsolatedAsyncioTestCase):
    async def test_base(self):
        result = await ChatCompletion.create_async(
            g4f.models.default, DEFAULT_MESSAGES, ProviderMock
        )
        self.assertEqual("Mock", result)

    async def test_async(self):
        result = await ChatCompletion.create_async(
            g4f.models.default, DEFAULT_MESSAGES, AsyncProviderMock
        )
        self.assertEqual("Mock", result)

    async def test_create_generator(self):
        result = await ChatCompletion.create_async(
            g4f.models.default, DEFAULT_MESSAGES, AsyncGeneratorProviderMock
        )
        self.assertEqual("Mock", result)


class TestChatCompletionNestAsync(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        if not has_nest_asyncio:
            self.skipTest('"nest_asyncio" not installed')
        nest_asyncio.apply(run_close_loop=True)

    async def test_create(self):
        result = await ChatCompletion.create_async(
            g4f.models.default, DEFAULT_MESSAGES, ProviderMock
        )
        self.assertEqual("Mock", result)

    async def _test_nested(self):
        result = ChatCompletion.create(
            g4f.models.default, DEFAULT_MESSAGES, AsyncProviderMock
        )
        self.assertEqual("Mock", result)

    async def _test_nested_generator(self):
        result = ChatCompletion.create(
            g4f.models.default, DEFAULT_MESSAGES, AsyncGeneratorProviderMock
        )
        self.assertEqual("Mock", result)


class TestProviderCleanup(unittest.IsolatedAsyncioTestCase):
    async def test_early_exit_closes_provider_before_returning(self):
        class Provider(AsyncGeneratorProviderMock):
            @classmethod
            async def create_async_generator(cls, model, messages, stream, **kwargs):
                active_log = closed
                try:
                    if raw:
                        yield JsonResponse(content="one")
                    else:
                        yield "one"
                        if mode in ("stop", "batch"):
                            yield "STOP"
                    self.fail("provider read after early exit")
                finally:
                    active_log.append(True)

        for client in (AsyncClient, Client):
            if client is Client and not has_nest_asyncio:
                continue
            for mode in ("stop", "limit", "close", "batch", "raw", "raw-close"):
                with self.subTest(client=client.__name__, mode=mode):
                    raw = mode.startswith("raw")
                    closed = []
                    response = client(provider=Provider).chat.completions.create(
                        "test", "mock", stream=mode not in ("batch", "raw"),
                        raw=raw, stop="STOP", max_tokens=1 if mode == "limit" else None,
                    )
                    if mode in ("raw", "batch"):
                        if client is AsyncClient:
                            await response
                    elif mode.endswith("close"):
                        if client is AsyncClient:
                            await anext(response)
                            await response.aclose()
                        else:
                            next(response)
                            response.close()
                    elif client is AsyncClient:
                        async for _ in response:
                            pass
                    else:
                        list(response)
                    self.assertEqual(closed, [True])

    async def test_cancellation_while_waiting_closes_provider(self):
        waiting, closed = asyncio.Event(), asyncio.Event()

        class Provider(AsyncGeneratorProviderMock):
            @classmethod
            async def create_async_generator(cls, model, messages, stream, **kwargs):
                try:
                    yield "first"
                    waiting.set()
                    await asyncio.Event().wait()
                finally:
                    closed.set()

        stream = AsyncClient(provider=Provider).chat.completions.stream("test", "mock")
        await anext(stream)
        task = asyncio.create_task(anext(stream))
        await asyncio.wait_for(waiting.wait(), timeout=2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())

    async def test_provider_error_is_preserved(self):
        closed = []

        class Provider(AsyncGeneratorProviderMock):
            @classmethod
            async def create_async_generator(cls, model, messages, stream, **kwargs):
                try:
                    yield "Hello ST"
                    raise ValueError("failed source")
                finally:
                    closed.append(True)

        stream = AsyncClient(provider=Provider).chat.completions.stream(
            "test", "mock", stop="STOP"
        )
        await anext(stream)
        with self.assertRaisesRegex(ValueError, "failed source"):
            await anext(stream)
        self.assertEqual(closed, [True])


class TestIteratorBridges(unittest.IsolatedAsyncioTestCase):
    """Regression: asyncio.iscoroutine() is True for plain generators on
    Python 3.10, so to_async_iterator() tried to await a sync generator
    (TypeError: object generator can't be used in 'await' expression)."""

    async def test_to_async_iterator_sync_generator(self):
        def source():
            yield "a"
            yield "b"

        self.assertFalse(is_coroutine(source()))
        self.assertEqual([item async for item in to_async_iterator(source())], ["a", "b"])

    async def test_to_async_iterator_coroutine(self):
        async def value():
            return "a"

        self.assertTrue(is_coroutine(value()))
        self.assertEqual([item async for item in to_async_iterator(value())], ["a"])

    async def test_to_async_iterator_async_generator_and_list(self):
        async def source():
            yield "a"
            yield "b"

        self.assertEqual([item async for item in to_async_iterator(source())], ["a", "b"])
        self.assertEqual([item async for item in to_async_iterator(["a", "b"])], ["a", "b"])
        self.assertEqual([item async for item in to_async_iterator("a")], ["a"])

    def test_to_sync_generator_sync_generator(self):
        def source():
            yield "a"
            yield "b"

        self.assertEqual(list(to_sync_generator(source())), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
