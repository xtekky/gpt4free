"""The request path from the client to the provider: arguments and routing."""
from __future__ import annotations

import base64
import copy
import os
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

from g4f.client import AsyncClient, Client
from g4f.errors import RateLimitError
from g4f.image import copy_images
from g4f.providers import any_provider
from g4f.providers.any_provider import AnyModelProviderMixin, AnyProvider
from g4f.providers.base_provider import AsyncGeneratorProvider, ProviderModelMixin
from g4f.providers.response import ImageResponse, Usage
from g4f.providers.retry_provider import (
    IterListProvider,
    ProviderCircuitBreaker,
    RetryProvider,
    RotatedProvider,
)

MESSAGES = [{"role": "user", "content": "Hi"}]


class Recorder(AsyncGeneratorProvider, ProviderModelMixin):
    """Remembers what it was called with."""

    working = True
    supports_native_tools = True
    default_model = "recorder"
    calls: list[dict[str, Any]] = []

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        cls.calls.append({"model": model, "messages": copy.deepcopy(messages), **kwargs})
        yield "ok"


class ImageRecorder(Recorder):
    calls: list[dict[str, Any]] = []

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        cls.calls.append(kwargs)
        yield ImageResponse("https://example.com/a.png", "alt")


class RequestPathCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        Recorder.calls = []
        ImageRecorder.calls = []
        ProviderCircuitBreaker.reset()
        self.addCleanup(ProviderCircuitBreaker.reset)


class ClientArgumentsTest(RequestPathCase):
    def test_async_client_uses_its_base_url(self) -> None:
        for client in (
            Client(base_url="https://llm.example.com/v1", api_key="k"),
            AsyncClient(base_url="https://llm.example.com/v1", api_key="k"),
        ):
            with self.subTest(type(client).__name__):
                provider: Any = client.chat.completions.provider
                self.assertEqual(getattr(provider, "base_url", None), "https://llm.example.com/v1")

    def test_call_arguments_override_the_client(self) -> None:
        client = Client(provider=Recorder, api_key="client", base_url="https://a.example")
        client.chat.completions.create(
            MESSAGES, "m", api_key="call", base_url="https://b.example"
        )
        self.assertEqual(Recorder.calls[0]["api_key"], "call")
        self.assertEqual(Recorder.calls[0]["base_url"], "https://b.example")

    async def test_call_arguments_override_the_async_client(self) -> None:
        client = AsyncClient(provider=Recorder, api_key="client")
        await client.chat.completions.create(MESSAGES, "m", api_key="call")
        await client.chat.completions.create(MESSAGES, "m", api_key=None)
        self.assertEqual([c["api_key"] for c in Recorder.calls], ["call", "client"])

    async def test_variation_uses_the_client_key_and_proxy(self) -> None:
        client = AsyncClient(provider=ImageRecorder, api_key="client", proxies="http://p:1")
        await client.images.create_variation(b"x", response_format="url")
        self.assertEqual(ImageRecorder.calls[0].get("api_key"), "client")
        self.assertEqual(ImageRecorder.calls[0].get("proxy"), "http://p:1")

    async def test_base64_of_a_saved_file_with_its_source_url(self) -> None:
        with tempfile.TemporaryDirectory() as media:
            with open(os.path.join(media, "1_cat.png"), "wb") as f:
                f.write(b"cat")

            class Saved(ImageRecorder):
                @classmethod
                async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
                    yield ImageResponse("/media/1_cat.png?url=https%3A//example.com/other.png", "alt")
                    yield ImageResponse("/media/1_cat.png?url=https://example.com/other.png", "alt")

            with patch.object(copy_images, "get_media_dir", return_value=media):
                result = await AsyncClient(provider=Saved).images.generate(
                    "cat", response_format="b64_json"
                )
        self.assertEqual([base64.b64decode(i.b64_json) for i in result.data], [b"cat", b"cat"])


class CallerDataTest(RequestPathCase):
    """A request must not rewrite the lists and dicts the caller passed in."""

    def request(self) -> tuple[list[Any], list[Any]]:
        messages = [
            {"role": "system", "content": "You are helpful.\n\n\n\n\nBe   brief.   \n\n\n"},
            {"role": "user", "content": "Read a.txt   \n\n\n\n\nplease"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "text"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Reads   a file.\n\n\n\nIMPORTANT: only text.",
                    "parameters": {
                        "$schema": "x", "type": "object", "title": "T",
                        "properties": {"path": {"type": "string", "title": "Path"}},
                    },
                },
            }
        ]
        return messages, tools

    async def test_messages_and_tools_stay_the_same(self) -> None:
        for name in ("sync", "async"):
            with self.subTest(name):
                messages, tools = self.request()
                expected = copy.deepcopy((messages, tools))
                if name == "sync":
                    Client(provider=Recorder).chat.completions.create(messages, "m", tools=tools)
                else:
                    await AsyncClient(provider=Recorder).chat.completions.create(
                        messages, "m", tools=tools
                    )
                self.assertEqual((messages, tools), expected)

    async def test_web_search_stays_out_of_the_history(self) -> None:
        async def search(prompt: str, *args: Any, **kwargs: Any) -> Any:
            return f"RESULTS {prompt}", None

        for name in ("sync", "async"):
            with self.subTest(name), patch("g4f.tools.run_tools.do_search", search):
                Recorder.calls = []
                messages = [{"role": "user", "content": "news?"}]
                if name == "sync":
                    Client(provider=Recorder).chat.completions.create(
                        messages, "m", web_search=True
                    )
                else:
                    await AsyncClient(provider=Recorder).chat.completions.create(
                        messages, "m", web_search=True
                    )
                self.assertEqual(Recorder.calls[0]["messages"][-1]["content"], "RESULTS news?")
                self.assertEqual(messages, [{"role": "user", "content": "news?"}])

    async def test_tool_results_are_named_in_both_clients(self) -> None:
        for name in ("sync", "async"):
            with self.subTest(name):
                Recorder.calls = []
                messages, tools = self.request()
                if name == "sync":
                    Client(provider=Recorder).chat.completions.create(messages, "m", tools=tools)
                else:
                    await AsyncClient(provider=Recorder).chat.completions.create(
                        messages, "m", tools=tools
                    )
                sent = Recorder.calls[0]["messages"]
                self.assertEqual(sent[-1].get("name"), "read")
                self.assertEqual(sent[-2].get("reasoning_content"), "")


class UsageTest(RequestPathCase):
    async def test_a_full_disk_does_not_fail_the_answer(self) -> None:
        def no_space(*args: Any) -> str:
            raise OSError("No space left on device")

        for name in ("sync", "async"):
            with self.subTest(name), patch("g4f.tools.run_tools.get_cache_path", no_space):
                if name == "sync":
                    result = Client(provider=Recorder).chat.completions.create(MESSAGES, "m")
                else:
                    result = await AsyncClient(provider=Recorder).chat.completions.create(
                        MESSAGES, "m"
                    )
                self.assertEqual(result.choices[0].message.content, "ok")

    async def test_cached_tokens_without_a_prompt_count(self) -> None:
        class Counted(Recorder):
            @classmethod
            async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
                yield "ok"
                yield Usage(prompt_tokens=0, prompt_tokens_details={"cached_tokens": 5})

        result = await AsyncClient(provider=Counted).chat.completions.create(MESSAGES, "m")
        self.assertEqual(result.choices[0].message.content, "ok")


class Closing(Recorder):
    closed = 0

    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        try:
            yield "one"
            yield "two"
        finally:
            cls.closed += 1


class Failing(Recorder):
    @classmethod
    async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
        raise RateLimitError("busy")
        yield ""


class NoMethod:
    """A listed provider that cannot answer chat requests."""

    working = True
    live = 0
    __name__ = "NoMethod"

    @classmethod
    def get_parent(cls) -> str:
        return "NoMethod"

    @classmethod
    def get_dict(cls) -> dict[str, Any]:
        return {"name": "NoMethod", "url": None, "label": None}


class RoutingTest(RequestPathCase):
    def setUp(self) -> None:
        super().setUp()
        # Looking for a model asks every provider for its list: no network.
        for target, name in ((any_provider.ProviderRouter, "discover"), (AnyProvider, "get_models")):
            patcher = patch.object(target, name, return_value=[])
            patcher.start()
            self.addCleanup(patcher.stop)

    async def collect(self, provider: Any, **kwargs: Any) -> list[str]:
        return [
            chunk
            async for chunk in provider.create_async_generator("m", MESSAGES, **kwargs)
            if isinstance(chunk, str)
        ]

    def test_ignored_list_is_not_extended_in_place(self) -> None:
        ignored = ["Parent"]
        with patch.object(any_provider, "parents", {"Parent": ["A", "B"]}):
            self.assertEqual(
                AnyModelProviderMixin.extend_ignored(ignored), ["Parent", "A", "B"]
            )
        self.assertEqual(ignored, ["Parent"])

    async def test_rotation_skips_a_provider_without_a_chat_method(self) -> None:
        rotated = RotatedProvider([NoMethod(), Recorder], shuffle=False)
        self.assertEqual(await self.collect(rotated), ["ok"])

    def test_rotation_keeps_the_callers_order(self) -> None:
        providers = [type(f"P{i}", (Recorder,), {}) for i in range(8)]
        original = list(providers)
        for _ in range(5):
            RotatedProvider(providers)
        self.assertEqual(providers, original)

    def test_lists_do_not_share_their_default(self) -> None:
        first, second = IterListProvider(), IterListProvider()
        first.providers.append(Recorder)
        self.assertEqual(second.providers, [])

    async def test_rotation_ignores_a_provider_by_name(self) -> None:
        child = type("Child", (Recorder,), {"parent": "Recorder"})
        for ignored in (["Child"], ["Recorder"]):
            with self.subTest(ignored):
                Recorder.calls = []
                rotated = RotatedProvider([child, Closing], shuffle=False)
                self.assertEqual(await self.collect(rotated, ignored=ignored), ["one", "two"])

    async def test_leaving_early_closes_the_provider(self) -> None:
        for wrapper in (
            RotatedProvider([Closing], shuffle=False),
            IterListProvider([Closing], shuffle=False),
            RetryProvider([Closing], single_provider_retry=True),
        ):
            with self.subTest(type(wrapper).__name__):
                Closing.closed = 0
                stream = wrapper.create_async_generator("m", MESSAGES)
                async for chunk in stream:
                    if chunk == "one":
                        break
                await stream.aclose()
                self.assertEqual(Closing.closed, 1)

    async def test_retry_stops_once_text_was_sent(self) -> None:
        class Breaks(Recorder):
            tries = 0

            @classmethod
            async def create_async_generator(cls, model: str, messages: Any, **kwargs: Any) -> Any:
                cls.tries += 1
                yield "half "
                raise ConnectionError("lost")

        provider = RetryProvider([Breaks], single_provider_retry=True, max_retries=3)
        text = ""
        with self.assertRaises(ConnectionError):
            async for chunk in provider.create_async_generator("m", MESSAGES):
                text += str(chunk)
        self.assertEqual((text, Breaks.tries), ("half ", 1))

    async def test_a_provider_that_cannot_load_is_skipped(self) -> None:
        loader = any_provider.ProviderLoader
        real = loader.from_name

        def from_name(name: str) -> Any:
            if name == "Broken":
                raise ImportError("missing package")
            if name == "Recorder":
                return Recorder
            return real(name)

        with patch.object(loader, "from_name", from_name), patch.object(
            loader, "names", [*loader.names, "Broken", "Recorder"]
        ), patch.object(
            AnyProvider, "model_map", {"some-model": {"Broken": "x", "Recorder": "y"}}
        ):
            stream = AnyProvider.create_async_generator("some-model", MESSAGES)
            chunks = [c async for c in stream if isinstance(c, str)]
        self.assertEqual(chunks, ["ok"])

    async def test_audio_none_is_no_audio_request(self) -> None:
        seen: list[Any] = []

        def rank(providers: Any, **kwargs: Any) -> Any:
            seen.extend(p.__name__ for p in providers)
            return [Recorder]

        with patch.object(any_provider.ProviderRouter, "rank", rank):
            for kwargs in ({"audio": None}, {"modalities": None}):
                seen.clear()
                with self.subTest(kwargs):
                    stream = AnyProvider.create_async_generator("auto", MESSAGES, **kwargs)
                    self.assertEqual([c async for c in stream if isinstance(c, str)], ["ok"])
                    self.assertNotIn("OpenAIFM", seen)

    def test_a_cooldown_does_not_change_the_preferred_order(self) -> None:
        from g4f.client.service import get_model_and_provider

        first = type("First", (Recorder,), {})
        second = type("Second", (Recorder,), {})
        providers = IterListProvider([first, second], shuffle=False)
        ProviderCircuitBreaker.record_failure("First", 60)
        _, used = get_model_and_provider("m", providers, logging=False)
        self.assertEqual([p.__name__ for p in used.get_providers()], ["Second", "First"])
        ProviderCircuitBreaker.reset()
        _, used = get_model_and_provider("m", providers, logging=False)
        self.assertEqual([p.__name__ for p in used.get_providers()], ["First", "Second"])


if __name__ == "__main__":
    unittest.main()
