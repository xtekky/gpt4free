import gc
import unittest
import weakref

from g4f.client import AsyncClient, Client
from g4f.client.helper import find_stop
from g4f.client.response import async_iter_response, iter_response
from g4f.providers.asyncio import to_async_iterator
from g4f.providers.response import AudioResponse, ImageResponse, Reasoning, ToolCalls

from .mocks import YieldProviderMock


class TestFindStop(unittest.TestCase):
    def test_no_stop(self):
        self.assertEqual(find_stop(None, "abc", "c"), (-1, "abc", "c"))

    def test_stop_inside_chunk_truncates_chunk(self):
        first, content, chunk = find_stop(["STOP"], "Hello STOP more", "lo STOP more")
        self.assertEqual(content, "Hello ")
        self.assertEqual(chunk, "lo ")
        self.assertNotEqual(first, -1)

    def test_stop_started_in_previous_chunk(self):
        # "ST" was part of the previous chunk; nothing of this chunk is kept.
        first, content, chunk = find_stop(["STOP"], "Hello STOP more", "OP more")
        self.assertEqual(content, "Hello ")
        self.assertEqual(chunk, "")
        self.assertNotEqual(first, -1)

    def test_earliest_stop_wins(self):
        _, content, chunk = find_stop(["b", "a"], "xaxb", "xaxb")
        self.assertEqual(content, "x")
        self.assertEqual(chunk, "x")

    def test_empty_stop_is_ignored(self):
        self.assertEqual(find_stop([""], "abc", "abc")[0], -1)


class TestStreamingStops(unittest.IsolatedAsyncioTestCase):
    async def test_split_stops(self):
        cases = [
            (["Hello ST", "O", "P more"], "STOP", None, "Hello ", "stop"),
            (["aba", "b!"], ["ba?", "abab"], None, "", "stop"),
            (["ST", "xST", "OP"], "STOP", None, "STx", "stop"),
            (["Hi S", "T"], ["", "STOP"], None, "Hi ST", "stop"),
            (["Hi ST", "OP"], "STOP", 1, "Hi ST", "length"),
            (["STOP"], "STOP", None, "", "stop"),
            (["", "ST", "", "OP"], "STOP", None, "", "stop"),
            (["only", " text"], [""], None, "only text", "stop"),
        ]
        for parts, stop, limit, expected, reason in cases:
            messages = [{"role": "user", "content": part} for part in parts]
            for client in (Client, AsyncClient):
                with self.subTest(client=client.__name__, parts=parts):
                    stream = client(provider=YieldProviderMock).chat.completions.create(
                        messages, "Mock", stream=True, stop=stop, max_tokens=limit
                    )
                    chunks = (
                        [chunk async for chunk in stream]
                        if client is AsyncClient
                        else list(stream)
                    )
                    deltas = [c.choices[0].delta.content for c in chunks[:-1]]
                    self.assertNotIn("", deltas)
                    self.assertEqual("".join(deltas), expected)
                    self.assertEqual(chunks[-1].choices[0].finish_reason, reason)

    async def test_side_channels_do_not_wait_for_a_stop_decision(self):
        def source():
            yield "Hello ST"
            yield Reasoning("thinking")
            yield ToolCalls([{
                "index": 0, "id": "t", "type": "function",
                "function": {"name": "example", "arguments": "{}"},
            }])
            self.assertTrue(received, "read ahead before yielding side channels")
            yield "OP more"

        for use_async in (False, True):
            received = False
            if use_async:
                chunks = async_iter_response(
                    to_async_iterator(source()), stream=True, stop=["STOP"]
                )
            else:
                chunks = iter_response(source(), stream=True, stop=["STOP"])
            first, thought, call = [
                (await anext(chunks) if use_async else next(chunks)).choices[0].delta
                for _ in range(3)
            ]
            self.assertEqual(first.content, "Hello ")
            self.assertEqual(thought.reasoning, "thinking")
            self.assertEqual(call.tool_calls[0].id, "t")
            received = True
            rest = [c async for c in chunks] if use_async else list(chunks)
            self.assertEqual(len(rest), 1)
            self.assertEqual(rest[0].choices[0].finish_reason, "stop")

    async def test_media_separates_text_without_becoming_text(self):
        for media in (
            ImageResponse("/media/STOP.png", "photo"),
            AudioResponse("/media/STOP.mp3"),
        ):
            with self.subTest(media=type(media).__name__):
                parts = ["Hello ST", media, "OP"]

                sync = iter_response(iter(parts), stream=True, stop=["STOP"])
                stream = async_iter_response(
                    to_async_iterator(parts), stream=True, stop=["STOP"]
                )
                for chunks in (list(sync), [chunk async for chunk in stream]):
                    deltas = [c.choices[0].delta.content for c in chunks]
                    self.assertEqual(deltas, ["Hello ", "ST", media, "OP", None])
                    self.assertIs(deltas[2], media)
                    self.assertEqual(chunks[-1].usage.completion_tokens, len(parts))


class TestStopBuffer(unittest.TestCase):
    def test_stream_does_not_retain_emitted_reasoning(self):
        refs = []

        def source():
            thought = Reasoning("first")
            refs.append(weakref.ref(thought))
            yield thought
            del thought
            yield Reasoning("second")

        chunks = iter_response(source(), stream=True, stop=["STOP"])
        for expected in ("first", "second"):
            self.assertEqual(next(chunks).choices[0].delta.reasoning, expected)
        gc.collect()
        self.assertIsNone(refs[0]())
        chunks.close()

    def test_safe_text_streams_immediately(self):
        received = False

        def source():
            yield "Hello ST"
            self.assertTrue(received, "buffered text that cannot be part of a stop")
            yield "OP more"
            self.fail("read past the stop sequence")

        response = iter_response(source(), stream=True, stop=["STOP"])
        self.assertEqual(next(response).choices[0].delta.content, "Hello ")
        received = True
        final = next(response)
        self.assertEqual(final.choices[0].finish_reason, "stop")
        self.assertEqual(final.usage.completion_tokens, 2)
        self.assertRaises(StopIteration, next, response)


if __name__ == "__main__":
    unittest.main()
