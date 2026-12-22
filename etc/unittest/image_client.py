from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from g4f.client import AsyncClient, Client
from g4f.client.stubs import Image, ImagesResponse
from g4f.providers.response import AudioResponse, ImageResponse, Reasoning
from g4f.providers.retry_provider import IterListProvider
from .mocks import (
    AsyncGeneratorProviderMock,
    YieldImageResponseProviderMock,
    MissingAuthProviderMock,
    AsyncRaiseExceptionProviderMock,
    YieldNoneProviderMock,
)

DEFAULT_MESSAGES = [{"role": "user", "content": "Hello"}]


class TestMediaPreviews(unittest.TestCase):
    def test_preview_list_for_single_image(self):
        from g4f.providers.response import ImageResponse

        for urls in ("a.png", ["a.png"]):
            self.assertEqual(
                str(ImageResponse(urls, "alt", {"preview": ["small.png"]})),
                "[![alt](small.png)](a.png)",
            )

    def test_missing_image_preview_falls_back_to_original(self):
        from g4f.providers.response import ImageResponse

        images = ImageResponse(["a.png", "b.png"], "alt", {"preview": ["x.png"]})
        self.assertEqual(
            str(images), "[![#1 alt](x.png)](a.png)\n[![#2 alt](b.png)](b.png)"
        )

    def test_missing_video_preview_omits_the_poster(self):
        from g4f.providers.response import VideoResponse

        for options in ({"preview": ["x.jpg"]}, {"preview": ["x.jpg", None]}):
            videos = VideoResponse(["a.mp4", "b.mp4"], "alt", options)
            self.assertEqual(
                str(videos),
                '<video src="a.mp4" poster="x.jpg"></video>\n<video src="b.mp4"></video>',
            )

    def test_media_defaults_are_independent(self):
        from g4f.providers.response import ImageResponse, VideoResponse

        image = ImageResponse("a.png", "alt")
        video = VideoResponse("b.mp4", "alt")
        self.assertIsNot(image.options, video.options)


class TestIterListProvider(unittest.IsolatedAsyncioTestCase):
    async def test_skip_provider(self):
        client = AsyncClient(
            image_provider=IterListProvider(
                [MissingAuthProviderMock, YieldImageResponseProviderMock], False
            )
        )
        response = await client.images.generate("Hello", "", response_format="orginal")
        self.assertIsInstance(response, ImagesResponse)
        self.assertEqual("Hello", response.data[0].url)

    async def test_only_one_result(self):
        client = AsyncClient(
            image_provider=IterListProvider(
                [YieldImageResponseProviderMock, YieldImageResponseProviderMock], False
            )
        )
        response = await client.images.generate("Hello", "", response_format="orginal")
        self.assertIsInstance(response, ImagesResponse)
        self.assertEqual("Hello", response.data[0].url)

    async def test_skip_none(self):
        client = AsyncClient(
            image_provider=IterListProvider(
                [YieldNoneProviderMock, YieldImageResponseProviderMock], False
            )
        )
        response = await client.images.generate("Hello", "", response_format="orginal")
        self.assertIsInstance(response, ImagesResponse)
        self.assertEqual("Hello", response.data[0].url)

    def test_raise_exception(self):
        async def run_exception():
            client = AsyncClient(
                image_provider=IterListProvider(
                    [YieldNoneProviderMock, AsyncRaiseExceptionProviderMock], False
                )
            )
            await client.images.generate("Hello", "")

        self.assertRaises(RuntimeError, asyncio.run, run_exception())


class TestInlineMedia(unittest.IsolatedAsyncioTestCase):
    async def test_audio_round_trip(self):
        class Provider(AsyncGeneratorProviderMock):
            @classmethod
            async def create_async_generator(cls, **kwargs):
                yield Reasoning("caption")
                yield AudioResponse(data, transcript="hello")

        for data in (b"hello", "data:audio/mpeg;base64,aGVsbG8="):
            for stop in (None, [], ["audio"]):
                for client in (Client, AsyncClient):
                    with self.subTest(client=client.__name__, stop=stop, data=data):
                        result = client(provider=Provider).chat.completions.create(
                            "input", "mock", stop=stop
                        )
                        if client is AsyncClient:
                            result = await result
                        message = result.choices[0].message
                        self.assertEqual(message.audio.data, "aGVsbG8=")
                        self.assertEqual(message.audio.transcript, "hello")
                        self.assertEqual(message.reasoning, "caption")
                        with tempfile.TemporaryDirectory() as tmp:
                            path = Path(tmp) / "out.mp3"
                            message.save(path)
                            self.assertEqual(path.read_bytes(), b"hello")

    async def test_stop_does_not_match_rendered_image_url(self):
        class Provider(AsyncGeneratorProviderMock):
            @classmethod
            async def create_async_generator(cls, **kwargs):
                yield image

        image = ImageResponse("/media/STOP.png", "photo")
        for client in (Client, AsyncClient):
            result = client(provider=Provider).chat.completions.create(
                "input", "mock", stop="STOP"
            )
            if client is AsyncClient:
                result = await result
            self.assertIs(result.choices[0].message.content, image)

    async def test_base64_image_needs_no_download(self):
        for client in (Client, AsyncClient):
            with self.subTest(client=client.__name__):
                result = client(provider=YieldImageResponseProviderMock).images.generate(
                    "data:image/png;base64,AAECAw==", "mock", response_format="b64_json"
                )
                if client is AsyncClient:
                    result = await result
                image = result.data[0]
                self.assertEqual(image.b64_json, "AAECAw==")
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "out.png"
                    image.save(path)
                    self.assertEqual(path.read_bytes(), bytes(range(4)))

    def test_save_standalone_base64_image(self):
        image = Image.model_construct(b64_json="AAECAw==")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.png"
            image.save(path)
            self.assertEqual(path.read_bytes(), bytes(range(4)))

    def test_save_inline_image_validates_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.png"
            Image.model_construct(url="data:image/png;base64,AAEC\nAw==").save(path)
            with self.assertRaises(ValueError):
                Image.model_construct(b64_json="????").save(path)
            self.assertEqual(path.read_bytes(), bytes(range(4)))

    async def test_media_input_list_is_not_modified(self):
        original = ["first.png", ("second.png", "photo")]
        for client in (Client, AsyncClient):
            with self.subTest(client=client.__name__):
                images = original.copy()
                result = client(provider=AsyncGeneratorProviderMock).chat.completions.create(
                    "input", "mock", images=images
                )
                if client is AsyncClient:
                    await result
                self.assertEqual(images, original)


if __name__ == "__main__":
    unittest.main()
