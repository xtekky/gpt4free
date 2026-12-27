"""Attachments, file names, web pages, tool calls in text, and the terminal client."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Literal, Optional
from unittest.mock import patch

from g4f import image as image_module
from g4f.cli import client as cli
from g4f.cli.cmd import extract_command, run_command
from g4f.files import secure_filename
from g4f.image import (
    detect_file_type,
    extract_data_uri,
    is_data_uri_an_image,
    to_bytes,
    to_input_audio,
)
from g4f.tools import fetch_and_scrape, web_search
from g4f.tools.media import render_messages
from g4f.tools.tool_support import (
    function_to_tool_def,
    normalize_tool_calls,
    parse_tool_calls_from_text,
)

SOUND = base64.b64encode(b"RIFF1234WAVEfmt " * 4).decode()
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8


class AttachmentTest(unittest.TestCase):
    def test_audio_is_complete(self) -> None:
        # Only the first letter of the data was sent.
        for header, format in (
            ("audio/wav", "wav"), ("audio/x-wav", "wav"), ("audio/mpeg", "mp3"),
            ("audio/webm;codecs=opus", "webm"),
        ):
            with self.subTest(header):
                self.assertEqual(
                    to_input_audio(f"data:{header};base64,{SOUND}"), {"data": SOUND, "format": format}
                )
        with self.assertRaises(ValueError):
            to_input_audio("data:audio/wav;base64,")

    def test_media_beside_a_message_with_parts(self) -> None:
        text = {"type": "text", "text": "What is this?"}
        for content in ("What is this?", [text]):
            with self.subTest(content):
                [message] = render_messages(
                    [{"role": "user", "content": content}], [(PNG, "a.png")]
                )
                self.assertEqual([part["type"] for part in message["content"]], ["image_url", "text"])
                self.assertEqual(message["content"][1], text)

    def test_a_second_assistant_message_with_tool_calls_is_kept(self) -> None:
        call = {"id": "1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        messages: list[Any] = [
            {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "1", "content": "c"},
            {"role": "assistant", "content": "d"}, {"role": "assistant", "content": "e"},
        ]
        self.assertEqual(list(render_messages(messages)), messages[:-1])

    def test_data_uris(self) -> None:
        self.assertTrue(is_data_uri_an_image("data:image/svg+xml;base64,PHN2Zz4="))
        self.assertEqual(extract_data_uri("data:image/svg+xml;base64,PHN2Zz4="), b"<svg>")
        self.assertEqual(extract_data_uri("data:image/svg+xml,%3Csvg%3E"), b"<svg>")
        with self.assertRaises(ValueError):
            is_data_uri_an_image("data:text/html;base64,PHN2Zz4=")

    def test_speech_files_are_mp3(self) -> None:
        for start in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"ID3"):
            self.assertEqual(detect_file_type(start + b"\0" * 20), (".mp3", "audio/mpeg"))

    @unittest.skipUnless(image_module.has_requirements, "pillow is not installed")
    def test_images_without_a_background(self) -> None:
        from PIL import Image

        palette = Image.new("P", (2, 1))
        palette.putpalette([0, 0, 0, 255, 0, 0])
        palette.putpixel((1, 0), 1)
        palette.info["transparency"] = 0
        result = image_module.process_image(palette)
        # The transparent pixel was black.
        self.assertEqual([result.getpixel((x, 0)) for x in (0, 1)], [(255, 255, 255), (255, 0, 0)])
        self.assertTrue(to_bytes(result).startswith(b"\x89PNG"))


class FileNameTest(unittest.TestCase):
    def test_long_names_keep_their_extension(self) -> None:
        for name in ("a" * 200 + ".json", "Довга назва " * 12 + ".docx", "x" * 99 + ".md", "ї" * 60 + ".xlsx"):
            with self.subTest(name):
                result = secure_filename(name)
                self.assertEqual(os.path.splitext(result)[1], os.path.splitext(name)[1])
                self.assertLessEqual(len(result.encode()), 100)
                self.assertGreater(len(result.encode()), 90)
        self.assertEqual(secure_filename("a." + "b" * 200), "a." + "b" * 98)


@unittest.skipUnless(fetch_and_scrape.has_requirements, "beautifulsoup4 is not installed")
class PageTest(unittest.IsolatedAsyncioTestCase):
    page = (
        "<html><head><title>Title</title><link rel='canonical' href='https://example.com/a'>"
        "<meta name='description' content='Short text'>" + "<meta property='og:x' content='y'>" * 9
        + "</head><body><main><h1>Title</h1><p>Привіт</p></main></body></html>"
    )

    def test_the_description_appears_once(self) -> None:
        text = "".join(fetch_and_scrape.scrape_text(self.page, max_words=20, add_metadata=True))
        self.assertEqual(text.count("Short text"), 1)
        self.assertEqual(text.count("Title"), 1)
        # Nothing was left for it: every repetition counted as words.
        self.assertIn("Привіт", text)
        self.assertIn("Source: [example.com](https://example.com/a)", text)

    async def test_pages_are_cached_as_utf8(self) -> None:
        page = self.page
        requests: list[str] = []

        class Response:
            status = 200

            async def __aenter__(self) -> Any:
                return self

            async def __aexit__(self, *args: Any) -> None:
                pass

            async def text(self, **kwargs: Any) -> str:
                return page

        class Session:
            def get(self, url: str, **kwargs: Any) -> Any:
                requests.append(url)
                return Response()

        session: Any = Session()
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            fetch_and_scrape, "get_cache_dir", lambda: tmp
        ), patch("locale.getpreferredencoding", lambda *args: "cp1252"):
            first = await fetch_and_scrape.fetch_and_scrape(session, "https://example.com/a")
            self.assertIn("Привіт", first)
            self.assertEqual(
                await fetch_and_scrape.fetch_and_scrape(session, "https://example.com/a"), first
            )
        self.assertEqual(len(requests), 1)


class SearchTest(unittest.TestCase):
    def test_nothing_to_search_for(self) -> None:
        self.assertEqual(asyncio.run(web_search.do_search(" \n ")), (" \n ", None))

    def test_errors_can_be_caught_without_ddgs(self) -> None:
        self.assertTrue(issubclass(web_search.DDGSException, Exception))


class ToolTest(unittest.TestCase):
    def test_python_functions(self) -> None:
        def tool(
            size: "int | None", unit: Literal["a", "b"], old: Optional[float] = None,
            *args: Any, **kwargs: Any,
        ) -> None:
            """Doc."""

        self.assertEqual(function_to_tool_def(tool)["function"]["parameters"], {
            "type": "object",
            "properties": {
                "size": {"type": "integer"}, "unit": {"type": "string", "enum": ["a", "b"]},
                "old": {"type": "number"},
            },
            "required": ["size", "unit"],
        })

    def test_a_call_without_a_type(self) -> None:
        [call] = normalize_tool_calls([{"id": "1", "function": {"name": "read", "arguments": "{}"}}])
        self.assertEqual((call["id"], call["type"], call["function"]["name"]), ("1", "function", "read"))

    def test_text_with_other_braces(self) -> None:
        call = json.dumps({"name": "read", "arguments": {"path": "a{b}"}})
        for text in (
            f"I use {{read}} now:\n{call}\nThen {{done}}.",
            f"See [1] and {{x: 1}}. {call}",
            f'{{"note": 1}} {call} {{"note": 2}}',
        ):
            with self.subTest(text):
                [found] = parse_tool_calls_from_text(text, ["read"])
                self.assertEqual((found["name"], found["arguments"]), ("read", {"path": "a{b}"}))
        self.assertEqual(parse_tool_calls_from_text('Use {"name": "Ann"} or [1, 2', ["read"]), [])
        self.assertEqual(parse_tool_calls_from_text("[" * 5000, ["read"]), [])


class TerminalTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_clearing_the_history(self) -> None:
        file = self.dir / "conversation.json"
        content = {"provider": "P", "model": "m", "data": {"P": {"id": "old"}}, "items": [{"role": "user"}]}
        file.write_text(json.dumps(content))
        args = cli.get_parser().parse_args(
            ["-C", "--conversation-file", str(file), "-c", str(self.dir / "cookies")]
        )
        with contextlib.redirect_stdout(io.StringIO()), patch("sys.stdin", io.StringIO("")):
            cli.run_client_args(args)
        # The conversation at the provider was continued on the next run.
        manager = cli.ConversationManager(file)
        self.assertEqual((manager.history, manager.data, manager.conversation), ([], {}, None))
        self.assertEqual((manager.provider, manager.model), ("P", "m"))

    def test_saving_media_to_another_disk(self) -> None:
        media = self.dir / "media"
        media.mkdir()
        (media / "1_a.png").write_bytes(PNG)

        def rename(*args: Any) -> None:
            raise OSError(18, "Invalid cross-device link")

        with patch("g4f.image.copy_images.get_media_dir", lambda: str(media)), patch("os.rename", rename):
            saved = asyncio.run(
                cli.save_content("/media/1_a.png?url=https://x/media/b", None, str(self.dir / "b.png"))
            )
        self.assertTrue(saved)
        self.assertEqual((self.dir / "b.png").read_bytes(), PNG)

    def test_commands(self) -> None:
        for reply, command in (
            ('"my program" "my file"', '"my program" "my file"'),
            ("'ls -la'", "ls -la"), ("`ls`", "ls"),
            ("```sh\ndocker run \\\n  -it alpine\n```", "docker run -it alpine"),
        ):
            with self.subTest(reply):
                self.assertEqual(extract_command(reply), command)

    @unittest.skipIf(os.name == "nt", "uses printf")
    def test_output_that_is_no_utf8(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            code, output = run_command(r"printf 'a\377b'")
        self.assertEqual((code, output), (0, "a\ufffdb"))


if __name__ == "__main__":
    unittest.main()
