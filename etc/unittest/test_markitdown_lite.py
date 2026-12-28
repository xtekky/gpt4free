"""g4f.tools.markitdown: files are built here, nothing uses the network."""

from __future__ import annotations

import importlib
import io
import json
import math
import os
import sys
import threading
import types
import unittest
import wave
import zipfile
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import patch

from g4f.tools import markitdown
from g4f.tools.markitdown import (
    FileConversionException,
    MarkItDown,
    MissingDependencyException,
    StreamInfo,
    UnsupportedFormatException,
    html_to_markdown,
    pdf,
    sites,
    speech,
    video,
)

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def make_zip(files: dict[str, str]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as file:
        for name, content in files.items():
            file.writestr(name, content)
    return data.getvalue()


def rels(*items: tuple[str, str, str]) -> str:
    return "<Relationships>" + "".join(
        f'<Relationship Id="{name}" Type="x/{kind}" Target="{target}"'
        f'{" TargetMode=" + chr(34) + "External" + chr(34) if "://" in target else ""}/>'
        for name, kind, target in items
    ) + "</Relationships>"


def wav(samples: "array[int]", rate: int = 16000, channels: int = 1) -> bytes:
    data = io.BytesIO()
    with wave.open(data, "wb") as file:
        file.setnchannels(channels)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(samples.tobytes())
    return data.getvalue()


def convert(data: bytes, extension: str, **info: Any) -> str:
    return str(MarkItDown().convert(data, stream_info=StreamInfo(extension=extension, **info)).text_content)


class WebpageTest(unittest.TestCase):
    def text(self, html: str, url: str = "https://site.org/dir/page") -> str:
        return str(html_to_markdown(html, url).text_content)

    def test_blocks_and_inline(self) -> None:
        text = self.text(
            "<title>T</title><h2>Head <a href='#x' class='headerlink'>¶</a></h2>"
            "<p>A <b>bold </b>word, <a href='../a b'>link</a>.<br>next"
            "<ul><li>one<ol start=3><li>x<li>y</ol><li>two</ul>"
            "<pre class='language-py'>a\n  b</pre><blockquote><p>q</blockquote>"
        )
        self.assertEqual(
            text,
            "## Head\n\nA **bold** word, [link](https://site.org/a%20b).\nnext\n\n"
            "- one\n  3. x\n  4. y\n- two\n\n```py\na\n  b\n```\n\n> q",
        )

    def test_navigation_and_scripts_are_left_out(self) -> None:
        text = self.text(
            "<nav>Menu</nav><script>x()</script><p style='display: none'>no</p><p>yes</p><footer>foot</footer>"
        )
        self.assertEqual(text, "yes")
        self.assertEqual(self.text("<nav><p>only this</p></nav>"), "only this")

    def test_main_is_preferred_unless_it_is_empty(self) -> None:
        long = "word " * 60
        self.assertEqual(self.text(f"<div>around</div><main><p>{long}</p></main>"), long.strip())
        self.assertIn("around", self.text(f"<div>around {long}</div><main></main>"))

    def test_tables(self) -> None:
        self.assertEqual(
            self.text("<table><tr><th>a<th>b|c<tr><td colspan=2>1</table>"),
            "| a | b\\|c |\n| --- | --- |\n| 1 |  |",
        )
        layout = "<table><tr><td>side<td><table><tr><td>a<td>b</table></table>"
        self.assertEqual(self.text(layout), "side\n\n| a | b |\n| --- | --- |")

    def test_deep_and_broken_pages(self) -> None:
        self.assertIn("deep", self.text("<div>" * 20000 + "deep"))
        self.assertEqual(self.text("</p></div>a</b> c"), "a c")

    def test_charsets(self) -> None:
        for data, charset in (
            ("ä".encode(), None),
            ("ä".encode("latin-1"), "iso-8859-1"),
            (b"<meta charset='windows-1252'>" + "ä".encode("cp1252"), None),
            ("ä".encode("cp1252"), None),
            ("ä".encode("utf-16"), None),
        ):
            with self.subTest(data=data):
                self.assertEqual(convert(data, ".html", charset=charset), "ä")


class OfficeTest(unittest.TestCase):
    def test_docx(self) -> None:
        def paragraph(text: str, properties: str = "") -> str:
            return f"<w:p><w:pPr>{properties}</w:pPr>{text}</w:p>"

        def run(text: str, properties: str = "") -> str:
            return f"<w:r><w:rPr>{properties}</w:rPr><w:t>{text}</w:t></w:r>"

        item = '<w:numPr><w:ilvl w:val="{}"/><w:numId w:val="1"/></w:numPr>'
        body = (
            paragraph(run("Title"), '<w:pStyle w:val="berschrift1"/>')
            + paragraph(
                run("a ") + run("bo", "<w:b/>") + run("ld", "<w:b/>") + run(" off", '<w:b w:val="0"/>')
                + "<w:del><w:r><w:t>gone</w:t></w:r></w:del>"
                + f'<w:hyperlink r:id="r1">{run("site")}</w:hyperlink>'
            )
            + paragraph(run("one"), item.format(0))
            + paragraph(run("sub"), item.format(1))
            + paragraph(run("two"), '<w:pStyle w:val="L"/>')
            + f"<w:tbl><w:tr><w:tc>{paragraph(run('h'))}</w:tc></w:tr><w:tr><w:tc>{paragraph(run('v'))}</w:tc></w:tr></w:tbl>"
        )
        data = make_zip({
            "word/document.xml": f"<w:document {W} {R}><w:body>{body}</w:body></w:document>",
            "word/_rels/document.xml.rels": rels(("r1", "hyperlink", "https://site.org/")),
            "word/styles.xml": f'<w:styles {W}><w:style w:styleId="berschrift1"><w:name w:val="heading 1"/></w:style>'
            f'<w:style w:styleId="L"><w:name w:val="List"/><w:pPr>{item.format(0)}</w:pPr></w:style></w:styles>',
            "word/numbering.xml": f'<w:numbering {W}><w:abstractNum w:abstractNumId="0">'
            '<w:lvl w:ilvl="0"><w:numFmt w:val="decimal"/></w:lvl><w:lvl w:ilvl="1"><w:numFmt w:val="bullet"/></w:lvl>'
            '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>',
        })
        expected = (
            "# Title\n\na **bold** off[site](https://site.org/)\n\n1. one\n    - sub\n2. two\n\n"
            "| h |\n| --- |\n| v |"
        )
        self.assertEqual(convert(data, ".docx"), expected)
        # Found by its content as well.
        self.assertEqual(MarkItDown().convert(io.BytesIO(data)).text_content, expected)

    def test_xlsx(self) -> None:
        data = make_zip({
            "xl/workbook.xml": f'<workbook {S} {R}><sheets><sheet name="One" r:id="r1"/></sheets></workbook>',
            "xl/_rels/workbook.xml.rels": rels(("r1", "worksheet", "/xl/worksheets/s.xml")),
            "xl/sharedStrings.xml": f"<sst {S}><si><t>Name</t></si><si><r><t>a</t></r><r><t>b</t></r></si></sst>",
            "xl/styles.xml": f'<styleSheet {S}><cellXfs><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs></styleSheet>',
            "xl/worksheets/s.xml": f'<worksheet {S}><sheetData>'
            '<row><c r="A1" t="s"><v>0</v></c><c r="C1" t="inlineStr"><is><t>Day</t></is></c></row>'
            '<row><c r="A2" t="s"><v>1</v></c><c r="B2"><v>0.30000000000000004</v></c><c r="C2" s="1"><v>46384</v></c></row>'
            '<row><c r="XFD3"/></row></sheetData></worksheet>',
        })
        self.assertEqual(
            convert(data, ".xlsx"),
            "## One\n\n| Name |  | Day |\n| --- | --- | --- |\n| ab | 0.3 | 2026-12-28 |",
        )

    def test_epub_in_reading_order(self) -> None:
        data = make_zip({
            "META-INF/container.xml": '<container><rootfiles><rootfile full-path="b/x.opf"/></rootfiles></container>',
            "b/x.opf": '<package><metadata><title>Book</title></metadata><manifest><item id="1" href="1.html"/>'
            '<item id="2" href="a%20b.html"/></manifest><spine><itemref idref="2"/><itemref idref="1"/></spine></package>',
            "b/1.html": "<p>second</p>",
            "b/a b.html": "<p>first</p>",
        })
        self.assertEqual(convert(data, ".epub"), "# Book\n\nfirst\n\nsecond")

    def test_entities_and_broken_files_are_refused(self) -> None:
        bomb = '<!DOCTYPE x [<!ENTITY a "aaaa">]><x>&a;</x>'
        for data in (make_zip({"word/document.xml": bomb}), b"no archive"):
            with self.assertRaises(FileConversionException):
                convert(data, ".docx")


class PlainTest(unittest.TestCase):
    def test_kinds(self) -> None:
        self.assertEqual(convert(b"a;b\r\n1,5;2\r\n", ".csv"), "| a | b |\n| --- | --- |\n| 1,5 | 2 |")
        notebook = {"cells": [{"cell_type": "markdown", "source": ["# A"]}, {"cell_type": "code", "source": "1"}]}
        self.assertEqual(convert(json.dumps(notebook).encode(), ".ipynb"), "# A\n\n```python\n1\n```")
        self.assertEqual(MarkItDown().convert(b"text").text_content, "text")
        self.assertEqual(MarkItDown().convert(b"\x89PNG\r\n\x1a\n\0\0").text_content, "")
        with self.assertRaises(UnsupportedFormatException):
            MarkItDown().convert(b"\x7fELF\0\0")

    def test_integration_has_a_converter_without_the_package(self) -> None:
        names = [name for name in sys.modules if name.split(".")[0] == "markitdown" or "integration.markitdown" in name]
        with patch.dict(sys.modules):
            for name in names:
                del sys.modules[name]
            sys.modules["markitdown"] = None  # type: ignore[assignment]
            from g4f.integration.markitdown import MarkItDown as Fallback, is_lite

            self.assertTrue(is_lite)
            self.assertIs(Fallback, MarkItDown)

    def test_pdf_readers(self) -> None:
        def missing() -> Any:
            raise ImportError

        with patch.object(pdf, "READERS", (missing,)), self.assertRaises(MissingDependencyException):
            convert(b"%PDF-", ".pdf")
        with patch.object(pdf, "READERS", (missing, lambda: lambda data: ["one ", "", "two"])):
            self.assertEqual(convert(b"%PDF-", ".pdf"), "one\n\ntwo")
        with patch.object(pdf, "READERS", (lambda: lambda data: [""],)):
            with self.assertRaisesRegex(FileConversionException, "only images"):
                convert(b"%PDF-", ".pdf")


class SpeechTest(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            patch.dict(os.environ, {"G4F_SPEECH_ENGINE": "google"}),
            patch.object(speech.shutil, "which", lambda name: None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_wav_is_mixed_down(self) -> None:
        samples, rate = speech.load_samples(wav(array("h", [100, 300, -100, -300]), 44100, 2))
        self.assertEqual((list(samples), rate), ([200, -200], 44100))

    def test_long_recordings_are_cut_at_the_pause(self) -> None:
        rate = 8000
        samples = array("h", (int(9000 * math.sin(i / 3)) for i in range(60 * rate)))
        pause = slice(40 * rate, 40 * rate + rate // 2)
        samples[pause] = array("h", [0] * (rate // 2))
        parts = speech.split_samples(samples, rate)
        self.assertEqual(len(parts), 2)
        self.assertEqual(sum(map(len, parts)), len(samples))
        self.assertTrue(pause.start <= len(parts[0]) <= pause.stop)

        with patch.object(speech, "recognize_google", lambda part, *_: "first" if len(part) > 30 * rate else "second"):
            self.assertEqual(speech.transcribe(wav(samples, rate)), "first second")

    def test_request_and_answer(self) -> None:
        requests = []

        def urlopen(request: Any, timeout: float) -> Any:
            requests.append(request)
            return io.BytesIO(
                b'{"result":[]}\n{"result":[{"alternative":[{"transcript":"yes","confidence":0.9},'
                b'{"transcript":"no"}],"final":true}],"result_index":0}\n'
            )

        with patch.object(speech, "urlopen", urlopen):
            self.assertEqual(speech.transcribe(wav(array("h", [1, 2])), "de-DE"), "yes")
        self.assertIn("lang=de-DE", requests[0].full_url)
        self.assertEqual(requests[0].get_header("Content-type"), "audio/l16; rate=16000")
        self.assertEqual(requests[0].data, b"\1\0\2\0")

    def test_nothing_understood(self) -> None:
        with patch.object(speech, "recognize_google", lambda *_: ""):
            self.assertEqual(speech.transcribe(wav(array("h", [0]))), speech.NO_SPEECH)

    def test_missing_programs_and_switch(self) -> None:
        with self.assertRaisesRegex(MissingDependencyException, "ffmpeg"):
            speech.transcribe(b"ID3...")
        with patch.dict(os.environ, {"G4F_SPEECH_ENGINE": "none"}):
            with self.assertRaisesRegex(MissingDependencyException, "turned off"):
                speech.transcribe(wav(array("h", [0])))


class VideoTest(unittest.TestCase):
    def test_hosts(self) -> None:
        for url in ("https://youtu.be/x", "https://www.youtube.com/watch?v=x", "https://vimeo.com/1"):
            self.assertTrue(video.is_video_url(url), url)
        for url in ("https://notyoutube.com/", "https://site.org/?u=youtube.com", "http://[bad"):
            self.assertFalse(video.is_video_url(url), url)

    def test_choice_of_subtitles(self) -> None:
        info = {
            "language": "de",
            "subtitles": {"live_chat": [{"ext": "json"}], "fr": ["fr"]},
            "automatic_captions": {"en": ["auto en"], "de-orig": ["auto de"], "it": ["auto it"]},
        }
        self.assertEqual(video.choose_subtitles(info), ["auto de"])
        self.assertEqual(video.choose_subtitles(info, "it-IT"), ["auto it"])
        info["subtitles"] = {"de": ["de"], "en-GB": ["en"]}
        self.assertEqual(video.choose_subtitles(info), ["de"])
        self.assertEqual(video.choose_subtitles(info, "en"), ["en"])
        self.assertEqual(video.choose_subtitles({}), [])

    def test_formats_of_subtitles(self) -> None:
        vtt = "WEBVTT\n\n00:01 --> 00:02 align:start\nHello <c>you</c>\n\n00:02 --> 00:03\nHello you\nthere &amp; here\n"
        self.assertEqual(video.parse_subtitles(vtt, "vtt"), "Hello you there & here")
        self.assertEqual(video.parse_subtitles("1\r\n00:01 --> 00:02\r\nHi\r\n\r\n2\r\n00:02 --> 00:03\r\nyou\r\n", "srt"), "Hi you")
        self.assertEqual(video.parse_subtitles('{"events":[{"segs":[{"utf8":"a "},{"utf8":"b"}]},{}]}', "json3"), "a b")

    def convert(self, info: dict[str, Any], subtitles: bytes = b"") -> str:
        class YoutubeDL:
            def __init__(self, options: dict[str, Any]) -> None:
                self.options = options

            def __enter__(self) -> "YoutubeDL":
                return self

            def __exit__(self, *_: Any) -> None:
                pass

            def extract_info(self, url: str, download: bool) -> dict[str, Any]:
                if download:
                    with open(self.options["outtmpl"].replace("%(ext)s", "m4a"), "wb") as file:
                        file.write(b"sound")
                return info

            def urlopen(self, url: str) -> io.BytesIO:
                return io.BytesIO(subtitles)

        module: Any = types.ModuleType("yt_dlp")
        module.YoutubeDL = YoutubeDL
        module.utils = types.SimpleNamespace(YoutubeDLError=RuntimeError)
        with patch.dict(sys.modules, {"yt_dlp": module}), patch.object(
            video, "transcribe", lambda data, language: f"heard {data.decode()}"
        ):
            return str(MarkItDown().convert("https://youtu.be/x").text_content)

    def test_subtitles_then_sound(self) -> None:
        info: dict[str, Any] = {"title": "T", "duration": 65, "upload_date": "20260102"}
        self.assertEqual(
            self.convert(info),
            "# T\n\n- **Published:** 2026-01-02\n- **Duration:** 1:05\n- **URL:** https://youtu.be/x\n\n"
            "## Transcript\n\nheard sound",
        )
        info["subtitles"] = {"en": [{"ext": "vtt", "url": "u"}]}
        self.assertIn("## Transcript\n\nread", self.convert(info, b"WEBVTT\n\n1 --> 2\nread"))
        self.assertNotIn("Transcript", self.convert({"title": "T", "duration": 9**6}))

    def test_playlist(self) -> None:
        entries = [{"title": "A", "url": "https://youtu.be/a", "duration": 5}, None]
        self.assertEqual(self.convert({"title": "L", "entries": entries}), "# L\n\n- [A](https://youtu.be/a) (0:05)")


class SitesTest(unittest.TestCase):
    def convert(self, url: str, answers: dict[str, Any]) -> str:
        self.asked: list[str] = []

        def download(address: str, accept: Any = None, user_agent: str = "") -> tuple[bytes, StreamInfo]:
            self.assertNotIn("Mozilla", user_agent)
            self.asked.append(address)
            for part, answer in answers.items():
                if address.endswith(part):
                    return (answer if isinstance(answer, str) else json.dumps(answer)).encode(), StreamInfo()
            raise OSError("404")

        # patch.object on the module itself: the package exports a
        # download() function under the submodule's name, so the dotted
        # patch target traverses to the function on Python 3.10.
        download_module = importlib.import_module("g4f.tools.markitdown.download")
        with patch.object(download_module, "download", download):
            result = sites.site_to_markdown(url)
        return "" if result is None else str(result.text_content)

    def test_commit(self) -> None:
        patch_text = (
            "From abcdef1234 Mon Sep 17 00:00:00 2001\nFrom: Ann <ann@site.org>\nDate: Mon, 1 Jan 2026\n"
            "Subject: [PATCH] A long\n subject\n\nWhy.\n\n---\n a.py | 2 +-\n\ndiff --git a/a.py b/a.py\n-1\n+2\n"
        )
        for path in ("commit/abcdef1", "pull/5/commits/abcdef1"):
            text = self.convert(f"https://github.com/o/r/{path}", {"/o/r/commit/abcdef1.patch": patch_text})
            self.assertEqual(
                text,
                "# A long subject\n\n- **Commit:** abcdef1234\n- **Repository:** o/r\n- **Author:** Ann\n"
                "- **Date:** Mon, 1 Jan 2026\n\nWhy.\n\n```diff\ndiff --git a/a.py b/a.py\n-1\n+2\n```",
            )

    def test_pull_request_without_the_api(self) -> None:
        text = self.convert("https://github.com/o/r/pull/5/files", {"/o/r/pull/5.diff": "diff --git x"})
        self.assertEqual(
            text, "# Pull request (#5)\n\n- **Pull request:** o/r#5\n\n## Changes\n\n```diff\ndiff --git x\n```"
        )

    def test_issue_with_comments(self) -> None:
        issue = {
            "title": "Bug", "state": "closed", "state_reason": "completed", "user": None,
            "created_at": "2026-01-02T00:00:00Z", "labels": [{"name": "x"}], "comments": 1, "body": "Broken",
        }
        comment = {"user": {"login": "ann"}, "created_at": "2026-01-03T00:00:00Z", "body": "Fixed"}
        text = self.convert(
            "https://github.com/o/r/issues/7#issuecomment-1",
            {"/issues/7": issue, "/issues/7/comments?per_page=100": [comment]},
        )
        self.assertIn("# Bug (#7)", text)
        self.assertIn("- **State:** closed (completed)\n- **Author:** ghost", text)
        self.assertTrue(text.endswith("Broken\n\n## Comments\n\n### ann, 2026-01-03\n\nFixed"))

    def test_repository_release_and_folder(self) -> None:
        text = self.convert("https://github.com/o/r.git", {"/o/r/HEAD/README.md": "# Hi"})
        self.assertEqual(text, "# o/r\n\n---\n\n# Hi")
        release = {"tag_name": "v1", "assets": [{"name": "a.zip", "browser_download_url": "u", "size": 1234}]}
        for path, asked in (("latest", "/releases/latest"), ("tag/v1", "/releases/tags/v1")):
            text = self.convert(f"https://github.com/o/r/releases/{path}", {asked: release})
            self.assertIn("- [a.zip](u) (1,234 bytes)", text)
        items = [{"name": "b.py", "type": "file", "html_url": "f", "size": 5}, {"name": "z", "type": "dir", "html_url": "d"}]
        text = self.convert("https://github.com/o/r/tree/main/src", {"/contents/src?ref=main": items})
        self.assertTrue(text.endswith("- [z/](d)\n- [b.py](f) (5 bytes)"))

    def test_other_pages_are_loaded_normally(self) -> None:
        for url in (
            "https://github.com/", "https://github.com/features/copilot", "https://github.com/o/r/actions",
            "https://github.com/o/r/issues?q=bug", "https://github.com.evil.org/o/r",
            "https://en.wikipedia.org/wiki/Special:Random", "https://en.wikipedia.org/wiki/A?action=history",
            "https://site.org/", "http://[bad",
        ):
            self.assertEqual(self.convert(url, {}), "", url)
            self.assertEqual(self.asked, [], url)
        # The API is over its limit.
        self.assertEqual(self.convert("https://github.com/o/r/issues/7", {}), "")

    def test_wikipedia(self) -> None:
        extract = "Intro.\nMore.\n\n\n== One ==\nText\n\n\n=== Sub ===\n\n\n== Empty ==\n\n\n== References ==\n"
        page = {"query": {"pages": [{"title": "Käse Brot", "extract": extract}]}}
        text = self.convert("https://de.m.wikipedia.org/wiki/K%C3%A4se_Brot#One", {"titles=K%C3%A4se+Brot": page})
        self.assertEqual(
            text,
            "# Käse Brot\n\nIntro.\n\nMore.\n\n## One\n\nText\n\nSource: https://de.wikipedia.org/wiki/K%C3%A4se_Brot",
        )
        self.assertTrue(self.asked[0].startswith("https://de.wikipedia.org/w/api.php?"))
        self.assertEqual(self.convert("https://en.wikipedia.org/wiki/X", {"X": {"query": {"pages": [{"missing": True}]}}}), "")


class DownloadTest(unittest.TestCase):
    def setUp(self) -> None:
        class Site(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/moved":
                    self.send_response(302)
                    self.send_header("Location", "/dir/page.php")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=latin-1")
                self.end_headers()
                self.wfile.write("<title>T</title><p>ä <a href='x'>l</a>".encode("latin-1"))

            def log_message(self, *args: Any) -> None:
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Site)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        patcher = patch.dict(os.environ, {"NO_PROXY": "*", "no_proxy": "*"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_page_after_a_redirect(self) -> None:
        result = MarkItDown().convert_url(f"{self.base}/moved")
        self.assertEqual(result.title, "T")
        self.assertEqual(result.text_content, f"ä [l]({self.base}/dir/x)")

    def test_public_address_cannot_redirect_to_a_local_one(self) -> None:
        with patch("g4f.image.is_safe_url", lambda url: url.endswith("/moved")):
            with self.assertRaisesRegex(FileConversionException, "Blocked redirect"):
                MarkItDown().convert_url(f"{self.base}/moved")

    def test_addresses(self) -> None:
        with self.assertRaises(ValueError):
            MarkItDown().convert_url("file:///etc/passwd")
        self.assertEqual(
            markitdown.github_raw_url("https://github.com/a/b/blob/main/c/d.py#L1"),
            "https://raw.githubusercontent.com/a/b/main/c/d.py",
        )
        self.assertEqual(markitdown.github_raw_url("https://github.com/a/b"), "https://github.com/a/b")


if __name__ == "__main__":
    unittest.main()
