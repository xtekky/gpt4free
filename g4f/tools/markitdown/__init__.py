"""MarkItDown lite: files and web pages to Markdown without heavy packages.

A small stand-in for Microsoft's ``markitdown`` with the same interface for
what g4f uses of it. :mod:`g4f.integration.markitdown` takes it when the full
package is not installed. One module per tool, each usable on its own:

========================  ==========================================  ==============
module                    converts                                    needs
========================  ==========================================  ==============
:mod:`.webpage`           HTML                                        --
:mod:`.office`            docx, xlsx, pptx, odt, ods, odp, epub       --
:mod:`.pdf`               PDF                                         pypdf
:mod:`.speech`            audio and video files (transcript)          ffmpeg, not for WAV
:mod:`.sites`             GitHub and Wikipedia addresses              --
:mod:`.video`             YouTube and other video pages (transcript)  yt-dlp
========================  ==========================================  ==============

Example::

    from g4f.tools.markitdown import MarkItDown

    print(MarkItDown().convert("report.docx").text_content)
    print(MarkItDown().convert("https://example.com").text_content)

or ``python -m g4f.tools.markitdown <file or URL>``.
"""

from __future__ import annotations

import csv
import io
import json
import mimetypes
import os
import re
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

from .base import (
    DocumentConverterResult,
    FileConversionException,
    MarkItDownException,
    MissingDependencyException,
    StreamInfo,
    UnsupportedFormatException,
    markdown_table,
)
from .download import download
from .office import CONVERTERS as OFFICE_CONVERTERS
from .pdf import pdf_to_markdown
from .sites import github_raw_url, site_to_markdown
from .speech import AUDIO_EXTENSIONS, transcribe
from .video import is_video_url, is_youtube_url, video_to_markdown
from .webpage import decode_html, html_to_markdown

__all__ = [
    "DocumentConverterResult",
    "FileConversionException",
    "MarkItDown",
    "MarkItDownException",
    "MissingDependencyException",
    "StreamInfo",
    "UnsupportedFormatException",
    "github_raw_url",
    "html_to_markdown",
    "pdf_to_markdown",
    "site_to_markdown",
    "transcribe",
    "video_to_markdown",
]

HTML_EXTENSIONS = (".html", ".htm", ".xhtml")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff", ".ico", ".avif", ".heic")

# Types the mimetypes module does not know everywhere, or names differently.
EXTENSIONS = {
    "text/html": ".html",
    "application/xhtml+xml": ".html",
    "application/pdf": ".pdf",
    "application/epub+zip": ".epub",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.oasis.opendocument.text": ".odt",
    "application/vnd.oasis.opendocument.spreadsheet": ".ods",
    "application/vnd.oasis.opendocument.presentation": ".odp",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "text/plain": ".txt",
    "text/markdown": ".md",
    "audio/mpeg": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
}


def guess_extension(data: bytes) -> Optional[str]:
    """The kind of a file by its content."""
    head = data[:16]
    if data[:1024].lstrip().startswith(b"%PDF-"):
        return ".pdf"
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = set(archive.namelist())
                kind = archive.read("mimetype")[:100].decode("ascii", "replace").strip() if "mimetype" in names else ""
        except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError):
            return None
        for name, extension in (
            ("word/document.xml", ".docx"), ("xl/workbook.xml", ".xlsx"), ("ppt/presentation.xml", ".pptx")
        ):
            if name in names:
                return extension
        return EXTENSIONS.get(kind)
    if head.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8")) or head[8:12] == b"WEBP":
        return ".png"
    if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
        return ".wav"
    if head.startswith((b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
        return ".mp3"
    if head.startswith(b"OggS"):
        return ".ogg"
    if head.startswith(b"fLaC"):
        return ".flac"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if head[4:8] == b"ftyp":
        return ".mp4"
    start = data[:1024].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if start.startswith((b"<!doctype html", b"<html")):
        return ".html"
    return None


def _notebook(text: str) -> str:
    notebook = json.loads(text)
    language = notebook.get("metadata", {}).get("kernelspec", {}).get("language", "python")
    parts = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        source = (source if isinstance(source, str) else "".join(source)).strip()
        if source:
            parts.append(f"```{language}\n{source}\n```" if cell.get("cell_type") == "code" else source)
    return "\n\n".join(parts)


def _table(text: str, extension: str) -> str:
    delimiter = "\t"
    if extension == ".csv":
        # Excel writes ";" where the decimal sign is a comma.
        first = text.partition("\n")[0]
        delimiter = max(",;\t", key=first.count)
    return markdown_table(list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)))


class MarkItDown:
    """Same calls as Microsoft's ``MarkItDown``; its options are ignored."""

    def __init__(self, **kwargs: Any) -> None:
        pass

    def convert(
        self,
        source: Union[str, os.PathLike[str], bytes, BinaryIO],
        *,
        stream_info: Optional[StreamInfo] = None,
        **kwargs: Any,
    ) -> DocumentConverterResult:
        """Convert a path, an address, bytes or a binary file object."""
        if isinstance(source, str) and re.match(r"https?://", source, re.I):
            return self.convert_url(source, stream_info=stream_info, **kwargs)
        if isinstance(source, (str, os.PathLike)):
            return self.convert_local(source, stream_info=stream_info, **kwargs)
        if isinstance(source, bytes):
            return self._convert(source, stream_info or StreamInfo(), **kwargs)
        return self.convert_stream(source, stream_info=stream_info, **kwargs)

    def convert_local(
        self, path: Union[str, os.PathLike[str]], *, stream_info: Optional[StreamInfo] = None, **kwargs: Any
    ) -> DocumentConverterResult:
        path = Path(path)
        info = stream_info or StreamInfo()
        return self._convert(path.read_bytes(), replace(info, filename=info.filename or path.name), **kwargs)

    def convert_stream(
        self, stream: BinaryIO, *, stream_info: Optional[StreamInfo] = None, **kwargs: Any
    ) -> DocumentConverterResult:
        data = stream.read()
        if not isinstance(data, bytes):
            raise TypeError("The stream must be opened in binary mode")
        return self._convert(data, stream_info or StreamInfo(), **kwargs)

    def convert_url(
        self, url: str, *, stream_info: Optional[StreamInfo] = None, **kwargs: Any
    ) -> DocumentConverterResult:
        """Load an address and convert what is there, videos with their transcript.

        The caller decides whether *url* may be a local address; a public one
        may not redirect to a local one.
        """
        if not isinstance(url, str) or not re.match(r"https?://", url, re.I):
            raise ValueError("url must start with http:// or https://")
        if stream_info is None and (page := site_to_markdown(url)):
            return page
        if is_video_url(url):
            try:
                return video_to_markdown(url, kwargs.get("recognition_language"))
            except MarkItDownException:
                # A YouTube page has no text without its scripts; others may.
                if is_youtube_url(url):
                    raise
        data, info = download(github_raw_url(url))
        if stream_info is not None:
            info = replace(info, **{key: value for key, value in vars(stream_info).items() if value})
        return self._convert(data, info, **kwargs)

    @staticmethod
    def _extension(data: bytes, info: StreamInfo) -> str:
        if info.extension:
            return f".{info.extension.lower().lstrip('.')}"
        mimetype = (info.mimetype or "").partition(";")[0].strip().lower()
        by_name = os.path.splitext(info.filename or "")[1].lower()
        by_type = EXTENSIONS.get(mimetype, "")
        # "page.php" is HTML, but servers send source files as text/plain and
        # downloads as application/octet-stream.
        if by_type and by_type != ".txt":
            return by_type
        known = by_name in (*OFFICE_CONVERTERS, *AUDIO_EXTENSIONS, *HTML_EXTENSIONS, *IMAGE_EXTENSIONS, ".pdf")
        if known or by_name in (".csv", ".tsv", ".ipynb"):
            return by_name
        return guess_extension(data) or by_type or mimetypes.guess_extension(mimetype) or by_name

    def _convert(self, data: bytes, info: StreamInfo, **kwargs: Any) -> DocumentConverterResult:
        extension = self._extension(data, info)
        language = kwargs.get("recognition_language")
        try:
            if extension in HTML_EXTENSIONS:
                result = html_to_markdown(decode_html(data, info.charset), info.url)
            elif extension == ".pdf":
                result = DocumentConverterResult(pdf_to_markdown(data))
            elif extension in OFFICE_CONVERTERS:
                result = DocumentConverterResult(OFFICE_CONVERTERS[extension](data))
            elif extension in AUDIO_EXTENSIONS:
                result = DocumentConverterResult(transcribe(data, language))
            elif extension in IMAGE_EXTENSIONS or (info.mimetype or "").startswith("image/"):
                # Nothing to read, as in the full version without a model.
                result = DocumentConverterResult("")
            else:
                result = DocumentConverterResult(self._plain(data, extension, info.charset))
        except MarkItDownException:
            raise
        except Exception as e:
            raise FileConversionException(
                f"Cannot convert the {extension or 'unknown'} file: {type(e).__name__}: {e}"
            ) from e
        text = "\n".join(line.rstrip() for line in re.split(r"\r?\n", str(result.text_content)))
        result.text_content = re.sub(r"\n{3,}", "\n\n", text).strip()
        return result

    @staticmethod
    def _plain(data: bytes, extension: str, charset: Optional[str]) -> str:
        if b"\0" in data[:8192] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise UnsupportedFormatException(f"Files of this kind are not supported: {extension or 'unknown'}")
        text = decode_html(data, charset)
        if extension == ".ipynb":
            return _notebook(text)
        if extension in (".csv", ".tsv"):
            return _table(text, extension)
        return text
