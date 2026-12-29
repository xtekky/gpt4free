"""Types shared by the converters of this package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


class MarkItDownException(Exception):
    """Base error of the package."""


class UnsupportedFormatException(MarkItDownException):
    """No converter knows this kind of file."""


class FileConversionException(MarkItDownException):
    """The file is of a known kind but cannot be read."""


class MissingDependencyException(MarkItDownException):
    """An optional package or program is needed for this file."""


@dataclass(frozen=True)
class StreamInfo:
    """What is known about a file. Same fields as in Microsoft's markitdown."""

    mimetype: Optional[str] = None
    extension: Optional[str] = None
    charset: Optional[str] = None
    filename: Optional[str] = None
    local_path: Optional[str] = None
    url: Optional[str] = None


@dataclass
class DocumentConverterResult:
    # Any: the full MarkItDown may put a coroutine here (image captions).
    text_content: Any = ""
    title: Optional[str] = field(default=None)

    @property
    def markdown(self) -> Any:
        return self.text_content

    def __str__(self) -> str:
        return str(self.text_content)


def markdown_table(rows: list[list[str]]) -> str:
    """A Markdown table whose first row is the header."""
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)

    def line(row: list[str]) -> str:
        cells = [
            " ".join(cell.split()).replace("|", "\\|")
            for cell in row + [""] * (width - len(row))
        ]
        return f"| {' | '.join(cells)} |"

    return "\n".join([line(rows[0]), "|" + " --- |" * width, *map(line, rows[1:])])
