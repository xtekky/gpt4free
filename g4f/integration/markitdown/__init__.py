"""MarkItDown for g4f: Microsoft's package with our converters, or the lite
version from :mod:`g4f.tools.markitdown` where it is not installed."""

try:
    from ._full import MarkItDown as MarkItDown, StreamInfo as StreamInfo

    is_lite = False
except ImportError:
    from ...tools.markitdown import (  # type: ignore[assignment]
        MarkItDown as MarkItDown,
        StreamInfo as StreamInfo,
    )

    is_lite = True
