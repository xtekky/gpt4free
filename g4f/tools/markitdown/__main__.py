"""``python -m g4f.tools.markitdown <file or URL>``"""

from __future__ import annotations

import argparse
import sys

from . import MarkItDown, MarkItDownException


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m g4f.tools.markitdown", description="Convert files, web pages and videos to Markdown."
    )
    parser.add_argument("source", nargs="+", help="file or URL")
    parser.add_argument("-l", "--language", help='language of the speech, like "de-DE" (default: en-US)')
    args = parser.parse_args()
    status = 0
    for source in args.source:
        try:
            print(MarkItDown().convert(source, recognition_language=args.language).text_content)
        except (MarkItDownException, OSError) as e:
            print(f"{source}: {e}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
