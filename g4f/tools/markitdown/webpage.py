"""HTML to Markdown with the standard library only."""

from __future__ import annotations

import codecs
import re
from html.parser import HTMLParser
from typing import Iterator, Optional, Union
from urllib.parse import urljoin

from .base import DocumentConverterResult, markdown_table

VOID = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
SKIP = frozenset(
    "script style noscript template svg canvas iframe object head button select "
    "textarea input dialog title".split()
)
# Navigation around the text; dropped unless it is all there is.
CHROME = frozenset(("nav", "footer", "aside"))
# The same without a tag of its own (Wikipedia, Sphinx).
CHROME_CLASSES = frozenset("navbox mw-editsection mw-jump-link vector-dropdown headerlink".split())
BLOCK = frozenset(
    "address article aside blockquote body center dd details div dl dt fieldset figcaption "
    "figure footer form h1 h2 h3 h4 h5 h6 header hr html li main nav ol p pre "
    "section summary table tbody td tfoot th thead tr ul".split()
)
# A new one of these ends an open one, up to the given container.
CLOSES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "li": (frozenset(("li",)), frozenset(("ul", "ol"))),
    "dt": (frozenset(("dt", "dd")), frozenset(("dl",))),
    "dd": (frozenset(("dt", "dd")), frozenset(("dl",))),
    "tr": (frozenset(("tr",)), frozenset(("table",))),
    "td": (frozenset(("td", "th")), frozenset(("tr", "table"))),
    "th": (frozenset(("td", "th")), frozenset(("tr", "table"))),
    "option": (frozenset(("option",)), frozenset(("select",))),
}
# Rendering is recursive; deeper elements become siblings.
MAX_DEPTH = 150


class Node:
    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: Optional[dict[str, str]] = None) -> None:
        self.tag = tag
        self.attrs = attrs or {}
        self.children: list[Union[Node, str]] = []

    def walk(self) -> Iterator[Node]:
        for child in self.children:
            if isinstance(child, Node):
                yield child
                yield from child.walk()

    def find(self, *tags: str) -> Optional[Node]:
        return next((node for node in self.walk() if node.tag in tags), None)

    def text(self) -> str:
        return "".join(
            child if isinstance(child, str) else child.text()
            for child in self.children
            if isinstance(child, str) or child.tag not in SKIP
        )


class TreeParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("document")
        self.stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        if tag in CLOSES:
            ends, limits = CLOSES[tag]
            for index in range(len(self.stack) - 1, 0, -1):
                open_tag = self.stack[index].tag
                if open_tag in ends:
                    del self.stack[index:]
                    break
                if open_tag in limits:
                    break
        elif tag in BLOCK and self.stack[-1].tag == "p":
            self.stack.pop()
        node = Node(tag, {name: value or "" for name, value in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID and len(self.stack) < MAX_DEPTH:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        # "<div/>" opens a div in HTML; only void elements end here.
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return
            if self.stack[index].tag in ("table", "body") and tag not in ("table", "body", "html"):
                return

    def handle_data(self, data: str) -> None:
        self.stack[-1].children.append(data)


def decode_html(data: bytes, charset: Optional[str] = None) -> str:
    """Decode a page: byte order mark, HTTP header, <meta>, UTF-8, Windows-1252."""
    if data.startswith(codecs.BOM_UTF8):
        return data.decode("utf-8-sig", "replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", "replace")
    found = re.search(rb"<meta[^>]+charset\s*=\s*[\"']?\s*([\w.:-]+)", data[:4096], re.I)
    for name in (charset, found.group(1).decode("ascii", "replace") if found else None, "utf-8"):
        if name:
            try:
                return data.decode(name)
            except (LookupError, UnicodeDecodeError):
                continue
    return data.decode("cp1252", "replace")


class Renderer:
    def __init__(self, base_url: Optional[str], skip: frozenset[str]) -> None:
        self.base_url = base_url
        self.skip = skip

    def hidden(self, node: Node) -> bool:
        return (
            node.tag in self.skip
            or "hidden" in node.attrs
            or node.attrs.get("aria-hidden") == "true"
            or "nav" in self.skip
            and (
                node.attrs.get("role") == "navigation"
                or not CHROME_CLASSES.isdisjoint(node.attrs.get("class", "").split())
            )
            or "display:none" in node.attrs.get("style", "").replace(" ", "").lower()
        )

    def link(self, address: str) -> str:
        address = address.strip()
        if self.base_url:
            try:
                address = urljoin(self.base_url, address)
            except ValueError:
                pass
        return address.replace(" ", "%20").replace("(", "%28").replace(")", "%29")

    def inline(self, node: Node) -> str:
        """The content of a node on one line (``<br>`` starts a new one)."""
        text = ""
        for child in node.children:
            part = self.inline_child(child)
            # Tags and menus: links that only styles keep apart.
            text += f" {part}" if part.startswith("[") and text.endswith(")") else part
        return re.sub(r" *\n *", "\n", re.sub(r"[ \t]+", " ", text))

    def inline_child(self, child: Union[Node, str]) -> str:
        if isinstance(child, str):
            return re.sub(r"\s+", " ", child)
        if self.hidden(child):
            return ""
        tag = child.tag
        if tag == "br":
            return "\n"
        if tag == "img":
            source = child.attrs.get("src") or child.attrs.get("data-src", "")
            alt = " ".join(child.attrs.get("alt", "").split())
            if not source or source.startswith("data:"):
                return alt
            return f"![{alt}]({self.link(source)})" if alt else ""
        if tag in ("code", "kbd", "samp", "tt"):
            text = " ".join(child.text().split())
            fence = "``" if "`" in text else "`"
            return f"{fence}{text}{fence}" if text else ""
        text = self.inline(child)
        if tag == "a":
            href = child.attrs.get("href", "")
            label = " ".join(text.split())
            if not label or not href or href.startswith(("#", "javascript:", "data:")):
                return text
            return f"{self.edge(text, 0)}[{label}]({self.link(href)}){self.edge(text, -1)}"
        marker = {"b": "**", "strong": "**", "i": "*", "em": "*", "del": "~~", "s": "~~"}.get(tag)
        if marker and text.strip() and "\n" not in text.strip():
            return f"{self.edge(text, 0)}{marker}{text.strip()}{marker}{self.edge(text, -1)}"
        return f" {text} " if tag in BLOCK else text

    @staticmethod
    def edge(text: str, index: int) -> str:
        """The space a marker must stay outside of."""
        return " " if text and text[index].isspace() else ""

    def blocks(self, node: Node) -> list[str]:
        """The content of a node as Markdown blocks."""
        result: list[str] = []
        line = Node("span")

        def end_line() -> None:
            if line.children:
                text = self.inline(line).strip()
                if text:
                    result.append(text)
                line.children = []

        for child in node.children:
            if isinstance(child, str):
                line.children.append(child)
            elif self.hidden(child):
                continue
            elif child.tag in BLOCK or child.find(*BLOCK):
                end_line()
                result.extend(self.block(child))
            else:
                line.children.append(child)
        end_line()
        return result

    def block(self, node: Node) -> list[str]:
        tag = node.tag
        if re.fullmatch(r"h[1-6]", tag):
            text = " ".join(self.inline(node).split())
            return [f"{'#' * int(tag[1])} {text}"] if text else []
        if tag == "hr":
            return ["---"]
        if tag == "pre":
            return self.code(node)
        if tag in ("ul", "ol"):
            text = self.items(node)
            return [text] if text else []
        if tag == "table":
            return self.table(node)
        if tag == "blockquote":
            text = "\n\n".join(self.blocks(node))
            return ["\n".join(f"> {line}".rstrip() for line in text.split("\n"))] if text else []
        if tag == "dt":
            text = " ".join(self.inline(node).split())
            return [f"**{text}**"] if text else []
        return self.blocks(node)

    @staticmethod
    def code(node: Node) -> list[str]:
        text = "".join(
            "\n" if isinstance(child, Node) and child.tag == "br"
            else child if isinstance(child, str)
            else child.text()
            for child in node.children
        ).strip("\n")
        if not text.strip():
            return []
        language = ""
        for element in [node, *node.walk()]:
            found = re.search(r"\b(?:language|lang|highlight-source)-([\w+#-]+)", element.attrs.get("class", ""))
            if found:
                language = found.group(1)
                break
        fence = "```"
        while fence in text:
            fence += "`"
        return [f"{fence}{language}\n{text}\n{fence}"]

    def items(self, node: Node) -> str:
        lines = []
        start = node.attrs.get("start", "")
        number = int(start) if start.isdecimal() else 1
        for child in node.children:
            if not isinstance(child, Node) or self.hidden(child):
                continue
            blocks = self.block(child) if child.tag in ("ul", "ol") else self.blocks(child)
            if not blocks:
                continue
            marker = f"{number}. " if node.tag == "ol" else "- "
            number += 1
            indent = " " * len(marker)
            lines.append(marker + "\n".join(blocks).replace("\n", f"\n{indent}"))
        return "\n".join(lines)

    def table(self, node: Node) -> list[str]:
        rows: list[list[Node]] = []
        nested = False

        def collect(parent: Node) -> None:
            nonlocal nested
            for child in parent.children:
                if not isinstance(child, Node) or self.hidden(child):
                    continue
                if child.tag == "tr":
                    cells = [
                        cell
                        for cell in child.children
                        if isinstance(cell, Node) and cell.tag in ("td", "th") and not self.hidden(cell)
                    ]
                    nested = nested or any(cell.find("table") for cell in cells)
                    rows.append(cells)
                elif child.tag != "table":
                    collect(child)

        collect(node)
        # A table around other tables, or of one column, is page layout.
        if nested or all(len(row) < 2 for row in rows):
            return [block for row in rows for cell in row for block in self.blocks(cell)]
        lines = []
        for row in rows:
            line: list[str] = []
            for cell in row:
                line.append(" ".join(self.blocks(cell)))
                span = cell.attrs.get("colspan", "")
                if span.isdecimal():
                    line.extend([""] * (min(int(span), 50) - 1))
            lines.append(line)
        text = markdown_table(lines)
        return [text] if text else []


def html_to_markdown(html: str, url: Optional[str] = None) -> DocumentConverterResult:
    """Convert a page. Navigation is left out and links are made absolute."""
    parser = TreeParser()
    parser.feed(html)
    parser.close()
    root = parser.root
    title_node = root.find("title")
    title = " ".join(title_node.text().split()) if title_node else ""
    base = root.find("base")
    if base and base.attrs.get("href"):
        url = urljoin(url or "", base.attrs["href"])
    body = root.find("body") or root

    page = Renderer(url, SKIP | CHROME)
    text = "\n\n".join(page.blocks(body))
    articles = [node for node in body.walk() if node.tag == "article"]
    main = next(
        (node for node in body.walk() if node.tag == "main" or node.attrs.get("role") == "main"),
        articles[0] if len(articles) == 1 else None,
    )
    if main:
        main_text = "\n\n".join(page.blocks(main))
        # Some pages have an empty or tiny <main> that scripts fill.
        if len(main_text) >= max(200, len(text) // 10):
            text = main_text
    if not text.strip():
        text = "\n\n".join(Renderer(url, SKIP).blocks(body))
    if not text.strip():
        # A page made by scripts: its description is better than nothing.
        for node in root.walk():
            if node.tag == "meta" and "description" in (
                node.attrs.get("name"), node.attrs.get("property", "").replace("og:", "")
            ):
                text = node.attrs.get("content", "")
                break
    return DocumentConverterResult(text, title or None)
