"""Word, Excel, PowerPoint, OpenDocument and EPUB files to Markdown.

They are all ZIP archives with XML inside, so the standard library is enough.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from datetime import datetime, timedelta
from io import BytesIO
from typing import Callable, Iterator, Optional
from urllib.parse import unquote
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

from .base import FileConversionException, markdown_table
from .webpage import decode_html, html_to_markdown

# One part unpacked; a small archive can hold gigabytes of zeros.
MAX_PART_SIZE = 100 * 1024 * 1024
# Spreadsheets with formatting down to the last possible row or column.
MAX_COLUMNS = 1000


def local(element: Element) -> str:
    """The tag without its namespace (Office has a second, "strict" set of them)."""
    return element.tag.rpartition("}")[2] if isinstance(element.tag, str) else ""


def attr(element: Optional[Element], name: str) -> Optional[str]:
    if element is not None:
        for key, value in element.attrib.items():
            if key.rpartition("}")[2] == name:
                return value
    return None


def children(element: Optional[Element], name: str) -> Iterator[Element]:
    return (child for child in (element if element is not None else ()) if local(child) == name)


def child(element: Optional[Element], *path: str) -> Optional[Element]:
    for name in path:
        element = next(children(element, name), None)
    return element


def descendants(element: Element, name: str) -> Iterator[Element]:
    return (node for node in element.iter() if local(node) == name)


class Archive:
    def __init__(self, data: bytes) -> None:
        try:
            self.zip = zipfile.ZipFile(BytesIO(data))
        except zipfile.BadZipFile as e:
            raise FileConversionException("Not a valid document (or it has a password)") from e
        self.names = set(self.zip.namelist())

    def read(self, name: str) -> bytes:
        info = self.zip.getinfo(name)
        if info.file_size > MAX_PART_SIZE:
            raise FileConversionException(f"{name} is too large")
        return self.zip.read(info)

    def xml(self, name: str) -> Optional[Element]:
        if name not in self.names:
            return None
        data = self.read(name)
        if b"<!ENTITY" in data:
            raise FileConversionException(f"{name} defines XML entities")
        return ElementTree.fromstring(data)

    def relations(self, name: str) -> dict[str, tuple[str, str]]:
        """Id -> (type, target) of the links from one part to others."""
        folder, filename = posixpath.split(name)
        root = self.xml(f"{folder}/_rels/{filename}.rels")
        result = {}
        for item in root if root is not None else ():
            target = item.get("Target", "")
            if item.get("TargetMode") != "External":
                target = posixpath.normpath(posixpath.join("/", folder, target)).lstrip("/")
            result[item.get("Id", "")] = (item.get("Type", "").rpartition("/")[2], target)
        return result


def mark(text: str, bold: bool, italic: bool) -> str:
    marker = "*" * (2 * bold + italic)
    core = text.strip()
    if not marker or not core or "\n" in core:
        return text
    start = text.index(core)
    return f"{text[:start]}{marker}{core}{marker}{text[start + len(core):]}"


# -- Word ---------------------------------------------------------------


def docx_to_markdown(data: bytes) -> str:
    archive = Archive(data)
    name = "word/document.xml"
    root = archive.xml(name)
    body = child(root, "body")
    if body is None:
        raise FileConversionException("Not a Word document")
    relations = archive.relations(name)

    # Heading styles have translated ids; their names and levels do not.
    headings: dict[str, int] = {}
    list_styles: dict[str, Element] = {}
    styles = archive.xml("word/styles.xml")
    for style in children(styles, "style"):
        title = (attr(child(style, "name"), "val") or "").lower()
        found = re.fullmatch(r"heading (\d)", title)
        level = 1 if title == "title" else int(found.group(1)) if found else 0
        if level:
            headings[attr(style, "styleId") or ""] = min(level, 6)
        in_style = child(style, "pPr", "numPr")
        if in_style is not None:
            list_styles[attr(style, "styleId") or ""] = in_style

    formats: dict[tuple[str, str], str] = {}
    numbering = archive.xml("word/numbering.xml")
    abstract = {
        attr(item, "abstractNumId"): item for item in children(numbering, "abstractNum")
    }
    for item in children(numbering, "num"):
        kind = abstract.get(attr(child(item, "abstractNumId"), "val"))
        for level_node in children(kind, "lvl"):
            formats[attr(item, "numId") or "", attr(level_node, "ilvl") or "0"] = (
                attr(child(level_node, "numFmt"), "val") or "bullet"
            )

    def is_on(properties: Optional[Element], name: str) -> bool:
        node = child(properties, name)
        return node is not None and attr(node, "val") not in ("0", "false", "none")

    def inline(parent: Element, plain: bool = False) -> str:
        parts: list[tuple[str, bool, bool]] = []
        for node in parent:
            tag = local(node)
            if tag == "r":
                properties = child(node, "rPr")
                if is_on(properties, "vanish"):
                    continue
                text = "".join(
                    piece.text or "" if local(piece) == "t"
                    else "\t" if local(piece) == "tab"
                    else "\n" if local(piece) in ("br", "cr")
                    else "-" if local(piece) == "noBreakHyphen"
                    else ""
                    for piece in node
                )
                bold = not plain and is_on(properties, "b")
                italic = not plain and is_on(properties, "i")
            elif tag == "hyperlink":
                text = inline(node, plain)
                target = relations.get(attr(node, "id") or "", ("", ""))[1]
                if text.strip() and re.match(r"(https?|mailto):", target):
                    text = f"[{text.strip()}]({target})"
                bold = italic = False
            elif tag in ("ins", "smartTag", "fldSimple", "sdt", "sdtContent"):
                text, bold, italic = inline(node, plain), False, False
            elif tag in ("oMath", "oMathPara"):
                text = "".join(piece.text or "" for piece in descendants(node, "t"))
                bold = italic = False
            else:
                # Includes "del": text removed with tracked changes.
                continue
            # Word splits a sentence into many runs of the same format.
            if parts and parts[-1][1:] == (bold, italic):
                parts[-1] = (parts[-1][0] + text, bold, italic)
            else:
                parts.append((text, bold, italic))
        return "".join(mark(*part) for part in parts)

    counters: dict[tuple[str, int], int] = {}

    def blocks(parent: Element) -> Iterator[tuple[str, bool]]:
        """(Markdown, is a list item)"""
        for node in parent:
            tag = local(node)
            if tag == "p":
                properties = child(node, "pPr")
                style_id = attr(child(properties, "pStyle"), "val") or ""
                level = headings.get(style_id, 0)
                text = inline(node, plain=bool(level)).strip()
                if not text:
                    continue
                numbered = child(properties, "numPr")
                if numbered is None:
                    numbered = list_styles.get(style_id)
                number = attr(child(numbered, "numId"), "val")
                if level:
                    yield f"{'#' * level} {' '.join(text.split())}", False
                elif number and number != "0":
                    depth_text = attr(child(numbered, "ilvl"), "val") or "0"
                    depth = int(depth_text) if depth_text.isdecimal() else 0
                    for key in [key for key in counters if key[0] == number and key[1] > depth]:
                        del counters[key]
                    counters[number, depth] = counters.get((number, depth), 0) + 1
                    bullet = formats.get((number, depth_text), "bullet") in ("bullet", "none")
                    marker = "-" if bullet else f"{counters[number, depth]}."
                    yield f"{'    ' * depth}{marker} {text}", True
                else:
                    yield text, False
            elif tag == "tbl":
                yield markdown_table(
                    [
                        [
                            " ".join(text for text, _ in blocks(cell))
                            for cell in children(row, "tc")
                        ]
                        for row in children(node, "tr")
                    ]
                ), False
            elif tag in ("sdt", "sdtContent", "ins", "customXml"):
                yield from blocks(node)

    return join_blocks(blocks(body))


def join_blocks(blocks: Iterator[tuple[str, bool]]) -> str:
    """Items of a list stay together, other blocks get an empty line."""
    result = ""
    previous = False
    for text, is_item in blocks:
        if not text:
            continue
        if result:
            result += "\n" if previous and is_item else "\n\n"
        result += text
        previous = is_item
    return result


# -- Excel --------------------------------------------------------------


def column_index(reference: str) -> int:
    index = 0
    for letter in re.sub(r"[^A-Z]", "", reference.upper()):
        index = index * 26 + ord(letter) - 64
    return index - 1


def is_date_format(code: str) -> bool:
    code = re.sub(r'"[^"]*"|\\.|\[(?!h+\]|m+\]|s+\])[^\]]*\]|_.', "", code.lower())
    return bool(re.search(r"[ymdhs]", code)) and "general" not in code


def excel_date(value: str, epoch: datetime) -> str:
    try:
        number = float(value)
        moment = epoch + timedelta(seconds=round(number * 86400))
    except (ValueError, OverflowError):
        return value
    if 0 <= number < 1:
        return moment.strftime("%H:%M:%S")
    return moment.strftime("%Y-%m-%d" if number.is_integer() else "%Y-%m-%d %H:%M:%S")


def xlsx_to_markdown(data: bytes) -> str:
    archive = Archive(data)
    name = "xl/workbook.xml"
    workbook = archive.xml(name)
    if workbook is None:
        raise FileConversionException("Not an Excel workbook")
    relations = archive.relations(name)

    def text_of(item: Element) -> str:
        # Without <rPh>, the pronunciation of Japanese text.
        return "".join(
            node.text or ""
            for part in item
            for node in ([part] if local(part) == "t" else children(part, "t") if local(part) == "r" else ())
        )

    strings = [text_of(item) for item in children(archive.xml("xl/sharedStrings.xml"), "si")]
    styles = archive.xml("xl/styles.xml")
    codes = {
        item.get("numFmtId"): item.get("formatCode", "")
        for item in children(child(styles, "numFmts"), "numFmt")
    }
    builtin = {str(number) for number in (*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59))}
    dates = [
        item.get("numFmtId") in builtin or is_date_format(codes.get(item.get("numFmtId"), ""))
        for item in children(child(styles, "cellXfs"), "xf")
    ]
    since_1904 = attr(child(workbook, "workbookPr"), "date1904") in ("1", "true")
    epoch = datetime(1904, 1, 1) if since_1904 else datetime(1899, 12, 30)

    def value_of(cell: Element) -> str:
        kind = cell.get("t", "n")
        if kind == "inlineStr":
            inline = child(cell, "is")
            return text_of(inline) if inline is not None else ""
        node = child(cell, "v")
        value = (node.text or "") if node is not None else ""
        if kind == "s":
            return strings[int(value)] if value.isdecimal() and int(value) < len(strings) else ""
        if kind == "b":
            return "TRUE" if value == "1" else "FALSE"
        if kind == "n" and value:
            style = cell.get("s", "0")
            if style.isdecimal() and int(style) < len(dates) and dates[int(style)]:
                return excel_date(value, epoch)
            if re.fullmatch(r"-?\d+\.\d{10,}(E-?\d+)?", value):
                # 0.1 + 0.2 is stored as 0.30000000000000004.
                return f"{float(value):.15g}"
        return value

    sheets = []
    for sheet in children(child(workbook, "sheets"), "sheet"):
        root = archive.xml(relations.get(attr(sheet, "id") or "", ("", ""))[1])
        rows = []
        for row in children(child(root, "sheetData"), "row"):
            cells: list[str] = []
            for cell in children(row, "c"):
                reference = cell.get("r")
                index = column_index(reference) if reference else len(cells)
                value = value_of(cell)
                if value and index < MAX_COLUMNS:
                    cells.extend([""] * (index + 1 - len(cells)))
                    cells[index] = value
            rows.append(cells)
        table = markdown_table(rows)
        if table:
            sheets.append(f"## {sheet.get('name', '')}\n\n{table}")
    return "\n\n".join(sheets)


# -- PowerPoint ---------------------------------------------------------


def pptx_to_markdown(data: bytes) -> str:
    archive = Archive(data)
    name = "ppt/presentation.xml"
    presentation = archive.xml(name)
    if presentation is None:
        raise FileConversionException("Not a PowerPoint presentation")
    relations = archive.relations(name)

    def paragraphs(body: Optional[Element]) -> list[str]:
        lines = []
        for paragraph in children(body, "p"):
            text = "".join(
                "\n" if local(node) == "br" else node.text or ""
                for node in paragraph.iter()
                if local(node) in ("t", "br")
            ).strip()
            if text:
                level = attr(child(paragraph, "pPr"), "lvl") or "0"
                lines.append("    " * (int(level) if level.isdecimal() else 0) + text)
        return lines

    def shapes(tree: Optional[Element]) -> Iterator[str]:
        for shape in tree if tree is not None else ():
            tag = local(shape)
            if tag == "grpSp":
                yield from shapes(shape)
            elif tag == "sp":
                lines = paragraphs(child(shape, "txBody"))
                place = child(shape, "nvSpPr", "nvPr", "ph")
                kind = attr(place, "type")
                if not lines or kind in ("sldNum", "dt", "ftr"):
                    continue
                if kind in ("title", "ctrTitle"):
                    yield f"## {' '.join(' '.join(lines).split())}"
                elif place is not None and kind != "subTitle":
                    # The text of a content placeholder is a list.
                    yield "\n".join(re.sub(r"^( *)", r"\1- ", line, count=1) for line in lines)
                else:
                    yield "\n".join(line.strip() for line in lines)
            elif tag == "graphicFrame":
                for table in descendants(shape, "tbl"):
                    yield markdown_table(
                        [
                            [" ".join(paragraphs(child(cell, "txBody"))) for cell in children(row, "tc")]
                            for row in children(table, "tr")
                        ]
                    )

    slides = []
    for number, slide in enumerate(children(child(presentation, "sldIdLst"), "sldId"), 1):
        # Two attributes are called "id"; the relation is the one with a namespace.
        relation = next((value for key, value in slide.attrib.items() if key.endswith("}id")), "")
        path = relations.get(relation, ("", ""))[1]
        blocks = [
            block for block in shapes(child(archive.xml(path), "cSld", "spTree")) if block
        ]
        for kind, target in archive.relations(path).values() if path else ():
            if kind == "notesSlide":
                notes = [
                    line
                    for shape in descendants(archive.xml(target) or Element("none"), "sp")
                    if attr(child(shape, "nvSpPr", "nvPr", "ph"), "type") == "body"
                    for line in paragraphs(child(shape, "txBody"))
                ]
                if notes:
                    blocks.append("### Notes\n\n" + "\n".join(notes))
        slides.append("\n\n".join([f"<!-- Slide {number} -->", *blocks]))
    return "\n\n".join(slides)


# -- OpenDocument -------------------------------------------------------


def odf_to_markdown(data: bytes) -> str:
    root = Archive(data).xml("content.xml")
    body = child(root, "body")
    if body is None:
        raise FileConversionException("Not an OpenDocument file")

    def repeat(node: Element, name: str) -> int:
        value = attr(node, name) or "1"
        return int(value) if value.isdecimal() else 1

    def inline(node: Element) -> str:
        text = node.text or ""
        for part in node:
            tag = local(part)
            if tag == "s":
                text += " " * min(repeat(part, "c"), 100)
            elif tag == "tab":
                text += "\t"
            elif tag == "line-break":
                text += "\n"
            elif tag == "a":
                label, target = inline(part), attr(part, "href") or ""
                linked = label.strip() and re.match(r"(https?|mailto):", target)
                text += f"[{label.strip()}]({target})" if linked else label
            elif tag not in ("note", "annotation", "tracked-changes", "frame"):
                text += inline(part)
            text += part.tail or ""
        return text

    def rows(table: Element) -> Iterator[list[str]]:
        for node in table:
            if local(node) == "table-row":
                cells: list[str] = []
                for cell in node:
                    if local(cell) in ("table-cell", "covered-table-cell"):
                        text = " ".join(value for value, _ in blocks(cell))
                        # Empty cells are repeated up to the sheet's edge.
                        cells += [text] * min(
                            repeat(cell, "number-columns-repeated"), MAX_COLUMNS - len(cells)
                        )
                while cells and not cells[-1]:
                    cells.pop()
                if cells:
                    for _ in range(min(repeat(node, "number-rows-repeated"), 1000)):
                        yield cells
            elif local(node) in ("table-header-rows", "table-rows", "table-row-group"):
                yield from rows(node)

    def blocks(parent: Element, depth: int = 0) -> Iterator[tuple[str, bool]]:
        for node in parent:
            tag = local(node)
            if tag == "h":
                text = " ".join(inline(node).split())
                if text:
                    yield f"{'#' * min(repeat(node, 'outline-level'), 6)} {text}", False
            elif tag == "p":
                yield inline(node).strip(), False
            elif tag == "list":
                for item in children(node, "list-item"):
                    for text, is_item in blocks(item, depth + 1):
                        yield (text if is_item else f"{'    ' * depth}- {text}" if text else ""), True
            elif tag == "table":
                text = markdown_table(list(rows(node)))
                name = attr(node, "name")
                sheet = local(parent) == "spreadsheet"
                yield f"## {name}\n\n{text}" if text and sheet and name else text, False
            elif tag == "page":
                yield f"<!-- {attr(node, 'name') or 'Slide'} -->", False
                yield from blocks(node, depth)
            elif tag in ("text", "spreadsheet", "presentation", "section", "frame", "text-box"):
                yield from blocks(node, depth)

    return join_blocks(blocks(body))


# -- EPUB ---------------------------------------------------------------


def epub_to_markdown(data: bytes) -> str:
    archive = Archive(data)
    container = archive.xml("META-INF/container.xml")
    path = next(
        (node.get("full-path", "") for node in descendants(container, "rootfile")), ""
    ) if container is not None else ""
    package = archive.xml(path)
    if package is None:
        raise FileConversionException("Not an EPUB book")
    items = {
        item.get("id"): posixpath.normpath(
            posixpath.join(posixpath.dirname(path), unquote(item.get("href", "")))
        )
        for item in children(child(package, "manifest"), "item")
    }
    metadata = child(package, "metadata")
    title = "".join(getattr(child(metadata, "title"), "text", None) or "").strip()
    creators = [node.text.strip() for node in children(metadata, "creator") if node.text]
    parts = [f"# {title}"] if title else []
    if creators:
        parts.append(f"*{', '.join(creators)}*")
    for item in children(child(package, "spine"), "itemref"):
        name = items.get(item.get("idref"), "")
        if name in archive.names:
            parts.append(str(html_to_markdown(decode_html(archive.read(name)))))
    return "\n\n".join(part for part in parts if part)


CONVERTERS: dict[str, Callable[[bytes], str]] = {
    ".docx": docx_to_markdown,
    ".docm": docx_to_markdown,
    ".xlsx": xlsx_to_markdown,
    ".xlsm": xlsx_to_markdown,
    ".pptx": pptx_to_markdown,
    ".pptm": pptx_to_markdown,
    ".odt": odf_to_markdown,
    ".ods": odf_to_markdown,
    ".odp": odf_to_markdown,
    ".epub": epub_to_markdown,
}
