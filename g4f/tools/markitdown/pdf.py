"""PDF to text with the first reader that is installed."""

from __future__ import annotations

import importlib
import re
import shutil
import subprocess
from io import BytesIO
from typing import Callable

from .base import FileConversionException, MissingDependencyException


def _pypdf(name: str) -> Callable[[bytes], list[str]]:
    module = importlib.import_module(name)

    def read(data: bytes) -> list[str]:
        reader = module.PdfReader(BytesIO(data))
        if reader.is_encrypted:
            # Many files are encrypted with an empty password.
            reader.decrypt("")
        return [page.extract_text() or "" for page in reader.pages]

    return read


def _pdfminer() -> Callable[[bytes], list[str]]:
    module = importlib.import_module("pdfminer.high_level")
    return lambda data: str(module.extract_text(BytesIO(data))).split("\f")


def _pdftotext() -> Callable[[bytes], list[str]]:
    program = shutil.which("pdftotext")
    if program is None:
        raise ImportError("pdftotext")

    def read(data: bytes) -> list[str]:
        result = subprocess.run(
            [program, "-enc", "UTF-8", "-", "-"], input=data, capture_output=True, timeout=120
        )
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace").strip())
        return result.stdout.decode("utf-8", "replace").split("\f")

    return read


READERS: tuple[Callable[[], Callable[[bytes], list[str]]], ...] = (
    lambda: _pypdf("pypdf"),
    _pdfminer,
    _pdftotext,
    lambda: _pypdf("PyPDF2"),
)


def pdf_to_markdown(data: bytes) -> str:
    error: Exception | None = None
    empty = False
    for load in READERS:
        try:
            read = load()
        except ImportError:
            continue
        try:
            pages = [re.sub(r"[ \t]+\n", "\n", page).strip() for page in read(data)]
        except Exception as e:
            error = error or e
            continue
        text = "\n\n".join(page for page in pages if page)
        if text:
            return text
        empty = True
    if empty:
        raise FileConversionException("The PDF has no text, only images (OCR is not supported)")
    if error is not None:
        raise FileConversionException(f"Cannot read the PDF: {error}") from error
    raise MissingDependencyException(
        'Reading PDF files needs "pypdf" | pip install -U g4f[markitdown-lite]'
    )
