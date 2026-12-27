"""Tests for reading office documents out of a file bucket."""

import tempfile
import unittest
from pathlib import Path

from g4f.tools import files


class OfficeFileTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.bucket = Path(temp_dir.name)

    def read(self, filename: str) -> str:
        return "".join(files.stream_read_files(self.bucket, [filename]))

    @unittest.skipUnless(files.has_docx, "python-docx is not installed")
    def test_docx_paragraphs_are_on_separate_lines(self):
        document = files.Document()
        document.add_paragraph("First paragraph.")
        document.add_paragraph("Second paragraph.")
        document.save(str(self.bucket / "a.docx"))
        self.assertIn("First paragraph.\nSecond paragraph.\n", self.read("a.docx"))

    @unittest.skipUnless(files.has_odfpy, "odfpy is not installed")
    def test_odt_paragraphs_are_on_separate_lines(self):
        from odf.opendocument import OpenDocumentText

        document = OpenDocumentText()
        document.text.addElement(files.P(text="First paragraph."))
        document.text.addElement(files.P(text="Second paragraph."))
        document.save(str(self.bucket / "a.odt"))
        self.assertIn("First paragraph.\nSecond paragraph.\n", self.read("a.odt"))

    @unittest.skipUnless(files.has_odfpy, "odfpy is not installed")
    def test_odt_formatted_text_is_kept(self):
        from odf.opendocument import OpenDocumentText
        from odf.text import Span

        document = OpenDocumentText()
        paragraph = files.P()
        paragraph.addElement(Span(text="Bold"))
        paragraph.addText(" and plain.")
        document.text.addElement(paragraph)
        document.save(str(self.bucket / "a.odt"))
        self.assertIn("Bold and plain.\n", self.read("a.odt"))

    @unittest.skipUnless(files.has_openpyxl, "pandas is not installed")
    def test_xlsx_rows_are_on_separate_lines_with_header(self):
        try:
            import openpyxl
        except ImportError:
            self.skipTest("openpyxl is not installed")
        workbook = openpyxl.Workbook()
        for row in (["Name", "Age"], ["Ada", 36], ["Bob", 41]):
            workbook.active.append(row)
        workbook.save(self.bucket / "a.xlsx")
        self.assertIn("Name Age\nAda 36\nBob 41\n", self.read("a.xlsx"))


if __name__ == "__main__":
    unittest.main()
