"""Tests for the Python fallback of the apply_patch tool."""

import tempfile
import unittest
from pathlib import Path

from g4f.mcp.apply_patch import _apply_patch_python, apply_patch_with_fallback

ORIGINAL = "import os\n\ndef keep_me():\n    return 1\n\ndef other():\n    return 2\n"


class ApplyPatchTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.target = Path(temp_dir.name) / "module.py"
        self.target.write_text(ORIGINAL)

    def test_mismatched_patch_leaves_file_unchanged(self):
        # Neither the context nor the removed line exists in the file.
        patch = (
            "--- module.py\n+++ module.py\n@@ -3,2 +3,2 @@\n"
            " def missing():\n-    return 'old'\n+    return 'new'\n"
        )
        result = apply_patch_with_fallback(patch, str(self.target), backup=False)
        self.assertFalse(result["success"])
        self.assertEqual(self.target.read_text(), ORIGINAL)

    def test_matching_patch_is_applied(self):
        patch = (
            "@@ -3,2 +3,3 @@\n def keep_me():\n-    return 1\n"
            "+    value = 10\n+    return value\n"
            "@@ -6,2 +7,2 @@\n def other():\n-    return 2\n+    return 20\n"
        )
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(
            self.target.read_text(),
            "import os\n\ndef keep_me():\n    value = 10\n    return value\n\n"
            "def other():\n    return 20\n",
        )

    def test_unprefixed_blank_context_line_is_kept(self):
        # Models and editors often strip the single space of a blank context line.
        patch = "@@ -1,3 +1,3 @@\n-import os\n+import sys\n\n def keep_me():\n"
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(
            self.target.read_text(), ORIGINAL.replace("import os", "import sys")
        )

    def test_insertion_without_context_goes_after_the_given_line(self):
        patch = "@@ -1,0 +2 @@\n+import sys\n"
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(
            self.target.read_text(),
            ORIGINAL.replace("import os\n", "import os\nimport sys\n"),
        )

    def test_git_format_patch_signature_is_not_a_removed_line(self):
        patch = (
            "From 0123456 Mon Sep 17 00:00:00 2001\nSubject: [PATCH] Change\n\n---\n"
            "diff --git a/module.py b/module.py\n--- a/module.py\n+++ b/module.py\n"
            "@@ -6,2 +6,2 @@ def keep_me():\n def other():\n-    return 2\n"
            "+    return 20\n-- \n2.43.0\n\n"
        )
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(
            self.target.read_text(), ORIGINAL.replace("return 2", "return 20")
        )

    def test_at_signs_in_a_line_do_not_end_the_hunk(self):
        patch = (
            "@@ -3,2 +3,3 @@\n def keep_me():\n-    return 1\n"
            "+    value = '@@ -1 +1 @@'\n+    return value\n"
        )
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(
            self.target.read_text(),
            ORIGINAL.replace(
                "    return 1\n", "    value = '@@ -1 +1 @@'\n    return value\n"
            ),
        )

    def test_truncated_patch_leaves_file_unchanged(self):
        # The header announces two removed lines, but the patch ends after one.
        patch = "@@ -2,3 +2,1 @@\n \n-def keep_me():"
        result = _apply_patch_python(patch, str(self.target))
        self.assertFalse(result.success)
        self.assertEqual(self.target.read_text(), ORIGINAL)

    def test_hunk_longer_than_its_header_leaves_file_unchanged(self):
        # The header announces one removed line, but the hunk has two.
        patch = "@@ -3 +3 @@\n-def keep_me():\n+def kept():\n-    return 1\n"
        result = _apply_patch_python(patch, str(self.target))
        self.assertFalse(result.success)
        self.assertEqual(self.target.read_text(), ORIGINAL)

    def test_already_applied_patch_is_a_no_op(self):
        patch = "@@ -3,2 +3,2 @@\n def keep_me():\n-    return 0\n+    return 1\n"
        result = _apply_patch_python(patch, str(self.target))
        self.assertTrue(result.success)
        self.assertEqual(result.output, "Patch already applied")
        self.assertEqual(self.target.read_text(), ORIGINAL)


if __name__ == "__main__":
    unittest.main()
