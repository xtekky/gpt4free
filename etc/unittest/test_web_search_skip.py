"""do_search returns the prompt unchanged when there is nothing to search."""
from __future__ import annotations

import unittest

from g4f.tools.web_search import DEFAULT_INSTRUCTIONS, do_search


class TestDoSearchSkips(unittest.IsolatedAsyncioTestCase):
    async def test_heading_prompt_is_kept(self):
        self.assertEqual(await do_search("## Notes"), ("## Notes", None))

    async def test_prompt_with_instructions_is_kept(self):
        prompt = f"results\n\nInstruction: {DEFAULT_INSTRUCTIONS}"
        self.assertEqual(await do_search(prompt), (prompt, None))

    async def test_empty_prompt_is_kept(self):
        self.assertEqual(await do_search(""), ("", None))
