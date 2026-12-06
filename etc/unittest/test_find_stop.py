import unittest

from g4f.client.helper import find_stop


class TestFindStop(unittest.TestCase):
    def test_no_stop(self):
        self.assertEqual(find_stop(None, "abc", "c"), (-1, "abc", "c"))

    def test_stop_inside_chunk_truncates_chunk(self):
        first, content, chunk = find_stop(["STOP"], "Hello STOP more", "lo STOP more")
        self.assertEqual(content, "Hello ")
        self.assertEqual(chunk, "lo ")
        self.assertNotEqual(first, -1)

    def test_stop_started_in_previous_chunk(self):
        # "ST" was part of the previous chunk; nothing of this chunk is kept.
        first, content, chunk = find_stop(["STOP"], "Hello STOP more", "OP more")
        self.assertEqual(content, "Hello ")
        self.assertEqual(chunk, "")
        self.assertNotEqual(first, -1)

    def test_earliest_stop_wins(self):
        _, content, chunk = find_stop(["b", "a"], "xaxb", "xaxb")
        self.assertEqual(content, "x")
        self.assertEqual(chunk, "x")

    def test_empty_stop_is_ignored(self):
        self.assertEqual(find_stop([""], "abc", "abc")[0], -1)


if __name__ == "__main__":
    unittest.main()
