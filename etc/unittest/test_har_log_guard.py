import json
import unittest

from g4f.har import sanitize_har_text, strip_har_binary


# TestCase (not plain pytest functions) so the serial
# ``python -m etc.unittest`` fallback collects these too, not only
# the pytest-xdist CI runner.
class TestHarLogGuard(unittest.TestCase):
    def test_strip_har_binary_keeps_non_dict_log(self):
        har = {"log": None}
        self.assertEqual(strip_har_binary(har), {"log": None})

    def test_sanitize_har_text_keeps_non_dict_log(self):
        text = '{"log": "invalid"}'
        self.assertEqual(json.loads(sanitize_har_text(text)), {"log": "invalid"})


if __name__ == "__main__":
    unittest.main()
