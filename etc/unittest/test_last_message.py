import unittest

from g4f.providers.helper import get_last_message


class TestGetLastMessage(unittest.TestCase):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "Read this aloud."},
    ]

    def test_returns_last_message(self):
        self.assertEqual(get_last_message(self.messages), "Read this aloud.")

    def test_skips_empty_messages(self):
        messages = [*self.messages, {"role": "user", "content": " "}]
        self.assertEqual(get_last_message(messages), "Read this aloud.")

    def test_prompt_takes_precedence(self):
        self.assertEqual(get_last_message(self.messages, "Prompt"), "Prompt")

    def test_no_text(self):
        self.assertIsNone(get_last_message([{"role": "user", "content": ""}]))


if __name__ == "__main__":
    unittest.main()
