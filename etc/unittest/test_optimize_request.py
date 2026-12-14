"""Tests for g4f.tools.optimize_request."""

import unittest

from g4f.tools.optimize_request import optimize_request, optimize_tools


WORKFLOW = (
    "CRITICAL workflow:\n"
    "1. Plan tasks by writing {word} list with specific, actionable items\n"
    "2. Mark ONE {word} as in-progress before starting work\n"
    "3. Complete the work for that specific {word}\n"
    "4. Mark that {word} as completed IMMEDIATELY\n"
    "5. Move to next {word} and repeat"
)


class ManageTodoWorkflowTests(unittest.TestCase):
    def _optimize(self, word, prefix="CRITICAL "):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "manage_todo_list",
                    "description": prefix + WORKFLOW.format(word=word),
                },
            }
        ]
        optimized, _, _ = optimize_tools(tools)
        return optimized[0]["function"]["description"]

    def test_condenses_workflow_wording_variants(self):
        for word in ("todo", "to-do", "to do"):
            with self.subTest(word=word):
                description = self._optimize(word)
                self.assertEqual(
                    description,
                    "Workflow: write todos → mark one as in-progress → "
                    "complete it → mark completed → repeat.",
                )

    def test_condenses_workflow_without_prefix_and_uppercase(self):
        description = self._optimize("TO-DO", prefix="")
        self.assertEqual(
            description,
            "Workflow: write todos → mark one as in-progress → "
            "complete it → mark completed → repeat.",
        )


class ToolMessageOptimizationTests(unittest.TestCase):
    def test_repeated_assistant_content_keeps_distinct_tool_calls(self):
        messages = [
            {"role": "assistant", "content": "Checking", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "check", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "first"},
            {"role": "assistant", "content": "Checking", "tool_calls": [
                {"id": "call_2", "type": "function", "function": {"name": "check", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_2", "content": "second"},
        ]
        expected = list(messages)
        optimize_request(messages, None)
        self.assertEqual(messages, expected)

    def test_history_trimming_keeps_complete_parallel_tool_exchange(self):
        assistant = {"role": "assistant", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "check", "arguments": "{}"}},
            {"id": "call_2", "type": "function", "function": {"name": "check", "arguments": "{}"}},
        ]}
        replies = [
            {"role": "tool", "tool_call_id": "call_1", "content": "first"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second"},
        ]
        messages = [{"role": "user", "content": "old"}] + [assistant] + replies
        messages += [{"role": "user", "content": f"message {i}"} for i in range(39)]

        optimize_request(messages, None)

        self.assertEqual(messages[:3], [assistant] + replies)
        self.assertEqual(len(messages), 42)

    def test_repeated_user_turn_is_kept(self):
        # "again" sent twice, further apart, is two real turns: dropping the
        # last one would leave the model answering the previous request.
        messages = [
            {"role": "user", "content": "Write a poem"},
            {"role": "assistant", "content": "Roses..."},
            {"role": "user", "content": "again"},
            {"role": "assistant", "content": "Violets..."},
            {"role": "user", "content": "again"},
        ]
        expected = list(messages)
        optimize_request(messages, None)
        self.assertEqual(messages, expected)

    def test_adjacent_duplicate_turn_is_collapsed(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "user", "content": "hello"},
        ]
        optimize_request(messages, None)
        self.assertEqual(messages, [{"role": "user", "content": "hello"}])

    def test_empty_trailing_tool_reply_is_preserved(self):
        messages = [
            {"role": "assistant", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "check", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": ""},
        ]
        expected = list(messages)
        optimize_request(messages, None)
        self.assertEqual(messages, expected)

    def test_trailing_assistant_tool_call_is_preserved(self):
        messages = [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "check", "arguments": "{}"}}
        ]}]
        expected = list(messages)
        optimize_request(messages, None)
        self.assertEqual(messages, expected)


if __name__ == "__main__":
    unittest.main()
