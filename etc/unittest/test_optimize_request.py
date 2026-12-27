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

    def test_parameters_named_like_schema_keywords_are_kept(self):
        # create_issue(title, body) lost its title, which was still required.
        names = ["title", "default", "examples", "deprecated", "x-tag", "body"]
        schema = {
            "type": "object",
            "title": "CreateIssue",
            "properties": {
                name: {"type": "string", "title": name.upper(), "enum": ["a"]} for name in names
            },
            "$defs": {"title": {"type": "string", "title": "T"}},
            "required": names,
        }
        tools = [{"type": "function", "function": {
            "name": "create_issue", "description": "Create an issue.", "parameters": schema,
        }}]
        optimize_request([{"role": "user", "content": "hi"}], tools)
        result = tools[0]["function"]["parameters"]
        self.assertEqual(result, {
            "type": "object",
            "properties": {name: {"type": "string", "enum": ["a"]} for name in names},
            "$defs": {"title": {"type": "string"}},
            "required": names,
        })

    def test_images_are_never_dropped(self):
        def image(data, *text):
            return {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}},
                *[{"type": "text", "text": part} for part in text],
            ]}

        messages = [
            {"role": "user", "content": "a" * 100}, {"role": "user", "content": "a" * 100},
            image("AAAA", "this"), image("BBBB", "this"), image("CCCC"),
        ]
        expected = messages[1:]
        optimize_request(messages, None)
        self.assertEqual(messages, expected)

    def test_code_and_tool_results_keep_their_blank_lines(self):
        code = "def a():\n    return 1  \n\n\ndef b():\n    return 2\n" * 3
        fenced = "Look at this:   \n```\na\n\n\n\nb\n```\n" * 3
        plain = "text  \n\n\n\nmore text\n" * 5
        messages = [
            {"role": "user", "content": code},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c", "content": plain},
            {"role": "user", "content": fenced},
            {"role": "user", "content": plain},
        ]
        optimize_request(messages, None)
        self.assertEqual(
            [message["content"] for message in messages],
            [code, None, plain, fenced, "text\n\nmore text\n" * 5],
        )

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
