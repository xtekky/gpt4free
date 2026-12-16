"""OpenaiChat/ChatGPT system prompt (#3634) and truncated replies (#3635).

All transports here are fakes: SSE lines are hand-built patch-protocol
events and the browser is mocked. No real ChatGPT account is used.
"""
import importlib
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from g4f import debug
from g4f.Provider.free.ChatGPT import ChatGPT
from g4f.Provider.needs_auth.OpenaiAccount import OpenaiAccount
from g4f.Provider.needs_auth.OpenaiChat import (
    ContentReferences,
    Conversation,
    OpenaiChat,
    OpenAISources,
)
from g4f.providers.response import AuthResult

CHATGPT_MODULE = importlib.import_module("g4f.Provider.free.ChatGPT")

SYSTEM = "You are a professional translation engine. Answer in Russian."
USER = "Translate into Russian:\n\ntest"


def snapshot(text, *, message_id="msg-1", status="in_progress", finish=None,
             recipient="all", channel="final"):
    message = {
        "id": message_id,
        "author": {"role": "assistant"},
        "recipient": recipient,
        "channel": channel,
        "status": status,
        "content": {"content_type": "text", "parts": [text]},
        "metadata": {},
    }
    if finish:
        message["metadata"]["finish_details"] = {"type": finish}
    return {"v": {"conversation_id": "conv-1", "message": message}}


async def parse(lines, conversation=None):
    """Feed fake SSE lines through the real patch parser."""
    conversation = conversation or Conversation()
    chunks = []
    for line in lines:
        raw = b"data: " + json.dumps(line).encode()
        async for chunk in OpenaiChat.iter_messages_line(
            MagicMock(), AuthResult(headers={}), raw, conversation,
            OpenAISources([]), ContentReferences(),
        ):
            chunks.append(chunk)
    text = "".join(c for c in chunks if isinstance(c, str))
    return text, conversation


class TestSystemPromptFolding(unittest.TestCase):
    def test_create_messages_folds_system_into_first_user(self):
        messages = OpenaiChat.create_messages([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ])
        self.assertEqual([m["author"]["role"] for m in messages], ["user"])
        parts = messages[0]["content"]["parts"]
        self.assertEqual(parts, [f"{SYSTEM}\n\n{USER}"])

    def test_create_messages_folds_developer_and_mid_conversation_system(self):
        messages = OpenaiChat.create_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "developer", "content": SYSTEM},
            {"role": "user", "content": USER},
        ])
        self.assertEqual(
            [m["author"]["role"] for m in messages],
            ["user", "assistant", "user"],
        )
        self.assertEqual(messages[0]["content"]["parts"], ["hi"])
        self.assertEqual(messages[2]["content"]["parts"], [f"{SYSTEM}\n\n{USER}"])

    def test_create_messages_system_only_becomes_user(self):
        messages = OpenaiChat.create_messages([
            {"role": "system", "content": SYSTEM},
        ])
        self.assertEqual([m["author"]["role"] for m in messages], ["user"])
        self.assertEqual(messages[0]["content"]["parts"], [SYSTEM])

    def test_create_messages_without_system_unchanged(self):
        messages = OpenaiChat.create_messages([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "again"},
        ])
        self.assertEqual(
            [m["content"]["parts"][0] for m in messages],
            ["hi", "hello", "again"],
        )

    def test_account_create_messages_folds_system(self):
        messages = OpenaiAccount._create_messages([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ])
        self.assertEqual([m["author"]["role"] for m in messages], ["user"])
        self.assertEqual(messages[0]["content"]["parts"], [f"{SYSTEM}\n\n{USER}"])


class TestChatGPTSystemPrompt(unittest.IsolatedAsyncioTestCase):
    async def test_system_prompt_is_typed_into_new_chat(self):
        browser = MagicMock()
        browser.__aenter__ = AsyncMock(return_value=browser)
        browser.navigate = AsyncMock()
        browser.evaluate_js = AsyncMock(side_effect=[
            True, None, True, None,
            {"text": "Answer", "done": True},
            {"conversation_id": "c1", "message_id": "m1"},
        ])
        with patch.object(CHATGPT_MODULE, "CDPSession", return_value=browser), \
                patch.object(debug, "version_check", False):
            chunks = [chunk async for chunk in ChatGPT.create_async_generator(
                model=ChatGPT.default_model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": USER},
                ],
            )]
        self.assertIn("Answer", chunks)
        typed = browser.evaluate_js.await_args_list[1].args[0]
        self.assertIn(SYSTEM, typed)
        self.assertLess(typed.index(SYSTEM), typed.index("Translate into Russian"))
        # The poller must not call a reply done while generation is running.
        poller = browser.evaluate_js.await_args_list[3].args[0]
        self.assertIn("stop-button", poller)
        self.assertTrue(ChatGPT.supports_system_message)


class TestTruncationParser(unittest.IsolatedAsyncioTestCase):
    async def test_batch_content_after_metadata_is_not_dropped(self):
        text, conversation = await parse([
            {"p": "/message/content/parts/0", "o": "append", "v": "Hello"},
            {"v": [
                {"p": "/message/metadata", "o": "replace",
                 "v": {"finish_details": {"type": "stop"}}},
                {"p": "/message/content/parts/0", "o": "append", "v": " tail"},
            ]},
        ])
        self.assertEqual(text, "Hello tail")
        self.assertEqual(conversation.finish_reason, "stop")

    async def test_metadata_without_finish_details_keeps_finish_reason(self):
        text, conversation = await parse([
            {"v": [
                {"p": "/message/content/parts/0", "o": "append", "v": "partial"},
                {"p": "/message/metadata", "o": "replace",
                 "v": {"finish_details": {"type": "max_tokens"}}},
            ]},
            {"v": [
                {"p": "/message/metadata", "o": "replace",
                 "v": {"citations": []}},
            ]},
        ])
        self.assertEqual(text, "partial")
        self.assertEqual(conversation.finish_reason, "max_tokens")

    async def test_final_snapshot_recovers_missing_tail(self):
        # Shape of #3635: appends stop mid-word, the finished message
        # snapshot carries the complete text.
        text, conversation = await parse([
            snapshot("", status="in_progress"),
            {"p": "/message/content/parts/0", "o": "append", "v": "От староф"},
            snapshot("От старофранцузского слова.", status="finished_successfully",
                     finish="stop"),
        ])
        self.assertEqual(text, "От старофранцузского слова.")
        self.assertEqual(conversation.finish_reason, "stop")

    async def test_snapshot_first_chunk_not_duplicated(self):
        text, _ = await parse([
            snapshot("Hel"),
            {"p": "/message/content/parts/0", "o": "append", "v": "lo"},
            snapshot("Hello", status="finished_successfully", finish="stop"),
        ])
        self.assertEqual(text, "Hello")

    async def test_replace_patch_recovers_missing_tail(self):
        text, _ = await parse([
            {"p": "/message/content/parts/0", "o": "append", "v": "Hello wor"},
            {"p": "/message/content/parts/0", "o": "replace", "v": "Hello world!"},
        ])
        self.assertEqual(text, "Hello world!")

    async def test_parts_array_patch_recovers_missing_tail(self):
        text, _ = await parse([
            {"p": "/message/content/parts/0", "o": "append", "v": "Hello wor"},
            {"p": "/message/content/parts", "o": "replace", "v": ["Hello world!"]},
        ])
        self.assertEqual(text, "Hello world!")

    async def test_top_level_metadata_patch_sets_finish_reason(self):
        _, conversation = await parse([
            {"p": "/message/content/parts/0", "o": "append", "v": "done"},
            {"p": "/message/metadata", "o": "replace",
             "v": {"finish_details": {"type": "max_tokens"}}},
        ])
        self.assertEqual(conversation.finish_reason, "max_tokens")

    async def test_text_dropped_while_recipient_not_all_is_recovered(self):
        text, conversation = await parse([
            snapshot("", recipient="browser"),
            {"p": "/message/content/parts/0", "o": "append", "v": "final answer"},
            snapshot("final answer", status="finished_successfully", finish="stop"),
        ])
        self.assertEqual(text, "final answer")
        self.assertEqual(conversation.finish_reason, "stop")

    async def test_plain_append_stream_unchanged(self):
        text, conversation = await parse([
            snapshot(""),
            {"p": "/message/content/parts/0", "o": "append", "v": "one "},
            {"v": "two"},
            {"v": [
                {"p": "/message/content/parts/0", "o": "append", "v": " three"},
                {"p": "/message/metadata", "o": "replace",
                 "v": {"finish_details": {"type": "stop"}}},
            ]},
        ])
        self.assertEqual(text, "one two three")
        self.assertEqual(conversation.finish_reason, "stop")


if __name__ == "__main__":
    unittest.main()
