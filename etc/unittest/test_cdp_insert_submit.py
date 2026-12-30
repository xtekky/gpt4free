"""Regression tests for CDPSession.insert_text_and_submit (#3715)."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from g4f.requests.cdp import CDPSession


class _FakeInsertSession(CDPSession):
    """Minimal CDPSession subclass recording CDP calls and scripted JS results."""

    def __init__(self, js_handler, **kwargs):
        super().__init__(**kwargs)
        self._js_handler = js_handler
        self.cdp_calls: list[tuple[str, dict]] = []
        self.js_scripts: list[str] = []

    async def call(self, method: str, _browser_level: bool = False, **params):
        self.cdp_calls.append((method, params))
        return {}

    async def wrapped_js(self, expression: str):
        self.js_scripts.append(expression)
        return self._js_handler(expression, self.cdp_calls)


class TestCDPInsertTextAndSubmit(unittest.IsolatedAsyncioTestCase):
    async def test_visible_textarea_brings_to_front_clicks_and_uses_value_setter(self):
        poll_count = {"send": 0}

        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Hello Copilot",
                    "found": True,
                    "tag": "TEXTAREA",
                    "isContentEditable": False,
                    "x": 420,
                    "y": 510,
                    "obscured": False,
                    "aiModeClicked": False,
                }
            if "HTMLTextAreaElement" in expr:
                return {"ok": True, "value": "Hello Copilot"}
            if "sendButtonSelectors" in expr:
                poll_count["send"] += 1
                if poll_count["send"] < 2:
                    return {"found": False}
                return {
                    "found": True,
                    "x": 680,
                    "y": 510,
                    "label": "Отправить",
                }
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Hello Copilot")

        self.assertTrue(ok)
        methods = [m for m, _ in session.cdp_calls]
        self.assertIn("Page.bringToFront", methods)
        mouse_clicks = [
            (p["x"], p["y"])
            for m, p in session.cdp_calls
            if m == "Input.dispatchMouseEvent" and p.get("type") == "mousePressed"
        ]
        # Clicked composer center first, then clicked the localized Send button
        self.assertEqual(mouse_clicks, [(420, 510), (680, 510)])
        self.assertEqual(poll_count["send"], 2)

        # Must never overwrite HTMLElement.prototype.innerText
        combined_js = "\n".join(session.js_scripts)
        self.assertNotIn("'innerText'", combined_js)
        self.assertNotIn('"innerText"', combined_js)
        # Must include bare textarea selector and Russian Отправить send label
        self.assertIn("'textarea'", combined_js)
        self.assertIn("Отправить", combined_js)

    async def test_offscreen_window_uses_focus_emulation_not_bring_to_front(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Hello",
                    "found": True,
                    "tag": "TEXTAREA",
                    "isContentEditable": False,
                    "x": 100,
                    "y": 200,
                    "obscured": False,
                    "aiModeClicked": False,
                }
            if "HTMLTextAreaElement" in expr:
                return {"ok": True, "value": "Hello"}
            if "sendButtonSelectors" in expr:
                return {"found": True, "x": 300, "y": 200, "label": "Send"}
            return None

        session = _FakeInsertSession(js_handler, headless=False, window="offscreen")
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Hello")

        self.assertTrue(ok)
        methods = [m for m, _ in session.cdp_calls]
        self.assertIn("Emulation.setFocusEmulationEnabled", methods)
        self.assertNotIn("Page.bringToFront", methods)

    async def test_contenteditable_uses_cdp_insert_text_and_enter_fallback(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Prompt text",
                    "found": True,
                    "tag": "DIV",
                    "isContentEditable": True,
                    "x": 250,
                    "y": 350,
                    "obscured": False,
                    "aiModeClicked": False,
                }
            if "selectAll" in expr:
                return {"focused": True}
            if "verifyComposer" in expr:
                inserted = any(m == "Input.insertText" for m, _ in calls)
                return {"hasText": inserted}
            if "sendButtonSelectors" in expr:
                return {"found": False}
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Prompt text")

        self.assertTrue(ok)
        insert_calls = [
            p for m, p in session.cdp_calls if m == "Input.insertText"
        ]
        self.assertEqual(insert_calls, [{"text": "Prompt text"}])
        key_events = [
            p for m, p in session.cdp_calls if m == "Input.dispatchKeyEvent"
        ]
        self.assertTrue(
            any(
                e.get("type") == "rawKeyDown" and e.get("key") == "Enter"
                for e in key_events
            )
        )
        self.assertTrue(
            any(
                e.get("type") == "keyUp" and e.get("key") == "Enter"
                for e in key_events
            )
        )

    async def test_obscured_composer_is_not_clicked_or_submitted(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Blocked prompt",
                    "found": True,
                    "tag": "TEXTAREA",
                    "isContentEditable": False,
                    "x": 200,
                    "y": 300,
                    "obscured": True,
                    "aiModeClicked": False,
                }
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Blocked prompt")

        self.assertFalse(ok)
        mouse_events = [
            m for m, _ in session.cdp_calls if m == "Input.dispatchMouseEvent"
        ]
        key_events = [
            m for m, _ in session.cdp_calls if m == "Input.dispatchKeyEvent"
        ]
        self.assertEqual(mouse_events, [])
        self.assertEqual(key_events, [])

    async def test_aborts_submit_when_composer_verification_fails(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Missing text",
                    "found": True,
                    "tag": "DIV",
                    "isContentEditable": True,
                    "x": 200,
                    "y": 300,
                    "obscured": False,
                    "aiModeClicked": False,
                }
            if "selectAll" in expr:
                return {"focused": True}
            if "verifyComposer" in expr:
                return {"hasText": False}
            if "execCommand('insertText'" in expr:
                return {"hasText": False}
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Missing text")

        self.assertFalse(ok)
        key_events = [
            m for m, _ in session.cdp_calls if m == "Input.dispatchKeyEvent"
        ]
        self.assertEqual(key_events, [])

    async def test_empty_query_returns_false_without_clicking(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "",
                    "found": False,
                    "aiModeClicked": False,
                }
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("")

        self.assertFalse(ok)
        mouse_events = [
            m for m, _ in session.cdp_calls if m == "Input.dispatchMouseEvent"
        ]
        self.assertEqual(mouse_events, [])

    async def test_contenteditable_falls_back_to_exec_command_without_inner_text(self):
        def js_handler(expr, calls):
            if "fieldSelectors" in expr:
                return {
                    "query": "Fallback prompt",
                    "found": True,
                    "tag": "DIV",
                    "isContentEditable": True,
                    "x": 200,
                    "y": 300,
                    "obscured": False,
                    "aiModeClicked": False,
                }
            if "selectAll" in expr and "execCommand('insertText'" not in expr:
                return {"focused": True}
            if "verifyComposer" in expr:
                # Simulate CDP Input.insertText not updating DOM
                return {"hasText": False}
            if "execCommand('insertText'" in expr:
                return {"hasText": True}
            if "sendButtonSelectors" in expr:
                return {"found": True, "x": 400, "y": 300, "label": "Send"}
            return None

        session = _FakeInsertSession(js_handler, headless=False)
        with patch("g4f.requests.cdp.asyncio.sleep", new=AsyncMock()):
            ok = await session.insert_text_and_submit("Fallback prompt")

        self.assertTrue(ok)
        self.assertTrue(
            any("execCommand('insertText'" in js for js in session.js_scripts)
        )
        combined_js = "\n".join(session.js_scripts)
        self.assertNotIn("'innerText'", combined_js)
        self.assertNotIn('"innerText"', combined_js)


if __name__ == "__main__":
    unittest.main()
