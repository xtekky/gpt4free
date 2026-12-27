"""CDP-over-socket detection for the Android app and its PRoot container.

The container runs a normal Linux Python, so it cannot derive the app process'
``@webview_devtools_remote_<pid>`` socket from its own pid. These tests cover
the environment hand-off that makes provider automation work there too.
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

from g4f.requests import cdp


class WebViewContainerSocketTests(unittest.TestCase):
    def test_container_is_android(self):
        with patch.dict(os.environ, {"G4F_CONTAINER": "1"}, clear=True):
            self.assertTrue(cdp._is_android())

    def test_socket_env_marks_android(self):
        with patch.dict(
            os.environ,
            {"G4F_WEBVIEW_DEVTOOLS_SOCKET": "webview_devtools_remote_123"},
            clear=True,
        ):
            self.assertTrue(cdp._is_android())

    def test_not_android_without_signals(self):
        with patch.dict(os.environ, {}, clear=True), patch(
            "os.path.exists", return_value=False
        ), patch("builtins.__import__", side_effect=ImportError):
            self.assertFalse(cdp._is_android())

    def test_socket_override_wins(self):
        with patch.dict(
            os.environ,
            {"G4F_WEBVIEW_DEVTOOLS_SOCKET": "@webview_devtools_remote_4321"},
            clear=True,
        ):
            self.assertEqual(
                cdp._find_webview_devtools_socket(),
                "webview_devtools_remote_4321",
            )

    def test_app_pid_override(self):
        with patch.dict(os.environ, {"G4F_WEBVIEW_PID": "9876"}, clear=True):
            self.assertEqual(
                cdp._find_webview_devtools_socket(),
                "webview_devtools_remote_9876",
            )

    def test_container_auto_detect_requires_reachable_socket(self):
        with patch.dict(os.environ, {"G4F_CONTAINER": "1"}, clear=True), patch.object(
            cdp, "_find_webview_devtools_socket_exists", return_value=False
        ):
            self.assertFalse(cdp._webview_auto_detect())
        with patch.dict(os.environ, {"G4F_CONTAINER": "1"}, clear=True), patch.object(
            cdp, "_find_webview_devtools_socket_exists", return_value=True
        ):
            self.assertTrue(cdp._webview_auto_detect())

    def test_app_mode_auto_detects_without_container(self):
        with patch.dict(
            os.environ,
            {"G4F_WEBVIEW_DEVTOOLS_SOCKET": "webview_devtools_remote_1"},
            clear=True,
        ):
            self.assertTrue(cdp._webview_auto_detect())

    def test_socket_file_marks_container_without_env(self):
        # A container API session can lose prootEnv(); the app writes the
        # socket name into the bind-mounted scripts directory instead.
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "webview-devtools-socket"
            marker.write_text("@webview_devtools_remote_42\n", encoding="utf-8")
            with patch.object(
                cdp, "_CONTAINER_WEBVIEW_SOCKET_FILE", str(marker)
            ), patch.dict(os.environ, {}, clear=True), patch(
                "os.path.exists", return_value=False
            ), patch("builtins.__import__", side_effect=ImportError):
                self.assertTrue(cdp._is_android())
                self.assertEqual(
                    cdp._find_webview_devtools_socket(),
                    "webview_devtools_remote_42",
                )

    def test_socket_scan_fallback(self):
        proc = (
            "00000000 00000000 00000000 00000000 000000000000 "
            "@webview_devtools_remote_77\n"
        )
        with patch.dict(os.environ, {}, clear=True), patch.object(
            cdp, "_container_webview_socket", return_value=""
        ), patch("builtins.open", mock_open(read_data=proc)):
            self.assertEqual(
                cdp._find_webview_devtools_socket(),
                "webview_devtools_remote_77",
            )

    def test_reachable_socket_beats_stale_handoff(self):
        def request(name, path, timeout=5.0):
            return {"Browser": "WebView"} if name == "webview_devtools_remote_77" else None

        with patch.dict(
            os.environ,
            {"G4F_WEBVIEW_DEVTOOLS_SOCKET": "webview_devtools_remote_1"},
            clear=True,
        ), patch.object(
            cdp, "_webview_devtools_socket_scan",
            return_value=["webview_devtools_remote_77"],
        ), patch.object(cdp, "_webview_devtools_request", side_effect=request):
            self.assertEqual(
                cdp._resolve_webview_devtools_socket(),
                "webview_devtools_remote_77",
            )
            self.assertTrue(cdp._find_webview_devtools_socket_exists())


class AndroidBackgroundWindowTests(unittest.TestCase):
    """New CDP targets process in their own background window on Android:
    attached + INVISIBLE behind the UI, never brought to front/focused;
    showTarget() is the only path that surfaces one (for logins)."""

    ROOT = Path(__file__).resolve().parents[2]
    ACTIVITIES = (
        "projects/android/app/src/main/java/dev/g4f/android/MainActivity.java",
        "projects/android/app/src/main/java/dev/g4f/android/container/"
        "ContainerActivity.java",
    )

    def _source(self, rel):
        return (self.ROOT / rel).read_text(encoding="utf-8")

    def test_targets_open_in_background_window(self):
        for rel in self.ACTIVITIES:
            src = self._source(rel)
            with self.subTest(activity=rel):
                self.assertIn("automationWindows", src)
                self.assertIn("container.setVisibility(View.INVISIBLE)", src)
                self.assertIn("container.setFocusable(false)", src)
                self.assertIn("FOCUS_BLOCK_DESCENDANTS", src)
                # Added as first child: behind the chat/stage UI.
                self.assertRegex(src, r"addView\(container, 0,")
                # createTarget must not surface the window: the only
                # bringToFront on an automation window is in show*.
                create = src.split("private void createAutomationWebView", 1)[1]
                create = create.split("private void showAutomationWebView", 1)[0]
                self.assertNotIn("bringToFront", create)
                self.assertNotIn("requestFocus", create)

    def test_show_hide_bridge(self):
        for rel in self.ACTIVITIES:
            src = self._source(rel)
            with self.subTest(activity=rel):
                self.assertIn("public void showTarget", src)
                self.assertIn("public void hideTarget", src)
                show = src.split("private void showAutomationWebView", 1)[1][:600]
                self.assertIn("View.VISIBLE", show)
                self.assertIn("bringToFront", show)
                hide = src.split("private void hideAutomationWebView", 1)[1][:600]
                self.assertIn("View.INVISIBLE", hide)
                self.assertIn("clearFocus", hide)


if __name__ == "__main__":
    unittest.main()
