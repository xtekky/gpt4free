from __future__ import annotations

from .Copilot import _CopilotBrowser


class CopilotSession(_CopilotBrowser):
    """Copilot in the shared browser session, pinned to the consumer chat socket."""

    parent = "Copilot"
    label = "Microsoft Copilot (Session)"
    chat_ws_prefix = "wss://copilot.microsoft.com/c/api/chat"
