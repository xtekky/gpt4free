from __future__ import annotations

from ..template import OpenaiTemplate


class GeminiPro(OpenaiTemplate):
    label = "Google Gemini API"
    url = "https://ai.google.dev"
    login_url = "https://aistudio.google.com/u/0/apikey"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    backup_url = "https://g4f.space/api/gemini"
    health_url = backup_url + "/models"
    active_by_default = True
    working = True
    models_needs_auth = True
    add_thought_signature = True
    # Since 2026-12-01 the Gemini API reroutes gemini-2.5-pro to
    # gemini-3.8-flash and gemini-2.5-flash to gemini-3.5-flash-lite
    # (billed at the replacement rates); the live backup catalog
    # (probed 2026-12-16) lists the replacements and no gemini-2.5
    # model.  Keep the legacy names as aliases but resolve them to
    # the replacement ids explicitly, so the model we send is the
    # model that actually serves the request.  This rerouting is a
    # Gemini API change only: the Gemini web, Antigravity, GitHub
    # Copilot and DeepAI catalogs are separate and keep their own
    # names.  gemini-2.5-flash-lite is not deprecated and is left
    # untouched.
    model_aliases = {
        "gemini-2.5-pro": "models/gemini-3.8-flash",
        "gemini-2.5-flash": "models/gemini-3.5-flash-lite",
        "gemini-3.8-flash": "models/gemini-3.8-flash",
        "gemini-3.5-flash-lite": "models/gemini-3.5-flash-lite",
        "gemini-2.0-flash": "models/gemini-2.0-flash",
        "gemini-2.0-flash-thinking": "models/gemini-2.0-flash-thinking",
    }
