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
    # The backup catalog and an authenticated account catalog can
    # differ; cache them separately so the static fallback list below
    # (served while unconfigured) never shadows a real catalog fetch.
    models_cache_by_auth = True
    add_thought_signature = True
    # Verified catalog ids (backup catalog probed live, GET only,
    # 2026-12-26 via https://g4f.space/api/gemini/v1/models: the
    # free Gemini catalog; gemini-helium and gemini-4-helium added
    # then, the other 23 ids were already listed).  This is the
    # static claim registry generation and router matching may use
    # while no API key is configured: the
    # catalog is auth-gated there, so without this list GeminiPro
    # contributed no models at all and create_model_map() instead
    # claimed every model_map key containing "gemini"/"gemma" --
    # including Gemini-web alias names (gemini-auto,
    # gemini-3.5-flash-thinking), names absent
    # from the catalog (gemini-3-pro-preview, gemini-3.1-pro,
    # gemini-3.8-pro) and every gemma-* key.  Only ids listed here
    # (or returned by a live catalog fetch, or named by an explicit
    # alias / best_provider entry) may be claimed now.  A direct
    # get_models() call still fetches the live catalog; this list is
    # only the fallback when that fetch is unavailable.
    fallback_models = [
        "models/gemini-3-flash-preview",
        "models/gemini-3.1-flash-lite",
        "models/gemini-3.1-flash-lite-preview",
        "models/gemini-3.5-flash",
        "models/gemini-3.5-flash-lite",
        "models/gemini-3.5-transcribe",
        "models/gemini-3.6-flash",
        "models/gemini-3.7-flash",
        "models/gemini-3.8-flash",
        "models/gemini-4-argon",
        "models/gemini-4-carbon",
        "models/gemini-4-helium",
        "models/gemini-4-hydrogen",
        "models/gemini-4-neon",
        "models/gemini-decision-1",
        "models/gemini-decision-2",
        "models/gemini-flash-latest",
        "models/gemini-flash-lite-latest",
        "models/gemini-helium",
        "models/gemini-nano-banana-2.1",
        "models/gemini-nano-banana-3",
        "models/gemini-omni-1.1-flash",
        "models/gemini-omni-1.2-flash",
        "models/gemini-omni-flash-preview",
        "models/gemini-transcribe-1",
    ]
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
