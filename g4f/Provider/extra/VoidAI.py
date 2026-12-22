from __future__ import annotations

from ..template import OpenaiTemplate


class VoidAI(OpenaiTemplate):
    """VoidAI: OpenAI-compatible unified gateway.

    Needs a VoidAI API key; the free plan grants daily credits
    (125,000/day at the time of writing) and the public catalogue
    marks which models the free plan may use (probed 2026-12-16:
    100 models, 51 free-plan chat models).  The default model is a
    free-plan model and the one VoidAI's own quickstart uses.
    """

    label = "VoidAI"
    url = "https://voidai.app"
    login_url = "https://voidai.app"
    base_url = "https://api.voidai.app/v1"
    working = True
    needs_auth = True
    default_model = "gpt-4o-mini"
