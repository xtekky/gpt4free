from __future__ import annotations

from ..template import OpenaiTemplate


class Requesty(OpenaiTemplate):
    """Requesty AI gateway: OpenAI-compatible router over many providers.

    Needs a Requesty API key; the free plan serves the zero-priced
    models in the catalogue (200 requests/day, no card, probed
    2026-12-16).  The default model is one of those free routes.
    """

    label = "Requesty"
    url = "https://www.requesty.ai"
    login_url = "https://app.requesty.ai/api-keys"
    base_url = "https://router.requesty.ai/v1"
    working = True
    needs_auth = True
    default_model = "nvidia/nemotron-3.5-lightning-30b-a3b"
