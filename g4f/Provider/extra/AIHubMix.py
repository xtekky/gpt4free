from __future__ import annotations

from ..template import OpenaiTemplate


class AIHubMix(OpenaiTemplate):
    """AIHubMix: OpenAI-compatible aggregator, one key for many models.

    Needs an AIHubMix API key.  The catalogue is fetched live; the
    ``auto`` route is the provider's own default selection.
    """

    label = "AIHubMix"
    url = "https://aihubmix.com"
    login_url = "https://aihubmix.com"
    base_url = "https://aihubmix.com/v1"
    working = True
    needs_auth = True
    default_model = "auto"
