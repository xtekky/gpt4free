from __future__ import annotations

from ..template import OpenaiTemplate


class PerplexityApi(OpenaiTemplate):
    label = "Perplexity API"
    url = "https://www.perplexity.ai"
    login_url = "https://www.perplexity.ai/settings/api"
    working = True
    needs_auth = True
    base_url = "https://api.perplexity.ai"
    default_model = "sonar"
    models = [
        default_model,
        "sonar-pro",
        "sonar-reasoning",
        "sonar-reasoning-pro",
    ]
