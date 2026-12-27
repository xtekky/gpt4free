from __future__ import annotations

from ..template import OpenaiTemplate


class AinestraCloud(OpenaiTemplate):
    """Ainestra Cloud: OpenAI-compatible multi-model gateway.

    Requires an Ainestra Cloud API key (set ``AINESTRACLOUD_API_KEY`` or pass
    ``api_key``). Both ``GET /v1/models`` and ``POST /v1/chat/completions``
    require bearer auth, so ``models_needs_auth = True`` prevents unauthenticated
    model discovery calls.
    """

    label = "Ainestra Cloud"
    url = "https://ainestracloud.com"
    login_url = "https://ainestracloud.com"
    base_url = "https://api.ainestracloud.com/v1"
    working = True
    needs_auth = True
    models_needs_auth = True
    default_model = "deepseek-v4-pro"
