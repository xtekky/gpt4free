from __future__ import annotations

from ..template import OpenaiTemplate


class ZenMux(OpenaiTemplate):
    """ZenMux: OpenAI-compatible gateway over many providers.

    Needs a ZenMux API key (pay-as-you-go or subscription key); the
    catalogue is public and contains zero-priced models (probed
    2026-12-16: 235 models, 6 at $0 prompt/completion).  The default
    model is one of those free routes.
    """

    label = "ZenMux"
    url = "https://zenmux.ai"
    login_url = "https://zenmux.ai/platform/pay-as-you-go"
    base_url = "https://zenmux.ai/api/v1"
    working = True
    needs_auth = True
    default_model = "z-ai/glm-4.7-flash-free"
