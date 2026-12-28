"""Official Z.ai API (https://docs.z.ai), used by GLM when an API key is set."""

from __future__ import annotations

from ..template import OpenaiTemplate


class GLMApi(OpenaiTemplate):
    label = "GLM API"
    url = "https://z.ai"
    login_url = "https://z.ai/manage-apikey/apikey-list"
    base_url = "https://api.z.ai/api/paas/v4"
    parent = "GLM"
    working = True
    needs_auth = True
    models_needs_auth = True
    default_model = "glm-5.3-flash"
