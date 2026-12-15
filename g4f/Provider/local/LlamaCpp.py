from __future__ import annotations

import os

from ..template import OpenaiTemplate


def get_base_url() -> str:
    """The OpenAI-compatible base URL of the local llama.cpp llama-server.

    11435 is the port `sandbox-cli llamacpp` starts it on (8080, llama-server's
    own default, is taken by the g4f API in the sandbox).
    """
    base_url = os.environ.get("LLAMACPP_BASE_URL")
    if base_url:
        base_url = base_url.rstrip("/")
        return base_url if base_url.endswith("/v1") else f"{base_url}/v1"
    host = os.environ.get("LLAMACPP_HOST") or "127.0.0.1"
    port = os.environ.get("LLAMACPP_PORT") or "11435"
    return f"http://{host}:{port}/v1"


class LlamaCpp(OpenaiTemplate):
    """A locally running llama.cpp server: on-device models, for example in
    the Android app's container (Store → llama.cpp), without WebGPU."""

    label = "llama.cpp (local)"
    url = "https://github.com/ggml-org/llama.cpp"
    base_url = get_base_url()
    health_url = f"{base_url}/models"
    working = True
    active_by_default = False
    needs_auth = False
    sort_models = False

    # llama-server serves the one model it was started with and accepts any
    # model name for it.
    default_model = "local"
    models: list[str] = []

    @classmethod
    def get_models(cls, api_key: str = None, **kwargs) -> list[str]:
        if cls.models:
            return cls.models
        timeout = kwargs.pop("timeout", 2)
        try:
            models = super().get_models(api_key=api_key, timeout=timeout, **kwargs)
        except Exception:
            # A local service: stay quiet when it is not running.
            return [cls.default_model]
        cls.models = list(models or []) or [cls.default_model]
        cls.default_model = cls.models[0]
        return cls.models
