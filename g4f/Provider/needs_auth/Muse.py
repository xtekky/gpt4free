from __future__ import annotations

from ..template import OpenaiTemplate


class Muse(OpenaiTemplate):
    """Meta Muse models via the official Meta Model API.

    The muse.ai personal agent itself has no official public API
    (checked 2026-12-17 against dev.meta.ai docs): there is no guest
    endpoint and no documented cookie/token surface for the agent
    chat, so this provider does not pretend to drive muse.ai.
    What Meta does expose is the Model API at ``api.meta.ai/v1`` --
    OpenAI-compatible Chat Completions (plus Responses/Messages) --
    serving the Muse model family behind the agent: Muse Wonder,
    Muse Spark and Muse Ember, all multimodal (text/image/video/
    audio/PDF in, text out) with a 1,048,576-token context window.

    Needs a Model API key from the dev.meta.ai dashboard, passed as
    ``api_key`` or via ``MODEL_API_KEY`` (Meta's documented variable;
    ``MUSE_API_KEY`` also works).  Pay-as-you-go, Standard mode only:
    the ``-contributor`` Spark variants were removed from Model API
    on 2026-12-16, so they alias to the Standard IDs.  Model list
    verified 2026-12-17 against dev.meta.ai/docs/models and
    /docs/choose-a-model; live generation is untested (no key).
    """

    label = "Meta Muse (Model API)"
    url = "https://muse.ai"
    login_url = "https://dev.meta.ai"
    base_url = "https://api.meta.ai/v1"
    working = True
    needs_auth = True
    models_needs_auth = True
    default_model = "muse-spark-1.3"
    models = [
        default_model,
        "muse-wonder-1.0",
        "muse-spark-1.2",
        "muse-spark-1.1",
        "muse-ember-1.1",
        "muse-ember-1.0",
    ]
    vision_models = list(models)
    model_aliases = {
        "muse-spark": default_model,
        "muse-wonder": "muse-wonder-1.0",
        "muse-ember": "muse-ember-1.1",
        # Removed from Model API 2026-12-16; Meta's docs say to
        # change the ID to the Standard variant.
        "muse-spark-1.3-contributor": "muse-spark-1.3",
        "muse-spark-1.2-contributor": "muse-spark-1.2",
    }
