from __future__ import annotations

from ..template import OpenaiTemplate


class BlazeAPI(OpenaiTemplate):
    """BlazeAPI free endpoint: OpenAI-compatible gateway.

    Needs a BlazeAPI key (free account, email verification, daily
    credit allowance on the free models).  This provider targets the
    documented free base URL, not the paid catalogue.
    """

    label = "BlazeAPI"
    url = "https://blazeapi.org"
    login_url = "https://blazeapi.org"
    base_url = "https://api.blazeapi.org/free/v1"
    working = True
    needs_auth = True
    default_model = "deepseek-v4.1-flash"
