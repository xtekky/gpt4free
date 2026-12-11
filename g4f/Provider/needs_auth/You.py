from __future__ import annotations

from ..template import OpenaiTemplate

class You(OpenaiTemplate):
    label = "You.com"
    url = "https://you.com"
    base_url = "https://g4f.space/api/you.com"
    working = True