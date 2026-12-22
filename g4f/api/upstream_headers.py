"""Compatibility re-export: the helpers live in g4f.providers.upstream_headers
so providers can use them without importing the API server (uvicorn, FastAPI)."""
from ..providers.upstream_headers import *  # noqa: F401,F403
from ..providers.upstream_headers import is_forwarded, upstream_headers  # noqa: F401
